import numpy as np
import torch
import gpytorch

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Union


@dataclass
class GPParams:
    lengthscale: float = 5.0
    outputscale: float = 1.0
    noise: float = 1e-4


class _ExactGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood, gp_params: GPParams):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.RBFKernel()
        )

        self.covar_module.base_kernel.lengthscale = gp_params.lengthscale
        self.covar_module.outputscale = gp_params.outputscale
        self.likelihood.noise = gp_params.noise

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


class GPExactRegressor:
    """
    单个 GP regressor 的封装。

    当前职责：
    - 管理训练数据
    - 构建/更新 exact GP
    - 在 eval grid / 指定测试点上预测
    - 提供高信息区域提取
    - 提供 information form 以支持 distributed fusion
    - 提供 RMSE / trace / MI 等指标计算
    """

    def __init__(self, payload: Dict, gp_params: Union[Dict, GPParams], grid_N: int = 100):
        self.grid_N = int(grid_N)

        if isinstance(gp_params, dict):
            self.gp_params = GPParams(
                lengthscale=float(gp_params['lengthscale']),
                outputscale=float(gp_params['outputscale']),
                noise=float(gp_params['noise']),
            )
        else:
            self.gp_params = gp_params

        self.device = torch.device("cpu")

        self.train_x = None
        self.train_y = None
        self.model = None
        self.likelihood = None

        self.eval_x = None
        self.eval_grid_shape = None

        self.set_dataset(payload)
        self._build_eval_grid(payload)
        self._build_model()

    def _get_env_value(self, env_like, key: str):
        """
        兼容两种 env 传入形式：
        1. 真正的环境对象：env_like.Lx
        2. 字典：env_like['Lx']
        """
        if isinstance(env_like, dict):
            if key not in env_like:
                raise KeyError(f"payload['env'] dict 中缺少键: {key}")
            return env_like[key]

        if not hasattr(env_like, key):
            raise AttributeError(f"payload['env'] 对象中缺少属性: {key}")
        return getattr(env_like, key)
    # -------------------------
    # dataset / model
    # -------------------------
    def set_dataset(self, payload: Dict):
        X = np.asarray(payload['X'], dtype=np.float32)
        y = np.asarray(payload['y'], dtype=np.float32).reshape(-1)

        self.train_x = torch.tensor(X, dtype=torch.float32, device=self.device)
        self.train_y = torch.tensor(y, dtype=torch.float32, device=self.device)

    def set_dataset_global(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).reshape(-1)

        self.train_x = torch.tensor(X, dtype=torch.float32, device=self.device)
        self.train_y = torch.tensor(y, dtype=torch.float32, device=self.device)
        self._build_model()

    def select_agent_dataset(self, payload: Dict, agent_id: int) -> Dict:
        """
        从全局 payload 中提取单个 agent 的局部数据，返回兼容 payload 格式。
        """
        agent_payload = {
            'X': payload['per_agent'][agent_id]['X'],
            'y': payload['per_agent'][agent_id]['y'],
            'per_agent': [payload['per_agent'][agent_id]],
            'env': payload['env'],
        }
        return agent_payload

    def update_dataset_from_payload(self, payload: Dict):
        """
        更新训练数据并重建 GP 模型。
        """
        self.set_dataset(payload)
        self._build_model()

    def _build_eval_grid(self, payload: Dict):
        """
        构建 GP 评估网格。

        兼容：
        - payload['env'] 是环境对象
        - payload['env'] 是字典
        """
        env_like = payload['env']

        Lx = float(self._get_env_value(env_like, 'Lx'))
        Ly = float(self._get_env_value(env_like, 'Ly'))

        gx = np.linspace(0.0, Lx, self.grid_N, dtype=np.float32)
        gy = np.linspace(0.0, Ly, self.grid_N, dtype=np.float32)
        Xg, Yg = np.meshgrid(gx, gy, indexing='xy')
        eval_xy = np.stack([Xg.ravel(), Yg.ravel()], axis=1).astype(np.float32)

        self.eval_x = torch.tensor(eval_xy, dtype=torch.float32, device=self.device)
        self.eval_grid_shape = (self.grid_N, self.grid_N)


    def _build_model(self):
        self.likelihood = gpytorch.likelihoods.GaussianLikelihood()
        self.model = _ExactGPModel(self.train_x, self.train_y, self.likelihood, self.gp_params)

        self.model.eval()
        self.likelihood.eval()

    # -------------------------
    # predict
    # -------------------------
    @torch.no_grad()
    def predict(self, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X_test = np.asarray(X_test, dtype=np.float32)
        x_t = torch.tensor(X_test, dtype=torch.float32, device=self.device)

        with gpytorch.settings.fast_pred_var():
            pred = self.model(x_t)
            mean = pred.mean.detach().cpu().numpy()
            var = pred.variance.detach().cpu().numpy()

        return mean.astype(np.float32), np.maximum(var, 0.0).astype(np.float32)

    @torch.no_grad()
    def predict_on_eval_grid(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        with gpytorch.settings.fast_pred_var():
            pred = self.model(self.eval_x)
            mean = pred.mean.detach().cpu().numpy().astype(np.float32)
            var = np.maximum(pred.variance.detach().cpu().numpy(), 0.0).astype(np.float32)

        mean_grid = mean.reshape(self.eval_grid_shape)
        var_grid = var.reshape(self.eval_grid_shape)
        return mean_grid, var_grid, self.eval_x.detach().cpu().numpy().astype(np.float32)

    # -------------------------
    # high-info area
    # -------------------------
    def get_high_info_area(
        self,
        threshold: float = 0.0,
        beta: float = 2.0,
        keep_ratio: float = 0.2,
        fused_mean: Optional[np.ndarray] = None,
        fused_var: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        根据 posterior 的 UCB 选取高信息区域点。
        """
        if fused_mean is None or fused_var is None:
            mean_grid, var_grid, eval_xy = self.predict_on_eval_grid()
            mean = mean_grid.reshape(-1)
            var = var_grid.reshape(-1)
        else:
            mean = np.asarray(fused_mean, dtype=np.float32).reshape(-1)
            var = np.maximum(np.asarray(fused_var, dtype=np.float32).reshape(-1), 0.0)
            eval_xy = self.eval_x.detach().cpu().numpy().astype(np.float32)

        std = np.sqrt(np.maximum(var, 1e-8))
        ucb = mean + float(beta) * std

        valid_mask = ucb >= float(threshold)
        valid_points = eval_xy[valid_mask]
        valid_scores = ucb[valid_mask]

        if valid_points.shape[0] == 0:
            return np.zeros((0, 2), dtype=np.float32)

        n_keep = max(1, int(np.ceil(valid_points.shape[0] * float(keep_ratio))))
        top_idx = np.argsort(valid_scores)[-n_keep:]
        return valid_points[top_idx].astype(np.float32)

    # -------------------------
    # information form
    # -------------------------
    def get_information_form(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        返回 GP posterior 在 eval grid 上的 information form:
        eta = Lambda * mu
        Lambda = diag(1 / var)
        """
        mean_grid, var_grid, _ = self.predict_on_eval_grid()
        mu = mean_grid.reshape(-1).astype(np.float32)
        var = np.maximum(var_grid.reshape(-1).astype(np.float32), 1e-8)

        lam = 1.0 / var
        eta = lam * mu
        return eta.astype(np.float32), lam.astype(np.float32)

    @staticmethod
    def set_from_information_form(eta: np.ndarray, lam: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        lam = np.maximum(np.asarray(lam, dtype=np.float32), 1e-8)
        eta = np.asarray(eta, dtype=np.float32)

        mu = eta / lam
        var = 1.0 / lam
        return mu.astype(np.float32), var.astype(np.float32)

    # -------------------------
    # metrics
    # -------------------------
    def compute_rmse(self, true_field: np.ndarray, mean_grid: Optional[np.ndarray] = None) -> float:
        if mean_grid is None:
            mean_grid, _, _ = self.predict_on_eval_grid()

        pred = np.asarray(mean_grid, dtype=np.float32)
        gt = np.asarray(true_field, dtype=np.float32)

        if pred.shape != gt.shape:
            raise ValueError(f"RMSE shape mismatch: pred {pred.shape}, gt {gt.shape}")

        rmse = np.sqrt(np.mean((pred - gt) ** 2))
        return float(rmse)

    def compute_cov_trace(self, X_test: Optional[np.ndarray] = None) -> float:
        """
        保持与你当前工程兼容：
        trace = sum(var^2)
        """
        if X_test is None:
            _, var_grid, _ = self.predict_on_eval_grid()
            var = var_grid.reshape(-1)
        else:
            _, var = self.predict(X_test=X_test)

        trace_val = np.sum(np.asarray(var, dtype=np.float32) ** 2)
        return float(trace_val)

    def compute_mutual_info(self, X_test: Optional[np.ndarray] = None) -> float:
        """
        一个兼容版本的 MI 近似。
        """
        if X_test is None:
            _, var_grid, _ = self.predict_on_eval_grid()
            var = var_grid.reshape(-1)
        else:
            _, var = self.predict(X_test=X_test)

        noise = max(float(self.gp_params.noise), 1e-8)
        mi = 0.5 * np.sum(np.log1p(np.asarray(var, dtype=np.float32) / noise))
        return float(mi)

    # -------------------------
    # consensus helper
    # -------------------------
    @staticmethod
    def consensus_step(
        eta_i: np.ndarray,
        lambda_i: np.ndarray,
        neighbors_eta: list,
        neighbors_lambda: list,
        gamma: float = 0.3,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        对 information form 做一轮共识更新。
        """
        eta_new = eta_i.copy()
        lambda_new = lambda_i.copy()

        for eta_j, lambda_j in zip(neighbors_eta, neighbors_lambda):
            eta_new = eta_new + gamma * (eta_j - eta_new)
            lambda_new = lambda_new + gamma * (lambda_j - lambda_new)

        lambda_new = np.maximum(lambda_new, 1e-8)
        return eta_new.astype(np.float32), lambda_new.astype(np.float32)
