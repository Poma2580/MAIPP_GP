# field_env.py
# ======================================================================
# 多智能体信息路径规划环境 (Multi-Agent Information Path Planning Env)
# ======================================================================
# 本文件定义核心环境类 MultiRobotFieldEnv，仅负责：
#   - 环境初始化（地图、GP、动作空间、观测空间等）
#   - reset / step 主流程
#   - GP belief 更新与团队指标计算
#   - 地图数据集管理
#
# 已解耦到独立模块：
#   - observation_builder.py: 观测构造（Part A/B/C/D）
#   - reward_builder.py:      奖励计算（5项分量）
#   - visit_map.py:           团队访问记录
#   - belief_summary.py:      GP belief 统计
#
# 可视化（render）函数在 field_env_render.py (RenderMixin)
# ======================================================================
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import pandas as pd
import torch

from maipp.gp import GPExactRegressor, distributed_gp_fusion, build_team_metric_gp
from maipp.communication import (
    build_undirected_knn_graph,
    AgentObservationMemory,
    synchronous_one_hop_union,
    compute_memory_overlap_ratio,
)
from maipp.envs.maps import (
    load_single_field,
    scan_split_maps,
    sample_map_item,
    build_map_state,
)
from maipp.envs.reward_builder import compute_reward, RewardBreakdown
from maipp.envs.observation_builder import build_all_observations, _pos_to_cell_rc
from maipp.envs.visit_map import TeamVisitMap
from maipp.envs.field_env_render import RenderMixin

# 保留旧模块中的九宫格元数据构建（纯几何，不涉及 high_info）
from maipp.envs.observations import build_region_cell_metadata


class MultiRobotFieldEnv(RenderMixin):
    def __init__(self, args, reward_fn=None, done_fn=None):
        self.args = args
        self.num_agents = args.num_agents
        # 观测里"邻居槽位"的固定数量
        self.obs_neighbor_k = getattr(args, 'obs_neighbor_k', None)
        if self.obs_neighbor_k is None:
            self.obs_neighbor_k = self.num_agents - 1
        self.obs_neighbor_k = int(max(0, self.obs_neighbor_k))
        # 对齐外部训练器的接口
        self.n = self.num_agents
        self.grid_size = args.grid_size  # (Ny, Nx)
        self.Lx, self.Ly = args.Lx, args.Ly
        self.dx = self.Lx / (self.grid_size[1] - 1)
        self.dy = self.Ly / (self.grid_size[0] - 1)
        x_coords = np.linspace(0, self.Lx, self.grid_size[1])
        y_coords = np.linspace(0, self.Ly, self.grid_size[0])
        self.map_coords = [np.array([x, y], dtype=np.float32) for x in x_coords for y in y_coords]

        # ---------------------- GP belief 状态变量 ----------------------
        # 每个 agent 自己的 belief map（用于 observation）
        self.agent_map_means = None
        self.agent_map_vars = None
        self.agent_map_means_grid = None
        self.agent_map_vars_grid = None

        # 团队统一 metric map
        self.metric_gp_regressor = None
        self.team_mean = None
        self.team_var = None
        self.team_mean_grid = None
        self.team_var_grid = None

        # 团队指标
        self.metric_trace = 0.0
        self.metric_trace_prev = 0.0
        self.metric_MI = 0.0
        self.metric_MI_init = None

        # reward 参考（全局 trace）
        self.reward_eval_points_xy = None
        self.reward_trace_prev = 0.0
        self.reward_trace_curr = 0.0

        # reward 参考（局部 trace：step 前后的 team var flat）
        self.team_var_flat_prev = None
        self.team_var_flat_curr = None

        # innovation reward 数据（per-agent，每步更新）
        self.innovation_data = None

        # ============ visit_map 实例化 ============
        self.visit_map = TeamVisitMap(self.grid_size, self.Lx, self.Ly)
        self.obs_var_scale = 1.0  # 初始化观测方差缩放因子

        # GP 相关兼容变量
        self.map_values, self.map_vars = None, None
        self.max_steps = args.max_steps
        self.use_relative_pos = args.use_relative_pos
        self.np_random = np.random.RandomState(args.seed)
        self.local_var_len = getattr(args, 'local_var_len', 4)
        self.gp_grid_N = getattr(args, 'gp_grid_N', 10)

        # ============ 奖励系数 ============
        self.repeat_penalty_coef = float(getattr(args, 'repeat_penalty_coef', 1.0))
        self.boundary_coef = float(getattr(args, 'boundary_coef', 0.5))
        self.gp_reward_coef = float(getattr(args, 'gp_reward_coef', 0.5))
        self.local_reward_coef = float(getattr(args, 'local_reward_coef', 5.0))
        self.innovation_coef = float(getattr(args, 'innovation_coef', 1.0))

        # ============ 多地图训练参数 ============
        self.use_map_dataset = getattr(args, 'use_map_dataset', True)
        self.dataset_root = getattr(args, 'dataset_root', args.field_path)
        self.train_split = getattr(args, 'train_split', 'train')
        self.eval_split = getattr(args, 'eval_split', 'eval')
        self.test_split = getattr(args, 'test_split', 'test')
        self.dataset_mode = getattr(args, 'dataset_mode', 'train')

        self.preload_dataset_maps = getattr(args, 'preload_dataset_maps', True)
        self.train_random_map = getattr(args, 'train_random_map', True)
        self.eval_random_map = getattr(args, 'eval_random_map', True)
        self.eval_fixed_index = getattr(args, 'eval_fixed_index', 0)
        self.allowed_source_counts = getattr(args, 'allowed_source_counts', None)

        self.gp_lengthscale_factor = getattr(args, 'gp_lengthscale_factor', 3.0)
        self.base_config_path = args.config_path

        # 当前地图元信息
        self.current_map_item = None
        self.current_map_id = None
        self.current_map_split = None
        self.current_num_sources = None

        if self.use_map_dataset:
            self.train_maps = scan_split_maps(
                dataset_root=self.dataset_root, split=self.train_split,
                grid_size=self.grid_size, preload_fields=self.preload_dataset_maps,
                allowed_source_counts=self.allowed_source_counts,
            )
            self.eval_maps = scan_split_maps(
                dataset_root=self.dataset_root, split=self.eval_split,
                grid_size=self.grid_size, preload_fields=self.preload_dataset_maps,
                allowed_source_counts=self.allowed_source_counts,
            )
            self.test_maps = scan_split_maps(
                dataset_root=self.dataset_root, split=self.test_split,
                grid_size=self.grid_size, preload_fields=self.preload_dataset_maps,
                allowed_source_counts=self.allowed_source_counts,
            )
            print(
                f"[MapDataset] train={len(self.train_maps)}, "
                f"eval={len(self.eval_maps)}, test={len(self.test_maps)}"
            )

        # ============ 已删除: UCB / high_info 相关参数 ============
        # 以下参数仅为 render 兼容保留，不再用于 obs/reward
        self.ucb_beta = getattr(args, 'ucb_beta', 0.5)
        self.ucb_threshold = getattr(args, 'ucb_threshold', 0.5)
        self.use_dynamic_hi_threshold = getattr(args, 'use_dynamic_hi_threshold', False)
        self.hi_keep_ratio_min = getattr(args, 'hi_keep_ratio_min', 0.2)
        self.hi_keep_ratio_max = getattr(args, 'hi_keep_ratio_max', 1.0)
        self.hi_anneal_epsilon = getattr(args, 'hi_anneal_epsilon', 0.01)

        # 分布式 GP 参数（旧接口保留，内部逻辑已替换为 per-agent memory GP）
        self.use_distributed_gp = getattr(args, 'use_distributed_gp', False)
        self.gp_consensus_neighbors = getattr(args, 'gp_consensus_neighbors', 2)
        self.gp_consensus_gamma = getattr(args, 'gp_consensus_gamma', 0.3)
        self.gp_consensus_iters = getattr(args, 'gp_consensus_iters', 5)
        self.local_gp_regressors = []

        # ============ 新通信机制参数 ============
        comm_cfg = getattr(args, 'communication', None)
        if comm_cfg and isinstance(comm_cfg, dict):
            self.comm_enabled = comm_cfg.get('enabled', True)
            self.comm_k = comm_cfg.get('k', 2)
            self.comm_ensure_connected = comm_cfg.get('ensure_connected', True)
            self.comm_rounds = comm_cfg.get('rounds', 1)
            self.comm_memory_merge_mode = comm_cfg.get('memory_merge_mode', 'overwrite')
        else:
            self.comm_enabled = bool(getattr(args, 'comm_enabled', True))
            self.comm_k = int(getattr(args, 'comm_k', 2))
            self.comm_ensure_connected = bool(getattr(args, 'comm_ensure_connected', True))
            self.comm_rounds = int(getattr(args, 'comm_rounds', 1))
            self.comm_memory_merge_mode = str(getattr(args, 'comm_memory_merge_mode', 'overwrite'))

        # 通信状态变量
        self.agent_memories = []       # 每个 agent 的 AgentObservationMemory
        self.comm_edges = []           # 当前 step 的通信边

        # 动作：8方向（dy, dx）
        self.step_size = getattr(args, 'step_size', 4)
        self.action_space = [spaces.Discrete(8) for _ in range(self.num_agents)]
        self.action_to_delta = [
            (-1, 0),   # ↑
            (-1, 1),   # ↗
            (0, 1),    # →
            (1, 1),    # ↘
            (1, 0),    # ↓
            (1, -1),   # ↙
            (0, -1),   # ←
            (-1, -1)   # ↖
        ]

        # 固定九宫格元数据
        self.region_eval_points_xy = np.zeros((0, 2), dtype=np.float32)
        # self.region_eval_point_cell_rc = np.zeros((0, 2), dtype=np.int32)
        # self.region_cell_total_points = np.zeros((3, 3), dtype=np.int32)

        eval_points, cell_rc, totals = build_region_cell_metadata(self)
        self.region_eval_points_xy = eval_points
        self.region_eval_point_cell_rc = cell_rc
        self.region_cell_total_points = totals

        # ============ 新版 observation 维度 ============
        # 状态消融只影响 actor/critic 的输入；环境转移、GP 更新、通信与 reward 均不变。
        self.obs_ablation_mode = getattr(args, 'obs_ablation_mode', 'full')
        obs_dim_by_mode = {
            # Part A(4) + Part B(24) + Part C(36) + Part D(K * 4)
            'full': 4 + 24 + 36 + self.obs_neighbor_k * 4,
            # Part A(x,y=2) + Part B(24) + Part C(36) + Part D(rel_x,rel_y=K * 2)
            'wo_coarse_position': 2 + 24 + 36 + self.obs_neighbor_k * 2,
            # Part A(x,y=2) + Part B(24) + Part C(0) + Part D(rel_x,rel_y=K * 2)
            'wo_coarse_position_global': 2 + 24 + self.obs_neighbor_k * 2,
        }
        if self.obs_ablation_mode not in obs_dim_by_mode:
            raise ValueError(
                f"Unknown obs_ablation_mode: {self.obs_ablation_mode}. "
                f"Expected one of {list(obs_dim_by_mode)}"
            )
        obs_dim = obs_dim_by_mode[self.obs_ablation_mode]
        print(f"[Observation] mode={self.obs_ablation_mode}, obs_dim={obs_dim}")
        self._single_observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.observation_space = [self._single_observation_space for _ in range(self.num_agents)]

        # 图像/轨迹
        self.trajectories = [[] for _ in range(self.num_agents)]
        self.meas_values = [[] for _ in range(self.num_agents)]
        self.frame_files = [] # 当前episode保存的帧图路径，用于合成gif
        self.fig = None
        self.ax = None

        # 内部状态
        self.positions = [(0, 0) for _ in range(self.num_agents)]
        self.step_count = 0
        self.time_left = self.max_steps
        self.last_actions = [(0.0, 0.0) for _ in range(self.num_agents)]
        self.local_vars_state = [np.zeros(self.local_var_len, dtype=np.float32) for _ in range(self.num_agents)]
        self.last_repeat_flags = [False for _ in range(self.num_agents)]

        # step 前的 visited 标志（用于 reward 计算）
        self._pre_step_visited_flags = [False for _ in range(self.num_agents)]

        # ============ 临时保留供 render 使用 ============
        self.agent_high_info_areas = None
        self.high_info_area = np.zeros((0, 2), dtype=np.float32)
        self.agent_region_summaries_3x3 = None

    # =====================================================================
    # reset
    # =====================================================================
    def reset(self, seed=None, evaluate=False):
        if seed is not None:
            self.np_random = np.random.RandomState(seed)

        if self.use_map_dataset:
            self._load_dataset_map(evaluate=evaluate)

        # 随机初始化位置（避免重叠）
        positions = []
        while len(positions) < self.num_agents:
            pos = (
                self.np_random.randint(0, self.grid_size[0]),
                self.np_random.randint(0, self.grid_size[1])
            )
            if pos not in positions:
                positions.append(pos)
        self.positions = positions
        self.step_count = 0
        self.time_left = self.max_steps
        self.last_repeat_flags = [False for _ in range(self.num_agents)]
        self._pre_step_visited_flags = [False for _ in range(self.num_agents)]

        # 重置 visit_map 并记录初始位置
        self.visit_map.reset()
        self.visit_map.mark_positions(self.positions)

        # 清空轨迹、观测值、帧文件并记录初始位置
        self.trajectories = [[] for _ in range(self.num_agents)]
        self.meas_values = [[] for _ in range(self.num_agents)]
        self.frame_files = []
        for i, (y, x) in enumerate(self.positions):
            px = x * self.dx
            py = y * self.dy
            self.trajectories[i].append((px, py))

        # 记录初始观测值
        for i, (y, x) in enumerate(self.positions):
            conc = float(self.field[y, x] + self.np_random.normal(0, 0.01))
            self.meas_values[i].append(conc)

        # ============ 初始化 per-agent observation memory ============
        self.agent_memories = []
        for i in range(self.num_agents):
            mem = AgentObservationMemory(merge_mode=self.comm_memory_merge_mode)
            # 将初始观测加入对应 agent 自己的 memory（不共享给其他 agent）
            y_grid, x_grid = self.positions[i]
            px = x_grid * self.dx
            py = y_grid * self.dy
            z_val = self.meas_values[i][0]
            mem.add_sample(px, py, z_val)
            self.agent_memories.append(mem)
        # reset 后不执行通信，每个 agent 初始 belief 来自自身初始观测
        self.comm_edges = []

        # GP 更新：per-agent belief 从 memory 重建
        payload = self.train_pos()
        self._update_agent_beliefs_from_memories(payload)
        self._update_team_metric_map(payload)

        # 初始化 obs 方差归一化尺度
        self.obs_var_scale = float(np.max(self.team_var))

        # 初始化 reward reference
        self._initialize_reward_reference()

        # 初始化 innovation_data（reset 时无先验比较，设为空）
        self.innovation_data = [
            {'y_observed': 0.0, 'mu_prior': 0.0, 'var_prior': 0.0}
            for _ in range(self.num_agents)
        ]

        # 构建初始观测（新版）
        obs = build_all_observations(self)
        return obs

    # =====================================================================
    # step
    # =====================================================================
    def step(self, actions):
        """
        actions: list of int, length = num_agents
        returns: obs_list, rewards_list, done_list, info
        """
        assert len(actions) == self.num_agents, "Invalid actions length"
        self.step_count += 1

# ---- 1. 在移动前，从 belief map 查表获取先验预测（用于 innovation reward）----
        from maipp.envs.belief_summary import lookup_belief_at_grid
        pre_move_predictions = []
        for i, action in enumerate(actions):
            dy, dx = self.action_to_delta[action]
            y, x = self.positions[i]
            ny = int(np.clip(y + dy * self.step_size, 0, self.grid_size[0] - 1))
            nx = int(np.clip(x + dx * self.step_size, 0, self.grid_size[1] - 1))

            if self.agent_map_means_grid is not None:
                mu_arr, var_arr = lookup_belief_at_grid(
                    self.agent_map_means_grid[i],
                    self.agent_map_vars_grid[i],
                    [(ny, nx)],
                    self.gp_grid_N,
                    self.grid_size,
                )
                pre_move_predictions.append({
                    'mu_prior': float(mu_arr[0]),
                    'var_prior': float(var_arr[0]),
                })
            else:
                pre_move_predictions.append({'mu_prior': 0.0, 'var_prior': 0.0})

        # ---- 2. 更新位置（边界反弹）----
        new_positions = []
        hit_boundaries = [False] * self.num_agents

        for i, action in enumerate(actions):
            dy, dx = self.action_to_delta[action]
            y, x = self.positions[i]
            desired_y = y + dy * self.step_size
            desired_x = x + dx * self.step_size

            ny = int(np.clip(desired_y, 0, self.grid_size[0] - 1))
            nx = int(np.clip(desired_x, 0, self.grid_size[1] - 1))

            if (ny != desired_y) or (nx != desired_x):
                hit_boundaries[i] = True
                self.last_actions[i] = (-dx * self.dx, -dy * self.dy)
            else:
                self.last_actions[i] = (dx * self.dx, dy * self.dy)

            new_positions.append((int(ny), int(nx)))

        self.positions = new_positions

        # ---- 3. 在更新 visit_map 之前，记录哪些位置已被访问（用于 repeat penalty）----
        self._pre_step_visited_flags = [
            self.visit_map.is_visited(y, x) for (y, x) in self.positions
        ]
        self.last_repeat_flags = list(self._pre_step_visited_flags)

        # ---- 4. 更新 visit_map（标记新位置）----
        self.visit_map.mark_positions(self.positions)

        # ---- 5. 记录轨迹和观测值 ----
        for i, (y, x) in enumerate(self.positions):
            px = x * self.dx
            py = y * self.dy
            self.trajectories[i].append((px, py))

        for i, (y, x) in enumerate(self.positions):
            z_val = float(self.field[y, x] + self.np_random.normal(0, 0.01))
            self.meas_values[i].append(z_val)

        # ---- 6. 构建 innovation_data（先验 vs 实际观测）----
        self.innovation_data = []
        for i in range(self.num_agents):
            y_observed = self.meas_values[i][-1]
            self.innovation_data.append({
                'y_observed': float(y_observed),
                'mu_prior': pre_move_predictions[i]['mu_prior'],
                'var_prior': pre_move_predictions[i]['var_prior'],
            })

        # ---- 7. 保存 step 前的 team var flat（用于 local trace reward）----
        if self.team_var is not None:
            self.team_var_flat_prev = self.team_var.copy()
        else:
            self.team_var_flat_prev = None

        # ---- 7.5 新通信机制：per-agent memory 更新 ----
        # Step 1: 每个 agent 把自己的新观测加入自己的 memory
        for i, (y, x) in enumerate(self.positions):
            px = x * self.dx
            py = y * self.dy
            z_val = self.meas_values[i][-1]
            self.agent_memories[i].add_sample(px, py, z_val)

        # Step 2: 根据当前所有 agent 位置构建无向 KNN 通信图
        agent_positions_xy = np.array([
            [x * self.dx, y * self.dy]
            for (y, x) in self.positions
        ], dtype=np.float64)
        self.comm_edges = build_undirected_knn_graph(
            positions=agent_positions_xy,
            k=self.comm_k,
            ensure_connected=self.comm_ensure_connected,
        )

        # Step 3: 如果通信开启，执行同步一跳 memory union
        if self.comm_enabled:
            for _ in range(self.comm_rounds):
                self.agent_memories = synchronous_one_hop_union(
                    self.agent_memories, self.comm_edges
                )

        # ---- 8. GP / metric 更新 ----
        payload = self.train_pos()
        # Step 4: 基于通信后的每个 agent memory 重建 per-agent GP belief
        self._update_agent_beliefs_from_memories(payload)
        # Step 5: team metric GP 仍然用全队真实历史观测更新
        self._update_team_metric_map(payload)
        self._update_reward_reference()

        # 保存 step 后的 team var flat
        if self.team_var is not None:
            self.team_var_flat_curr = self.team_var.copy()
        else:
            self.team_var_flat_curr = None

        # # 为 render 兼容
        # self._update_high_info_for_render()

        # ---- 9. 构建观测（新版）----
        obs = build_all_observations(self)

        # ---- 10. 计算奖励 ----
        rewards = []
        gp_rewards = []
        gp_local_rewards = []
        innovation_rewards = []
        boundary_penalties = []
        repeat_penalties = []

        for i in range(self.num_agents):
            reward_info = compute_reward(self, i, actions[i], hit_boundaries[i])
            rewards.append(reward_info.total_reward)
            gp_rewards.append(reward_info.gp_reward_team)
            gp_local_rewards.append(reward_info.gp_reward_local)
            innovation_rewards.append(reward_info.innovation_reward)
            boundary_penalties.append(reward_info.boundary_penalty)
            repeat_penalties.append(reward_info.repeat_penalty)

        # ---- 11. 构建 info ----
        # 通信相关调试指标
        memory_sizes = [len(self.agent_memories[i]) for i in range(self.num_agents)]
        mem_overlap = compute_memory_overlap_ratio(self.agent_memories)

        info = {
            'hit_boundaries': hit_boundaries,
            'repeat_flags': [int(f) for f in self._pre_step_visited_flags],
            'gp_rewards': gp_rewards,
            'gp_local_rewards': gp_local_rewards,
            'innovation_rewards': innovation_rewards,
            'boundary_penalties': boundary_penalties,
            'repeat_penalties': repeat_penalties,
            'metric_trace': float(self.metric_trace),
            'metric_MI': float(self.metric_MI),
            'reward_trace_prev': float(self.reward_trace_prev),
            'reward_trace_curr': float(self.reward_trace_curr),
            # 通信调试指标
            'comm_num_edges': len(self.comm_edges),
            'comm_memory_sizes': memory_sizes,
            'comm_memory_overlap_ratio': float(mem_overlap),
        }

        # ---- 12. 终止条件 ----
        self.time_left = max(0, self.max_steps - self.step_count)
        terminated = (self.step_count >= self.max_steps)
        done_list = [terminated] * self.num_agents

        # # 兼容旧字段
        # self.cov_trace = self.reward_trace_prev
        # self.cov_trace_new = self.reward_trace_curr

        return obs, rewards, done_list, info

    # =====================================================================
    # train_pos: 构建 GP 训练数据
    # =====================================================================
    def train_pos(self):
        """
        构建用于 GP 训练的数据（全局聚合 + 分 agent）。
        逻辑不变，保持兼容。
        """
        per_agent_samples = []
        for i in range(self.num_agents):
            traj = self.trajectories[i]
            meas = self.meas_values[i]
            n = min(len(traj), len(meas))
            if n == 0:
                per_agent_samples.append(np.zeros((0, 3), dtype=np.float32))
                continue
            xy = np.array(traj[:n], dtype=np.float32)
            z = np.array(meas[:n], dtype=np.float32).reshape(-1, 1)
            per_agent_samples.append(np.concatenate([xy, z], axis=1))

        per_agent_payload = []
        try:
            for i, arr in enumerate(per_agent_samples):
                if arr.shape[0] == 0:
                    per_agent_payload.append({'agent': i, 'X': np.zeros((0, 2), dtype=np.float32), 'y': np.zeros((0,), dtype=np.float32)})
                    continue
                df = pd.DataFrame(arr, columns=['x', 'y', 'z'])
                g = df.groupby(['x', 'y'], as_index=False)['z'].mean()
                X_i = g[['x', 'y']].to_numpy(dtype=np.float32)
                y_i = g['z'].to_numpy(dtype=np.float32)
                per_agent_payload.append({'agent': i, 'X': X_i, 'y': y_i})
        except Exception:
            for i, arr in enumerate(per_agent_samples):
                if arr.shape[0] == 0:
                    per_agent_payload.append({'agent': i, 'X': np.zeros((0, 2), dtype=np.float32), 'y': np.zeros((0,), dtype=np.float32)})
                    continue
                xy = arr[:, :2]
                z = arr[:, 2]
                xy_unique, inv = np.unique(xy, axis=0, return_inverse=True)
                y_accum = np.zeros((xy_unique.shape[0],), dtype=np.float64)
                counts = np.zeros((xy_unique.shape[0],), dtype=np.int64)
                for idx, val in zip(inv, z):
                    y_accum[idx] += float(val)
                    counts[idx] += 1
                y_mean = (y_accum / np.maximum(counts, 1)).astype(np.float32)
                per_agent_payload.append({'agent': i, 'X': xy_unique.astype(np.float32), 'y': y_mean})

        all_xyz = np.concatenate(per_agent_samples, axis=0) if len(per_agent_samples) > 0 else np.zeros((0, 3), dtype=np.float32)
        if all_xyz.shape[0] == 0:
            X = np.zeros((0, 2), dtype=np.float32)
            y = np.zeros((0,), dtype=np.float32)
        else:
            try:
                df_all = pd.DataFrame(all_xyz, columns=['x', 'y', 'z'])
                g_all = df_all.groupby(['x', 'y'], as_index=False)['z'].mean()
                X = g_all[['x', 'y']].to_numpy(dtype=np.float32)
                y = g_all['z'].to_numpy(dtype=np.float32)
            except Exception:
                xy = all_xyz[:, :2]
                z = all_xyz[:, 2]
                xy_unique, inv = np.unique(xy, axis=0, return_inverse=True)
                y_accum = np.zeros((xy_unique.shape[0],), dtype=np.float64)
                counts = np.zeros((xy_unique.shape[0],), dtype=np.int64)
                for idx, val in zip(inv, z):
                    y_accum[idx] += float(val)
                    counts[idx] += 1
                y_mean = (y_accum / np.maximum(counts, 1)).astype(np.float32)
                X = xy_unique.astype(np.float32)
                y = y_mean

        payload = {
            'X': X, 'y': y,
            'per_agent': per_agent_payload,
            'env': {
                'Lx': float(self.Lx), 'Ly': float(self.Ly),
                'dx': float(self.dx), 'dy': float(self.dy),
                'grid_size': tuple(self.grid_size),
            }
        }
        return payload

    # =====================================================================
    # 内部工具函数
    # =====================================================================
    def _find_nearest_neighbors(self, agent_id: int, K: int = 2) -> list:
        """找到距离当前 agent 最近的 K 个邻居"""
        y_i, x_i = self.positions[agent_id]
        pos_i = np.array([x_i * self.dx, y_i * self.dy])
        distances = []
        for j in range(self.num_agents):
            if j == agent_id:
                continue
            y_j, x_j = self.positions[j]
            pos_j = np.array([x_j * self.dx, y_j * self.dy])
            dist = np.linalg.norm(pos_i - pos_j)
            distances.append((dist, j))
        distances.sort(key=lambda x: x[0])
        neighbors = [j for _, j in distances[:K]]
        return neighbors

    def _memory_to_gp_payload(self, agent_id: int, env_dict: dict) -> dict:
        """
        将 AgentObservationMemory 转换为当前 GP 需要的 payload 格式。

        该函数只做格式转换，不做通信，不做图构建。
        保留当前 GP 超参数、eval grid、设备设置。
        不改变 team metric GP 的 payload 逻辑。

        参数
        ----------
        agent_id : int
        env_dict : dict  环境参数字典（Lx, Ly, dx, dy, grid_size）

        返回
        -------
        payload : dict  GP 构造所需的 payload
        """
        X, y = self.agent_memories[agent_id].to_arrays()
        return {
            'X': X,
            'y': y,
            'per_agent': [{'agent': agent_id, 'X': X, 'y': y}],
            'env': env_dict,
        }

    def _update_agent_beliefs_from_memories(self, payload):
        """
        从每个 agent 的 observation memory 重建 per-agent GP belief map。

        该函数替代旧的 _update_distributed_beliefs / map-level fusion 机制。
        复用当前项目已有的 GPExactRegressor，不重新实现 GP。

        逻辑：
        1. 遍历每个 agent。
        2. 从 agent 的 AgentObservationMemory 中取出 X_i 和 y_i。
        3. 构建该 agent 的 GP，在 eval grid 上预测 posterior mean 和 variance。
        4. 将结果保存为 agent_map_means 和 agent_map_vars。
        """
        env_dict = payload['env']
        agent_means_list = []
        agent_vars_list = []

        for i in range(self.num_agents):
            X_i, y_i = self.agent_memories[i].to_arrays()

            if X_i.shape[0] == 0:
                # memory 为空时使用 prior belief（全零 mean，先验 variance）
                n_eval = self.gp_grid_N * self.gp_grid_N
                agent_means_list.append(np.zeros(n_eval, dtype=np.float32))
                agent_vars_list.append(np.full(n_eval, float(getattr(self, 'prior_var', 1.0)), dtype=np.float32))
                continue

            # 构建该 agent 的 GP payload
            agent_payload = {
                'X': X_i,
                'y': y_i,
                'per_agent': [{'agent': i, 'X': X_i, 'y': y_i}],
                'env': env_dict,
            }

            # 复用 GPExactRegressor 构建 GP 并预测
            gp_i = GPExactRegressor(agent_payload, gp_params=self.gp_hyperparams, grid_N=self.gp_grid_N)
            mean_grid, var_grid, _ = gp_i.predict_on_eval_grid()
            mean_flat = mean_grid.reshape(-1).astype(np.float32)
            var_flat = var_grid.reshape(-1).astype(np.float32)

            agent_means_list.append(mean_flat)
            agent_vars_list.append(var_flat)

            # 更新 local_gp_regressors（保持兼容旧接口）
            if len(self.local_gp_regressors) < self.num_agents:
                self.local_gp_regressors.append(gp_i)
            else:
                self.local_gp_regressors[i] = gp_i

        self.agent_map_means = np.stack(agent_means_list, axis=0).astype(np.float32)
        self.agent_map_vars = np.stack(agent_vars_list, axis=0).astype(np.float32)
        self.agent_map_means_grid = self.agent_map_means.reshape(self.num_agents, self.gp_grid_N, self.gp_grid_N)
        self.agent_map_vars_grid = self.agent_map_vars.reshape(self.num_agents, self.gp_grid_N, self.gp_grid_N)

        # 兼容旧接口
        self.map_values = self.agent_map_means_grid[0].copy()
        self.map_vars = self.agent_map_vars_grid[0].copy()
        if len(self.local_gp_regressors) > 0:
            self.gp_regressor = self.local_gp_regressors[0]

    # def _update_distributed_beliefs(self, payload):
    #     """
    #     旧接口兼容入口。内部调用新的 _update_agent_beliefs_from_memories。
    #     保留此函数名以避免破坏外部可能存在的调用。
    #     """
    #     self._update_agent_beliefs_from_memories(payload)

    def _update_team_metric_map(self, payload):
        """用团队联合观测构造 centralized oracle GP（用于 RMSE / trace / MI）"""
        (
            self.metric_gp_regressor,
            self.team_mean_grid,
            self.team_var_grid,
            self.team_mean,
            self.team_var,
        ) = build_team_metric_gp(payload, gp_params=self.gp_hyperparams, grid_N=self.gp_grid_N)

        self.rmse = self.metric_gp_regressor.compute_rmse(self.field, mean_grid=self.team_mean_grid)
        self.metric_trace = self.metric_gp_regressor.compute_cov_trace()
        if self.metric_MI_init is None:
            self.metric_MI_init = self.metric_gp_regressor.compute_mutual_info()
        self.metric_MI = self.metric_gp_regressor.compute_mutual_info()

    def _initialize_reward_reference(self):
        """reset 时初始化 reward trace"""
        self.reward_trace_prev = 0.0
        if self.metric_gp_regressor is None:
            self.reward_trace_curr = 0.0
        else:
            self.reward_trace_curr = self.metric_gp_regressor.compute_cov_trace(
                X_test=self.reward_eval_points_xy
            )

    def _update_reward_reference(self):
        """step 时更新 reward trace"""
        self.reward_trace_prev = float(self.reward_trace_curr)
        if self.metric_gp_regressor is None:
            self.reward_trace_curr = 0.0
        else:
            self.reward_trace_curr = self.metric_gp_regressor.compute_cov_trace(
                X_test=self.reward_eval_points_xy
            )
        # # 兼容旧字段
        # self.cov_trace = self.reward_trace_prev
        # self.cov_trace_new = self.reward_trace_curr

    # =====================================================================
    # 地图管理（逻辑不变）
    # =====================================================================
    def _apply_map_state(self, map_state):
        self.field = map_state.field
        self.gp_hyperparams = map_state.gp_hyperparams
        self.gp_lengthscale = map_state.gp_lengthscale
        self.gp_outputscale = map_state.gp_outputscale
        self.gp_noise = map_state.gp_noise
        self.gp_mode = map_state.gp_mode
        self.conc_min = map_state.conc_min
        self.conc_max = map_state.conc_max
        self.sigma_f = map_state.sigma_f
        self.prior_var = map_state.prior_var

    def _choose_map_pool(self, evaluate: bool):
        if not self.use_map_dataset:
            return None, "single"
        if not evaluate:
            return self.train_maps, self.train_split
        if self.dataset_mode == 'test':
            return self.test_maps, self.test_split
        else:
            return self.eval_maps, self.eval_split

    def _load_dataset_map(self, evaluate: bool):
        map_pool, split_name = self._choose_map_pool(evaluate=evaluate)
        if map_pool is None:
            return

        random_select = self.train_random_map if not evaluate else self.eval_random_map
        item = sample_map_item(
            items=map_pool, np_random=self.np_random,
            random_select=random_select, fixed_index=self.eval_fixed_index,
        )

        raw_field = item.field
        if raw_field is None:
            raw_field = load_single_field(item.field_path, self.grid_size)

        map_state = build_map_state(
            raw_field=raw_field, config_path=item.config_path,
            gp_lengthscale_factor=self.gp_lengthscale_factor, gp_grid_N=self.gp_grid_N,
        )
        self._apply_map_state(map_state)

        self.current_map_item = item
        self.current_map_id = item.map_id
        self.current_map_split = split_name
        self.current_num_sources = item.num_sources

        mode_text = "[Eval]" if evaluate else "[Train]"
        print(
            f"{mode_text} split={self.current_map_split}, "
            f"sources={self.current_num_sources}, map_id={self.current_map_id}"
        )
