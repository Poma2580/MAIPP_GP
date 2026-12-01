# observation_builder.py
# ======================================================================
# 观测构造模块 (Observation Builder)
# ======================================================================
# 职责：
#   - 构造 Part A: self state（4维）
#   - 构造 Part B: local action map（8 x 3 = 24维）
#   - 构造 Part C: global 3x3 summary（9 x 4 = 36维）
#   - 构造 Part D: neighbor info（obs_neighbor_k x 4维）
#   - 拼接完整 observation 向量
#
# 总观测维度 = 4 + 24 + 36 + (obs_neighbor_k * 4)
# ======================================================================
import numpy as np
from typing import List, Tuple

from maipp.envs.belief_summary import (
    lookup_belief_at_grid,
    compute_cell_avg_mean_var,
)


def _pos_to_cell_rc(x: float, y: float, Lx: float, Ly: float) -> Tuple[int, int]:
    """
    将连续坐标映射到 3x3 九宫格的 (row, col)。

    参数
    ----------
    x, y : float  物理坐标（米）
    Lx, Ly : float  区域大小

    返回
    -------
    (row, col) : (int, int)  取值 {0, 1, 2}
    """
    cell_w = Lx / 3.0 if Lx > 0 else 1.0
    cell_h = Ly / 3.0 if Ly > 0 else 1.0
    col = int(np.clip(int(np.floor(x / cell_w)), 0, 2))
    row = int(np.clip(int(np.floor(y / cell_h)), 0, 2))
    return row, col


def build_self_state(
    x_pos: float, y_pos: float,
    Lx: float, Ly: float,
) -> np.ndarray:
    """
    Part A: 自身状态，4维。

    内容：
    [pos_x_norm, pos_y_norm, self_cell_row_norm, self_cell_col_norm]

    归一化规则：
    - pos_x / Lx, pos_y / Ly
    - cell_row / 2, cell_col / 2  使其在 [0, 1]

    供 observation 使用（Part A）
    """
    row, col = _pos_to_cell_rc(x_pos, y_pos, Lx, Ly)
    return np.array([
        x_pos / max(Lx, 1e-8),
        y_pos / max(Ly, 1e-8),
        row / 2.0,
        col / 2.0,
    ], dtype=np.float32)


def build_local_action_features(
    agent_pos: Tuple[int, int],
    action_to_delta: list,
    step_size: float,
    grid_size: tuple,
    agent_mean_grid: np.ndarray,
    agent_var_grid: np.ndarray,
    gp_grid_N: int,
    visit_map,
    obs_var_scale: float = 1.0,
) -> np.ndarray:
    """
    Part B: 局部动作特征图，8个动作 x 3个特征 = 24维。

    对每个离散动作对应的候选下一位置，从 belief map 上直接查表提取：
    1. local_mean:  GP posterior mean（归一化后）
    2. local_var:   GP posterior variance（归一化后）
    3. visited_by_team: 是否已被团队访问过，0/1

    参数
    ----------
    agent_pos : (y, x)  当前网格坐标
    action_to_delta : list of (dy, dx)  8个动作方向
    step_size : float  步长
    grid_size : (Ny, Nx)
    agent_mean_grid : np.ndarray, shape (gp_grid_N, gp_grid_N)  该 agent 的 belief map mean
    agent_var_grid : np.ndarray, shape (gp_grid_N, gp_grid_N)  该 agent 的 belief map var
    gp_grid_N : int
    visit_map : TeamVisitMap
    obs_var_scale : float  episode 初始的全图最大方差，用于 var 归一化

    返回
    -------
    features : np.ndarray, shape (24,)

    供 observation 使用（Part B）
    """
    y_curr, x_curr = agent_pos
    Ny, Nx = grid_size

    # 1. 计算 8 个候选位置（裁剪到边界）
    candidate_positions = []
    for (d_y, d_x) in action_to_delta:
        ny = int(np.clip(y_curr + d_y * step_size, 0, Ny - 1))
        nx = int(np.clip(x_curr + d_x * step_size, 0, Nx - 1))
        candidate_positions.append((ny, nx))

    # 2. 从 belief map 查表取值
    means, vars_ = lookup_belief_at_grid(
        agent_mean_grid, agent_var_grid,
        candidate_positions, gp_grid_N, grid_size,
    )

    # 3. 归一化 mean 和 var
    # mean: field 已归一化到 0~1，直接 clip
    means_norm = np.clip(means, 0.0, 1.0)
    # var: 除以 episode 初始的全图最大方差，再 clip
    vars_norm = np.clip(vars_ / max(obs_var_scale, 1e-8), 0.0, 1.0)

    # 4. 查询 visited_by_team
    visited_flags = np.array([
        1.0 if visit_map.is_visited(cy, cx) else 0.0
        for (cy, cx) in candidate_positions
    ], dtype=np.float32)

    # 5. 拼接为 (8, 3) 再展平
    features = np.zeros((8, 3), dtype=np.float32)
    features[:, 0] = means_norm
    features[:, 1] = vars_norm
    features[:, 2] = visited_flags

    return features.reshape(-1).astype(np.float32)

def build_global_grid_summary(
    agent_id: int,
    agent_mean_flat: np.ndarray,
    agent_var_flat: np.ndarray,
    cell_rc: np.ndarray,
    cell_total_points: np.ndarray,
    positions: list,
    num_agents: int,
    visit_map,
    Lx: float, Ly: float,
    grid_size: tuple,
    obs_var_scale: float = 1.0,
    max_steps: int = 20,
) -> np.ndarray:
    """
    Part C: 全局 3x3 九宫格摘要，9个格子 x 4个特征 = 36维。

    每个格子的 4 个特征：
    1. sum_mean_norm:  该格所有评估点 mean 的累和（九宫格内归一化）
    2. sum_var_norm:   该格所有评估点 var 的累和（九宫格内归一化）
    3. occupancy:      当前该格是否被"其他队友"占据，0/1（不包含自己）
    4. visit_count:    该格累计被团队访问过多少次

    参数
    ----------
    agent_id : int  当前 agent 编号
    agent_mean_flat : np.ndarray  该 agent 的 GP posterior mean（展平）
    agent_var_flat : np.ndarray  该 agent 的 GP posterior variance（展平）
    cell_rc : np.ndarray  评估网格点的 cell 映射
    cell_total_points : np.ndarray  每个 cell 的总评估点数
    positions : list of (y, x)  所有 agent 的当前位置
    num_agents : int
    visit_map : TeamVisitMap
    Lx, Ly : float
    grid_size : (Ny, Nx)
    obs_var_scale : float  episode 初始的全图最大方差
    max_steps : int  episode 最大步数

    返回
    -------
    features : np.ndarray, shape (36,)
        按 row-major 展平九宫格，每格 4 维

    供 observation 使用（Part C）
    """
    # 1. 计算 avg_mean, avg_var（每个 cell 内评估点的平均值）
    avg_mean, avg_var = compute_cell_avg_mean_var(
        agent_mean_flat, agent_var_flat, cell_rc, cell_total_points
    )
    # 归一化：mean 直接 clip，var 除以 obs_var_scale 再 clip
    avg_mean_norm = np.clip(avg_mean, 0.0, 1.0)
    avg_var_norm = np.clip(avg_var / max(obs_var_scale, 1e-8), 0.0, 1.0)

    # 2. 计算 occupancy（队友占据，不包含自己）
    occupancy = np.zeros((3, 3), dtype=np.float32)
    dx_phys = Lx / max(grid_size[1] - 1, 1)
    dy_phys = Ly / max(grid_size[0] - 1, 1)
    for j in range(num_agents):
        if j == agent_id:
            continue
        yj, xj = positions[j]
        xj_pos = xj * dx_phys
        yj_pos = yj * dy_phys
        row, col = _pos_to_cell_rc(xj_pos, yj_pos, Lx, Ly)
        occupancy[row, col] = 1.0

    # 3. 获取 visit_count 并线性归一化
    cell_visit_counts = visit_map.get_cell_visit_counts()
    visit_count_norm = np.clip(
        cell_visit_counts / max(num_agents * max_steps, 1),
        0.0, 1.0,
    )

    # 4. 拼接为 (3, 3, 4) 再展平
    summary = np.zeros((3, 3, 4), dtype=np.float32)
    summary[:, :, 0] = avg_mean_norm
    summary[:, :, 1] = avg_var_norm
    summary[:, :, 2] = occupancy
    summary[:, :, 3] = visit_count_norm

    return summary.reshape(-1).astype(np.float32)


def build_neighbor_info(
    agent_id: int,
    agent_pos: Tuple[int, int],
    positions: list,
    dx: float, dy: float,
    Lx: float, Ly: float,
    obs_neighbor_k: int,
    find_nearest_neighbors_fn,
) -> np.ndarray:
    """
    Part D: 邻居信息，obs_neighbor_k x 4维。

    每个邻居 4 维特征：
    [rel_x_norm, rel_y_norm, neighbor_cell_row_norm, neighbor_cell_col_norm]

    保持与旧版兼容，不改变编码规则。

    参数
    ----------
    agent_id : int
    agent_pos : (y, x)  当前 agent 网格坐标
    positions : list of (y, x)
    dx, dy : float
    Lx, Ly : float
    obs_neighbor_k : int
    find_nearest_neighbors_fn : callable  找最近邻的函数

    返回
    -------
    features : np.ndarray, shape (obs_neighbor_k * 4,)

    供 observation 使用（Part D）
    """
    y_i, x_i = agent_pos
    neighbor_ids = find_nearest_neighbors_fn(agent_id, K=obs_neighbor_k)
    neighbor_ids = list(neighbor_ids)[:obs_neighbor_k]

    # 不足时用 -1 填充
    while len(neighbor_ids) < obs_neighbor_k:
        neighbor_ids.append(-1)

    features = []
    for j in neighbor_ids:
        if j < 0 or j >= len(positions):
            features.extend([0.0, 0.0, 0.0, 0.0])
            continue

        y_j, x_j = positions[j]
        # 相对位置（归一化到区域大小）
        rel_x = float((x_j - x_i) * dx) / max(Lx, 1e-8)
        rel_y = float((y_j - y_i) * dy) / max(Ly, 1e-8)
        # 邻居所在 cell
        nbr_x = float(x_j * dx)
        nbr_y = float(y_j * dy)
        nbr_row, nbr_col = _pos_to_cell_rc(nbr_x, nbr_y, Lx, Ly)
        features.extend([rel_x, rel_y, nbr_row / 2.0, nbr_col / 2.0])

    return np.array(features, dtype=np.float32)


def assemble_agent_observation(
    self_state: np.ndarray,
    local_action_features: np.ndarray,
    global_grid_summary: np.ndarray,
    neighbor_info: np.ndarray,
) -> np.ndarray:
    """
    将四部分拼接为完整的 observation 向量。

    维度：4 + 24 + 36 + (obs_neighbor_k * 4)

    参数
    ----------
    self_state : (4,)  Part A
    local_action_features : (24,)  Part B
    global_grid_summary : (36,)  Part C
    neighbor_info : (obs_neighbor_k * 4,)  Part D

    返回
    -------
    obs : np.ndarray, shape (total_dim,)
    """
    return np.concatenate([
        self_state,
        local_action_features,
        global_grid_summary,
        neighbor_info,
    ]).astype(np.float32)


def build_all_observations(env) -> List[np.ndarray]:
    """
    构造所有 agent 的观测向量（新版入口函数）。

    该函数由 field_env.py 的 reset() 和 step() 调用。

    参数
    ----------
    env : MultiRobotFieldEnv
        需要访问 env 的以下属性：
        - positions, num_agents, dx, dy, Lx, Ly, grid_size
        - action_to_delta, step_size
        - local_gp_regressors (或 metric_gp_regressor)
        - agent_map_means, agent_map_vars
        - region_eval_point_cell_rc, region_cell_total_points
        - visit_map (TeamVisitMap 实例)
        - obs_neighbor_k
        - _find_nearest_neighbors (方法)

    返回
    -------
    obs_list : list of np.ndarray
    """
    obs_list = []

    obs_ablation_mode = getattr(env, 'obs_ablation_mode', 'full')

    for i in range(env.num_agents):
        y_i, x_i = env.positions[i]
        x_pos = float(x_i * env.dx)
        y_pos = float(y_i * env.dy)


        # Part A: self state (4维)
        self_state = build_self_state(x_pos, y_pos, env.Lx, env.Ly)

        # Part B: local action map (24维)
        if env.agent_map_means_grid is not None:
            local_action = build_local_action_features(
                agent_pos=(y_i, x_i),
                action_to_delta=env.action_to_delta,
                step_size=env.step_size,
                grid_size=env.grid_size,
                agent_mean_grid=env.agent_map_means_grid[i],
                agent_var_grid=env.agent_map_vars_grid[i],
                gp_grid_N=env.gp_grid_N,
                visit_map=env.visit_map,
                obs_var_scale=env.obs_var_scale,
            )
        else:
            local_action = np.zeros(24, dtype=np.float32)

        # Part C: global 3x3 summary (36维)。全局摘要消融时不构造也不传入网络。
        if obs_ablation_mode == 'wo_coarse_position_global':
            global_summary = np.empty(0, dtype=np.float32)
        else:
            agent_mean_flat = (
                env.agent_map_means[i] if env.agent_map_means is not None
                else np.zeros(0, dtype=np.float32)
            )
            agent_var_flat = (
                env.agent_map_vars[i] if env.agent_map_vars is not None
                else np.zeros(0, dtype=np.float32)
            )
            global_summary = build_global_grid_summary(
                agent_id=i,
                agent_mean_flat=agent_mean_flat,
                agent_var_flat=agent_var_flat,
                cell_rc=env.region_eval_point_cell_rc,
                cell_total_points=env.region_cell_total_points,
                positions=env.positions,
                num_agents=env.num_agents,
                visit_map=env.visit_map,
                Lx=env.Lx, Ly=env.Ly,
                grid_size=env.grid_size,
                obs_var_scale=env.obs_var_scale,
                max_steps=env.max_steps,
            )

        # Part D: neighbor info (obs_neighbor_k * 4 维)
        neighbor_info = build_neighbor_info(
            agent_id=i,
            agent_pos=(y_i, x_i),
            positions=env.positions,
            dx=env.dx, dy=env.dy,
            Lx=env.Lx, Ly=env.Ly,
            obs_neighbor_k=env.obs_neighbor_k,
            find_nearest_neighbors_fn=env._find_nearest_neighbors,
        )

        # 状态消融：删除特征维度而不是置零，确保 actor、critic 与 replay buffer
        # 都使用相应的低维 observation。这里不改变环境状态、通信或奖励计算。
        if obs_ablation_mode in ('wo_coarse_position', 'wo_coarse_position_global'):
            # Part A: [x, y, self_row, self_col] -> [x, y]
            self_state = self_state[:2]

            # Part D: K x [rel_x, rel_y, neighbor_row, neighbor_col]
            #       -> K x [rel_x, rel_y]
            neighbor_info = neighbor_info.reshape(env.obs_neighbor_k, 4)[:, :2].reshape(-1)

        # 拼接
        obs = assemble_agent_observation(
            self_state, local_action, global_summary, neighbor_info
        )
        obs_list.append(obs)

    return obs_list

# def build_region_cell_metadata(env):
#     """
#     预计算 GP 评估网格点到 3x3 九宫格的映射关系，以及每个 cell 的总点数。

#     返回：
#     - eval_points: (N_eval, 2)
#     - cell_rc:     (N_eval, 2)
#     - totals:      (3, 3)
#     """
#     gx = np.linspace(0.0, float(env.Lx), int(env.gp_grid_N), dtype=np.float32)
#     gy = np.linspace(0.0, float(env.Ly), int(env.gp_grid_N), dtype=np.float32)
#     Xg, Yg = np.meshgrid(gx, gy, indexing='xy')
#     eval_points = np.stack([Xg.ravel(), Yg.ravel()], axis=1).astype(np.float32)

#     cell_rc = np.zeros((eval_points.shape[0], 2), dtype=np.int32)
#     totals = np.zeros((3, 3), dtype=np.int32)

#     for idx, (x_val, y_val) in enumerate(eval_points):
#         row, col = _pos_to_cell_rc(env, float(x_val), float(y_val))
#         cell_rc[idx, 0] = row
#         cell_rc[idx, 1] = col
#         totals[row, col] += 1

#     return eval_points, cell_rc, totals
