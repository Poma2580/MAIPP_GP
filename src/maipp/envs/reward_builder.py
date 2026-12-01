# reward_builder.py
# ======================================================================
# 奖励构造模块 (Reward Builder)
# ======================================================================
# 职责：
#   - 计算 5 项 reward 分量并组合
#   1. global trace reward: 全局 trace 下降量
#   2. local trace reward:  agent 所在 cell 的局部 trace 下降量
#   3. innovation reward:   观测值与 GP 先验预测的偏差
#   4. team repeat visit penalty: 团队重复访问惩罚
#   5. boundary penalty:    边界/出界惩罚
#
# field_env.py 的 step() 调用本模块，不再直接内嵌公式
# ======================================================================
from __future__ import annotations

import numpy as np
from dataclasses import dataclass

from maipp.envs.belief_summary import compute_cell_trace


@dataclass
class RewardBreakdown:
    """
    奖励分解结构，便于调试和日志记录。

    各字段含义：
    - total_reward: 加权后的总奖励
    - gp_reward_team: 全局 trace reduction reward
    - gp_reward_local: 局部 cell trace reduction reward
    - innovation_reward: 观测创新奖励
    - repeat_penalty: 团队重复访问惩罚（负值或 0）
    - boundary_penalty: 边界惩罚（负值或 0）
    """
    total_reward: float
    gp_reward_team: float
    gp_reward_local: float
    innovation_reward: float
    repeat_penalty: float
    boundary_penalty: float


def compute_global_trace_reward(
    trace_prev: float,
    trace_curr: float,
) -> float:
    """
    1. 全局 trace reward: team GP trace 的相对下降量。

    公式：delta = (trace_prev - trace_curr) / max(trace_prev, eps)
    取 max(delta, 0) 确保非负。

    参数
    ----------
    trace_prev : float  上一步的全局 trace
    trace_curr : float  当前步的全局 trace

    返回
    -------
    reward : float  非负的 trace reduction 奖励

    供 reward 使用
    """
    eps = 1e-8
    if trace_prev <= 0.0:
        return 0.0
    delta = (trace_prev - trace_curr) / max(trace_prev, eps)
    return float(max(delta, 0.0))


def compute_local_trace_reward(
    var_flat_prev: np.ndarray,
    var_flat_curr: np.ndarray,
    cell_rc: np.ndarray,
    agent_cell_row: int,
    agent_cell_col: int,
) -> float:
    """
    2. 局部 trace reward: agent 所在九宫格 cell 内的 variance 下降量。

    比较 step 前后该 cell 内部所有评估点的 variance 总和的下降。

    参数
    ----------
    var_flat_prev : np.ndarray  step 前的 GP posterior var（展平）
    var_flat_curr : np.ndarray  step 后的 GP posterior var（展平）
    cell_rc : np.ndarray  评估网格点的 cell 映射
    agent_cell_row : int  agent 所在 cell 行
    agent_cell_col : int  agent 所在 cell 列

    返回
    -------
    reward : float  局部 trace 下降量（可正可负）

    供 reward 使用
    """
    trace_prev = compute_cell_trace(var_flat_prev, cell_rc, agent_cell_row, agent_cell_col)
    trace_curr = compute_cell_trace(var_flat_curr, cell_rc, agent_cell_row, agent_cell_col)

    if trace_prev <= 1e-8:
        return 0.0

    delta = (trace_prev - trace_curr) / max(trace_prev, 1e-8)
    return float(max(delta, 0.0))


def compute_innovation_reward(
    y_observed: float,
    mu_prior: float,
    var_prior: float = None,
    noise: float = None,
) -> float:
    """
    3. Innovation reward: 观测值与 GP 先验预测的偏差。

    简化版：innovation = |y_t - mu_prior|
    标准化版（如 var_prior 可用）：innovation = |y_t - mu_prior| / sqrt(var_prior + noise)

    参数
    ----------
    y_observed : float  实际观测值
    mu_prior : float  GP 先验预测均值
    var_prior : float, optional  GP 先验预测方差
    noise : float, optional  观测噪声

    返回
    -------
    reward : float  非负的 innovation 奖励

    供 reward 使用
    """
    innovation = abs(float(y_observed) - float(mu_prior))

    # 如果方差和噪声都提供了，使用标准化形式
    if var_prior is not None and noise is not None:
        denom = np.sqrt(max(float(var_prior) + float(noise), 1e-8))
        innovation = innovation / denom

    return float(innovation)


def compute_repeat_penalty(is_visited: bool) -> float:
    """
    4. 团队重复访问惩罚。

    如果当前 agent 走到的位置已被团队访问过，返回 -1.0。

    参数
    ----------
    is_visited : bool  该位置是否已被团队访问过

    返回
    -------
    penalty : float  -1.0 或 0.0

    供 reward 使用
    """
    return -1.0 if is_visited else 0.0


def compute_boundary_penalty(hit_boundary: bool) -> float:
    """
    5. 边界惩罚。

    如果 agent 撞到了边界，返回 -1.0。

    参数
    ----------
    hit_boundary : bool  是否撞到边界

    返回
    -------
    penalty : float  -1.0 或 0.0

    供 reward 使用
    """
    return -1.0 if hit_boundary else 0.0


def combine_reward_terms(
    gp_reward_team: float,
    gp_reward_local: float,
    innovation_reward: float,
    repeat_penalty: float,
    boundary_penalty: float,
    gp_reward_coef: float = 1.0,
    local_reward_coef: float = 1.0,
    innovation_coef: float = 1.0,
    repeat_penalty_coef: float = 1.0,
    boundary_coef: float = 1.0,
) -> float:
    """
    将各项奖励加权求和。

    公式：
    total = gp_reward_team * gp_reward_coef
          + gp_reward_local * local_reward_coef
          + innovation_reward * innovation_coef
          + repeat_penalty * repeat_penalty_coef
          + boundary_penalty * boundary_coef

    返回
    -------
    total : float

    供 reward 使用
    """
    total = (
        gp_reward_team * gp_reward_coef
        + gp_reward_local * local_reward_coef
        + innovation_reward * innovation_coef
        + repeat_penalty * repeat_penalty_coef
        + boundary_penalty * boundary_coef
    )
    return float(total)


def compute_reward(env, agent_id: int, action: int, hit_boundary: bool) -> RewardBreakdown:
    """
    新版奖励计算入口（由 field_env.py step() 调用）。

    参数
    ----------
    env : MultiRobotFieldEnv
        需要访问的属性：
        - reward_trace_prev, reward_trace_curr  （全局 trace）
        - team_var_flat_prev, team_var_flat_curr  （step 前后的 var flat）
        - region_eval_point_cell_rc  （cell 映射）
        - positions, dx, dy, Lx, Ly
        - visit_map  （TeamVisitMap）
        - innovation_data  （per-agent 的先验预测和实际观测）
        - gp_reward_coef, local_reward_coef, innovation_coef
        - repeat_penalty_coef, boundary_coef
        - gp_noise
    agent_id : int
    action : int
    hit_boundary : bool

    返回
    -------
    RewardBreakdown
    """
    # 1. 全局 trace reward
    gp_reward_team = compute_global_trace_reward(
        env.reward_trace_prev, env.reward_trace_curr
    )

    # 2. 局部 trace reward
    y_i, x_i = env.positions[agent_id]
    x_pos = float(x_i * env.dx)
    y_pos = float(y_i * env.dy)
    from maipp.envs.observation_builder import _pos_to_cell_rc
    agent_row, agent_col = _pos_to_cell_rc(x_pos, y_pos, env.Lx, env.Ly)

    var_prev = getattr(env, 'team_var_flat_prev', None)
    var_curr = getattr(env, 'team_var_flat_curr', None)
    if var_prev is not None and var_curr is not None:
        gp_reward_local = compute_local_trace_reward(
            var_prev, var_curr,
            env.region_eval_point_cell_rc,
            agent_row, agent_col,
        )
    else:
        gp_reward_local = 0.0

    # 3. Innovation reward
    innovation_data = getattr(env, 'innovation_data', None)
    if innovation_data is not None and agent_id < len(innovation_data):
        data = innovation_data[agent_id]
        innovation_reward = compute_innovation_reward(
            y_observed=data['y_observed'],
            mu_prior=data['mu_prior'],
            var_prior=data.get('var_prior', None),
            noise=getattr(env, 'gp_noise', None),
        )
    else:
        innovation_reward = 0.0

    # 4. 团队重复访问惩罚（使用 visit_map）
    is_visited = env.visit_map.is_visited(y_i, x_i)
    # 注意：这里判断的是 step 之前该位置是否已被访问过
    # visit_map 的更新应在 reward 计算之后
    repeat_penalty = compute_repeat_penalty(
        getattr(env, '_pre_step_visited_flags', [False] * env.num_agents)[agent_id]
    )

    # 5. 边界惩罚
    boundary_penalty = compute_boundary_penalty(hit_boundary)

    # 加权组合
    total = combine_reward_terms(
        gp_reward_team=gp_reward_team,
        gp_reward_local=gp_reward_local,
        innovation_reward=innovation_reward,
        repeat_penalty=repeat_penalty,
        boundary_penalty=boundary_penalty,
        gp_reward_coef=float(getattr(env, 'gp_reward_coef', 25.0)),
        local_reward_coef=float(getattr(env, 'local_reward_coef', 5.0)),
        innovation_coef=float(getattr(env, 'innovation_coef', 1.0)),
        repeat_penalty_coef=float(getattr(env, 'repeat_penalty_coef', 3.0)),
        boundary_coef=float(getattr(env, 'boundary_coef', 3.0)),
    )

    return RewardBreakdown(
        total_reward=total,
        gp_reward_team=gp_reward_team,
        gp_reward_local=gp_reward_local,
        innovation_reward=innovation_reward,
        repeat_penalty=repeat_penalty,
        boundary_penalty=boundary_penalty,
    )
