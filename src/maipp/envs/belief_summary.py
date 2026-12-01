# belief_summary.py
# ======================================================================
# GP Belief 统计模块 (Belief Summary)
# ======================================================================
# 职责：
#   - 根据当前 GP posterior（mean/var）计算九宫格统计
#   - 计算候选动作点的 local mean/var 特征
#   - 计算局部 cell trace（用于 local trace reward）
#
# 供 observation 使用：Part B (local action map), Part C (global 3x3 summary)
# 供 reward 使用：local trace reward
# ======================================================================
import numpy as np
from typing import Tuple, Optional


def lookup_belief_at_grid(
    agent_mean_grid: np.ndarray,
    agent_var_grid: np.ndarray,
    positions_yx: list,
    gp_grid_N: int,
    grid_size: tuple,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    从已有的 belief map 网格上查表取值（避免重复调用 GP predict）。

    参数
    ----------
    agent_mean_grid : np.ndarray, shape (gp_grid_N, gp_grid_N)
        该 agent 的 GP posterior mean 网格
    agent_var_grid : np.ndarray, shape (gp_grid_N, gp_grid_N)
        该 agent 的 GP posterior variance 网格
    positions_yx : list of (y, x)
        要查询的网格坐标（环境网格坐标，非物理坐标）
    gp_grid_N : int
        GP 评估网格每维的点数
    grid_size : tuple (Ny, Nx)
        环境网格尺寸

    返回
    -------
    means : np.ndarray, shape (N,)
    vars : np.ndarray, shape (N,)

    供 observation 使用（Part B: local_mean, local_var）
    """
    Ny, Nx = grid_size
    means = []
    vars_ = []
    for (y, x) in positions_yx:
        # 环境网格坐标映射到 GP 评估网格索引
        gp_row = int(np.clip(round(y / max(Ny - 1, 1) * (gp_grid_N - 1)), 0, gp_grid_N - 1))
        gp_col = int(np.clip(round(x / max(Nx - 1, 1) * (gp_grid_N - 1)), 0, gp_grid_N - 1))
        means.append(float(agent_mean_grid[gp_row, gp_col]))
        vars_.append(float(max(agent_var_grid[gp_row, gp_col], 0.0)))
    return np.array(means, dtype=np.float32), np.array(vars_, dtype=np.float32)


def compute_cell_avg_mean_var(
    agent_mean_flat: np.ndarray,
    agent_var_flat: np.ndarray,
    cell_rc: np.ndarray,
    cell_total_points: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算 3x3 九宫格中每个 cell 的 avg_mean 和 avg_var。

    参数
    ----------
    agent_mean_flat : np.ndarray, shape (M,)
        某个 agent 的 GP posterior mean（展平后的评估网格点）
    agent_var_flat : np.ndarray, shape (M,)
        某个 agent 的 GP posterior variance（展平后的评估网格点）
    cell_rc : np.ndarray, shape (M, 2)
        每个评估点所属的九宫格 cell (row, col)
    cell_total_points : np.ndarray, shape (3, 3)
        每个 cell 的总评估点数

    返回
    -------
    avg_mean : np.ndarray, shape (3, 3)
        每个 cell 内所有评估点的 mean 平均值
    avg_var : np.ndarray, shape (3, 3)
        每个 cell 内所有评估点的 var 平均值

    供 observation 使用（Part C: avg_mean, avg_var）
    """
    sum_mean = np.zeros((3, 3), dtype=np.float32)
    sum_var = np.zeros((3, 3), dtype=np.float32)

    mean_flat = np.asarray(agent_mean_flat, dtype=np.float32).reshape(-1)
    var_flat = np.asarray(agent_var_flat, dtype=np.float32).reshape(-1)

    M = min(mean_flat.shape[0], cell_rc.shape[0])
    for idx in range(M):
        r, c = int(cell_rc[idx, 0]), int(cell_rc[idx, 1])
        sum_mean[r, c] += mean_flat[idx]
        sum_var[r, c] += var_flat[idx]

    # 除以每个 cell 的点数得到平均值
    denom = np.maximum(cell_total_points.astype(np.float32), 1.0)
    avg_mean = sum_mean / denom
    avg_var = sum_var / denom

    return avg_mean, avg_var


def compute_cell_trace(
    agent_var_flat: np.ndarray,
    cell_rc: np.ndarray,
    target_row: int,
    target_col: int,
) -> float:
    """
    计算指定九宫格 cell 内所有评估点的 variance 总和（即该 cell 的局部 trace）。

    参数
    ----------
    agent_var_flat : np.ndarray, shape (M,)
        GP posterior variance（展平后的评估网格点）
    cell_rc : np.ndarray, shape (M, 2)
        每个评估点所属的 cell
    target_row : int
        目标 cell 行索引
    target_col : int
        目标 cell 列索引

    返回
    -------
    trace_val : float
        该 cell 内所有评估点的 variance 总和

    供 reward 使用（local trace reward）
    """
    var_flat = np.asarray(agent_var_flat, dtype=np.float32).reshape(-1)
    M = min(var_flat.shape[0], cell_rc.shape[0])

    trace_val = 0.0
    for idx in range(M):
        r, c = int(cell_rc[idx, 0]), int(cell_rc[idx, 1])
        if r == target_row and c == target_col:
            trace_val += float(var_flat[idx])

    return trace_val
