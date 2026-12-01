import numpy as np


def pos_to_cell_rc(env, x: float, y: float):
    """
    将连续坐标映射到固定 3x3 九宫格中的 (row, col)。

    说明：
    - row, col 都取值于 {0,1,2}
    - 这里是纯几何映射，与 GP 无关
    """
    if env.Lx <= 0 or env.Ly <= 0:
        return 0, 0

    cell_w = float(env.Lx) / 3.0
    cell_h = float(env.Ly) / 3.0

    col = int(np.floor(float(x) / cell_w)) if cell_w > 0 else 0
    row = int(np.floor(float(y) / cell_h)) if cell_h > 0 else 0

    col = int(np.clip(col, 0, 2))
    row = int(np.clip(row, 0, 2))
    return row, col


def build_region_cell_metadata(env):
    """
    预计算 GP 评估网格点到 3x3 九宫格的映射关系，以及每个 cell 的总点数。

    返回：
    - eval_points: (N_eval, 2)
    - cell_rc:     (N_eval, 2)
    - totals:      (3, 3)
    """
    gx = np.linspace(0.0, float(env.Lx), int(env.gp_grid_N), dtype=np.float32)
    gy = np.linspace(0.0, float(env.Ly), int(env.gp_grid_N), dtype=np.float32)
    Xg, Yg = np.meshgrid(gx, gy, indexing='xy')
    eval_points = np.stack([Xg.ravel(), Yg.ravel()], axis=1).astype(np.float32)

    cell_rc = np.zeros((eval_points.shape[0], 2), dtype=np.int32)
    totals = np.zeros((3, 3), dtype=np.int32)

    for idx, (x_val, y_val) in enumerate(eval_points):
        row, col = pos_to_cell_rc(env, float(x_val), float(y_val))
        cell_rc[idx, 0] = row
        cell_rc[idx, 1] = col
        totals[row, col] += 1

    return eval_points, cell_rc, totals
