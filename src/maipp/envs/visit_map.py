# visit_map.py
# ======================================================================
# 团队访问地图模块 (Team Visit Map)
# ======================================================================
# 职责：
#   - 维护全局团队访问记录（哪些网格点被团队中任意 agent 访问过）
#   - 提供查询接口供 observation 和 reward 共用
#   - 统计每个 3x3 九宫格 cell 的累计访问次数
#
# 供 observation 使用：visited_by_team 特征、visit_count 特征
# 供 reward 使用：team repeat visit penalty
# ======================================================================
import numpy as np


class TeamVisitMap:
    """
    团队访问地图。

    内部维护一个 (Ny, Nx) 的整型网格，记录每个位置被团队访问的总次数。
    visit_count[y, x] >= 1 表示该位置已被访问过。

    参数
    ----------
    grid_size : tuple (Ny, Nx)
        环境网格尺寸
    Lx, Ly : float
        物理区域长宽（米），用于计算九宫格映射
    """

    def __init__(self, grid_size: tuple, Lx: float, Ly: float):
        self.grid_size = grid_size  # (Ny, Nx)
        self.Lx = float(Lx)
        self.Ly = float(Ly)
        # visit_count[y, x] = 该网格点被团队访问的总次数
        self.visit_count = np.zeros(grid_size, dtype=np.int32)

    def reset(self):
        """每个 episode 开始时重置访问记录"""
        self.visit_count[:] = 0

    def mark_visited(self, y: int, x: int):
        """
        标记位置 (y, x) 被访问一次。

        参数
        ----------
        y : int  行索引（网格坐标）
        x : int  列索引（网格坐标）
        """
        y = int(np.clip(y, 0, self.grid_size[0] - 1))
        x = int(np.clip(x, 0, self.grid_size[1] - 1))
        self.visit_count[y, x] += 1

    def is_visited(self, y: int, x: int) -> bool:
        """
        查询位置 (y, x) 是否已被团队访问过。

        返回
        -------
        bool : True 表示至少被访问过一次

        供 observation 使用（visited_by_team 特征）
        供 reward 使用（repeat penalty 判定）
        """
        y = int(np.clip(y, 0, self.grid_size[0] - 1))
        x = int(np.clip(x, 0, self.grid_size[1] - 1))
        return int(self.visit_count[y, x]) >= 1

    def get_visit_count_at(self, y: int, x: int) -> int:
        """返回位置 (y, x) 的访问次数"""
        y = int(np.clip(y, 0, self.grid_size[0] - 1))
        x = int(np.clip(x, 0, self.grid_size[1] - 1))
        return int(self.visit_count[y, x])

    def get_cell_visit_counts(self) -> np.ndarray:
        """
        统计 3x3 九宫格内每个 cell 的累计访问次数。

        返回
        -------
        cell_counts : np.ndarray, shape (3, 3)
            每个 cell 的总访问次数（包含重复访问）

        供 observation 使用（Part C: visit_count 特征）
        """
        cell_counts = np.zeros((3, 3), dtype=np.float32)
        Ny, Nx = self.grid_size

        for cy in range(Ny):
            for cx in range(Nx):
                if self.visit_count[cy, cx] > 0:
                    # 将网格坐标映射到九宫格 cell
                    row = min(int(cy / (Ny / 3.0)), 2)
                    col = min(int(cx / (Nx / 3.0)), 2)
                    cell_counts[row, col] += float(self.visit_count[cy, cx])

        return cell_counts

    def mark_positions(self, positions: list):
        """
        批量标记多个 agent 的位置。

        参数
        ----------
        positions : list of (y, x)
            所有 agent 的当前网格坐标
        """
        for (y, x) in positions:
            self.mark_visited(y, x)
