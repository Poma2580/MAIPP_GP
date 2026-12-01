# memory.py
# ======================================================================
# 单个 Agent 的观测 Memory 管理 (Agent Observation Memory)
# ======================================================================
# 本模块只负责保存和合并观测样本，不包含通信图逻辑，不包含 GP 训练逻辑。
#
# 每个 agent 维护自己的 observation memory，存储 (位置, 观测值) 样本。
# 使用离散坐标 (grid_x, grid_y) 作为字典键，观测值 z 作为值。
#
# 合并模式（merge_mode）：
#   - "overwrite": 同一位置被重复采样时，新观测覆盖旧观测。
#     适用于当前静态场重构任务（无测量噪声或噪声可忽略）。
#   - "average": 同一位置维护观测均值和采样次数。
#     适用于未来考虑测量噪声的场景。
# ======================================================================
import numpy as np
from typing import List, Tuple, Optional, Dict
from copy import deepcopy


class AgentObservationMemory:
    """
    单个 agent 的观测 memory。

    存储格式：
        data: dict  {(grid_x, grid_y): z_value}  (overwrite 模式)
              或   {(grid_x, grid_y): (z_sum, count)}  (average 模式)

    该类只负责保存和合并观测样本。
    不包含任何通信图构建逻辑。
    不包含任何 GP 训练/预测逻辑。
    """

    def __init__(self, merge_mode: str = "overwrite"):
        """
        初始化 observation memory。

        参数
        ----------
        merge_mode : str, default="overwrite"
            合并模式：
            - "overwrite": 同一位置被重复采样时，新观测覆盖旧观测。
            - "average": 同一位置维护加权平均。
        """
        assert merge_mode in ("overwrite", "average"), \
            f"merge_mode 必须是 'overwrite' 或 'average'，收到: {merge_mode}"
        self.merge_mode = merge_mode
        self._data: Dict[Tuple[float, float], float] = {}
        # average 模式下额外维护计数
        self._counts: Dict[Tuple[float, float], int] = {}
        self._sums: Dict[Tuple[float, float], float] = {}

    def add_sample(self, x: float, y: float, z: float) -> None:
        """
        添加单个观测样本到 memory。

        参数
        ----------
        x : float  采样位置的 x 坐标（物理坐标）
        y : float  采样位置的 y 坐标（物理坐标）
        z : float  观测值
        """
        # 将坐标转为可 hash 的 key（使用 round 保证浮点数一致性）
        key = (round(float(x), 6), round(float(y), 6))
        z = float(z)

        if self.merge_mode == "overwrite":
            self._data[key] = z
        elif self.merge_mode == "average":
            if key in self._sums:
                self._sums[key] += z
                self._counts[key] += 1
            else:
                self._sums[key] = z
                self._counts[key] = 1
            self._data[key] = self._sums[key] / self._counts[key]

    def add_samples_batch(self, xs: np.ndarray, ys: np.ndarray, zs: np.ndarray) -> None:
        """
        批量添加观测样本。

        参数
        ----------
        xs : np.ndarray, shape (N,)  x 坐标数组
        ys : np.ndarray, shape (N,)  y 坐标数组
        zs : np.ndarray, shape (N,)  观测值数组
        """
        xs = np.asarray(xs, dtype=np.float64).ravel()
        ys = np.asarray(ys, dtype=np.float64).ravel()
        zs = np.asarray(zs, dtype=np.float64).ravel()
        assert len(xs) == len(ys) == len(zs), "xs, ys, zs 长度必须一致"

        for i in range(len(xs)):
            self.add_sample(xs[i], ys[i], zs[i])

    def to_sample_list(self) -> List[Tuple[float, float, float]]:
        """
        将 memory 转换为样本列表。

        返回
        -------
        samples : list of (x, y, z)
        """
        return [(k[0], k[1], v) for k, v in self._data.items()]

    def to_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        将 memory 转换为 GP 可用的数组形式。

        返回
        -------
        X : np.ndarray, shape (N, 2)  采样位置 [x, y]
        y : np.ndarray, shape (N,)    观测值
        """
        if len(self._data) == 0:
            return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        samples = self.to_sample_list()
        X = np.array([[s[0], s[1]] for s in samples], dtype=np.float32)
        y = np.array([s[2] for s in samples], dtype=np.float32)
        return X, y

    def copy(self) -> "AgentObservationMemory":
        """
        复制当前 memory，返回一个独立的深拷贝。

        返回
        -------
        new_memory : AgentObservationMemory
        """
        new_mem = AgentObservationMemory(merge_mode=self.merge_mode)
        new_mem._data = dict(self._data)
        new_mem._counts = dict(self._counts)
        new_mem._sums = dict(self._sums)
        return new_mem

    def merge_with(self, other: "AgentObservationMemory") -> "AgentObservationMemory":
        """
        与另一个 memory 合并，返回一个新的 memory。

        注意：不会原地修改 self 或 other。

        合并规则：
        - overwrite 模式：如果同一位置在两个 memory 中都有值，
          以 other 的值为准（即 other 覆盖 self）。
        - average 模式：合并计数和累计值，重新计算均值。

        参数
        ----------
        other : AgentObservationMemory

        返回
        -------
        merged : AgentObservationMemory
        """
        merged = AgentObservationMemory(merge_mode=self.merge_mode)

        if self.merge_mode == "overwrite":
            # 先复制 self 的所有数据
            merged._data = dict(self._data)
            # 再用 other 的数据覆盖/补充
            merged._data.update(other._data)

        elif self.merge_mode == "average":
            # 合并所有 key
            all_keys = set(self._data.keys()) | set(other._data.keys())
            for key in all_keys:
                s1 = self._sums.get(key, 0.0)
                c1 = self._counts.get(key, 0)
                s2 = other._sums.get(key, 0.0)
                c2 = other._counts.get(key, 0)
                total_sum = s1 + s2
                total_count = c1 + c2
                merged._sums[key] = total_sum
                merged._counts[key] = total_count
                merged._data[key] = total_sum / max(total_count, 1)

        return merged

    def __len__(self) -> int:
        """返回当前 memory 中的样本数量。"""
        return len(self._data)

    def __repr__(self) -> str:
        return f"AgentObservationMemory(mode={self.merge_mode}, size={len(self)})"
