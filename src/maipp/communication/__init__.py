# communication/__init__.py
# ======================================================================
# 通信模块 (Communication Module)
# ======================================================================
# 本包实现多智能体分布式通信机制，包括：
#   - graph.py:  无向 KNN 通信图构建与连通性修复
#   - memory.py: 单个 agent 的观测 memory 管理
#   - sync.py:   同步一跳 memory union 通信
# ======================================================================

from .graph import build_undirected_knn_graph
from .memory import AgentObservationMemory
from .sync import synchronous_one_hop_union, compute_memory_overlap_ratio

__all__ = [
    "build_undirected_knn_graph",
    "AgentObservationMemory",
    "synchronous_one_hop_union",
    "compute_memory_overlap_ratio",
]
