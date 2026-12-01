# graph.py
# ======================================================================
# 无向 KNN 通信图构建 (Undirected KNN Communication Graph)
# ======================================================================
# 本模块负责根据 agent 当前位置构建无向通信图。
#
# 核心设计思想：
#   1. 每个 agent 选择最近的 k 个邻居，构成有向 KNN 边。
#   2. 将所有 KNN 边无向化：只要 i 选择了 j，则 (i,j) 和 (j,i) 都视为
#      可通信的，即加入一条无向边 (min(i,j), max(i,j))。
#      理由：通信是双向的，如果 i 认为 j 足够近而选择了 j，
#      那么 j 也应该能向 i 发送/接收信息。
#   3. 如果需要保证全图连通（ensure_connected=True），则通过
#      "最短跨分量边修复"算法自动补边。
#      理由：如果通信图不连通，部分 agent 永远无法获得其他连通分量的
#      观测信息，导致信息孤岛。通过添加最少量的跨分量边可以在
#      保持局部通信结构的同时确保信息最终可达。
#
# 本模块只负责图构建，不包含 memory 或 GP 逻辑。
# 不依赖 networkx，仅使用 numpy 和 Python 标准库。
# ======================================================================
import numpy as np
from typing import List, Tuple, Set


def _compute_distance_matrix(positions: np.ndarray) -> np.ndarray:
    """
    计算所有 agent 之间的欧氏距离矩阵。

    参数
    ----------
    positions : np.ndarray, shape (num_agents, 2)
        每个 agent 的 (x, y) 坐标。

    返回
    -------
    dist_matrix : np.ndarray, shape (num_agents, num_agents)
        dist_matrix[i, j] = agent i 与 agent j 之间的欧氏距离。
        对角线元素为 0。
    """
    # diff[i, j] = positions[i] - positions[j]
    diff = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff ** 2, axis=-1))
    return dist_matrix


def _find_connected_components(num_nodes: int, edges: List[Tuple[int, int]]) -> List[Set[int]]:
    """
    使用 BFS 查找无向图的所有连通分量。

    参数
    ----------
    num_nodes : int
        图中的节点数。
    edges : list of (int, int)
        无向边列表。

    返回
    -------
    components : list of set
        每个集合包含一个连通分量中的所有节点编号。
    """
    # 构建邻接表
    adj = {i: set() for i in range(num_nodes)}
    for (i, j) in edges:
        adj[i].add(j)
        adj[j].add(i)

    visited = set()
    components = []

    for start in range(num_nodes):
        if start in visited:
            continue
        # BFS
        component = set()
        queue = [start]
        while queue:
            node = queue.pop(0)
            if node in visited:
                continue
            visited.add(node)
            component.add(node)
            for neighbor in adj[node]:
                if neighbor not in visited:
                    queue.append(neighbor)
        components.append(component)

    return components


def _is_connected(num_nodes: int, edges: List[Tuple[int, int]]) -> bool:
    """
    判断无向图是否连通。

    参数
    ----------
    num_nodes : int
    edges : list of (int, int)

    返回
    -------
    bool
        如果图连通返回 True，否则 False。
    """
    if num_nodes <= 1:
        return True
    components = _find_connected_components(num_nodes, edges)
    return len(components) == 1


def _repair_connectivity(
    num_nodes: int,
    edges: List[Tuple[int, int]],
    dist_matrix: np.ndarray,
) -> List[Tuple[int, int]]:
    """
    通过添加最短跨分量边来修复图的连通性。

    算法步骤：
    1. 找出当前所有连通分量。
    2. 在不同连通分量之间寻找距离最近的两个 agent。
    3. 加入这条最短跨分量边。
    4. 重复上述过程，直到全图连通。

    理由：
    - 每次只添加最短的跨分量边，使得补边的通信代价最小。
    - 这保证了补边数量等于 (连通分量数 - 1)，是使图连通的最少补边数。

    参数
    ----------
    num_nodes : int
    edges : list of (int, int)
        当前无向边列表（会被原地修改并返回）。
    dist_matrix : np.ndarray, shape (num_nodes, num_nodes)

    返回
    -------
    edges : list of (int, int)
        补边后的无向边列表。
    """
    edge_set = set(edges)

    while True:
        components = _find_connected_components(num_nodes, list(edge_set))
        if len(components) <= 1:
            break

        # 在所有不同连通分量对之间找距离最近的 agent 对
        best_dist = float('inf')
        best_edge = None

        for ci in range(len(components)):
            for cj in range(ci + 1, len(components)):
                for node_i in components[ci]:
                    for node_j in components[cj]:
                        d = dist_matrix[node_i, node_j]
                        if d < best_dist:
                            best_dist = d
                            best_edge = (min(node_i, node_j), max(node_i, node_j))

        if best_edge is not None:
            edge_set.add(best_edge)

    return sorted(edge_set)


def build_undirected_knn_graph(
    positions: np.ndarray,
    k: int = 2,
    ensure_connected: bool = True,
) -> List[Tuple[int, int]]:
    """
    根据当前 agent 位置构建无向 KNN 通信图。

    流程：
    1. 计算 agent 两两之间的欧氏距离。
    2. 每个 agent 选择最近的 k 个其他 agent 作为邻居。
    3. 将所有 KNN 有向边无向化并去重。
       无向化的含义：只要 i 选择了 j 作为邻居，就加入无向边 (i, j)。
       无需 j 同时也选择 i。这是因为通信是双向的——如果 i 可以感知到 j
       足够近，那么物理上 j 也应该在 i 的通信范围内。
    4. 如果 ensure_connected=True 且图不连通，则通过最短跨分量边修复连通性。

    参数
    ----------
    positions : np.ndarray, shape (num_agents, 2)
        所有 agent 的当前坐标。
    k : int, default=2
        每个 agent 选择最近的 k 个邻居。
    ensure_connected : bool, default=True
        是否强制保证无向图连通。

    返回
    -------
    edges : list of (int, int)
        无向边列表。每条边以 (i, j) 形式表示，其中 i < j，避免重复。
        如果 num_agents <= 1，返回空列表。
    """
    positions = np.asarray(positions, dtype=np.float64)
    num_agents = positions.shape[0]

    # 边界情况
    if num_agents <= 1:
        return []

    # 自动裁剪 k
    k = min(k, num_agents - 1)
    if k <= 0:
        k = 1

    # Step 1: 计算距离矩阵
    dist_matrix = _compute_distance_matrix(positions)

    # Step 2: 每个 agent 选择最近的 k 个邻居
    edge_set = set()
    for i in range(num_agents):
        # 将自己的距离设为 inf，避免选到自己
        dists = dist_matrix[i].copy()
        dists[i] = float('inf')
        # 取最近的 k 个
        nearest_indices = np.argsort(dists)[:k]
        for j in nearest_indices:
            # 无向化：统一保存为 (min, max) 形式
            edge = (min(i, int(j)), max(i, int(j)))
            edge_set.add(edge)

    edges = sorted(edge_set)

    # Step 3: 如果需要，检查并修复连通性
    if ensure_connected and not _is_connected(num_agents, edges):
        edges = _repair_connectivity(num_agents, edges, dist_matrix)

    return edges
