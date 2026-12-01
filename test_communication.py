#!/usr/bin/env python3
"""
测试新通信模块的核心功能。

测试 1: graph.py 连通性修复
测试 2: sync.py 同步一跳
测试 3: memory.py 基本操作
测试 4: compute_memory_overlap_ratio
"""
import sys
import os
import numpy as np

# 确保可以 import 项目代码
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from maipp.communication.graph import (
    build_undirected_knn_graph,
    _compute_distance_matrix,
    _find_connected_components,
    _is_connected,
)
from maipp.communication.memory import AgentObservationMemory
from maipp.communication.sync import synchronous_one_hop_union, compute_memory_overlap_ratio


def test_graph_connectivity_repair():
    """
    测试 1: graph.py 连通性修复

    构造 5 个 agent：前 3 个在一簇 (左下角)，后 2 个在另一簇 (右上角)。
    k=1 时普通 KNN 可能分成两个连通分量。
    ensure_connected=True 时，最终图必须连通。
    """
    print("=" * 60)
    print("测试 1: graph.py 连通性修复")
    print("=" * 60)

    # 两簇：前3个在 (0,0) 附近，后2个在 (100,100) 附近
    positions = np.array([
        [1.0, 1.0],
        [2.0, 1.5],
        [1.5, 2.0],
        [100.0, 100.0],
        [101.0, 100.5],
    ], dtype=np.float64)

    # k=1, ensure_connected=False => 可能不连通
    edges_no_repair = build_undirected_knn_graph(positions, k=1, ensure_connected=False)
    connected_no_repair = _is_connected(5, edges_no_repair)
    print(f"  k=1, ensure_connected=False:")
    print(f"    edges = {edges_no_repair}")
    print(f"    connected = {connected_no_repair}")

    # k=1, ensure_connected=True => 必须连通
    edges_with_repair = build_undirected_knn_graph(positions, k=1, ensure_connected=True)
    connected_with_repair = _is_connected(5, edges_with_repair)
    print(f"  k=1, ensure_connected=True:")
    print(f"    edges = {edges_with_repair}")
    print(f"    connected = {connected_with_repair}")

    # 验证
    assert connected_with_repair, "FAIL: ensure_connected=True 但图不连通!"

    # 检查无重复边
    edge_set = set(edges_with_repair)
    assert len(edge_set) == len(edges_with_repair), "FAIL: 存在重复边!"

    # 检查所有边都是 i < j 形式
    for (i, j) in edges_with_repair:
        assert i < j, f"FAIL: 边 ({i}, {j}) 不满足 i < j!"

    print("  ✓ 测试 1 通过\n")


def test_sync_one_hop():
    """
    测试 2: sync.py 同步一跳

    构造链式图 0--1--2。
    初始 memory: D0={a}, D1={b}, D2={c}
    一轮后应为: D0={a,b}, D1={a,b,c}, D2={b,c}
    D0 不应获得 c。
    """
    print("=" * 60)
    print("测试 2: sync.py 同步一跳")
    print("=" * 60)

    # 构建 3 个 agent 的 memory
    m0 = AgentObservationMemory(merge_mode="overwrite")
    m0.add_sample(0.0, 0.0, 1.0)  # sample 'a' at (0,0)

    m1 = AgentObservationMemory(merge_mode="overwrite")
    m1.add_sample(10.0, 10.0, 2.0)  # sample 'b' at (10,10)

    m2 = AgentObservationMemory(merge_mode="overwrite")
    m2.add_sample(20.0, 20.0, 3.0)  # sample 'c' at (20,20)

    edges = [(0, 1), (1, 2)]  # 链式图: 0--1--2

    new_memories = synchronous_one_hop_union([m0, m1, m2], edges)

    # 检查结果
    d0_keys = set(new_memories[0]._data.keys())
    d1_keys = set(new_memories[1]._data.keys())
    d2_keys = set(new_memories[2]._data.keys())

    key_a = (0.0, 0.0)
    key_b = (10.0, 10.0)
    key_c = (20.0, 20.0)

    print(f"  D0 keys: {d0_keys}")
    print(f"  D1 keys: {d1_keys}")
    print(f"  D2 keys: {d2_keys}")

    # D0 应有 {a, b}，不应有 c
    assert key_a in d0_keys, "FAIL: D0 缺少 a"
    assert key_b in d0_keys, "FAIL: D0 缺少 b"
    assert key_c not in d0_keys, "FAIL: D0 不应该有 c（多跳扩散错误！）"

    # D1 应有 {a, b, c}
    assert key_a in d1_keys, "FAIL: D1 缺少 a"
    assert key_b in d1_keys, "FAIL: D1 缺少 b"
    assert key_c in d1_keys, "FAIL: D1 缺少 c"

    # D2 应有 {b, c}，不应有 a
    assert key_b in d2_keys, "FAIL: D2 缺少 b"
    assert key_c in d2_keys, "FAIL: D2 缺少 c"
    assert key_a not in d2_keys, "FAIL: D2 不应该有 a（多跳扩散错误！）"

    print("  ✓ 测试 2 通过\n")


def test_memory_basic():
    """
    测试 3: memory.py 基本操作

    测试 AgentObservationMemory 的增删查改和合并。
    """
    print("=" * 60)
    print("测试 3: memory.py 基本操作")
    print("=" * 60)

    # 创建 memory
    mem = AgentObservationMemory(merge_mode="overwrite")
    assert len(mem) == 0, "FAIL: 初始 memory 应为空"

    # 添加样本
    mem.add_sample(1.0, 2.0, 0.5)
    assert len(mem) == 1, "FAIL: 添加 1 个样本后长度应为 1"

    # 重复位置覆盖
    mem.add_sample(1.0, 2.0, 0.9)
    assert len(mem) == 1, "FAIL: overwrite 模式下同一位置不应增加长度"
    X, y = mem.to_arrays()
    assert abs(y[0] - 0.9) < 1e-6, "FAIL: overwrite 模式下应使用新值"

    # 批量添加
    mem.add_samples_batch(
        np.array([3.0, 4.0]),
        np.array([3.0, 4.0]),
        np.array([0.3, 0.4]),
    )
    assert len(mem) == 3, "FAIL: 批量添加后长度应为 3"

    # 复制
    mem_copy = mem.copy()
    assert len(mem_copy) == len(mem), "FAIL: 复制后长度应相同"
    mem_copy.add_sample(99.0, 99.0, 0.99)
    assert len(mem_copy) == 4, "FAIL: 复制后修改不应影响原 memory"
    assert len(mem) == 3, "FAIL: 原 memory 不应被修改"

    # 合并
    mem2 = AgentObservationMemory(merge_mode="overwrite")
    mem2.add_sample(5.0, 5.0, 0.5)
    merged = mem.merge_with(mem2)
    assert len(merged) == 4, "FAIL: 合并后长度应为 4"
    assert len(mem) == 3, "FAIL: merge_with 不应修改 self"
    assert len(mem2) == 1, "FAIL: merge_with 不应修改 other"

    # to_arrays
    X, y = merged.to_arrays()
    assert X.shape == (4, 2), f"FAIL: X shape 应为 (4, 2)，实际 {X.shape}"
    assert y.shape == (4,), f"FAIL: y shape 应为 (4,)，实际 {y.shape}"

    print("  ✓ 测试 3 通过\n")


def test_memory_overlap_ratio():
    """
    测试 4: compute_memory_overlap_ratio
    """
    print("=" * 60)
    print("测试 4: compute_memory_overlap_ratio")
    print("=" * 60)

    # 完全不重叠的情况
    m0 = AgentObservationMemory()
    m0.add_sample(0.0, 0.0, 1.0)
    m1 = AgentObservationMemory()
    m1.add_sample(1.0, 1.0, 2.0)
    m2 = AgentObservationMemory()
    m2.add_sample(2.0, 2.0, 3.0)

    ratio = compute_memory_overlap_ratio([m0, m1, m2])
    expected = (1/3 + 1/3 + 1/3) / 3  # 每个 agent 有 1/3
    print(f"  不重叠: ratio = {ratio:.4f}, expected ≈ {expected:.4f}")
    assert abs(ratio - expected) < 1e-6, "FAIL: 不重叠时 ratio 不正确"

    # 完全重叠的情况（所有 agent 有相同数据）
    m0_full = AgentObservationMemory()
    m0_full.add_sample(0.0, 0.0, 1.0)
    m0_full.add_sample(1.0, 1.0, 2.0)
    m1_full = AgentObservationMemory()
    m1_full.add_sample(0.0, 0.0, 1.0)
    m1_full.add_sample(1.0, 1.0, 2.0)

    ratio_full = compute_memory_overlap_ratio([m0_full, m1_full])
    print(f"  完全重叠: ratio = {ratio_full:.4f}, expected ≈ 1.0")
    assert abs(ratio_full - 1.0) < 1e-6, "FAIL: 完全重叠时 ratio 应为 1.0"

    print("  ✓ 测试 4 通过\n")


def test_graph_edge_cases():
    """
    测试 5: graph.py 边界情况
    """
    print("=" * 60)
    print("测试 5: graph.py 边界情况")
    print("=" * 60)

    # 单个 agent
    edges = build_undirected_knn_graph(np.array([[0.0, 0.0]]), k=2)
    assert edges == [], f"FAIL: 单 agent 应返回空边列表，实际 {edges}"

    # 两个 agent
    edges = build_undirected_knn_graph(np.array([[0.0, 0.0], [1.0, 1.0]]), k=5)
    assert len(edges) == 1, f"FAIL: 两个 agent 应有 1 条边，实际 {len(edges)}"
    assert edges[0] == (0, 1), f"FAIL: 边应为 (0, 1)，实际 {edges[0]}"

    # k > num_agents - 1 的情况
    positions = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float64)
    edges = build_undirected_knn_graph(positions, k=10)
    assert _is_connected(3, edges), "FAIL: 3 个 agent 全连接应连通"

    print("  ✓ 测试 5 通过\n")


def test_two_round_sync():
    """
    测试 6: 两轮同步一跳

    链式图 0--1--2，初始 D0={a}, D1={b}, D2={c}。
    第一轮后: D0={a,b}, D1={a,b,c}, D2={b,c}
    第二轮后: D0={a,b,c}, D1={a,b,c}, D2={a,b,c}
    """
    print("=" * 60)
    print("测试 6: 两轮同步一跳传播")
    print("=" * 60)

    m0 = AgentObservationMemory()
    m0.add_sample(0.0, 0.0, 1.0)
    m1 = AgentObservationMemory()
    m1.add_sample(10.0, 10.0, 2.0)
    m2 = AgentObservationMemory()
    m2.add_sample(20.0, 20.0, 3.0)

    edges = [(0, 1), (1, 2)]

    # 第一轮
    memories = synchronous_one_hop_union([m0, m1, m2], edges)
    assert len(memories[0]) == 2, "FAIL: 第一轮后 D0 应有 2 个样本"
    assert len(memories[1]) == 3, "FAIL: 第一轮后 D1 应有 3 个样本"
    assert len(memories[2]) == 2, "FAIL: 第一轮后 D2 应有 2 个样本"

    # 第二轮
    memories = synchronous_one_hop_union(memories, edges)
    assert len(memories[0]) == 3, "FAIL: 第二轮后 D0 应有 3 个样本"
    assert len(memories[1]) == 3, "FAIL: 第二轮后 D1 应有 3 个样本"
    assert len(memories[2]) == 3, "FAIL: 第二轮后 D2 应有 3 个样本"

    print(f"  第二轮后 D0 size={len(memories[0])}, D1 size={len(memories[1])}, D2 size={len(memories[2])}")
    print("  ✓ 测试 6 通过\n")


if __name__ == "__main__":
    test_graph_connectivity_repair()
    test_sync_one_hop()
    test_memory_basic()
    test_memory_overlap_ratio()
    test_graph_edge_cases()
    test_two_round_sync()

    print("=" * 60)
    print("所有测试通过！✓")
    print("=" * 60)
