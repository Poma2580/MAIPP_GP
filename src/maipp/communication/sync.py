# sync.py
# ======================================================================
# 同步一跳 Memory Union 通信 (Synchronous One-Hop Memory Union)
# ======================================================================
# 本模块负责执行同步一跳通信。
#
# 核心机制说明：
#
# 为什么不能原地更新？
# --------------------
# 如果在遍历通信边的过程中直接原地修改 agent 的 memory，会导致
# "多跳扩散"问题。例如通信图为 0--1--2，初始 memory 分别为
# D0={a}, D1={b}, D2={c}。如果先处理边 (0,1) 使得 D1 变为
# {a,b}，再处理边 (1,2) 时 D1 已经包含了 a，于是 D2 也会获得 a。
# 这意味着 agent 2 在一步内就获得了 agent 0 的信息，违反了
# "一跳"的语义。
#
# 为什么同步一跳可以避免信息在一个 step 内扩散过快？
# --------------------------------------------------
# 同步一跳机制要求：所有通信边上的并集计算都只能基于"通信开始前的
# 旧 memory"。这确保了在任意一轮通信中，每个 agent 最多只能获得
# 其直接邻居（一跳距离）的信息。信息的传播速度被限制为每轮通信
# 一跳，需要多轮通信才能到达更远的 agent。
#
# 为什么该机制比一步全局同步更符合分布式局部通信？
# ------------------------------------------------
# 在真实的多机器人系统中，每个机器人只能与通信范围内的邻居交换信息。
# 一步全局同步意味着所有机器人在一步内就获得了所有其他机器人的全部
# 信息，这在物理上是不现实的。同步一跳机制更真实地模拟了局部通信
# 约束：信息需要通过多个中继才能从一端传到另一端，从而产生有意义的
# 信息梯度和局部差异，这正是分布式系统的本质特征。
# ======================================================================
import numpy as np
from typing import List, Tuple

from .memory import AgentObservationMemory


def synchronous_one_hop_union(
    agent_memories: List[AgentObservationMemory],
    edges: List[Tuple[int, int]],
) -> List[AgentObservationMemory]:
    """
    执行一轮同步一跳 memory union 通信。

    算法流程：
    1. 首先复制所有 agent 通信开始前的 memory（old_memories）。
    2. 对每个 agent，初始化其 new_memory 为 old_memory 的拷贝。
    3. 遍历所有通信边，对每条边 (i, j)：
       - 将 agent i 的 new_memory 与 agent j 的 old_memory 合并。
       - 将 agent j 的 new_memory 与 agent i 的 old_memory 合并。
       注意：这里合并使用的是 old_memory，不是 new_memory。
    4. 返回所有 agent 的 new_memory。

    关键保证：本轮刚从某条边收到的新样本，不能在同一轮通过另一条边
    继续传播到更远的 agent。

    预期效果示例：
    通信图 0--1--2，初始 memory D0={a}, D1={b}, D2={c}。
    一轮同步一跳后：
        D0 = {a, b}      (从 agent 1 获得 b)
        D1 = {a, b, c}   (从 agent 0 获得 a，从 agent 2 获得 c)
        D2 = {b, c}      (从 agent 1 获得 b)
    D0 不会获得 c，因为 c 只存在于 agent 2 的 old_memory 中，
    而 agent 0 和 agent 2 之间没有直接通信边。

    参数
    ----------
    agent_memories : list of AgentObservationMemory
        每个 agent 当前的 observation memory。长度为 num_agents。
    edges : list of (int, int)
        无向通信边列表。每条边 (i, j) 表示 agent i 和 agent j 可以
        双向通信。

    返回
    -------
    new_memories : list of AgentObservationMemory
        通信后每个 agent 的新 memory。长度与输入相同。
    """
    num_agents = len(agent_memories)

    # Step 1: 复制通信开始前的 old_memories（不可变快照）
    old_memories = [mem.copy() for mem in agent_memories]

    # Step 2: 初始化 new_memories 为 old_memories 的拷贝
    new_memories = [mem.copy() for mem in agent_memories]

    # Step 3: 遍历所有通信边，基于 old_memories 进行并集操作
    for (i, j) in edges:
        if i >= num_agents or j >= num_agents:
            continue
        # agent i 的新 memory = 当前 new_memory ∪ agent j 的 old_memory
        new_memories[i] = new_memories[i].merge_with(old_memories[j])
        # agent j 的新 memory = 当前 new_memory ∪ agent i 的 old_memory
        new_memories[j] = new_memories[j].merge_with(old_memories[i])

    return new_memories


def compute_memory_overlap_ratio(
    agent_memories: List[AgentObservationMemory],
) -> float:
    """
    计算 memory overlap ratio，用于衡量信息扩散速度。

    定义：
    1. 计算全队所有 agent memory 的位置键并集 D_team。
    2. 对每个 agent，计算它当前 memory 中包含的 D_team 的比例：
       ratio_i = |D_i| / |D_team|
    3. 对所有 agent 求平均，得到 memory_overlap_ratio。

    该指标含义：
    - 如果 memory_overlap_ratio 很快接近 1，说明通信过强，接近 centralized。
    - 如果 memory_overlap_ratio 长期很低，说明信息扩散太慢。
    - 如果它随时间逐步上升，说明局部通信机制是合理的。

    参数
    ----------
    agent_memories : list of AgentObservationMemory

    返回
    -------
    ratio : float
        平均 memory overlap ratio，取值 [0, 1]。
    """
    if len(agent_memories) == 0:
        return 0.0

    # 计算全队位置键并集
    team_keys = set()
    agent_key_sets = []
    for mem in agent_memories:
        keys = set(mem._data.keys())
        agent_key_sets.append(keys)
        team_keys |= keys

    if len(team_keys) == 0:
        return 0.0

    # 计算每个 agent 的覆盖比例并求平均
    total_ratio = 0.0
    for keys in agent_key_sets:
        total_ratio += len(keys) / len(team_keys)

    return total_ratio / len(agent_memories)
