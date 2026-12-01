import numpy as np


def distributed_gp_fusion(local_gp_regressors: list, neighbor_map: dict,
                          gamma: float = 0.3, n_iters: int = 5):
    """
    分布式 GP 融合（新版）：

    返回：
        agent_means: (num_agents, N_eval)
        agent_vars:  (num_agents, N_eval)

    关键语义：
    - 每个 agent 先从自己的局部 GP 得到 (eta_i, lambda_i)
    - 做 n_iters 轮 consensus
    - 每个 agent 保留自己最终的 eta/lambda
    - 不做最终全体平均
    """
    if len(local_gp_regressors) == 0:
        raise ValueError("local_gp_regressors is empty")

    reg_cls = type(local_gp_regressors[0])
    num_agents = len(local_gp_regressors)

    local_eta = []
    local_lambda = []
    for i in range(num_agents):
        eta_i, lambda_i = local_gp_regressors[i].get_information_form()
        local_eta.append(eta_i)
        local_lambda.append(lambda_i)

    for _ in range(n_iters):
        new_eta = []
        new_lambda = []

        for i in range(num_agents):
            nbr_ids = neighbor_map.get(i, [])
            neighbors_eta = [local_eta[j] for j in nbr_ids]
            neighbors_lambda = [local_lambda[j] for j in nbr_ids]

            eta_i_new, lambda_i_new = reg_cls.consensus_step(
                local_eta[i],
                local_lambda[i],
                neighbors_eta,
                neighbors_lambda,
                gamma=gamma,
            )
            new_eta.append(eta_i_new)
            new_lambda.append(lambda_i_new)

        local_eta = new_eta
        local_lambda = new_lambda

    agent_means = []
    agent_vars = []
    for i in range(num_agents):
        mu_i, var_i = reg_cls.set_from_information_form(local_eta[i], local_lambda[i])
        agent_means.append(mu_i.astype(np.float32))
        agent_vars.append(var_i.astype(np.float32))

    agent_means = np.stack(agent_means, axis=0)
    agent_vars = np.stack(agent_vars, axis=0)
    return agent_means, agent_vars
