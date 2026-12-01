import torch
import numpy as np
from torch.utils.tensorboard import SummaryWriter
import os
import csv
import json
import re
from datetime import datetime
from typing import Dict, List, Optional, Set, Union
from normalization import Normalization, RewardScaling
from replay_buffer import ReplayBuffer
from mappo_network import MAPPO_MPE
from field_env import MultiRobotFieldEnv
from args import get_args
from numpyencoder import NumpyEncoder

"""
继续训练脚本 - 从已保存的检查点恢复训练
基于 main_training.py 和 main_testing.py 的代码结构

用法:
python main_continue_training.py --env_name field_env --number 0 --seed 0 \
    --pretrained_dir ./data_train_MPE/field_env/MAPPO/number_0_seed_0 \
    --step_k 100 --max_train_steps 2000000 --continue_from_step 100000

功能:
1. 从指定目录和步数恢复已训练的模型
2. 继续训练，记录新的训练日志
3. 保持原有的超参数设置（可选择性覆盖）
"""


def _collect_per_agent_group(log_dir: str, step_k: int, n_agents: Optional[int]) -> Optional[List[str]]:
    """收集指定步数的所有agent actor文件"""
    pattern = re.compile(rf"MAPPO_actor_agent_(\d+)_step_{int(step_k)}k\.pth$")
    agent_ids: Set[int] = set()
    for fname in os.listdir(log_dir):
        m = pattern.match(fname)
        if m:
            agent_ids.add(int(m.group(1)))
    if not agent_ids:
        return None

    if n_agents is None:
        max_id = max(agent_ids)
        expected = set(range(max_id + 1))
        if agent_ids != expected:
            return None
        n_agents = max_id + 1
    else:
        expected = set(range(int(n_agents)))
        if not expected.issubset(agent_ids):
            return None

    return [os.path.join(log_dir, f"MAPPO_actor_agent_{i}_step_{int(step_k)}k.pth") for i in range(int(n_agents))]


def find_latest_checkpoint(log_dir: str, per_agent_actor: bool, n_agents: Optional[int]):
    """查找最新的检查点文件"""
    if not os.path.isdir(log_dir):
        return None

    if not per_agent_actor:
        pattern = re.compile(r"MAPPO_actor_step_(\d+)k\.pth")
        latest_step = -1
        latest_path = None
        for fname in os.listdir(log_dir):
            m = pattern.match(fname)
            if m:
                step_k = int(m.group(1))
                if step_k > latest_step:
                    latest_step = step_k
                    latest_path = os.path.join(log_dir, fname)
        return latest_path

    # per-agent模式: 选择最大的step_k，确保所有agent文件都存在
    pattern = re.compile(r"MAPPO_actor_agent_(\d+)_step_(\d+)k\.pth")
    have: Dict[int, Set[int]] = {}
    for fname in os.listdir(log_dir):
        m = pattern.match(fname)
        if not m:
            continue
        agent_id = int(m.group(1))
        step_k = int(m.group(2))
        have.setdefault(step_k, set()).add(agent_id)

    for step_k in sorted(have.keys(), reverse=True):
        group = _collect_per_agent_group(log_dir, step_k=step_k, n_agents=n_agents)
        if group is not None:
            return group
    return None


def load_model(model, path, device):
    """加载模型权重"""
    if path is None or not os.path.isfile(path):
        raise FileNotFoundError(f"[Error] 模型文件未找到: {path}")
    try:
        state_dict = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(path, map_location=device)
    model.load_state_dict(state_dict)
    print(f"[Load] 成功载入模型: {os.path.basename(path)}")


def resolve_checkpoint(
    log_dir: str,
    per_agent_actor: bool,
    n_agents: Optional[int],
    step_k: Optional[int],
) -> Union[str, List[str], None]:
    """解析检查点路径"""
    # 如果指定了step_k，尝试加载该步数的模型
    if step_k is not None:
        if per_agent_actor:
            group = _collect_per_agent_group(log_dir, step_k=int(step_k), n_agents=n_agents)
            if group is not None:
                return group
        else:
            candidate = os.path.join(log_dir, f"MAPPO_actor_step_{int(step_k)}k.pth")
            if os.path.isfile(candidate):
                return candidate

    # 否则查找最新的检查点
    resolved = find_latest_checkpoint(log_dir, per_agent_actor=per_agent_actor, n_agents=n_agents)
    if resolved is not None:
        return resolved

    # 回退到单文件检查点
    legacy = find_latest_checkpoint(log_dir, per_agent_actor=False, n_agents=n_agents)
    if legacy is not None:
        print("[Warn] 未找到 per-agent checkpoint，回退到单文件 MAPPO_actor_step_*.pth")
        return legacy
    return None


def load_pretrained_config(pretrained_dir: str):
    """从预训练目录加载配置文件"""
    config_path = os.path.join(pretrained_dir, 'config.json')
    if os.path.exists(config_path):
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            return config.get('args', {})
        except Exception as e:
            print(f"[Warn] 无法加载配置文件 {config_path}: {e}")
    return {}


class Runner_MAPPO_IPP_Continue:
    def __init__(self, args):
        self.args = args
        self.env_name = args.env_name
        self.number = args.number
        self.seed = int(args.seed)

        # 设置随机种子
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        # 设备设置
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        self.args.device = str(self.device)
        print("=========================================================")
        print(f"[Info] Using device: {self.device}")
        print("=========================================================")

        # 预训练参数
        self.pretrained_dir = getattr(args, 'pretrained_dir', None)
        self.step_k = getattr(args, 'step_k', None)
        self.continue_from_step = getattr(args, 'continue_from_step', 0)

        # 加载预训练配置
        if self.pretrained_dir and os.path.exists(self.pretrained_dir):
            pretrained_config = load_pretrained_config(self.pretrained_dir)
            # 选择性覆盖当前配置
            for key, value in pretrained_config.items():
                if not hasattr(args, key) or getattr(args, key) is None:
                    setattr(args, key, value)
            print(f"[Info] 从预训练目录加载配置: {self.pretrained_dir}")

        # 初始化环境
        self.env = MultiRobotFieldEnv(args)
        self.args.N = self.env.n
        self.args.obs_dim_n = [self.env.observation_space[i].shape[0] for i in range(self.args.N)]
        self.args.action_dim_n = [self.env.action_space[i].n for i in range(self.args.N)]
        self.args.obs_dim = self.args.obs_dim_n[0]
        self.args.action_dim = self.args.action_dim_n[0]
        self.args.state_dim = int(np.sum(self.args.obs_dim_n))

        print(f"[Env] obs_dim_n={self.args.obs_dim_n}, action_dim_n={self.args.action_dim_n}")
        print(f"[Env] Prior GP variance sum: {self.env.prior_var:.3f}")

        # 初始化智能体和缓冲区
        self.agent_n = MAPPO_MPE(args)
        self.replay_buffer = ReplayBuffer(args)

        # 加载预训练模型
        self.load_pretrained_model()

        # 评估奖励和总步数
        self.evaluate_rewards = []
        self.total_steps = self.continue_from_step

        # 奖励标准化
        if self.args.use_reward_norm:
            self.reward_norm = Normalization(shape=self.args.N)
        elif self.args.use_reward_scaling:
            self.reward_scaling = RewardScaling(shape=self.args.N, gamma=self.args.gamma)

        # 日志设置
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_dir = f'./data_train_MPE/{self.env_name}/MAPPO/number_{self.number}_seed_{self.seed}_continue_{timestamp}'
        os.makedirs(self.log_dir, exist_ok=True)

        # TensorBoard
        self.writer = SummaryWriter(log_dir=self.log_dir) if SummaryWriter is not None else None

        # CSV日志文件
        self.log_file = os.path.join(self.log_dir, 'metrics.csv')
        with open(self.log_file, 'w', newline='') as f:
            csv.writer(f).writerow(['total_steps', 'reward_mean', 'reward_std', 'reward_min', 'reward_max'])

        self.reward_components_log_file = os.path.join(self.log_dir, 'reward_components.csv')
        with open(self.reward_components_log_file, 'w', newline='') as f:
            csv.writer(f).writerow(['total_steps', 'conc_reward_mean', 'gp_reward_mean', 'boundary_penalty_mean', 'repeat_penalty_mean', 'coordination_reward_mean'])

        # 保存配置
        self.save_config()

    def load_pretrained_model(self):
        """加载预训练模型"""
        if not self.pretrained_dir:
            print("[Warn] 未指定预训练目录，从零开始训练")
            return

        per_agent_actor = bool(getattr(self.args, 'per_agent_actor', False))

        # 解析检查点
        ckpt = resolve_checkpoint(
            log_dir=self.pretrained_dir,
            per_agent_actor=per_agent_actor,
            n_agents=None,
            step_k=self.step_k,
        )

        if ckpt is None:
            print(f"[Warn] 未找到预训练模型，从零开始训练。目录: {self.pretrained_dir}")
            return

        # 加载模型
        if isinstance(ckpt, list):
            # 多智能体模式
            for i, path in enumerate(ckpt):
                if i < self.args.N:
                    load_model(self.agent_n.actor[i], path, self.device)
            print(f"[Info] 成功加载 {len(ckpt)} 个智能体的预训练模型")
        else:
            # 单智能体模式
            load_model(self.agent_n.actor, ckpt, self.device)
            print("[Info] 成功加载单智能体预训练模型")

        # 尝试加载critic模型（如果存在）
        self.load_critic_model()

    def load_critic_model(self):
        """尝试加载critic模型"""
        if not self.pretrained_dir or not self.step_k:
            return

        critic_path = os.path.join(self.pretrained_dir, f"MAPPO_critic_step_{int(self.step_k)}k.pth")
        if os.path.exists(critic_path):
            try:
                load_model(self.agent_n.critic, critic_path, self.device)
                print(f"[Info] 成功加载critic模型: MAPPO_critic_step_{int(self.step_k)}k.pth")
            except Exception as e:
                print(f"[Warn] 加载critic模型失败: {e}")

    def save_config(self):
        """保存当前配置"""
        try:
            config = {
                'env_name': self.env_name,
                'number': int(self.number),
                'seed': int(self.seed),
                'device': self.args.device,
                'pretrained_dir': self.pretrained_dir,
                'step_k': self.step_k,
                'continue_from_step': self.continue_from_step,
                'timestamp': datetime.now().isoformat(),
                'args': {k: (float(v) if isinstance(v, np.floating) else int(v) if isinstance(v, (np.integer,)) else v)
                         for k, v in vars(self.args).items()}
            }
            with open(os.path.join(self.log_dir, 'config.json'), 'w', encoding='utf-8') as cf:
                json.dump(config, cf, cls=NumpyEncoder, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[Warn] 保存配置失败: {e}")

    def run(self):
        """运行训练循环"""
        evaluate_num = self.total_steps // self.args.evaluate_freq

        print("=========================================================")
        print(f"[Info] 开始继续训练")
        print(f"[Info] 起始步数: {self.total_steps}")
        print(f"[Info] 目标步数: {self.args.max_train_steps}")
        print(f"[Info] 日志目录: {self.log_dir}")
        print("=========================================================")

        while self.total_steps < self.args.max_train_steps:
            if self.total_steps // self.args.evaluate_freq > evaluate_num:
                self.evaluate_policy()
                evaluate_num += 1

            _, ep_steps, _, _, _ = self.run_episode(evaluate=False)
            self.total_steps += ep_steps

            if self.replay_buffer.episode_num == self.args.batch_size:
                train_stats = self.agent_n.train(self.replay_buffer, self.total_steps)
                if self.writer is not None and isinstance(train_stats, dict):
                    # 记录训练统计信息
                    if 'adv_cf_mean' in train_stats:
                        self.writer.add_scalar('COMA/adv_cf_mean', train_stats['adv_cf_mean'], self.total_steps)
                    if 'adv_cf_std' in train_stats:
                        self.writer.add_scalar('COMA/adv_cf_std', train_stats['adv_cf_std'], self.total_steps)
                    if 'actor_loss' in train_stats:
                        self.writer.add_scalar('Loss/actor_loss', train_stats['actor_loss'], self.total_steps)
                    if 'critic_loss' in train_stats:
                        self.writer.add_scalar('Loss/critic_loss', train_stats['critic_loss'], self.total_steps)
                    if 'q_loss' in train_stats:
                        self.writer.add_scalar('Loss/q_loss', train_stats['q_loss'], self.total_steps)

                self.replay_buffer.reset_buffer()

        # 最终评估
        self.evaluate_policy()
        print("=========================================================")
        print("[Info] 继续训练完成")
        print("=========================================================")

    def evaluate_policy(self):
        """评估策略性能"""
        rewards = [self.run_episode(evaluate=True)[0] for _ in range(self.args.evaluate_times)]
        traces = [self.run_episode(evaluate=True)[2] for _ in range(self.args.evaluate_times)]
        rmses = [self.run_episode(evaluate=True)[3] for _ in range(self.args.evaluate_times)]
        reward_components = [self.run_episode(evaluate=True)[4] for _ in range(self.args.evaluate_times)]

        if len(rewards) == 0:
            return

        stats = (float(np.mean(rewards)), float(np.std(rewards)), float(np.min(rewards)), float(np.max(rewards)))
        traces_mean = float(np.mean(traces)) if traces[0] is not None else 0.0
        rmses_mean = float(np.mean(rmses)) if rmses[0] is not None else 0.0

        # 记录到CSV
        with open(self.log_file, 'a', newline='') as f:
            csv.writer(f).writerow([self.total_steps, *stats])

        self.evaluate_rewards.append(stats[0])
        print(f"[Eval] steps={self.total_steps} mean={stats[0]:.3f} std={stats[1]:.3f} min={stats[2]:.3f} max={stats[3]:.3f} posterior_trace_mean={traces_mean:.3f} rmse_mean={rmses_mean:.3f}")

        # 记录到TensorBoard
        if self.writer is not None:
            self.writer.add_scalar('Eval/reward_mean', stats[0], self.total_steps)
            self.writer.add_scalar('Eval/posterior_trace_mean', traces_mean, self.total_steps)
            self.writer.add_scalar('Eval/rmse_mean', rmses_mean, self.total_steps)

        # 记录奖励组件
        if reward_components:
            conc_reward_mean = float(np.mean([comp['conc_reward'] for comp in reward_components]))
            gp_reward_mean = float(np.mean([comp['gp_reward'] for comp in reward_components]))
            boundary_penalty_mean = float(np.mean([comp['boundary_penalty'] for comp in reward_components]))
            repeat_penalty_mean = float(np.mean([comp['repeat_penalty'] for comp in reward_components]))
            coordination_reward_mean = float(np.mean([comp['coordination_reward'] for comp in reward_components]))

            with open(self.reward_components_log_file, 'a', newline='') as f:
                csv.writer(f).writerow([self.total_steps, conc_reward_mean, gp_reward_mean, boundary_penalty_mean, repeat_penalty_mean, coordination_reward_mean])

        # 定期保存模型
        if self.total_steps % self.args.save_model_freq == 0:
            self.agent_n.save_model(self.total_steps, save_dir=self.log_dir)

    def run_episode(self, evaluate=False):
        """运行单个episode"""
        ep_reward = 0.0
        ep_reward_components = {
            'conc_reward': 0.0,
            'gp_reward': 0.0,
            'boundary_penalty': 0.0,
            'repeat_penalty': 0.0,
            'coordination_reward': 0.0
        }

        obs_n = self.env.reset(evaluate=evaluate)
        if self.args.use_reward_scaling:
            self.reward_scaling.reset()
        if self.args.use_rnn:
            self.agent_n.reset_rnn_hidden()

        for step in range(self.args.max_steps):
            a_n, a_logprob_n = self.agent_n.choose_action(obs_n, evaluate=evaluate)
            s = np.array(obs_n).flatten()
            v_n = self.agent_n.get_value(s)
            obs_next_n, r_n, done_n, info = self.env.step(a_n)
            ep_reward += float(sum(r_n))

            # 累积奖励组件（仅在评估时）
            if evaluate:
                ep_reward_components['conc_reward'] += float(sum(info.get('conc_rewards', [0.0]*self.args.N)))
                ep_reward_components['gp_reward'] += float(sum(info.get('gp_rewards', [0.0]*self.args.N)))
                ep_reward_components['boundary_penalty'] += float(sum(info.get('boundary_penalties', [0.0]*self.args.N)))
                ep_reward_components['repeat_penalty'] += float(sum(info.get('repeat_penalties', [0.0]*self.args.N)))
                ep_reward_components['coordination_reward'] += float(sum(info.get('coordination_rewards', [0.0]*self.args.N)))

            if not evaluate:
                if self.args.use_reward_norm:
                    r_n = self.reward_norm(r_n)
                elif self.args.use_reward_scaling:
                    r_n = self.reward_scaling(r_n)
                self.replay_buffer.store_transition(step, obs_n, s, v_n, a_n, a_logprob_n, r_n, done_n)

            obs_n = obs_next_n
            if all(done_n):
                break

        if not evaluate:
            s_last = np.array(obs_n).flatten()
            v_last = self.agent_n.get_value(s_last)
            self.replay_buffer.store_last_value(step + 1, v_last)
            ep_trace = None
            ep_rmse = None

        # 评估模式下计算额外指标
        if evaluate:
            ep_trace = None
            ep_rmse = None
            try:
                post_mean, post_var, _ = self.env.gp_regressor.predict_on_eval_grid()
                ep_trace = np.sum(post_var)
                ep_rmse = self.env.gp_regressor.compute_rmse(self.env.field, post_mean)
            except:
                ep_trace = getattr(self.env, 'map_vars', np.array([0.0])).sum()
                ep_rmse = getattr(self.env, 'rmse', 0.0)

        return ep_reward, step + 1, ep_trace, ep_rmse, ep_reward_components


def main():
    args = get_args()

    # 继续训练的专用参数
    import argparse
    parser = argparse.ArgumentParser(description="继续训练MAPPO模型", parents=[argparse.ArgumentParser(add_help=False)])
    parser.add_argument('--pretrained_dir', type=str, default='./data_train_MPE/field_env/MAPPO/number_0_seed_0',help='预训练模型目录路径')
    parser.add_argument('--step_k', type=int,default=None, help='指定加载的模型步数(k)')
    parser.add_argument('--continue_from_step', type=int, default=0, help='从哪一步开始继续训练')
    parser.add_argument('--env_name', type=str, default='field_env', help='环境名称')
    parser.add_argument('--number', type=int, default=0, help='实验编号')
    parser.add_argument('--seed', type=int, default=0, help='随机种子')

    # 解析继续训练参数
    continue_args, unknown = parser.parse_known_args()

    # 合并参数
    for key, value in vars(continue_args).items():
        if value is not None:
            setattr(args, key, value)

    # 设置默认值
    args.env_name = getattr(args, 'env_name', 'field_env')
    if not hasattr(args, 'max_steps'):
        args.max_steps = getattr(args, 'max_steps', 20)

    # 验证必要参数
    if not hasattr(args, 'pretrained_dir') or args.pretrained_dir is None:
        print("[Error] 请使用 --pretrained_dir 指定预训练模型目录")
        return

    if not os.path.exists(args.pretrained_dir):
        print(f"[Error] 预训练目录不存在: {args.pretrained_dir}")
        return

    print("=========================================================")
    print("继续训练MAPPO模型")
    print(f"预训练目录: {args.pretrained_dir}")
    print(f"指定步数: {getattr(args, 'step_k', '最新')}")
    print(f"起始步数: {getattr(args, 'continue_from_step', 0)}")
    print("=========================================================")

    runner = Runner_MAPPO_IPP_Continue(args)
    runner.run()


if __name__ == '__main__':
    main()
