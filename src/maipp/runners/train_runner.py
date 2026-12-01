from maipp.envs.field_env import MultiRobotFieldEnv
from maipp.algorithms.mappo.mappo_network import MAPPO_MPE
from maipp.algorithms.mappo.replay_buffer import ReplayBuffer
from maipp.algorithms.common.normalization import Normalization, RewardScaling
import torch
import numpy as np
from torch.utils.tensorboard import SummaryWriter  # type: ignore
import os
import csv
import json
from datetime import datetime
from numpyencoder import NumpyEncoder
from maipp.utils.paths import OUTPUTS_DIR

class TrainRunner:
    def __init__(self, args):
        self.args = args
        self.env_name = args.env_name
        self.number = args.number
        self.seed = int(args.seed)
        # Seeding
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        # Device
        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        self.args.device = str(self.device)
        print("=========================================================")
        print(f"[Info] Using device: {self.device}")
        print("=========================================================")
        # Training Mode
        self.args.dataset_mode = 'train'
        # Env
        self.env = MultiRobotFieldEnv(self.args)
        self.args.N = self.env.n
        self.args.obs_dim_n = [self.env.observation_space[i].shape[0] for i in range(self.args.N)]
        self.args.action_dim_n = [self.env.action_space[i].n for i in range(self.args.N)]
        self.args.obs_dim = self.args.obs_dim_n[0]
        self.args.action_dim = self.args.action_dim_n[0]
        self.args.state_dim = int(np.sum(self.args.obs_dim_n))
        print(f"[Env] obs_dim_n={self.args.obs_dim_n}, action_dim_n={self.args.action_dim_n}")

        # Agent & buffer
        self.agent_n = MAPPO_MPE(self.args)
        self.replay_buffer = ReplayBuffer(self.args)
        self.evaluate_rewards = []
        self.total_steps = 0
        if self.args.use_reward_norm:
            self.reward_norm = Normalization(shape=self.args.N)
        elif self.args.use_reward_scaling:
            self.reward_scaling = RewardScaling(shape=self.args.N, gamma=self.args.gamma)
        # Logging
        self.log_dir = OUTPUTS_DIR / "train" / self.env_name / "MAPPO" / f"number_{self.number}_seed_{self.seed}"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        # Initialize TensorBoard writer
        self.writer = SummaryWriter(log_dir=self.log_dir) if SummaryWriter is not None else None
        # Initialize CSV log file
        self.log_file = os.path.join(self.log_dir, 'metrics.csv')
        with open(self.log_file, 'w', newline='') as f:
            csv.writer(f).writerow(['total_steps', 'eval_map_id', 'reward_mean', 'reward_std', 'reward_min', 'reward_max',
 'trace_mean', 'rmse_mean', 'mi_mean'])
        # logging each reward component to new file if needed
        self.reward_components_log_file = os.path.join(self.log_dir, 'reward_components.csv')
        with open(self.reward_components_log_file, 'w', newline='') as f:
            csv.writer(f).writerow([
                'total_steps',
                'gp_reward_team_mean',
                'gp_reward_local_mean',
                'innovation_reward_mean',
                'boundary_penalty_mean',
                'repeat_penalty_mean'
            ])
        # Save config
        try:
            config = {
                'env_name': self.env_name,
                'number': int(self.number),
                'seed': int(self.seed),
                'device': self.args.device,
                'args': {k: (float(v) if isinstance(v, np.floating) else int(v) if isinstance(v, (np.integer,)) else v)
                         for k, v in vars(self.args).items()}
            }
            with open(os.path.join(self.log_dir, 'config.json'), 'w', encoding='utf-8') as cf:
                json.dump(config, cf, cls=NumpyEncoder, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[Warn] failed to write config.json: {e}")

    def run(self):
        evaluate_num = -1
        while self.total_steps < self.args.max_train_steps:
            if self.total_steps // self.args.evaluate_freq > evaluate_num:
                self.evaluate_policy(); evaluate_num += 1
            _, ep_steps, _, _, _, _ = self.run_episode(evaluate=False)
            self.total_steps += ep_steps
            if self.replay_buffer.episode_num == self.args.batch_size:
                train_stats = self.agent_n.train(self.replay_buffer, self.total_steps)
                if self.writer is not None and isinstance(train_stats, dict):
                    # COMA statistics (if enabled)
                    if 'adv_cf_mean' in train_stats:
                        self.writer.add_scalar('COMA/adv_cf_mean', train_stats['adv_cf_mean'], self.total_steps)
                    if 'adv_cf_std' in train_stats:
                        self.writer.add_scalar('COMA/adv_cf_std', train_stats['adv_cf_std'], self.total_steps)
                    # Batch-level losses
                    if 'actor_loss' in train_stats:
                        self.writer.add_scalar('Loss/actor_loss', train_stats['actor_loss'], self.total_steps)
                    if 'critic_loss' in train_stats:
                        self.writer.add_scalar('Loss/critic_loss', train_stats['critic_loss'], self.total_steps)
                    if 'q_loss' in train_stats:
                        self.writer.add_scalar('Loss/q_loss', train_stats['q_loss'], self.total_steps)
                self.replay_buffer.reset_buffer()
        self.evaluate_policy()

    def evaluate_policy(self):

        eval_results = [self.run_episode(evaluate=True) for _ in range(self.args.evaluate_times)]
        rewards = [result[0] for result in eval_results]
        traces = [result[2] for result in eval_results]
        rmses = [result[3] for result in eval_results]
        mis = [result[4] for result in eval_results]
        reward_components = [result[5] for result in eval_results]

        if len(rewards) == 0:
            return
        stats = (float(np.mean(rewards)), float(np.std(rewards)), float(np.min(rewards)), float(np.max(rewards)))
        traces_mean = float(np.mean(traces))
        rmses_mean = float(np.mean(rmses))
        mis_mean = float(np.mean(mis))
        # with open(self.log_file, 'a', newline='') as f:
        #     csv.writer(f).writerow([self.total_steps, *stats])
        #
        eval_map_id = getattr(self.env, 'current_map_index', self.env.current_map_id)

        with open(self.log_file, 'a', newline='') as f:
            csv.writer(f).writerow([
                self.total_steps,
                eval_map_id,
                *stats,
                traces_mean,
                rmses_mean,
                mis_mean,
            ])
        self.evaluate_rewards.append(stats[0])
        print(
            f"[Eval] steps={self.total_steps} "
            f"mean={stats[0]:.3f} std={stats[1]:.3f} min={stats[2]:.3f} max={stats[3]:.3f} "
            f"metric_trace_mean={traces_mean:.3f} rmse_mean={rmses_mean:.3f} metric_MI_mean={mis_mean:.3f}"
        )

        # Log to TensorBoard
        if self.writer is not None:
            self.writer.add_scalar('Eval/reward_mean', stats[0], self.total_steps)
            self.writer.add_scalar('Eval/posterior_trace_mean', traces_mean, self.total_steps)
            self.writer.add_scalar('Eval/rmse_mean', rmses_mean, self.total_steps)
            self.writer.add_scalar('Eval/metric_MI_mean', mis_mean, self.total_steps)

        # log each reward component
        gp_reward_team_mean = float(np.mean([comp['gp_reward_team'] for comp in reward_components]))
        gp_reward_local_mean = float(np.mean([comp['gp_reward_local'] for comp in reward_components]))
        innovation_reward_mean = float(np.mean([comp['innovation_reward'] for comp in reward_components]))
        boundary_penalty_mean = float(np.mean([comp['boundary_penalty'] for comp in reward_components]))
        repeat_penalty_mean = float(np.mean([comp['repeat_penalty'] for comp in reward_components]))
        with open(self.reward_components_log_file, 'a', newline='') as f:
            csv.writer(f).writerow([self.total_steps, gp_reward_team_mean, gp_reward_local_mean, innovation_reward_mean, boundary_penalty_mean, repeat_penalty_mean])
        # Save the model (actor) into the same folder as metrics.csv (uncomment if needed)
        # Example:
        # 间隔保存模型
        if self.total_steps % self.args.save_model_freq == 0:
            self.agent_n.save_model(self.total_steps, save_dir=self.log_dir)

    def run_episode(self, evaluate=False):
        ep_reward = 0.0
        ep_reward_components = {
            'gp_reward_team': 0.0,
            'gp_reward_local': 0.0,
            'innovation_reward': 0.0,
            'boundary_penalty': 0.0,
            'repeat_penalty': 0.0,
        }
        obs_n = self.env.reset(evaluate=evaluate)
        # print(f"[Env] Prior GP variance sum: {self.env.prior_var:.3f}")
        # 评估时打印地图信息
        if evaluate:
            print(
                f"[Eval] Map index: {self.env.current_map_id} "
                f"Prior GP variance sum: {self.env.prior_var:.3f} "
            )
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
            # accumulate each reward component
            if evaluate:
                ep_reward_components['gp_reward_team'] += float(sum(info.get('gp_rewards', [0.0]*self.args.N)))
                ep_reward_components['gp_reward_local'] += float(sum(info.get('gp_local_rewards', [0.0]*self.args.N)))
                ep_reward_components['innovation_reward'] += float(sum(info.get('innovation_rewards', [0.0]*self.args.N)))
                ep_reward_components['boundary_penalty'] += float(sum(info.get('boundary_penalties', [0.0]*self.args.N)))
                ep_reward_components['repeat_penalty'] += float(sum(info.get('repeat_penalties', [0.0]*self.args.N)))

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
            ep_mi = None
        # 如果是评估模式，返回协方差矩阵的迹作为指标
        if evaluate:
            ep_trace = float(self.env.metric_trace)
            ep_rmse = float(self.env.rmse)
            ep_mi = float(self.env.metric_MI)
        return ep_reward, step + 1, ep_trace, ep_rmse, ep_mi, ep_reward_components
