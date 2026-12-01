"""
train_runner_ablation_v2.py
No-local reward 消融实验版 TrainRunner。

v2 固定从训练奖励中移除 local GP reward，再消融 global / innovation /
repeat penalty。旧的 train_runner_ablation.py 不受影响。
"""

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
from numpyencoder import NumpyEncoder
from maipp.utils.paths import OUTPUTS_DIR


# ── v2 消融模式说明 ────────────────────────────────────────────────────────────
# 所有模式都固定去掉 local GP reward。
# 'base'          : global + innovation + repeat + boundary
# 'wo_global'     : innovation + repeat + boundary
# 'wo_innovation' : global + repeat + boundary
# 'wo_repeat'     : global + innovation + boundary
# 'minimal'       : global + boundary
# ───────────────────────────────────────────────────────────────────────────────

ABLATION_V2_LABELS = {
    'base':          'No Local',
    'wo_global':     'No Local + w/o Global',
    'wo_innovation': 'No Local + w/o Innovation',
    'wo_repeat':     'No Local + w/o Repeat',
    'minimal':       'No Local + Global Only',
}


REWARD_ABLATION_NAMES = {
    'base': 'full',
    'wo_global': 'wo_global_reward',
    'wo_innovation': 'wo_innovation_reward',
    'wo_repeat': 'wo_repeat_reward',
    'minimal': 'wo_innovation_and_repeat_reward',
}

OBS_ABLATION_NAMES = {
    'wo_coarse_position': 'wo_coarse_position_obs',
    'wo_coarse_position_global': 'wo_coarse_position_and_global_summary_obs',
}


def ablation_output_path(run_root, reward_mode, obs_mode):
    reward_name = REWARD_ABLATION_NAMES[reward_mode]
    if obs_mode == 'full':
        return run_root / 'reward_ablation' / f'ablation_v2_{reward_name}'

    obs_name = OBS_ABLATION_NAMES[obs_mode]
    run_name = obs_name if reward_mode == 'base' else f'{reward_name}_{obs_name}'
    return run_root / 'obs_ablation' / f'ablation_v2_{run_name}'


class TrainRunnerAblationV2:
    def __init__(self, args):
        self.args = args
        self.env_name = args.env_name
        self.number = args.number
        self.seed = int(args.seed)

        # ── v2 消融模式 ───────────────────────────────────────────────────────
        self.ablation_v2_mode = getattr(args, 'ablation_v2_mode', 'base')
        self.obs_ablation_mode = getattr(args, 'obs_ablation_mode', 'full')
        assert self.ablation_v2_mode in ABLATION_V2_LABELS, (
            f"ablation_v2_mode must be one of {list(ABLATION_V2_LABELS)}, "
            f"got '{self.ablation_v2_mode}'"
        )
        print(
            f"[AblationV2] mode = {self.ablation_v2_mode}  "
            f"({ABLATION_V2_LABELS[self.ablation_v2_mode]})"
        )
        print(f"[AblationV2] observation mode = {self.obs_ablation_mode}")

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

        # ── 日志目录（v2 模式写到独立子目录）──────────────────────────────────
        run_root = (
            OUTPUTS_DIR / "train" / self.env_name / "MAPPO"
            / f"number_{self.number}_seed_{self.seed}"
        )
        self.log_dir = ablation_output_path(
            run_root, self.ablation_v2_mode, self.obs_ablation_mode
        )
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # TensorBoard
        self.writer = SummaryWriter(log_dir=self.log_dir) if SummaryWriter is not None else None

        # metrics.csv
        self.log_file = os.path.join(self.log_dir, 'metrics.csv')
        with open(self.log_file, 'w', newline='') as f:
            csv.writer(f).writerow([
                'total_steps', 'eval_map_id',
                'reward_mean', 'reward_std', 'reward_min', 'reward_max',
                'trace_mean', 'rmse_mean', 'mi_mean',
            ])

        # reward_components.csv
        self.reward_components_log_file = os.path.join(self.log_dir, 'reward_components.csv')
        with open(self.reward_components_log_file, 'w', newline='') as f:
            csv.writer(f).writerow([
                'total_steps',
                'gp_reward_team_mean',
                'gp_reward_local_mean',
                'innovation_reward_mean',
                'boundary_penalty_mean',
                'repeat_penalty_mean',
            ])

        # config.json
        try:
            config = {
                'env_name': self.env_name,
                'number': int(self.number),
                'seed': int(self.seed),
                'runner': 'ablation_v2',
                'ablation_v2_mode': self.ablation_v2_mode,
                'obs_ablation_mode': self.obs_ablation_mode,
                'obs_dim': int(self.args.obs_dim),
                'device': self.args.device,
                'args': {
                    k: (float(v) if isinstance(v, np.floating)
                        else int(v) if isinstance(v, np.integer)
                        else v)
                    for k, v in vars(self.args).items()
                },
            }
            with open(os.path.join(self.log_dir, 'config.json'), 'w', encoding='utf-8') as cf:
                json.dump(config, cf, cls=NumpyEncoder, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[Warn] failed to write config.json: {e}")

    # ── v2 消融：对 reward 数组做遮蔽 ──────────────────────────────────────────
    def _apply_ablation(self, r_n: np.ndarray, info: dict) -> np.ndarray:
        """
        根据 v2 模式，把对应分量的加权贡献从 r_n 中减掉。

        env.step 返回的 r_n 是各 agent 的合并奖励；
        info 里有各分量的 per-agent list，这里不改 reward_builder.py，
        只在训练时遮蔽指定分量。
        """
        N = self.args.N
        r_n = np.array(r_n, dtype=float)

        local = np.array(info.get('gp_local_rewards', [0.0] * N), dtype=float)
        r_n -= local * float(getattr(self.args, 'local_reward_coef', 1.0))

        if self.ablation_v2_mode in ('wo_global',):
            global_ = np.array(info.get('gp_rewards', [0.0] * N), dtype=float)
            r_n -= global_ * float(getattr(self.args, 'gp_reward_coef', 1.0))

        if self.ablation_v2_mode in ('wo_innovation', 'minimal'):
            innovation = np.array(info.get('innovation_rewards', [0.0] * N), dtype=float)
            r_n -= innovation * float(getattr(self.args, 'innovation_coef', 1.0))

        if self.ablation_v2_mode in ('wo_repeat', 'minimal'):
            repeat = np.array(info.get('repeat_penalties', [0.0] * N), dtype=float)
            r_n -= repeat * float(getattr(self.args, 'repeat_penalty_coef', 1.0))

        return r_n

    # ───────────────────────────────────────────────────────────────────────────

    def run(self):
        evaluate_num = -1
        while self.total_steps < self.args.max_train_steps:
            if self.total_steps // self.args.evaluate_freq > evaluate_num:
                self.evaluate_policy()
                evaluate_num += 1
            _, ep_steps, _, _, _, _ = self.run_episode(evaluate=False)
            self.total_steps += ep_steps
            if self.replay_buffer.episode_num == self.args.batch_size:
                train_stats = self.agent_n.train(self.replay_buffer, self.total_steps)
                if self.writer is not None and isinstance(train_stats, dict):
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
        self.evaluate_policy()

    def evaluate_policy(self):
        eval_results = [self.run_episode(evaluate=True) for _ in range(self.args.evaluate_times)]
        rewards = [r[0] for r in eval_results]
        traces = [r[2] for r in eval_results]
        rmses = [r[3] for r in eval_results]
        mis = [r[4] for r in eval_results]
        reward_components = [r[5] for r in eval_results]

        if not rewards:
            return

        stats = (
            float(np.mean(rewards)), float(np.std(rewards)),
            float(np.min(rewards)), float(np.max(rewards)),
        )
        traces_mean = float(np.mean(traces))
        rmses_mean = float(np.mean(rmses))
        mis_mean = float(np.mean(mis))

        eval_map_id = getattr(self.env, 'current_map_index', self.env.current_map_id)

        with open(self.log_file, 'a', newline='') as f:
            csv.writer(f).writerow([
                self.total_steps, eval_map_id,
                *stats, traces_mean, rmses_mean, mis_mean,
            ])

        self.evaluate_rewards.append(stats[0])
        print(
            f"[Eval][AblationV2:{self.ablation_v2_mode}] steps={self.total_steps} "
            f"mean={stats[0]:.3f} std={stats[1]:.3f} "
            f"trace={traces_mean:.3f} rmse={rmses_mean:.3f} MI={mis_mean:.3f}"
        )

        if self.writer is not None:
            self.writer.add_scalar('Eval/reward_mean', stats[0], self.total_steps)
            self.writer.add_scalar('Eval/posterior_trace_mean', traces_mean, self.total_steps)
            self.writer.add_scalar('Eval/rmse_mean', rmses_mean, self.total_steps)
            self.writer.add_scalar('Eval/metric_MI_mean', mis_mean, self.total_steps)

        gp_team  = float(np.mean([c['gp_reward_team']    for c in reward_components]))
        gp_local = float(np.mean([c['gp_reward_local']   for c in reward_components]))
        innov    = float(np.mean([c['innovation_reward']  for c in reward_components]))
        bpen     = float(np.mean([c['boundary_penalty']   for c in reward_components]))
        rpen     = float(np.mean([c['repeat_penalty']     for c in reward_components]))
        with open(self.reward_components_log_file, 'a', newline='') as f:
            csv.writer(f).writerow([
                self.total_steps, gp_team, gp_local, innov, bpen, rpen,
            ])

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

        if evaluate:
            print(
                f"[Eval] Map index: {self.env.current_map_id} "
                f"Prior GP variance sum: {self.env.prior_var:.3f}"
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

            # ── 消融：训练时把对应分量从 r_n 里减掉 ──────────────────────────
            # 评估时 ep_reward 仍然用原始 r_n，体现真实表现；
            # 只有存进 replay buffer 的才是消融后的奖励信号。
            ep_reward += float(sum(r_n))

            if evaluate:
                ep_reward_components['gp_reward_team']    += float(sum(info.get('gp_rewards',         [0.0] * self.args.N)))
                ep_reward_components['gp_reward_local']   += float(sum(info.get('gp_local_rewards',   [0.0] * self.args.N)))
                ep_reward_components['innovation_reward'] += float(sum(info.get('innovation_rewards',  [0.0] * self.args.N)))
                ep_reward_components['boundary_penalty']  += float(sum(info.get('boundary_penalties', [0.0] * self.args.N)))
                ep_reward_components['repeat_penalty']    += float(sum(info.get('repeat_penalties',   [0.0] * self.args.N)))

            if not evaluate:
                # 先消融，再归一化/缩放，最后存 buffer
                r_n = self._apply_ablation(np.array(r_n, dtype=float), info)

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
            ep_trace = ep_rmse = ep_mi = None

        if evaluate:
            ep_trace = float(self.env.metric_trace)
            ep_rmse  = float(self.env.rmse)
            ep_mi    = float(self.env.metric_MI)

        return ep_reward, step + 1, ep_trace, ep_rmse, ep_mi, ep_reward_components
