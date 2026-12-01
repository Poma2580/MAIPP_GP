from pathlib import Path
import re
import csv
import json
from typing import Optional, List, Dict, Set, Union

import torch
import numpy as np

from maipp.envs.field_env import MultiRobotFieldEnv
from maipp.algorithms.mappo.mappo_network import MAPPO_MPE
from maipp.utils.paths import OUTPUTS_DIR
from numpyencoder import NumpyEncoder


def _collect_per_agent_group(log_dir: Path, step_k: int, n_agents: Optional[int]) -> Optional[List[Path]]:
    pattern = re.compile(rf"MAPPO_actor_agent_(\d+)_step_{int(step_k)}k\.pth$")
    agent_ids: Set[int] = set()

    for p in log_dir.iterdir():
        m = pattern.match(p.name)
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

    return [
        log_dir / f"MAPPO_actor_agent_{i}_step_{int(step_k)}k.pth"
        for i in range(int(n_agents))
    ]

def find_latest_checkpoint(
    log_dir: Path,
    per_agent_actor: bool,
    n_agents: Optional[int],
) -> Union[Path, List[Path], None]:
    if not log_dir.is_dir():
        return None

    if not per_agent_actor:
        pattern = re.compile(r"MAPPO_actor_step_(\d+)k\.pth$")
        latest_step = -1
        latest_path = None
        for p in log_dir.iterdir():
            m = pattern.match(p.name)
            if m:
                step_k = int(m.group(1))
                if step_k > latest_step:
                    latest_step = step_k
                    latest_path = p
        return latest_path

    pattern = re.compile(r"MAPPO_actor_agent_(\d+)_step_(\d+)k\.pth$")
    have: Dict[int, Set[int]] = {}

    for p in log_dir.iterdir():
        m = pattern.match(p.name)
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



def resolve_checkpoint(
    log_dir: Path,
    per_agent_actor: bool,
    n_agents: Optional[int],
    model_path: Optional[str],
    step_k: Optional[int],
) -> Union[Path, List[Path], None]:
    if model_path:
        p = Path(model_path)
        if p.is_dir():
            return find_latest_checkpoint(p, per_agent_actor=per_agent_actor, n_agents=n_agents)

        if not per_agent_actor:
            return p

        m = re.match(r".*MAPPO_actor_agent_(\d+)_step_(\d+)k\.pth$", p.name)
        if m:
            step = int(m.group(2))
            group = _collect_per_agent_group(p.parent, step_k=step, n_agents=n_agents)
            if group is not None:
                return group

        raise ValueError(
            "per_agent_actor=True 时，--model_path 应传目录，或传 agent_0 对应的某个 actor 文件"
        )

    if step_k is not None:
        if per_agent_actor:
            group = _collect_per_agent_group(log_dir, step_k=int(step_k), n_agents=n_agents)
            if group is not None:
                return group
        else:
            candidate = log_dir / f"MAPPO_actor_step_{int(step_k)}k.pth"
            if candidate.is_file():
                return candidate

    resolved = find_latest_checkpoint(log_dir, per_agent_actor=per_agent_actor, n_agents=n_agents)
    if resolved is not None:
        return resolved

    legacy = find_latest_checkpoint(log_dir, per_agent_actor=False, n_agents=n_agents)
    if legacy is not None:
        print("[Warn] 未找到 per-agent checkpoint，回退到单文件 MAPPO_actor_step_*.pth")
        return legacy

    return None

def load_model(actor, path: Path, device: torch.device):
    if path is None or (not path.is_file()):
        raise FileNotFoundError(f"模型文件未找到：{path}")
    try:
        state_dict = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(path, map_location=device)
    actor.load_state_dict(state_dict)
    print(f"[Load] 成功加载模型：{path.name}")

def parse_actor_assign(spec: Optional[str]) -> Dict[int, int]:
    if spec is None:
        return {}

    spec = spec.strip()
    if not spec:
        return {}

    mapping: Dict[int, int] = {}
    parts = [p.strip() for p in spec.split(",") if p.strip()]

    for part in parts:
        m = re.match(r"^(\d+)\s*:\s*(\d+)$", part)
        if not m:
            raise ValueError(f"无法解析 --actor_assign: '{part}'")
        agent_i = int(m.group(1))
        actor_i = int(m.group(2))
        mapping[agent_i] = actor_i

    return mapping


class TestRunner:
    def __init__(self, args):
        self.args = args
        self.env_name = args.env_name
        self.number = args.number
        self.seed = int(args.seed)
        self.test_episodes = args.test_episodes
        self.per_agent_actor = args.per_agent_actor
        # Testing mode: 强制覆盖成 "test"，同时关闭 eval_random_map，确保测试环境稳定可复现
        self.args.dataset_mode = "test"


        # Seeding
        self.args.seed = self.seed

        self.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        self.args.device = str(self.device)
        print("=========================================================")
        print(f"[Info] Testing on device: {self.device}")
        print("=========================================================")

        self.train_log_dir = (
            OUTPUTS_DIR / "train" / self.env_name / "MAPPO" / f"number_{self.number}_seed_{self.seed}"
        )
        self.test_log_dir = (
            OUTPUTS_DIR / "test" / self.env_name / "MAPPO" / f"number_{self.number}_seed_{self.seed}"
        )
        self.test_log_dir.mkdir(parents=True, exist_ok=True)

        self.ckpt = resolve_checkpoint(
            log_dir=self.train_log_dir,
            per_agent_actor=self.per_agent_actor,
            n_agents=None,
            model_path=getattr(self.args, "model_path", None),
            step_k=getattr(self.args, "step_k", None),
        )
        if self.ckpt is None:
            raise FileNotFoundError(f"未找到 checkpoint。训练目录: {self.train_log_dir}")

        self.saved_actor_n = len(self.ckpt) if isinstance(self.ckpt, list) else 1

        # 第一轮默认：如果指定 test_num_agents，就只覆盖 env 的 num_agents
        if getattr(self.args, "test_num_agents", None) is not None:
            self.args.num_agents = int(self.args.test_num_agents)

        # 第一轮建议：默认不要自动改 obs_neighbor_k，优先保持与训练一致
        # 你当前 loader 默认 obs_neighbor_k=2，训练 config 也是 2，这样最稳

        self.env = MultiRobotFieldEnv(self.args)
        self.args.N = self.env.n
        self.args.obs_dim_n = [self.env.observation_space[i].shape[0] for i in range(self.args.N)]
        self.args.action_dim_n = [self.env.action_space[i].n for i in range(self.args.N)]
        self.args.obs_dim = self.args.obs_dim_n[0]
        self.args.action_dim = self.args.action_dim_n[0]
        self.args.state_dim = int(np.sum(self.args.obs_dim_n))

        print(f"[Env] obs_dim_n={self.args.obs_dim_n}, action_dim_n={self.args.action_dim_n}")

        self.agent = MAPPO_MPE(self.args)
        self._load_actor_weights()

    def _load_actor_weights(self):
        if isinstance(self.ckpt, list):
            for i, p in enumerate(self.ckpt):
                if i >= self.args.N:
                    break
                load_model(self.agent.actor[i], p, self.device)  # type: ignore[index]

            if self.args.N > self.saved_actor_n:
                assign_map = parse_actor_assign(getattr(self.args, "actor_assign", None))
                for agent_i in range(self.saved_actor_n, self.args.N):
                    src = assign_map.get(agent_i, agent_i % self.saved_actor_n)
                    if src < 0 or src >= self.saved_actor_n:
                        raise ValueError(
                            f"--actor_assign 越界: agent {agent_i} -> actor {src}, "
                            f"合法范围应为 [0, {self.saved_actor_n - 1}]"
                        )
                    self.agent.actor[agent_i].load_state_dict(  # type: ignore[index]
                        self.agent.actor[src].state_dict()       # type: ignore[index]
                    )
        else:
            load_model(self.agent.actor, self.ckpt, self.device)

        self.agent.actor.eval()

    def run_episode(self, episode_idx: int, render: bool = False):
        obs_n = self.env.reset(evaluate=True)
        if self.args.use_rnn:
            self.agent.reset_rnn_hidden()

        ep_reward = 0.0
        info = {}

        # =========================================================
        # Step-level metrics records
        # 用于后续画 baseline comparison curve：
        # x-axis: used_time / step
        # y-axis: team GP trace reduction
        # =========================================================
        step_records = []
        # reset 后、尚未执行动作时的初始 trace
        initial_trace = float(self.env.metric_trace)
        initial_mi = float(self.env.metric_MI)

        # 如果 args 里有 max_time，则把 step 映射到真实 used_time；
        # 如果没有 max_time，就默认 used_time = step。
        max_time = float(getattr(self.args, "max_time", self.args.max_steps))
        time_per_step = max_time / max(float(self.args.max_steps), 1.0)

        algorithm_name = "Ours"

        # 先记录 step=0 的初始状态
        step_records.append({
            "algorithm": algorithm_name,
            "episode": episode_idx + 1,
            "split": self.env.current_map_split,
            "num_sources": self.env.current_num_sources,
            "map_id": self.env.current_map_id,
            "step": 0,
            "used_time": 0.0,
            "initial_trace": initial_trace,
            "posterior_trace": initial_trace,
            "trace_reduction": 0.0,
            "trace_reduction_norm": 0.0,
            "cum_reward": 0.0,
            "rmse": float(self.env.rmse),
            "metric_MI": initial_mi,
        })
        # =========================
        # 是否保存当前 episode 的可视化
        # save_test_gif: 是否合成 GIF
        # save_test_frames: 是否保留每一步 PNG 帧
        # 若只保存 GIF，也会临时生成 PNG 帧，GIF 合成后删除。
        # =========================
        save_gif = bool(getattr(self.args, "save_test_gif", False))
        save_frames = bool(getattr(self.args, "save_test_frames", True))
        gif_gap = int(getattr(self.args, "gif_episode_gap", 1))
        save_this_gif = save_gif and gif_gap > 0 and ((episode_idx + 1) % gif_gap == 0)
        save_this_episode_frames = save_frames or save_this_gif

        frame_dir = None
        gif_path = None

        if save_this_episode_frames:
            # 当前 episode 的可视化目录
            map_id = str(getattr(self.env, "current_map_id", "unknown_map"))
            src_num = str(getattr(self.env, "current_num_sources", "unknown_src"))

            frame_dir = (
                self.test_log_dir
                / "visualizations"
                / f"episode_{episode_idx + 1:03d}_map_{map_id}_src_{src_num}"
                / "frames"
            )

            if save_this_gif:
                gif_path = (
                    self.test_log_dir
                    / "visualizations"
                    / f"episode_{episode_idx + 1:03d}_map_{map_id}_src_{src_num}.gif"
                )

            self.env.init_frame_buffer()

            # 保存 reset 后的初始帧 step=0
            self.env.save_episode_frame(
                frame_dir=frame_dir,
                episode_idx=episode_idx + 1,
                step_idx=0,
                dpi=int(getattr(self.args, "frame_dpi", 150)),
                extra_title=f"| map_id={map_id}"
            )

        # =========================
        # 正常测试循环
        # =========================
        for step in range(self.args.max_steps):
            a_n, _ = self.agent.choose_action(obs_n, evaluate=True)
            obs_n, r_n, done_n, info = self.env.step(a_n)
            ep_reward += float(sum(r_n))

            # =====================================================
            # 每一步 env.step() 后，记录当前 team GP trace reduction
            # =====================================================
            current_trace = float(self.env.metric_trace)
            trace_reduction = initial_trace - current_trace
            trace_reduction_norm = trace_reduction / max(initial_trace, 1e-8)

            current_step = step + 1
            used_time = current_step * time_per_step

            step_records.append({
                "algorithm": algorithm_name,
                "episode": episode_idx + 1,
                "split": self.env.current_map_split,
                "num_sources": self.env.current_num_sources,
                "map_id": self.env.current_map_id,
                "step": current_step,
                "used_time": used_time,
                "initial_trace": initial_trace,
                "posterior_trace": current_trace,
                "trace_reduction": trace_reduction,
                "trace_reduction_norm": trace_reduction_norm,
                "cum_reward": ep_reward,
                "rmse": float(self.env.rmse),
                "metric_MI": float(self.env.metric_MI),
            })

            # 每一步 env.step() 后，GP 和轨迹都已经更新，此时保存帧
            if save_this_episode_frames:
                self.env.save_episode_frame(
                    frame_dir=frame_dir,
                    episode_idx=episode_idx + 1,
                    step_idx=step + 1,
                    dpi=int(getattr(self.args, "frame_dpi", 150)),
                    extra_title=f"| actions={list(map(int, a_n))}"
                )

            if all(done_n):
                break

        # =========================
        # episode 结束后合成 GIF
        # =========================
        if save_this_gif:
            self.env.make_episode_gif(
                gif_path=gif_path,
                duration=float(getattr(self.args, "gif_duration", 0.45)),
                delete_frames=not save_frames,
            )

        ep_trace = float(self.env.metric_trace)
        ep_rmse = float(self.env.rmse)
        ep_mi = float(self.env.metric_MI)

        # 这里顺便补充最终 trace reduction，方便终端查看
        ep_trace_reduction = initial_trace - ep_trace
        ep_trace_reduction_norm = ep_trace_reduction / max(initial_trace, 1e-8)
        # metric_MI 是剩余不确定性，初末值之差为信息增益。
        ep_mi_gain_norm = float(np.clip(
            (initial_mi - ep_mi) / max(initial_mi, 1e-8), 0.0, 1.0
        ))

        print(
            f"[Episode {episode_idx+1}] "
            f"split={self.env.current_map_split} "
            f"sources={self.env.current_num_sources} "
            f"map_id={self.env.current_map_id} "
            f"prior_var_sum={self.env.prior_var:.3f} "
            f"reward={ep_reward:.3f} "
            f"posterior_trace={ep_trace:.3f} "
            f"rmse={ep_rmse:.3f} "
            f"metric_MI={ep_mi:.3f} "
            f"final_comm_ratio={info.get('comm_memory_overlap_ratio', 0.0):.3f}"
        )

        if render:
            self.env.render(block=True)
            self.env.render_gp_prediction(block=True)

        # episode-level result：保持你原来的结果格式，同时增加 initial_trace 和 trace_reduction
        episode_result = {
            "episode": episode_idx + 1,
            "split": self.env.current_map_split,
            "num_sources": self.env.current_num_sources,
            "map_id": self.env.current_map_id,
            "reward": ep_reward,
            "initial_trace": initial_trace,
            "posterior_trace": ep_trace,
            "trace_reduction": ep_trace_reduction,
            "trace_reduction_norm": ep_trace_reduction_norm,
            "rmse": ep_rmse,
            "metric_MI": ep_mi,
            "MI_gain_norm": ep_mi_gain_norm,
            "posterior_trace__norm": 1.0 - ep_trace_reduction_norm,
            "gif_path": str(gif_path) if gif_path is not None else "",
        }
        return episode_result, step_records

    def run(self):
        render = bool(getattr(self.args, "render", 1))

        # episode-level results
        results = []

        # step-level results，用于画曲线
        all_step_records = []

        # 所有 episode、所有 agent 的实际轨迹。
        # trajectories 中 waypoint_index=0 是 reset 后的初始位置。
        all_trajectory_records = []

        for epi in range(self.test_episodes):
            episode_result, step_records = self.run_episode(epi, render=render)

            results.append(episode_result)
            all_step_records.extend(step_records)

            # 必须在下一轮 env.reset() 清空 trajectories 之前完成复制。
            for agent_id, trajectory in enumerate(self.env.trajectories, start=1):
                for waypoint_index, (x, y) in enumerate(trajectory):
                    all_trajectory_records.append({
                        "episode": episode_result["episode"],
                        "map_id": episode_result["map_id"],
                        "agent_id": agent_id,
                        "waypoint_index": waypoint_index,
                        "is_start": int(waypoint_index == 0),
                        "x": float(x),
                        "y": float(y),
                    })

        rewards = np.array([r["reward"] for r in results], dtype=np.float32)
        traces = np.array([r["posterior_trace"] for r in results], dtype=np.float32)
        trace_reductions = np.array([r["trace_reduction"] for r in results], dtype=np.float32)
        trace_reduction_norms = np.array([r["trace_reduction_norm"] for r in results], dtype=np.float32)
        rmses = np.array([r["rmse"] for r in results], dtype=np.float32)
        mis = np.array([r["metric_MI"] for r in results], dtype=np.float32)
        posterior_trace_norms = np.array([r["posterior_trace__norm"] for r in results], dtype=np.float64)
        mi_gain_norms = np.array([r["MI_gain_norm"] for r in results], dtype=np.float64)

        print("=========================================================")
        print(
            f"[Summary] method=MAPPO  "
            f"episode_count={self.test_episodes}  "
            f"map_splits={set(r['split'] for r in results)} "
            f"map_ids={set(r['map_id'] for r in results)}"
        )
        print(
            f"[Reward_INFO] reward_mean={rewards.mean():.3f} reward_std={rewards.std():.3f} "
            f"reward_max={rewards.max():.3f} reward_min={rewards.min():.3f}"
        )
        print(
            f"[Trace_INFO] posterior_trace_mean={traces.mean():.3f} posterior_trace_std={traces.std():.3f} "
            f"posterior_trace_max={traces.max():.3f} posterior_trace_min={traces.min():.3f}"
        )
        print(
            f"[Trace_Reduction_INFO] trace_reduction_mean={trace_reductions.mean():.3f} "
            f"trace_reduction_std={trace_reductions.std():.3f} "
            f"trace_reduction_max={trace_reductions.max():.3f} "
            f"trace_reduction_min={trace_reductions.min():.3f}"
        )
        print(
            f"[Trace_Reduction_Norm_INFO] trace_reduction_norm_mean={trace_reduction_norms.mean():.4f} "
            f"trace_reduction_norm_std={trace_reduction_norms.std():.4f} "
            f"trace_reduction_norm_max={trace_reduction_norms.max():.4f} "
            f"trace_reduction_norm_min={trace_reduction_norms.min():.4f}"
        )
        print(
            f"[RMSE_INFO] rmse_mean={rmses.mean():.3f} rmse_std={rmses.std():.3f} "
            f"rmse_max={rmses.max():.3f} rmse_min={rmses.min():.3f}"
        )
        print(
            f"[Metric_MI_INFO] metric_MI_mean={mis.mean():.3f} metric_MI_std={mis.std():.3f} "
            f"metric_MI_max={mis.max():.3f} metric_MI_min={mis.min():.3f}"
        )
        print("=========================================================")

        # =========================================================
        # 1. 保存 episode-level 测试结果
        # 这个文件和你原来的 test_metrics.csv 作用类似：
        # 每个 episode 一行，只记录最终性能。
        # =========================================================
        csv_path = self.test_log_dir / "test_metrics.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "episode",
                "split",
                "num_sources",
                "map_id",
                "reward",
                "initial_trace",
                "posterior_trace",
                "trace_reduction",
                "trace_reduction_norm",
                "rmse",
                "metric_MI",
                "gif_path",
                "MI_gain_norm",
                "posterior_trace__norm",
            ])

            for r in results:
                writer.writerow([
                    r["episode"],
                    r["split"],
                    r["num_sources"],
                    r["map_id"],
                    r["reward"],
                    r["initial_trace"],
                    r["posterior_trace"],
                    r["trace_reduction"],
                    r["trace_reduction_norm"],
                    r["rmse"],
                    r["metric_MI"],
                    r["gif_path"],
                    r["MI_gain_norm"],
                    r["posterior_trace__norm"],
                ])

        # =========================================================
        # 2. 保存 step-level 测试结果
        # 这是新增的关键文件：
        # 每个 episode 的每一步一行，用于画 trace reduction 曲线。
        # =========================================================
        step_csv_path = self.test_log_dir / "step_metrics.csv"

        step_fieldnames = [
            "algorithm",
            "episode",
            "split",
            "num_sources",
            "map_id",
            "step",
            "used_time",
            "initial_trace",
            "posterior_trace",
            "trace_reduction",
            "trace_reduction_norm",
            "cum_reward",
            "rmse",
            "metric_MI",
        ]

        with open(step_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=step_fieldnames)
            writer.writeheader()
            writer.writerows(all_step_records)

        # =========================================================
        # 3. 保存所有测试 episode 的 agent 轨迹
        # =========================================================
        trajectory_csv_path = self.test_log_dir / "agent_trajectories.csv"
        trajectory_fieldnames = [
            "episode",
            "map_id",
            "agent_id",
            "waypoint_index",
            "is_start",
            "x",
            "y",
        ]

        with open(trajectory_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=trajectory_fieldnames)
            writer.writeheader()
            writer.writerows(all_trajectory_records)

        # =========================================================
        # 4. 保存 summary JSON
        # =========================================================
        summary = {
            "env_name": self.env_name,
            "number_test": self.number,
            "seed_test": self.seed,
            "test_episodes": self.test_episodes,
            "checkpoint": [str(p) for p in self.ckpt] if isinstance(self.ckpt, list) else str(self.ckpt),

            "reward_mean": float(rewards.mean()),
            "reward_std": float(rewards.std()),

            "posterior_trace_mean": float(traces.mean()),
            "posterior_trace_std": float(traces.std()),

            "trace_reduction_mean": float(trace_reductions.mean()),
            "trace_reduction_std": float(trace_reductions.std()),

            "trace_reduction_norm_mean": float(trace_reduction_norms.mean()),
            "trace_reduction_norm_std": float(trace_reduction_norms.std()),

            "rmse_mean": float(rmses.mean()),
            "rmse_std": float(rmses.std()),

            "metric_MI_mean": float(mis.mean()),
            "metric_MI_std": float(mis.std()),
            "posterior_trace_norm_mean": float(posterior_trace_norms.mean()),
            "posterior_trace_norm_std": float(posterior_trace_norms.std(ddof=0)),
            "MI_gain_norm_mean": float(mi_gain_norms.mean()),
            "MI_gain_norm_std": float(mi_gain_norms.std(ddof=0)),
        }

        with open(self.test_log_dir / "test_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, cls=NumpyEncoder, ensure_ascii=False, indent=2)

        print(f"[Save] test_metrics.csv -> {csv_path}")
        print(f"[Save] step_metrics.csv -> {step_csv_path}")
        print(f"[Save] agent_trajectories.csv -> {trajectory_csv_path}")
        print(f"[Save] test_summary.json -> {self.test_log_dir / 'test_summary.json'}")
