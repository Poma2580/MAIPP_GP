import argparse
from maipp.utils.paths import SIM_FIELD_DATA_DIR


def get_args():
    parser = argparse.ArgumentParser(description="MAIPP Parameters")

    default_field_path = str(SIM_FIELD_DATA_DIR / "static")
    # default_field_path = str(SIM_FIELD_DATA_DIR / "static_scale_test")
    default_config_path = default_field_path

    # 场参数
    parser.add_argument("--field_path", type=str, default=default_field_path, help="Path to save or load the spatio-temporal field data")
    # 统一 env_name 与 number（供训练日志使用）
    parser.add_argument("--env_name", type=str, default='field_env', help='Environment name for logging')
    parser.add_argument("--number", type=int, default=16, help='Run number for  logging')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')

    # 机器人参数
    parser.add_argument("--num_agents", type=int, default=3, help="Number of agents in the simulation")
    parser.add_argument("--config_path", type=str, default=default_config_path, help="Path to config.json containing gp_hyperparams (default: same dir as field_path)")

    # 空间网格参数
    parser.add_argument('--grid_size_x', type=int, default=31)
    parser.add_argument('--grid_size_y', type=int, default=31)
    parser.add_argument('--Lx', type=float, default=30.0)
    parser.add_argument('--Ly', type=float, default=30.0)

    # parser.add_argument('--grid_size_x', type=int, default=61)
    # parser.add_argument('--grid_size_y', type=int, default=61)
    # parser.add_argument('--Lx', type=float, default=60.0)
    # parser.add_argument('--Ly', type=float, default=60.0)

    parser.add_argument('--max_steps', type=int, default=20) # conflict with episode_limit, but will not be used if episode_limit is smaller
    parser.add_argument('--use_relative_pos', action='store_true', default=True)


    # === 高斯过程模型参数 ===
    parser.add_argument('--gp_grid_N', type=int, default=31,
                        help='Number of grid points per dimension used for Gaussian Process estimation')
    parser.add_argument('--gp_lengthscale_factor', type=float, default=3.0,
                        help='Scaling factor applied to GP lengthscale from config to adjust for different grid resolutions')


    # === 新通信机制参数 ===
    parser.add_argument('--comm_enabled', type=lambda x: str(x).lower() == 'true', default=True,
                        help='Enable communication between agents')
    parser.add_argument('--comm_k', type=int, default=2,
                        help='Number of nearest neighbors for KNN communication graph')
    parser.add_argument('--comm_ensure_connected', type=lambda x: str(x).lower() == 'true', default=True,
                        help='Ensure communication graph is connected')
    parser.add_argument('--comm_rounds', type=int, default=1,
                        help='Number of synchronous one-hop communication rounds per step')
    parser.add_argument('--comm_memory_merge_mode', type=str, default='overwrite',
                        choices=['overwrite', 'average'],
                        help='Memory merge mode: overwrite or average')
    # === 多地图训练参数 ===
    parser.add_argument('--use_map_dataset',type=lambda x: str(x).lower() == 'true',default=True,help='是否使用新的 split 数据集地图结构')

    parser.add_argument('--dataset_root',type=str,default=str(default_field_path),help='地图数据集根目录，内部应包含 train/eval/test')

    parser.add_argument('--train_split',type=str,default='train',help='训练时使用的地图 split 名称')

    parser.add_argument('--eval_split',type=str,default='eval',help='训练过程中评估使用的地图 split 名称')

    parser.add_argument('--test_split',type=str,default='test',help='最终测试使用的地图 split 名称')

    parser.add_argument('--dataset_mode',type=str,default='train',choices=['train', 'test'],help='train: 训练/验证模式；test: 最终测试模式')

    parser.add_argument('--preload_dataset_maps',type=lambda x: str(x).lower() == 'true',default=True,help='是否在环境初始化时预加载 split 内所有地图')

    parser.add_argument('--train_random_map',type=lambda x: str(x).lower() == 'true',default=True,help='训练 episode 是否在 train split 中随机选图')

    parser.add_argument('--eval_random_map',type=lambda x: str(x).lower() == 'true',default=False,help='评估 episode 是否在 eval/test split 中随机选图')
## 选择固定地图索引（如果不随机选图）***************
    parser.add_argument('--eval_fixed_index',type=int,default=5,help='当 eval_random_map=False 时，固定使用的地图索引')
    parser.add_argument('--allowed_source_counts',type=str,default='',help='可选：限制只使用某些源数量，例如 "3,4,5"；空字符串表示不过滤')



    # === 奖励相关系数 ===
    parser.add_argument('--repeat_penalty_coef', type=float, default=3.0,
                        help='Penalty coefficient for revisiting the same cell')
    parser.add_argument('--boundary_coef', type=float, default=3.0,
                        help='Penalty coefficient for approaching boundary or leaving the valid area, ATTENTION: hit boundary will cause the agent to move back')
    parser.add_argument('--gp_reward_coef', type=float, default=20.0,
                        help='Reward coefficient for reducing GP predictive uncertainty (global trace)')
    parser.add_argument('--local_reward_coef', type=float, default=5.0,
                        help='Reward coefficient for local cell trace reduction')
    parser.add_argument('--innovation_coef', type=float, default=1.0,
                        help='Reward coefficient for observation innovation (|y - mu_prior|)')

    # === 运动控制参数 ===
    parser.add_argument('--step_size', type=float, default=2.0,
                        help='Step size (movement distance per action)')

    # === 测试/日志参数 ===
    parser.add_argument('--number_test', type=int, default=16, help='Run number for logging folder')
    parser.add_argument('--seed_test', type=int, default=1, help='Random seed for testing')
    parser.add_argument('--render', type=int, default=1, help='Render during testing (1 true, 0 false)')
    parser.add_argument('--test_episodes', type=int, default=3, help='Number of test episodes to run')
    parser.add_argument('--model_path', type=str, default=None, help='Explicit path to a model .pth to load during testing')
    parser.add_argument('--step_k', type=int, default=None, help='If specified, load MAPPO_actor_step_{step_k}k.pth from log_dir')
    parser.add_argument('--ablation', type=str, default='full',choices=['full', 'wo_local', 'wo_global'],help='消融模式: full=完整奖励, wo_local=去掉局部, wo_global=去掉全局')
    parser.add_argument('--runner', type=str, default='ablation', choices=['ablation', 'ablation_v2'], help='训练 runner: ablation=旧消融, ablation_v2=no-local 新消融')
    parser.add_argument('--ablation_v2_mode', type=str, default='base', choices=['base', 'wo_global', 'wo_innovation', 'wo_repeat', 'minimal'], help='v2 消融模式: 所有模式固定去除 local reward')
    parser.add_argument(
        '--obs_ablation_mode', type=str, default='full',
        choices=['full', 'wo_coarse_position', 'wo_coarse_position_global'],
        help=(
            'Observation ablation: full=完整观测; '
            'wo_coarse_position=删除 Part A/D 中显式的 3x3 cell row/col; '
            'wo_coarse_position_global=在前者基础上删除 Part C 全局九宫格摘要'
        ),
    )

    # === 测试可视化 / GIF 参数 ===
    parser.add_argument('--save_test_gif',type=lambda x: str(x).lower() == 'true',default=False,help='测试时是否为 episode 合成 GIF')

    parser.add_argument('--save_test_frames',type=lambda x: str(x).lower() == 'true',default=False,help='是否保留每一步 PNG 帧图')

    parser.add_argument('--delete_frames_after_gif',type=lambda x: str(x).lower() == 'true',default=False,help='兼容保留参数；当前是否保留 PNG 由 save_test_frames 控制')

    parser.add_argument('--gif_episode_gap',type=int,default=1,help='每隔多少个测试 episode 保存一次 GIF；1 表示每个 episode 都保存，0 表示关闭')

    parser.add_argument('--gif_duration',type=float,default=0.45,help='GIF 每帧持续时间，单位秒')

    parser.add_argument('--frame_dpi',type=int,default=150,help='保存每一帧 PNG 的 dpi')
    # 选择agent数量与对应 actor 分配（仅测试时覆盖训练时设置）
    parser.add_argument('--test_num_agents', type=int, default=3,
                    help='Override num_agents only for testing (keeps training log_dir unchanged)')
    parser.add_argument('--obs_neighbor_k', type=int, default=2,
                    help='Fix number of neighbor slots in observation (use nearest K + zero padding). '
                        'Set this to training neighbor count to keep actor input dim unchanged when test_num_agents differs.')
    parser.add_argument('--actor_assign', type=str, default="3:0,4:1,5:2,6:0,7:1,8:2",
                    help='When test_num_agents > saved actor count, assign extra agents to saved actors. '
                        'Format: "agent:actor,agent:actor" e.g. "3:2,4:2".')
    # === MAPPO 训练与算法超参数 ===
    parser.add_argument("--max_train_steps", type=int, default=int(1.5e5), help="Maximum number of training steps")
    parser.add_argument("--evaluate_freq", type=int, default=1000, help="Evaluate the policy every N env steps")
    parser.add_argument("--evaluate_times", type=int, default=3, help="How many episodes per evaluation")
    parser.add_argument("--save_model_freq", type=int, default=50000, help="Save the model every N env steps")

    parser.add_argument("--batch_size", type=int, default=64, help="Batch size (episodes per update)")
    parser.add_argument("--mini_batch_size", type=int, default=16, help="Minibatch size (episodes)")
    parser.add_argument("--rnn_hidden_dim", type=int, default=64, help="Hidden size for RNN (if used)")
    parser.add_argument("--mlp_hidden_dim", type=int, default=64, help="Hidden size for MLP")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--lamda", type=float, default=0.95, help="GAE lambda")
    parser.add_argument("--epsilon", type=float, default=0.2, help="PPO clip epsilon")
    parser.add_argument("--K_epochs", type=int, default=15, help="PPO update epochs")

    parser.add_argument("--use_adv_norm", type=bool, default=True, help="Trick: advantage normalization")
    parser.add_argument("--use_reward_norm", type=bool, default=True, help="Trick: reward normalization")
    parser.add_argument("--use_reward_scaling", type=bool, default=False, help="Trick: reward scaling")
    parser.add_argument("--entropy_coef", type=float, default=0.01, help="Entropy coefficient")
    parser.add_argument("--use_lr_decay", type=bool, default=True, help="Learning rate decay")
    parser.add_argument("--use_grad_clip", type=bool, default=True, help="Gradient clipping")
    parser.add_argument("--use_orthogonal_init", type=bool, default=True, help="Orthogonal initialization")
    parser.add_argument("--set_adam_eps", type=float, default=True, help="Set Adam epsilon=1e-5")
    parser.add_argument("--use_relu", type=bool, default=False, help="Use ReLU instead of Tanh")
    parser.add_argument("--use_rnn", type=bool, default=False, help="Use RNN policy/value")
    parser.add_argument("--add_agent_id", type=bool, default=False, help="Append agent id to observation")
    parser.add_argument("--per_agent_actor", type=bool, default=True, help="Use independent actor per agent (otherwise share one actor)")
    parser.add_argument("--use_value_clip", type=bool, default=False, help="Use value clip like PPO2")

    # 测试与训练: 若外部需要自定义模型加载, 允许命令行参数生效
    args = parser.parse_args()

    # 合并 grid_size 为 tuple
    args.grid_size = (args.grid_size_y, args.grid_size_x)  # 注意：(Ny, Nx) 对应 field.shape

    # 解析 allowed_source_counts
    if isinstance(args.allowed_source_counts, str) and args.allowed_source_counts.strip():
        args.allowed_source_counts = [
            int(x.strip()) for x in args.allowed_source_counts.split(",") if x.strip()
        ]
    else:
        args.allowed_source_counts = None

    # print(f"[INFO] Field path: {default_field_path}")
    return args
