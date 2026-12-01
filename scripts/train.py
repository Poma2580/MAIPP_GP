import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from maipp.config.loader import get_args
## nohub python3  scripts/train.py --ablation wo_local --seed 42 > train.log 2>&1 &
# python3 scripts/train.py --runner ablation_v2 --ablation_v2_mode base --seed 42
# python3 scripts/train.py --runner ablation_v2 --ablation_v2_mode wo_global --seed 42
# python3 scripts/train.py --runner ablation_v2 --ablation_v2_mode wo_innovation --seed 42
# python3 scripts/train.py --runner ablation_v2 --ablation_v2_mode wo_repeat --seed 42
# python3 scripts/train.py --runner ablation_v2 --ablation_v2_mode base --obs_ablation_mode wo_coarse_position --seed 42
# python3 scripts/train.py --runner ablation_v2 --ablation_v2_mode base --obs_ablation_mode wo_coarse_position_global --seed 42

def main():
    args = get_args()
    if getattr(args, "runner", "ablation") == "ablation_v2":
        from maipp.runners.train_runner_ablation_v2 import TrainRunnerAblationV2
        runner = TrainRunnerAblationV2(args)
    else:
        from maipp.runners.train_runner_ablation import TrainRunner
        runner = TrainRunner(args)
    runner.run()


if __name__ == "__main__":
    main()
