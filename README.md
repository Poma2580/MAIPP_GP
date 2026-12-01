# MAIPP-GP V11.0

This repository contains the V11 implementation of multi-agent informative path planning with Gaussian processes and MAPPO. It includes the static simulation maps and commands to reproduce the V11 evaluation in the paper's main comparison.

## Installation

Run the commands from the repository root. Use Python 3.10 and a virtual environment. For GPU evaluation, install a CUDA build of PyTorch compatible with your driver before installing the remaining dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

To install the CPU build first, run `python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu` in the virtual environment. The runners select CUDA automatically when PyTorch reports it as available. CPU smoke tests used Python 3.10.12, PyTorch 2.10.0, GPyTorch 1.15.2, NumPy 2.2.6, and Gymnasium 1.4.0.

## Static maps

The default dataset is `data/sim_field_data/static/`, with 69 training, 4 validation, and 6 test maps. The manifest paths are relative to the repository root. The manifest's settings describe the original dataset generator run. Each map includes a field array and Gaussian-process configuration. The evaluation indices below use the bundled test split without source-count filtering.

## Demo and training

```bash
MPLBACKEND=Agg python scripts/demo.py
python scripts/train.py --runner ablation --ablation full --number 16 --seed 1 \
  --max_train_steps 300000 --eval_fixed_index 0
```

The training command starts a new V11 run and writes checkpoints and metrics under `outputs/train/`. The weights used for the paper evaluation are the three 300k actor checkpoints from run 16, seed 1. Their archived training configuration references an earlier V10 working directory and includes options that are absent from V11.

## Paper evaluation

Download and verify both files from the [v11.0 release](https://github.com/Poma2580/MAIPP_GP/releases/tag/v11.0):

```bash
curl -fLO https://github.com/Poma2580/MAIPP_GP/releases/download/v11.0/maipp-v11.0-paper-actors.zip
curl -fLO https://github.com/Poma2580/MAIPP_GP/releases/download/v11.0/maipp-v11.0-paper-actors.zip.sha256
sha256sum -c maipp-v11.0-paper-actors.zip.sha256
unzip maipp-v11.0-paper-actors.zip -d pretrained
```

The test runner loads all three actors from `--model_path pretrained`. The five evaluation agents use the three saved actors, assigning evaluation agent 3 to actor 0 and agent 4 to actor 1 (zero-based).

Run the following in Bash from a fresh clone. Each scenario uses run 20 and seed 7. The script archives each scenario immediately because all three evaluations use the same runner output directory.

```bash
(
  set -e
  export MPLBACKEND=Agg
  run_dir=outputs/test/field_env/MAPPO/number_20_seed_7
  archive_dir=outputs/paper-eval
  test ! -e "$run_dir"
  mkdir -p outputs
  mkdir "$archive_dir"

  for pair in 3:1 4:3 5:5; do
    sources=${pair%:*}
    index=${pair#*:}
    python scripts/test.py --number 20 --seed 7 --test_num_agents 5 \
      --obs_neighbor_k 2 --actor_assign 3:0,4:1 --eval_random_map false \
      --eval_fixed_index "$index" --test_episodes 50 --render 0 \
      --model_path pretrained
    mv "$run_dir" "$archive_dir/sources_${sources}_map_103"
  done
)
```

Read `test_summary.json` in each archived result directory. The paper reports the episode mean and population standard deviation for RMSE (`rmse`), Trr (`posterior_trace_norm`), and MIr (`MI_gain_norm`). Each metric has `_mean` and `_std` summary fields. The three 50-episode runs matched the archived paper results to four decimal places on an NVIDIA GeForce RTX 5070 Laptop GPU using Python 3.10.12, PyTorch 2.10.0+cu128, GPyTorch 1.15.2, NumPy 1.26.4, and Gymnasium 1.2.3.

## Communication tests

```bash
python -m pip install pytest
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q test_communication.py
```
