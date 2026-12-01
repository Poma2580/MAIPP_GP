"""
plot_ablation.py
画消融实验训练曲线对比图。

用法：
    python plot_ablation.py \
        --full      outputs/train/.../ablation_full/metrics.csv \
        --wo_local  outputs/train/.../ablation_wo_local/metrics.csv \
        --wo_global outputs/train/.../ablation_wo_global/metrics.csv \
        --metric    reward_mean \
        --out       ablation_curve.png

支持的 metric: reward_mean / trace_mean / rmse_mean / mi_mean
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from scipy.ndimage import uniform_filter1d       # 轻量平滑，无额外依赖

# ── 样式配置 ──────────────────────────────────────────────────────────────────
STYLE = {
    'full':      dict(color='#2563EB', label='Full',         lw=2.0, ls='-'),
    'wo_local':  dict(color='#DC2626', label='w/o Local',    lw=2.0, ls='--'),
    'wo_global': dict(color='#16A34A', label='w/o Global',   lw=2.0, ls='-.'),
}

METRIC_LABELS = {
    'reward_mean': 'Mean Evaluation Reward',
    'trace_mean':  'Posterior Trace (↓ better)',
    'rmse_mean':   'RMSE (↓ better)',
    'mi_mean':     'Mutual Information (↑ better)',
}

SMOOTH_WIN = 5   # 滑动平均窗口大小（eval 点数），可按需调整


def load_csv(path: str, metric: str) -> tuple[np.ndarray, np.ndarray]:
    """读取 metrics.csv，返回 (steps, metric_values)。"""
    df = pd.read_csv(path)
    if metric not in df.columns:
        raise ValueError(f"列 '{metric}' 不存在于 {path}，可用列: {list(df.columns)}")
    steps = df['total_steps'].to_numpy(dtype=float)
    values = df[metric].to_numpy(dtype=float)
    return steps, values


def smooth(values: np.ndarray, win: int) -> np.ndarray:
    if win <= 1 or len(values) < win:
        return values
    return uniform_filter1d(values, size=win, mode='nearest')


def plot_ablation(
    csv_paths: dict[str, str],
    metric: str = 'reward_mean',
    smooth_win: int = SMOOTH_WIN,
    out: str = 'ablation_curve.png',
    title: str | None = None,
    steps_unit: float = 1e6,
    steps_unit_label: str = 'Steps (×10⁶)',
):
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor('#F8FAFC')
    ax.set_facecolor('#F8FAFC')

    for key, path in csv_paths.items():
        if path is None or not os.path.isfile(path):
            print(f"[Skip] {key}: 文件不存在 ({path})")
            continue
        steps, values = load_csv(path, metric)
        sty = STYLE[key]

        # 原始曲线（半透明）
        ax.plot(
            steps / steps_unit, values,
            color=sty['color'], lw=0.6, alpha=0.25, ls=sty['ls'],
        )
        # 平滑曲线（主展示）
        ax.plot(
            steps / steps_unit, smooth(values, smooth_win),
            color=sty['color'], lw=sty['lw'], ls=sty['ls'],
            label=sty['label'],
        )

    # ── 轴 & 标签 ─────────────────────────────────────────────────────────────
    y_label = METRIC_LABELS.get(metric, metric)
    ax.set_xlabel(steps_unit_label, fontsize=12, labelpad=6)
    ax.set_ylabel(y_label, fontsize=12, labelpad=6)
    ax.set_title(title or f'Ablation Study — {y_label}', fontsize=13, fontweight='bold', pad=10)

    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#CBD5E1')
    ax.tick_params(colors='#475569', labelsize=10)
    ax.grid(axis='y', color='#E2E8F0', lw=0.8, zorder=0)

    legend = ax.legend(
        fontsize=11, frameon=True,
        framealpha=0.92, edgecolor='#CBD5E1',
        loc='best',
    )

    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches='tight')
    print(f"[Done] 图片已保存: {out}")
    return fig


# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='消融实验训练曲线绘图')
    parser.add_argument('--full',      type=str, default=None, help='full 变体的 metrics.csv 路径')
    parser.add_argument('--wo_local',  type=str, default=None, help='wo_local 变体的 metrics.csv 路径')
    parser.add_argument('--wo_global', type=str, default=None, help='wo_global 变体的 metrics.csv 路径')
    parser.add_argument('--metric',    type=str, default='reward_mean',
                        choices=['reward_mean', 'trace_mean', 'rmse_mean', 'mi_mean'],
                        help='要绘制的指标列名')
    parser.add_argument('--smooth',    type=int, default=SMOOTH_WIN, help='平滑窗口大小（eval 点数）')
    parser.add_argument('--out',       type=str, default='ablation_curve.png', help='输出图片路径')
    parser.add_argument('--title',     type=str, default=None, help='图标题（可选）')
    args = parser.parse_args()

    csv_paths = {
        'full':      args.full,
        'wo_local':  args.wo_local,
        'wo_global': args.wo_global,
    }
    # 过滤掉没传入的
    csv_paths = {k: v for k, v in csv_paths.items() if v is not None}
    if not csv_paths:
        parser.error("至少需要传入一个 CSV 路径（--full / --wo_local / --wo_global）")

    plot_ablation(
        csv_paths=csv_paths,
        metric=args.metric,
        smooth_win=args.smooth,
        out=args.out,
        title=args.title,
    )


if __name__ == '__main__':
    main()
