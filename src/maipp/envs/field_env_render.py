# field_env_render.py
# ======================================================================
# 可视化渲染模块 (Render Mixin)
# ======================================================================
# 本文件将 MultiRobotFieldEnv 中所有与 matplotlib 绑定的可视化函数
# 提取为独立的 Mixin 类，以提高代码可维护性和可读性。
#
# 使用方式：
#   class MultiRobotFieldEnv(RenderMixin):
#       ...
#
# 重要修改说明（V9.1）：
#   - render_high_info_area()  删除
#   - render_gp_prediction()   现在使用 **全局团队 GP** 的 mean/var grid
#     来绘制预测结果，与 rmse、trace、MI 等指标保持一致的视角。
# ======================================================================

import os
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches


class RenderMixin:
    """
    可视化 Mixin 类。

    该类提供三个主要的渲染方法：
      1. render()                  - 绘制真实场 + 多智能体轨迹
      2. render_high_info_area()   - 已经删除
      3. render_gp_prediction()    - 绘制全局团队 GP 的均值/方差预测

    注意：本类需要宿主类（MultiRobotFieldEnv）提供以下属性：
      - self.fig, self.ax           : matplotlib 画布与坐标轴
      - self.field                  : 真实场数据 (Ny, Nx) 的 2D array
      - self.Lx, self.Ly            : 物理坐标范围
      - self.dx, self.dy            : 网格步长
      - self.num_agents             : 智能体数量
      - self.trajectories           : 每个 agent 的轨迹列表
      - self.step_count             : 当前步数
      - self.team_mean_grid         : 全局团队 GP 预测均值 (gp_grid_N, gp_grid_N)
      - self.team_var_grid          : 全局团队 GP 预测方差 (gp_grid_N, gp_grid_N)
      - self.metric_gp_regressor    : 全局团队 GP 回归器
      - self.agent_high_info_areas  : 每个 agent 的 high info area 列表
      - self.ucb_beta, self.ucb_threshold : UCB 参数
      - self.team_mean, self.team_var     : 全局团队 GP 的 flat 均值/方差
    """
    # ------------------------------------------------------------------
    # 辅助：计算带边距的坐标轴范围
    # ------------------------------------------------------------------
    def _get_padded_limits(self):
        """
        返回带有 1 个网格步长边距的坐标轴范围。

        原始范围是 [0, Lx] × [0, Ly]，如果 agent 恰好在边界上，
        标记和文字会被裁掉。扩展 1 个 dx/dy 的 padding 后，边界处
        的 agent 就能完整显示出来。

        Returns
        -------
        xlim : tuple (x_min, x_max)
        ylim : tuple (y_min, y_max)
        """
        pad_x = self.dx # 在 x 方向上添加一个网格步长的边距
        pad_y = self.dy # 在 y 方向上添加一个网格步长的边距
        return (-pad_x, self.Lx + pad_x), (-pad_y, self.Ly + pad_y)

    # ------------------------------------------------------------------
    # 子图 1：真实场 + 多智能体轨迹
    # ------------------------------------------------------------------
    def render(self, mode='human', block=False, save_path: str = None):
        """
        可视化多智能体搜索过程。

        绘制内容：
          - 背景：真实的浓度场（self.field）
          - 每个 agent 的轨迹（虚线）、起点（空心圆）、当前位置（实心圆）
          - 当前位置处的浓度数值标注

        参数：
            mode     : 渲染模式，目前仅支持 'human'（弹出 matplotlib 窗口）
            block    : 若为 True，窗口将保持打开直到手动关闭（适用于最后一步查看）
            save_path: 若指定路径，则保存当前帧为静态图像文件
        """
        if mode != 'human':
            return

        # ---- 确保 figure 存在且格式正确 ----
        # 如果 figure 被用户关闭或尚未创建，则新建一个单子图 figure
        if (self.fig is None) or (not plt.fignum_exists(self.fig.number)):
            self.fig, self.ax = plt.subplots(figsize=(8, 6))
            self.cbar = None  # colorbar 句柄，首次创建后复用
        else:
            self.ax.clear()  # 清空旧内容，保留 figure 框架

        # ---- 绘制真实浓度场作为背景 ----
        im = self.ax.imshow(
            self.field,                          # 真实场数据 shape=(Ny, Nx)
            origin='lower',                      # y 轴向上增长
            extent=[0, self.Lx, 0, self.Ly],     # 物理坐标范围
            cmap='plasma',                       # 颜色映射
            alpha=0.8                            # 透明度（避免遮盖轨迹）
        )

        # colorbar：只在首次创建，后续只更新数值范围
        if self.cbar is None:
            self.cbar = self.fig.colorbar(im, ax=self.ax, label='Concentration')
        else:
            self.cbar.update_normal(im)

        # ---- 绘制每个 agent 的轨迹和位置 ----
        # 预定义颜色列表，支持最多 5 个 agent（可按需扩展）
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        handles = []  # 用于构建 legend 的句柄列表

        for i in range(self.num_agents):
            color = colors[i % len(colors)]  # 循环使用颜色
            label = f'Agent {i + 1}'

            # 绘制轨迹线（虚线，加粗，方便观察）
            if len(self.trajectories[i]) > 1:
                traj = np.array(self.trajectories[i])  # shape=(T, 2)，米制坐标
                line, = self.ax.plot(
                    traj[:, 0], traj[:, 1],
                    color=color, linestyle='--',
                    alpha=0.9, linewidth=2.5, label=label
                )
                handles.append(line)
            else:
                # 没有轨迹时也需要占位，以便 legend 中显示该 agent
                line, = self.ax.plot(
                    [], [], color=color, linestyle='--',
                    alpha=0.9, linewidth=2.5, label=label
                )
                handles.append(line)

            # 绘制起点位置：空心圆（表示 agent 的出发点）
            sx, sy = self.trajectories[i][0]
            self.ax.plot(
                sx, sy, 'o',
                markerfacecolor='none', markeredgecolor=color,
                markersize=10, markeredgewidth=2
            )

            # 绘制当前位置：实心圆 + 黑色边框
            px, py = self.trajectories[i][-1]
            self.ax.plot(
                px, py, 'o',
                color=color, markersize=10, markeredgecolor='k'
            )

            # 在当前位置旁标注浓度数值
            # 将米制坐标反算回网格索引，读取真实场的值
            ix = min(int(py / self.dy), self.field.shape[0] - 1)
            jx = min(int(px / self.dx), self.field.shape[1] - 1)
            conc = self.field[ix, jx]
            self.ax.text(
                px + 1, py + 1, f'{conc:.2f}',
                color='white', fontsize=8, ha='center', va='center',
                bbox=dict(facecolor='black', alpha=0.5, pad=1)
            )

        # 添加图例（放在右上角，半透明背景防遮挡）
        self.ax.legend(
            handles=handles, loc='upper right',
            fontsize=9, frameon=True, framealpha=0.7
        )

        # 设置轴标签、标题和网格线
        self.ax.set_xlabel('X')
        self.ax.set_ylabel('Y')
        # =================== 使用带边距的坐标轴范围 ===================
        xlim, ylim = self._get_padded_limits()
        self.ax.set_xlim(xlim)
        self.ax.set_ylim(ylim)
        self.ax.grid(True, alpha=0.3)
        self.fig.tight_layout()

        # 保存静态图片（如果指定了路径）
        if save_path is not None:
            self.fig.savefig(save_path, dpi=300)
            print(f"Saved visualization to {save_path}")

        # 刷新画布并决定是否阻塞
        self.fig.canvas.draw()
        if block:
            plt.show(block=True)   # 阻塞模式：等待用户关闭窗口
        else:
            plt.pause(0.5)         # 非阻塞：短暂暂停让 GUI 刷新


    # ------------------------------------------------------------------
    # 子图 3：全局团队 GP 预测的均值与方差
    # ------------------------------------------------------------------
    def render_gp_prediction(self, mode='human', block=False, save_path: str = None):
        """
        可视化当前 GP 预测的均值与方差（不确定性）。

        【V9.1 修改】现在使用 **全局团队 GP** 的预测结果
        （self.team_mean_grid / self.team_var_grid），
        而不是仅使用 agent 0 的 belief map。
        这样可视化结果与 rmse、trace、MI 等指标所描述的角度完全一致。

        绘制内容：
          - 子图 1：真实浓度场
          - 子图 2：全局团队 GP 预测均值
          - 子图 3：全局团队 GP 预测方差

        参数：
            mode     : 渲染模式，目前仅支持 'human'
            block    : 若为 True，阻塞直到窗口关闭
            save_path: 若指定路径，保存图像
        """
        if mode != 'human':
            return

        # ---- 确保 figure 格式为 1×3 子图 ----
        if (self.fig is None) or (not plt.fignum_exists(self.fig.number)):
            self.fig, self.ax = plt.subplots(1, 3, figsize=(12, 5))
            self.cbar_mean = None
            self.cbar_var = None
        else:
            # 如果当前 ax 不是 3 个子图，需要重建
            try:
                if not isinstance(self.ax, (list, np.ndarray)) or len(self.ax) != 3:
                    plt.close(self.fig)
                    self.fig, self.ax = plt.subplots(1, 3, figsize=(12, 5))
                    self.cbar_mean = None
                    self.cbar_var = None
                else:
                    for a in self.ax:
                        a.clear()
            except Exception:
                plt.close(self.fig)
                self.fig, self.ax = plt.subplots(1, 3, figsize=(12, 5))
                self.cbar_mean = None
                self.cbar_var = None

        # ---- 获取全局团队 GP 的预测均值和方差 ----
        # 使用 team_mean_grid / team_var_grid（由 _update_team_metric_map 计算）
        # 它们是基于所有 agent 联合观测数据构建的集中式 GP 的预测结果。
        mean_grid = self.team_mean_grid   # shape = (gp_grid_N, gp_grid_N)
        var_grid = self.team_var_grid     # shape = (gp_grid_N, gp_grid_N)

        # -------- 子图 1：真实场 --------
        im0 = self.ax[0].imshow(
            self.field,
            origin='lower',
            extent=[0, self.Lx, 0, self.Ly],
            cmap='plasma',
            alpha=0.8
        )
        self.ax[0].set_xlabel('X')
        self.ax[0].set_ylabel('Y')
        # 为真实场创建或更新 colorbar
        if getattr(self, 'cbar_true', None) is None:
            self.cbar_true = self.fig.colorbar(im0, ax=self.ax[0], label='Concentration')

        # -------- 子图 2：全局团队 GP 预测均值 --------
        im1 = self.ax[1].imshow(
            mean_grid,
            origin='lower',
            extent=[0, self.Lx, 0, self.Ly],
            cmap='plasma',
            alpha=0.8
        )
        self.ax[1].set_xlabel('X')
        self.ax[1].set_ylabel('Y')
        if getattr(self, 'cbar_mean', None) is None:
            self.cbar_mean = self.fig.colorbar(im1, ax=self.ax[1], label='Mean')
        else:
            self.cbar_mean.update_normal(im1)

        # -------- 子图 3：全局团队 GP 预测方差 --------
        im2 = self.ax[2].imshow(
            var_grid,
            origin='lower',
            extent=[0, self.Lx, 0, self.Ly],
            cmap='viridis',
            alpha=0.8
        )
        self.ax[2].set_xlabel('X')
        self.ax[2].set_ylabel('Y')
        if getattr(self, 'cbar_var', None) is None:
            self.cbar_var = self.fig.colorbar(im2, ax=self.ax[2], label='Variance')
        else:
            self.cbar_var.update_normal(im2)
        # # ========== 新增：为三个子图都设置带边距的坐标范围 ==========
        # xlim, ylim = self._get_padded_limits()
        # for a in self.ax:
        #     a.set_xlim(*xlim)
        #     a.set_ylim(*ylim)
        self.fig.tight_layout()

        # 保存图像
        if save_path is not None:
            self.fig.savefig(save_path, dpi=300)
            print(f"Saved GP prediction visualization to {save_path}")

        # 显示 / 刷新
        self.fig.canvas.draw()
        if block:
            plt.show(block=True)
        else:
            plt.pause(0.5)


    # ------------------------------------------------------------------
    # GIF 可视化：初始化帧缓存
    # ------------------------------------------------------------------
    def init_frame_buffer(self):
        """
        初始化当前 episode 的帧文件列表。
        建议在 env.reset() 之后、保存第一帧之前调用。
        """
        self.frame_files = []

    # ------------------------------------------------------------------
    # GIF 可视化：轨迹叠加辅助函数
    # ------------------------------------------------------------------
    def _draw_agent_trajectories_on_axis(self, ax):
        """
        在指定子图上叠加多智能体轨迹、起点、当前位置。
        轨迹坐标使用物理坐标 [x, y]，与 imshow 的 extent=[0,Lx,0,Ly] 对齐。
        """
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                  '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']

        for i in range(self.num_agents):
            if len(self.trajectories[i]) == 0:
                continue

            color = colors[i % len(colors)]
            traj = np.asarray(self.trajectories[i], dtype=np.float32)

            # 轨迹线
            if traj.shape[0] >= 2:
                ax.plot(
                    traj[:, 0], traj[:, 1],
                    linestyle='--',
                    linewidth=2.0,
                    color=color,
                    alpha=0.9,
                    label=f'Agent {i + 1}'
                )

            # 起点
            sx, sy = traj[0]
            ax.plot(
                sx, sy,
                marker='o',
                markersize=8,
                markerfacecolor='none',
                markeredgecolor=color,
                markeredgewidth=2
            )

            # 当前位置
            px, py = traj[-1]
            ax.plot(
                px, py,
                marker='o',
                markersize=8,
                color=color,
                markeredgecolor='k'
            )

            # agent 编号
            ax.text(
                px + 0.3 * self.dx,
                py + 0.3 * self.dy,
                f'A{i + 1}',
                fontsize=8,
                color='white',
                bbox=dict(facecolor='black', alpha=0.55, pad=1.0)
            )

    # ------------------------------------------------------------------
    # GIF 可视化：保存当前 step 的三联图帧
    # ------------------------------------------------------------------
    def save_episode_frame(
        self,
        frame_dir,
        episode_idx: int,
        step_idx: int,
        dpi: int = 150,
        extra_title: str = "",
    ):
        """
        保存当前环境状态为一张 PNG 帧图。

        三个子图：
          1. True Field + trajectories
          2. Team GP Predicted Mean + trajectories
          3. Team GP Predictive Variance + trajectories

        Parameters
        ----------
        frame_dir : str or Path
            当前 episode 的帧保存目录。
        episode_idx : int
            episode 编号，建议从 1 开始传入。
        step_idx : int
            当前 step 编号。reset 后初始帧可用 0。
        dpi : int
            图片分辨率。
        extra_title : str
            可选标题附加信息，例如 map_id、trace、rmse。
        """
        frame_dir = Path(frame_dir)
        frame_dir.mkdir(parents=True, exist_ok=True)

        # 如果还没有 frame_files，就初始化
        if not hasattr(self, "frame_files") or self.frame_files is None:
            self.frame_files = []

        # 防御：如果 GP 还没准备好，就不要崩
        mean_grid = self.team_mean_grid
        var_grid = self.team_var_grid
        if mean_grid is None:
            mean_grid = np.zeros_like(self.field, dtype=np.float32)
        if var_grid is None:
            var_grid = np.zeros_like(self.field, dtype=np.float32)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # ---------------- 子图 1：真实场 ----------------
        im0 = axes[0].imshow(
            self.field,
            origin='lower',
            extent=[0, self.Lx, 0, self.Ly],
            cmap='plasma',
            alpha=0.85
        )
        axes[0].set_xlabel('X')
        axes[0].set_ylabel('Y')
        fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

        # ---------------- 子图 2：GP mean ----------------
        im1 = axes[1].imshow(
            mean_grid,
            origin='lower',
            extent=[0, self.Lx, 0, self.Ly],
            cmap='plasma',
            alpha=0.85
        )
        axes[1].set_xlabel('X')
        axes[1].set_ylabel('Y')
        fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

        # ---------------- 子图 3：GP variance ----------------
        im2 = axes[2].imshow(
            var_grid,
            origin='lower',
            extent=[0, self.Lx, 0, self.Ly],
            cmap='viridis',
            alpha=0.85
        )
        axes[2].set_xlabel('X')
        axes[2].set_ylabel('Y')
        fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

        # 三个子图都叠加轨迹
        xlim, ylim = self._get_padded_limits()
        for ax in axes:
            self._draw_agent_trajectories_on_axis(ax)
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.grid(True, alpha=0.25)

        # 图例只放在第一个子图，避免重复
        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            axes[0].legend(loc='upper right', fontsize=8, framealpha=0.75)

        # 总标题
        trace_val = getattr(self, "metric_trace", None)
        rmse_val = getattr(self, "rmse", None)
        mi_val = getattr(self, "metric_MI", None)

        metric_text = ""
        if trace_val is not None:
            metric_text += f" | trace={float(trace_val):.3f}"
        if rmse_val is not None:
            metric_text += f" | rmse={float(rmse_val):.3f}"
        if mi_val is not None:
            metric_text += f" | MI={float(mi_val):.3f}"

        fig.tight_layout()

        frame_path = frame_dir / f"frame_{step_idx:04d}.png"
        fig.savefig(frame_path, dpi=dpi)
        plt.close(fig)

        self.frame_files.append(str(frame_path))
        return frame_path

    # ------------------------------------------------------------------
    # GIF 可视化：合成 GIF
    # ------------------------------------------------------------------
    def make_episode_gif(
        self,
        gif_path,
        duration: float = 0.45,
        delete_frames: bool = False,
    ):
        """
        将当前 episode 中保存的 PNG 帧合成为 GIF。
        """
        gif_path = Path(gif_path)
        gif_path.parent.mkdir(parents=True, exist_ok=True)

        frame_files = getattr(self, "frame_files", [])
        frame_files = [f for f in frame_files if os.path.exists(f)]

        if len(frame_files) == 0:
            print("[GIF] No frame files found, skip gif generation.")
            return None

        with imageio.get_writer(str(gif_path), mode='I', duration=duration) as writer:
            for frame in frame_files:
                image = imageio.imread(frame)
                writer.append_data(image)

        print(f"[GIF] Saved gif to: {gif_path}")

        if delete_frames:
            for frame in frame_files:
                try:
                    os.remove(frame)
                except OSError:
                    pass

        return gif_path


    # ------------------------------------------------------------------
    # 辅助方法：基于全局团队 GP 计算 high info area
    # ------------------------------------------------------------------
    def _compute_team_high_info_area(self) -> np.ndarray:
        """
        使用全局团队 GP 的 posterior（self.team_mean / self.team_var）
        来计算 high info area。

        与 _extract_agent_high_info_areas() 中为每个 agent 分别计算不同，
        这里使用的是所有 agent 联合观测后的集中式 GP 结果，
        因此得到的 high info area 反映的是团队整体的信息状态。

        Returns
        -------
        high_info_points : np.ndarray, shape (K, 2)
            高信息区域的坐标点 [x, y]，米制单位。
            如果 metric_gp_regressor 尚未初始化，返回空数组。
        """
        # 如果团队 GP 回归器还没有初始化（例如 reset 之前），返回空数组
        if self.metric_gp_regressor is None:
            return np.zeros((0, 2), dtype=np.float32)

        # 计算当前的动态保留比例（如果启用了动态阈值退火）
        curr_ratio = self._compute_current_keep_ratio()

        # 调用 GP 回归器的 get_high_info_area 方法
        # 传入全局团队的 mean 和 var（flat 数组），而不是某个 agent 的
        team_hia = self.metric_gp_regressor.get_high_info_area(
            threshold=self.ucb_threshold,
            beta=self.ucb_beta,
            keep_ratio=curr_ratio,
            fused_mean=self.team_mean,     # 全局团队 GP 均值 (M,)
            fused_var=self.team_var,        # 全局团队 GP 方差 (M,)
        )

        return team_hia
