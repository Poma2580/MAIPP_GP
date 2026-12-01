# main_demo
from maipp.envs.field_env import MultiRobotFieldEnv
import numpy as np


class DemoRunner:
    def __init__(self, args):
        self.args = args
        self.env = MultiRobotFieldEnv(args)

    def run(self):
        # 重置环境
        obs = self.env.reset()

        # 简单演示几个步骤
        for step in range(20):
            actions = [self.env.action_space[i].sample() for i in range(self.env.num_agents)]
            obs, rewards, done_list, info = self.env.step(actions)
            print(f"Step {step+1}:")
            print("  Actions:", actions)
            # print("  Observations:", obs)
            print("  Rewards:", rewards)
            # print("  Dones:", done_list)
            # self.env.render(block=True)  # ← 新增：渲染当前状态
            if any(done_list):
                print("Done!")
                break

        # 阻塞保持图形窗口
        # self.env.render(block=True)
        # self.env.render_gp_prediction(block=True)

    # 保存渲染图像
    # self.env.render(save_path="./demo_render.png")
