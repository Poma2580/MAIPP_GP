import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, args):
        self.N = args.N
        self.obs_dim = args.obs_dim
        self.state_dim = args.state_dim
        self.action_dim = args.action_dim
        self.max_steps = args.max_steps
        self.batch_size = args.batch_size
        self.episode_num = 0
        self.buffer = None
        self.reset_buffer()
        # create a buffer (dictionary)

    def reset_buffer(self):
        self.buffer = {'obs_n': np.empty([self.batch_size, self.max_steps, self.N, self.obs_dim]),
                       's': np.empty([self.batch_size, self.max_steps, self.state_dim]),
                       'v_n': np.empty([self.batch_size, self.max_steps + 1, self.N]),
                       'a_n': np.empty([self.batch_size, self.max_steps, self.N]),
                       'a_logprob_n': np.empty([self.batch_size, self.max_steps, self.N]),
                       'r_n': np.empty([self.batch_size, self.max_steps, self.N]),
                       'done_n': np.empty([self.batch_size, self.max_steps, self.N]),
                       'actions_onehot_n': np.zeros([self.batch_size, self.max_steps, self.N, self.action_dim])
                       }
        self.episode_num = 0

    def store_transition(self, episode_step, obs_n, s, v_n, a_n, a_logprob_n, r_n, done_n):
        self.buffer['obs_n'][self.episode_num][episode_step] = obs_n
        self.buffer['s'][self.episode_num][episode_step] = s
        self.buffer['v_n'][self.episode_num][episode_step] = v_n
        self.buffer['a_n'][self.episode_num][episode_step] = a_n
        self.buffer['a_logprob_n'][self.episode_num][episode_step] = a_logprob_n
        self.buffer['r_n'][self.episode_num][episode_step] = r_n
        self.buffer['done_n'][self.episode_num][episode_step] = done_n
        # Store onehot encoded actions for COMA
        for i in range(self.N):
            self.buffer['actions_onehot_n'][self.episode_num][episode_step][i][a_n[i]] = 1.0

    def store_last_value(self, episode_step, v_n):
        self.buffer['v_n'][self.episode_num][episode_step] = v_n
        self.episode_num += 1

    def get_training_data(self):
        batch = {}
        for key in self.buffer.keys():
            if key == 'a_n':
                batch[key] = torch.tensor(self.buffer[key], dtype=torch.long)
            else:
                batch[key] = torch.tensor(self.buffer[key], dtype=torch.float32)
        return batch
