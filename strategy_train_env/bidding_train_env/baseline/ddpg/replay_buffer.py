import numpy as np
import torch

class ReplayBuffer:
    def __init__(self, capacity=100000):
        """
        Args:
            capacity: 经验池最大容量（超了就覆盖最早的经验）
        """
        self.capacity = capacity
        self.buffer = []  # 存储经验：(s, a, r, s', done)
        self.position = 0  # 记录当前存储位置

    def push(self, s, a, r, s_, done):
        """存入单条经验"""
        # 若经验池未满，直接append；满了则覆盖最早的
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (s, a, r, s_, done)
        self.position = (self.position + 1) % self.capacity  # 循环覆盖

    def sample(self, batch_size=64):
        """随机采样批次经验（返回torch张量，直接用于训练）"""
        batch = np.random.choice(len(self.buffer), batch_size, replace=False)
        s_list, a_list, r_list, s__list, done_list = [], [], [], [], []
        
        for idx in batch:
            s, a, r, s_, done = self.buffer[idx]
            s_list.append(s)
            a_list.append(a)
            r_list.append(r)
            s__list.append(s_)
            done_list.append(done)
        
        # 转换为torch张量（适配GPU训练）
        return (
            torch.tensor(np.array(s_list), dtype=torch.float32),
            torch.tensor(np.array(a_list), dtype=torch.float32),
            torch.tensor(np.array(r_list), dtype=torch.float32).unsqueeze(1),  # 维度适配
            torch.tensor(np.array(s__list), dtype=torch.float32),
            torch.tensor(np.array(done_list), dtype=torch.float32).unsqueeze(1)
        )

    def __len__(self):
        """返回当前经验池大小"""
        return len(self.buffer)