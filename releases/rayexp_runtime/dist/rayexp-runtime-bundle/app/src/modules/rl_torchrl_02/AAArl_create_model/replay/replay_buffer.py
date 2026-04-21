# /workspace/rl_torchrl/AAArl_create_model/replay/replay_buffer.py
import torch
import numpy as np
from typing import Tuple, Optional
import warnings


class ReplayBuffer:
    """经验回放缓冲区"""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_size: int = 1000000,
        device: str = "cuda"
    ):
        self.max_size = max_size
        self.device = device
        
        # 预分配内存
        self.states = torch.zeros((max_size, state_dim), dtype=torch.float32)
        self.actions = torch.zeros((max_size, action_dim), dtype=torch.float32)
        self.rewards = torch.zeros((max_size, 1), dtype=torch.float32)
        self.next_states = torch.zeros((max_size, state_dim), dtype=torch.float32)
        self.dones = torch.zeros((max_size, 1), dtype=torch.float32)
        
        # 指针和大小
        self.ptr = 0
        self.size = 0
    
    def store(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """存储转移经验"""
        idx = self.ptr
        
        # 存储数据
        self.states[idx] = torch.FloatTensor(state)
        self.actions[idx] = torch.FloatTensor(action)
        self.rewards[idx] = torch.FloatTensor([reward])
        self.next_states[idx] = torch.FloatTensor(next_state)
        self.dones[idx] = torch.FloatTensor([float(done)])
        
        # 更新指针和大小
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
    
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """随机采样批次"""
        indices = np.random.randint(0, self.size, size=batch_size)
        
        batch = (
            self.states[indices].to(self.device),
            self.actions[indices].to(self.device),
            self.rewards[indices].to(self.device),
            self.next_states[indices].to(self.device),
            self.dones[indices].to(self.device)
        )
        
        return batch
    
    def __len__(self) -> int:
        return self.size


class PPOBuffer:
    """PPO专用的经验缓冲区"""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_size: int = 2048,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        device: str = "cuda"
    ):
        self.max_size = max_size
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.device = device
        
        # 存储轨迹数据
        self.states = torch.zeros((max_size, state_dim), dtype=torch.float32)
        self.actions = torch.zeros((max_size, action_dim), dtype=torch.float32)
        self.rewards = torch.zeros((max_size, 1), dtype=torch.float32)
        self.values = torch.zeros((max_size, 1), dtype=torch.float32)
        self.log_probs = torch.zeros((max_size, 1), dtype=torch.float32)
        self.dones = torch.zeros((max_size, 1), dtype=torch.float32)
        
        # 计算后的数据
        self.returns = torch.zeros((max_size, 1), dtype=torch.float32)
        self.advantages = torch.zeros((max_size, 1), dtype=torch.float32)
        
        # 指针
        self.ptr = 0
        self.path_start_idx = 0
    
    def store(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        value: float,
        log_prob: float
    ):
        """存储转移经验"""
        idx = self.ptr
        
        self.states[idx] = torch.FloatTensor(state)
        self.actions[idx] = torch.FloatTensor(action)
        self.rewards[idx] = torch.FloatTensor([reward])
        self.values[idx] = torch.FloatTensor([value])
        self.log_probs[idx] = torch.FloatTensor([log_prob])
        self.dones[idx] = torch.FloatTensor([float(done)])
        
        self.ptr += 1
    
    def finish_path(self, last_value: float = 0):
        """完成一条轨迹的计算（GAE和returns）"""
        path_slice = slice(self.path_start_idx, self.ptr)
        
        rewards = self.rewards[path_slice]
        values = self.values[path_slice]
        dones = self.dones[path_slice]
        
        # 计算GAE和returns
        advantages = torch.zeros_like(rewards)
        last_gae_lam = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = last_value
                next_nonterminal = 1.0 - dones[t]
            else:
                next_value = values[t + 1]
                next_nonterminal = 1.0 - dones[t]
            
            delta = rewards[t] + self.gamma * next_value * next_nonterminal - values[t]
            advantages[t] = last_gae_lam = delta + self.gamma * self.gae_lambda * next_nonterminal * last_gae_lam
        
        returns = advantages + values
        
        # 存储计算结果
        self.returns[path_slice] = returns
        self.advantages[path_slice] = advantages
        
        # 标准化优势
        self.advantages[path_slice] = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 更新路径起始索引
        self.path_start_idx = self.ptr
    
    def get(self) -> Tuple[torch.Tensor, ...]:
        """获取所有数据"""
        idx = slice(0, self.ptr)
        
        return (
            self.states[idx].to(self.device),
            self.actions[idx].to(self.device),
            self.log_probs[idx].to(self.device),
            self.returns[idx].to(self.device),
            self.advantages[idx].to(self.device)
        )
    
    def clear(self):
        """清空缓冲区"""
        self.ptr = 0
        self.path_start_idx = 0
    
    def __len__(self) -> int:
        return self.ptr