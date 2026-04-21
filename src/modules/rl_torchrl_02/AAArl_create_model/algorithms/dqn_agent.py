# /workspace/rl_torchrl/AAArl_create_model/algorithms/dqn_agent.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Tuple, Optional, List
import warnings
import random

from core.base_agent import BaseRLAgent
from core.network_factory import NetworkFactory
from replay.replay_buffer import ReplayBuffer


class DQNAgent(BaseRLAgent):
    """DQN (Deep Q-Network) 智能体"""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: Dict[str, Any],
        device: str = "auto"
    ):
        # 先创建离散动作集
        self.discrete_actions = self._create_discrete_actions()
        self.num_discrete_actions = len(self.discrete_actions)
        
        # 保存原始action_dim
        self.original_action_dim = action_dim
        
        # 然后调用父类初始化 - 注意：这里action_dim应该是离散动作数量
        super().__init__(state_dim, self.num_discrete_actions, config, device)
        
        # DQN特定参数
        self.epsilon_start = self.algorithm_config.get("epsilon_start", 1.0)
        self.epsilon_end = self.algorithm_config.get("epsilon_end", 0.01)
        self.epsilon_decay = self.algorithm_config.get("epsilon_decay", 10000)
        self.target_update_freq = self.algorithm_config.get("target_update_freq", 1000)
        self.tau = self.algorithm_config.get("tau", 1.0)  # 1.0为硬更新
        
        # 经验缓冲区 - 注意action_dim应该是1（离散动作索引）
        self.buffer_size = self.training_config.get("buffer_size", 100000)
        self.buffer = ReplayBuffer(
            state_dim=state_dim,
            action_dim=1,  # 离散动作索引
            max_size=self.buffer_size,
            device=self.device
        )
        
        # 动作边界
        self.action_low = torch.tensor([0.0, -np.pi/2, 0.0], device=self.device)
        self.action_high = torch.tensor([
            self.training_config.get("dvA_step_max", 3.0),
            np.pi/2,
            2*np.pi
        ], device=self.device)
        
        # 当前epsilon
        self.epsilon = self.epsilon_start
        
        # 预定义的离散动作集合（球坐标系）
        self.discrete_actions = self._create_discrete_actions()
        self.num_discrete_actions = len(self.discrete_actions)
    
    def _create_discrete_actions(self) -> List[np.ndarray]:
        """创建离散动作集合"""
        # 在球坐标系中离散化动作空间
        magnitudes = [0.5, 1.0, 1.5, 2.0, 2.5]  # 推力大小
        thetas = [-np.pi/4, 0.0, np.pi/4]  # 俯仰角
        phis = [0.0, np.pi/2, np.pi, 3*np.pi/2]  # 偏航角
        
        actions = []
        for mag in magnitudes:
            for theta in thetas:
                for phi in phis:
                    actions.append([mag, theta, phi])
        
        return actions
    
    def _init_networks(self):
        """初始化网络"""
        # Q网络
        self.q_network = NetworkFactory.create_q_network(
            state_dim=self.state_dim,
            action_dim=self.num_discrete_actions,  # 离散动作数量
            model_config=self.model_config,
            dueling=True  # 使用决斗网络
        ).to(self.device)
        
        # 目标Q网络
        self.target_q_network = NetworkFactory.create_q_network(
            state_dim=self.state_dim,
            action_dim=self.num_discrete_actions,
            model_config=self.model_config,
            dueling=True
        ).to(self.device)
        
        # 初始化目标网络
        self.target_q_network.load_state_dict(self.q_network.state_dict())
    
    def _init_optimizers(self):
        """初始化优化器"""
        self.q_optimizer = torch.optim.Adam(
            self.q_network.parameters(),
            lr=self.learning_rate
        )
    
    def _discrete_to_continuous(self, action_idx: int) -> np.ndarray:
        """将离散动作索引映射到连续动作"""
        if 0 <= action_idx < self.num_discrete_actions:
            return self.discrete_actions[action_idx]
        else:
            # 默认动作
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
    
    def _continuous_to_discrete(self, action: np.ndarray) -> int:
        """将连续动作映射到最近的离散动作索引"""
        min_dist = float('inf')
        best_idx = 0
        
        for i, disc_action in enumerate(self.discrete_actions):
            dist = np.linalg.norm(action - disc_action)
            if dist < min_dist:
                min_dist = dist
                best_idx = i
        
        return best_idx
    
    def select_action(
        self, 
        state: np.ndarray, 
        deterministic: bool = False
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """选择动作"""
        if not deterministic and np.random.random() < self.epsilon:
            # 探索：随机选择离散动作
            action_idx = np.random.randint(0, self.num_discrete_actions)
        else:
            # 利用：选择Q值最大的动作
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            with torch.no_grad():
                q_values = self.q_network(state_tensor)
                action_idx = torch.argmax(q_values, dim=1).item()
        
        # 将离散动作映射到连续动作
        continuous_action = self._discrete_to_continuous(action_idx)
        
        # 更新epsilon
        if not deterministic:
            decay_rate = (self.epsilon_start - self.epsilon_end) / self.epsilon_decay
            self.epsilon = max(self.epsilon_end, self.epsilon - decay_rate)
        
        info = {
            "action_idx": action_idx,
            "epsilon": self.epsilon,
            "q_value": q_values[0, action_idx].item() if not deterministic else 0,
            "is_exploration": not deterministic and np.random.random() < self.epsilon
        }
        
        return continuous_action, info
    
    def store_transition(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        info: Dict[str, Any] = None
    ):
        """存储转移经验"""
        # 将连续动作转换为离散动作索引
        action_idx = self._continuous_to_discrete(action)
        
        # 存储到经验缓冲区
        self.buffer.store(
            state=state,
            action=np.array([action_idx], dtype=np.float32),
            reward=reward,
            next_state=next_state,
            done=done
        )
    
    def update(self, batch: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, float]:
        """更新网络参数"""
        if len(self.buffer) < self.batch_size:
            return {"buffer_size": len(self.buffer)}
        
        # 从缓冲区采样
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
        
        # 转换为离散动作索引
        action_indices = actions.long()
        
        # 计算当前Q值
        current_q = self.q_network(states).gather(1, action_indices)
        
        # 计算目标Q值（双Q学习）
        with torch.no_grad():
            # 使用在线网络选择动作
            next_q_values = self.q_network(next_states)
            next_actions = torch.argmax(next_q_values, dim=1, keepdim=True)
            
            # 使用目标网络评估
            next_q = self.target_q_network(next_states).gather(1, next_actions)
            target_q = rewards + self.gamma * (1 - dones) * next_q
        
        # 计算损失
        q_loss = F.mse_loss(current_q, target_q)
        
        # 更新Q网络
        self.q_optimizer.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 10.0)
        self.q_optimizer.step()
        
        # 更新目标网络
        self.total_updates += 1
        if self.total_updates % self.target_update_freq == 0:
            if self.tau == 1.0:
                # 硬更新
                self.target_q_network.load_state_dict(self.q_network.state_dict())
            else:
                # 软更新
                for target_param, param in zip(self.target_q_network.parameters(), self.q_network.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        
        return {
            "q_loss": q_loss.item(),
            "epsilon": self.epsilon,
            "avg_q": current_q.mean().item(),
            "max_q": current_q.max().item(),
            "total_updates": self.total_updates,
            "buffer_size": len(self.buffer)
        }
    
    def save(self, path: str):
        """保存模型"""
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_q_network_state_dict': self.target_q_network.state_dict(),
            'q_optimizer_state_dict': self.q_optimizer.state_dict(),
            'epsilon': self.epsilon,
            'config': self.config,
            'train_step': self.train_step,
            'total_updates': self.total_updates,
            'discrete_actions': self.discrete_actions
        }, path)
    
    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_q_network.load_state_dict(checkpoint['target_q_network_state_dict'])
        self.q_optimizer.load_state_dict(checkpoint['q_optimizer_state_dict'])
        self.epsilon = checkpoint.get('epsilon', self.epsilon_start)
        self.train_step = checkpoint.get('train_step', 0)
        self.total_updates = checkpoint.get('total_updates', 0)
        self.discrete_actions = checkpoint.get('discrete_actions', self.discrete_actions)
        self.num_discrete_actions = len(self.discrete_actions)
        self._synchronize_devices()