# /workspace/rl_torchrl/AAArl_create_model/algorithms/ddpg_agent.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Tuple, Optional
import warnings

from core.base_agent import BaseRLAgent
from core.network_factory import NetworkFactory
from replay.replay_buffer import ReplayBuffer


class DDPGAgent(BaseRLAgent):
    """DDPG (Deep Deterministic Policy Gradient) 智能体"""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: Dict[str, Any],
        device: str = "auto"
    ):
        super().__init__(state_dim, action_dim, config, device)
        
        # DDPG特定参数
        self.tau = self.algorithm_config.get("tau", 0.005)
        self.policy_noise = self.algorithm_config.get("policy_noise", 0.2)
        self.noise_clip = self.algorithm_config.get("noise_clip", 0.5)
        self.policy_freq = self.algorithm_config.get("policy_freq", 2)
        self.exploration_noise = self.algorithm_config.get("exploration_noise", 0.1)
        
        # 经验缓冲区
        self.buffer_size = self.training_config.get("buffer_size", 1000000)
        self.buffer = ReplayBuffer(
            state_dim=state_dim,
            action_dim=action_dim,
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
        
        # 初始化网络
        self._init_networks()
        self._init_optimizers()
        
        # 训练计数器
        self.critic_updates = 0
    
    def _init_networks(self):
        """初始化网络"""
        # 策略网络（确定性策略）
        self.policy_network = NetworkFactory.create_policy_network(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            model_config=self.model_config,
            policy_type="deterministic"
        ).to(self.device)
        
        # 目标策略网络
        self.target_policy_network = NetworkFactory.create_policy_network(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            model_config=self.model_config,
            policy_type="deterministic"
        ).to(self.device)
        
        # Q网络（Critic）
        self.q_network = NetworkFactory.create_q_network(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            model_config=self.model_config
        ).to(self.device)
        
        # 目标Q网络
        self.target_q_network = NetworkFactory.create_q_network(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            model_config=self.model_config
        ).to(self.device)
        
        # 初始化目标网络
        self.target_policy_network.load_state_dict(self.policy_network.state_dict())
        self.target_q_network.load_state_dict(self.q_network.state_dict())
        
        # 设置目标网络为eval模式
        self.target_policy_network.eval()
        self.target_q_network.eval()
    
    def _init_optimizers(self):
        """初始化优化器"""
        # 策略优化器
        self.policy_optimizer = torch.optim.Adam(
            self.policy_network.parameters(),
            lr=self.learning_rate
        )
        
        # Q网络优化器
        self.q_optimizer = torch.optim.Adam(
            self.q_network.parameters(),
            lr=self.learning_rate
        )
    
    def select_action(
        self, 
        state: np.ndarray, 
        deterministic: bool = False
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """选择动作"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            # 策略网络输出动作
            if deterministic:
                action = self.policy_network(state_tensor)
            else:
                action = self.policy_network(state_tensor)
                # 添加探索噪声
                noise = torch.randn_like(action) * self.exploration_noise
                action = action + noise
                action = torch.clamp(action, -1.0, 1.0)
            
            # 计算Q值
            q_value = self.q_network(state_tensor, action)
            
            # 缩放到实际动作范围
            action_scaled = (action + 1) * (self.action_high - self.action_low) / 2 + self.action_low
            action_np = action_scaled.cpu().numpy()[0]
            
            info = {
                "q_value": q_value.item(),
                "action_raw": action.cpu().numpy()[0],
                "exploration_noise": self.exploration_noise if not deterministic else 0.0
            }
        
        return action_np, info
    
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
        # 将动作缩放到[-1, 1]范围
        action_normalized = 2 * (action - self.action_low.cpu().numpy()) / (self.action_high.cpu().numpy() - self.action_low.cpu().numpy()) - 1
        
        # 存储到经验缓冲区
        self.buffer.store(
            state=state,
            action=action_normalized,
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
        
        # 更新Critic（Q网络）
        with torch.no_grad():
            # 目标策略输出下一状态的动作
            next_actions = self.target_policy_network(next_states)
            
            # 添加目标策略噪声（用于探索）
            target_noise = torch.randn_like(next_actions) * self.policy_noise
            target_noise = torch.clamp(target_noise, -self.noise_clip, self.noise_clip)
            next_actions = torch.clamp(next_actions + target_noise, -1.0, 1.0)
            
            # 计算目标Q值
            target_q = self.target_q_network(next_states, next_actions)
            target_value = rewards + self.gamma * (1 - dones) * target_q
        
        # 当前Q值
        current_q = self.q_network(states, actions)
        
        # Critic损失
        q_loss = F.mse_loss(current_q, target_value)
        
        # 更新Critic
        self.q_optimizer.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.q_optimizer.step()
        
        # 更新Actor（策略网络） - 每隔policy_freq步更新一次
        self.critic_updates += 1
        policy_loss = torch.tensor(0.0, device=self.device)
        
        if self.critic_updates % self.policy_freq == 0:
            # 策略网络输出的动作
            policy_actions = self.policy_network(states)
            
            # 策略损失：最大化Q值
            policy_loss = -self.q_network(states, policy_actions).mean()
            
            # 更新策略网络
            self.policy_optimizer.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy_network.parameters(), 1.0)
            self.policy_optimizer.step()
            
            # 软更新目标网络
            self._soft_update_target_networks()
        
        self.total_updates += 1
        
        return {
            "q_loss": q_loss.item(),
            "policy_loss": policy_loss.item() if self.critic_updates % self.policy_freq == 0 else 0.0,
            "avg_q": current_q.mean().item(),
            "max_q": current_q.max().item(),
            "total_updates": self.total_updates,
            "critic_updates": self.critic_updates,
            "buffer_size": len(self.buffer)
        }
    
    def _soft_update_target_networks(self):
        """软更新目标网络"""
        for target_param, param in zip(self.target_policy_network.parameters(), self.policy_network.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        
        for target_param, param in zip(self.target_q_network.parameters(), self.q_network.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
    
    def save(self, path: str):
        """保存模型"""
        torch.save({
            'policy_network_state_dict': self.policy_network.state_dict(),
            'target_policy_network_state_dict': self.target_policy_network.state_dict(),
            'q_network_state_dict': self.q_network.state_dict(),
            'target_q_network_state_dict': self.target_q_network.state_dict(),
            'policy_optimizer_state_dict': self.policy_optimizer.state_dict(),
            'q_optimizer_state_dict': self.q_optimizer.state_dict(),
            'config': self.config,
            'train_step': self.train_step,
            'total_updates': self.total_updates,
            'critic_updates': self.critic_updates,
            'exploration_noise': self.exploration_noise
        }, path)
    
    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_network.load_state_dict(checkpoint['policy_network_state_dict'])
        self.target_policy_network.load_state_dict(checkpoint['target_policy_network_state_dict'])
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_q_network.load_state_dict(checkpoint['target_q_network_state_dict'])
        self.policy_optimizer.load_state_dict(checkpoint['policy_optimizer_state_dict'])
        self.q_optimizer.load_state_dict(checkpoint['q_optimizer_state_dict'])
        self.train_step = checkpoint.get('train_step', 0)
        self.total_updates = checkpoint.get('total_updates', 0)
        self.critic_updates = checkpoint.get('critic_updates', 0)
        self.exploration_noise = checkpoint.get('exploration_noise', self.exploration_noise)
        self._synchronize_devices()