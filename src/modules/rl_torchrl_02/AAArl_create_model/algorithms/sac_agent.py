# /workspace/rl_torchrl/AAArl_create_model/algorithms/sac_agent.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Tuple, Optional
import warnings

from core.base_agent import BaseRLAgent
from core.network_factory import NetworkFactory
from replay.replay_buffer import ReplayBuffer


class SACAgent(BaseRLAgent):
    """SAC (Soft Actor-Critic) 智能体"""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: Dict[str, Any],
        device: str = "auto"
    ):
        super().__init__(state_dim, action_dim, config, device)
        
        # SAC特定参数
        self.tau = self.algorithm_config.get("tau", 0.005)
        self.alpha = self.algorithm_config.get("alpha", 0.2)
        self.target_entropy = self.algorithm_config.get("target_entropy", -action_dim)
        self.reward_scale = self.algorithm_config.get("reward_scale", 1.0)
        
        # 如果是auto，设置为负的动作维度
        if self.target_entropy == "auto":
            self.target_entropy = -action_dim
        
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
        
        # 初始化log_alpha（必须先初始化）
        self.log_alpha = torch.tensor(np.log(self.alpha), requires_grad=True, device=self.device)
        
        # 初始化网络和优化器
        self._init_networks()
        self._init_optimizers()
    
    def _init_networks(self):
        """初始化网络"""
        # 策略网络（高斯策略）
        self.policy_network = NetworkFactory.create_policy_network(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            model_config=self.model_config,
            policy_type="gaussian"
        ).to(self.device)
        
        # Q网络（双Q网络）
        self.q_network1 = NetworkFactory.create_q_network(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            model_config=self.model_config
        ).to(self.device)
        
        self.q_network2 = NetworkFactory.create_q_network(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            model_config=self.model_config
        ).to(self.device)
        
        # 目标Q网络
        self.target_q_network1 = NetworkFactory.create_q_network(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            model_config=self.model_config
        ).to(self.device)
        
        self.target_q_network2 = NetworkFactory.create_q_network(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            model_config=self.model_config
        ).to(self.device)
        
        # 初始化目标网络
        self.target_q_network1.load_state_dict(self.q_network1.state_dict())
        self.target_q_network2.load_state_dict(self.q_network2.state_dict())
    
    def _init_optimizers(self):
        """初始化优化器"""
        # 策略优化器
        self.policy_optimizer = torch.optim.Adam(
            self.policy_network.parameters(),
            lr=self.learning_rate
        )
        
        # Q网络优化器
        self.q_optimizer1 = torch.optim.Adam(
            self.q_network1.parameters(),
            lr=self.learning_rate
        )
        
        self.q_optimizer2 = torch.optim.Adam(
            self.q_network2.parameters(),
            lr=self.learning_rate
        )
        
        # alpha优化器
        self.alpha_optimizer = torch.optim.Adam(
            [self.log_alpha],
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
            # 高斯策略输出动作和log概率
            if deterministic:
                action, _ = self.policy_network(state_tensor, deterministic=True)
                log_prob = None
            else:
                action, log_prob = self.policy_network(state_tensor, deterministic=False)
            
            # 计算Q值
            q1 = self.q_network1(state_tensor, action)
            q2 = self.q_network2(state_tensor, action)
            q_value = torch.min(q1, q2)
            
            # 缩放到实际动作范围
            action_scaled = (action + 1) * (self.action_high - self.action_low) / 2 + self.action_low
            action_np = action_scaled.cpu().numpy()[0]
            
            info = {
                "log_prob": log_prob.item() if log_prob is not None else 0.0,
                "q_value": q_value.item(),
                "q1": q1.item(),
                "q2": q2.item(),
                "alpha": torch.exp(self.log_alpha).item()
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
            reward=reward * self.reward_scale,  # 应用奖励缩放
            next_state=next_state,
            done=done
        )
    
    def update(self, batch: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, float]:
        """更新网络参数"""
        if len(self.buffer) < self.batch_size:
            return {"buffer_size": len(self.buffer)}
        
        # 从缓冲区采样
        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)
        
        # 更新Q网络
        with torch.no_grad():
            # 下一状态的动作和log概率
            next_actions, next_log_probs = self.policy_network(next_states, deterministic=False)
            
            # 目标Q值
            target_q1 = self.target_q_network1(next_states, next_actions)
            target_q2 = self.target_q_network2(next_states, next_actions)
            target_q = torch.min(target_q1, target_q2) - torch.exp(self.log_alpha) * next_log_probs
            
            # 目标值
            target_value = rewards + self.gamma * (1 - dones) * target_q
        
        # 当前Q值
        current_q1 = self.q_network1(states, actions)
        current_q2 = self.q_network2(states, actions)
        
        # Q损失
        q_loss1 = F.mse_loss(current_q1, target_value)
        q_loss2 = F.mse_loss(current_q2, target_value)
        q_loss = q_loss1 + q_loss2
        
        # 更新Q网络
        self.q_optimizer1.zero_grad()
        self.q_optimizer2.zero_grad()
        q_loss.backward()
        self.q_optimizer1.step()
        self.q_optimizer2.step()
        
        # 更新策略网络
        new_actions, log_probs = self.policy_network(states, deterministic=False)
        new_q1 = self.q_network1(states, new_actions)
        new_q2 = self.q_network2(states, new_actions)
        new_q = torch.min(new_q1, new_q2)
        
        policy_loss = (torch.exp(self.log_alpha) * log_probs - new_q).mean()
        
        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()
        
        # 更新温度参数
        alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()
        
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        
        # 软更新目标网络
        for target_param, param in zip(self.target_q_network1.parameters(), self.q_network1.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        
        for target_param, param in zip(self.target_q_network2.parameters(), self.q_network2.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        
        self.total_updates += 1
        
        return {
            "q_loss": q_loss.item(),
            "policy_loss": policy_loss.item(),
            "alpha_loss": alpha_loss.item(),
            "alpha": torch.exp(self.log_alpha).item(),
            "avg_q": new_q.mean().item(),
            "avg_log_prob": log_probs.mean().item(),
            "total_updates": self.total_updates,
            "buffer_size": len(self.buffer)
        }
    
    def save(self, path: str):
        """保存模型"""
        torch.save({
            'policy_network_state_dict': self.policy_network.state_dict(),
            'q_network1_state_dict': self.q_network1.state_dict(),
            'q_network2_state_dict': self.q_network2.state_dict(),
            'target_q_network1_state_dict': self.target_q_network1.state_dict(),
            'target_q_network2_state_dict': self.target_q_network2.state_dict(),
            'policy_optimizer_state_dict': self.policy_optimizer.state_dict(),
            'q_optimizer1_state_dict': self.q_optimizer1.state_dict(),
            'q_optimizer2_state_dict': self.q_optimizer2.state_dict(),
            'alpha_optimizer_state_dict': self.alpha_optimizer.state_dict(),
            'log_alpha': self.log_alpha,
            'config': self.config,
            'train_step': self.train_step,
            'total_updates': self.total_updates
        }, path)
    
    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_network.load_state_dict(checkpoint['policy_network_state_dict'])
        self.q_network1.load_state_dict(checkpoint['q_network1_state_dict'])
        self.q_network2.load_state_dict(checkpoint['q_network2_state_dict'])
        self.target_q_network1.load_state_dict(checkpoint['target_q_network1_state_dict'])
        self.target_q_network2.load_state_dict(checkpoint['target_q_network2_state_dict'])
        self.policy_optimizer.load_state_dict(checkpoint['policy_optimizer_state_dict'])
        self.q_optimizer1.load_state_dict(checkpoint['q_optimizer1_state_dict'])
        self.q_optimizer2.load_state_dict(checkpoint['q_optimizer2_state_dict'])
        self.alpha_optimizer.load_state_dict(checkpoint['alpha_optimizer_state_dict'])
        self.log_alpha = checkpoint['log_alpha']
        self.train_step = checkpoint.get('train_step', 0)
        self.total_updates = checkpoint.get('total_updates', 0)
        self._synchronize_devices()