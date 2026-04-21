# /workspace/rl_torchrl/AAArl_create_model/algorithms/ppo_agent.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Tuple, Optional, List
import warnings

from core.base_agent import BaseRLAgent
from core.network_factory import NetworkFactory
from replay.replay_buffer import PPOBuffer


class PPOAgent(BaseRLAgent):
    """PPO (Proximal Policy Optimization) 智能体"""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: Dict[str, Any],
        device: str = "auto"
    ):
        super().__init__(state_dim, action_dim, config, device)
        
        # PPO特定参数
        self.clip_epsilon = self.algorithm_config.get("clip_epsilon", 0.2)
        self.entropy_coef = self.algorithm_config.get("entropy_coef", 0.01)
        self.value_coef = self.algorithm_config.get("value_coef", 0.5)
        self.ppo_epochs = self.algorithm_config.get("ppo_epochs", 10)
        self.gae_lambda = self.algorithm_config.get("gae_lambda", 0.95)
        
        # 经验缓冲区
        self.buffer_size = self.training_config.get("buffer_size", 10000)
        self.buffer = PPOBuffer(
            state_dim=state_dim,
            action_dim=action_dim,
            max_size=self.buffer_size,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            device=self.device
        )
        
        # 动作边界
        self.action_low = torch.tensor([0.0, -np.pi/2, 0.0], device=self.device)
        self.action_high = torch.tensor([
            self.training_config.get("dvA_step_max", 3.0),
            np.pi/2,
            2*np.pi
        ], device=self.device)
        
        # 训练参数
        self.mini_batch_size = self.training_config.get("mini_batch_size", self.batch_size)
    
    def _init_networks(self):
        """初始化网络"""
        # 策略网络（高斯策略）
        self.policy_network = NetworkFactory.create_policy_network(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            model_config=self.model_config,
            policy_type="gaussian"
        ).to(self.device)
        
        # 价值网络
        self.value_network = NetworkFactory.create_value_network(
            state_dim=self.state_dim,
            model_config=self.model_config
        ).to(self.device)
    
    def _init_optimizers(self):
        """初始化优化器"""
        self.policy_optimizer = torch.optim.Adam(
            self.policy_network.parameters(),
            lr=self.learning_rate
        )
        self.value_optimizer = torch.optim.Adam(
            self.value_network.parameters(),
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
            action, log_prob, mean = self.policy_network(state_tensor, deterministic=deterministic)
            
            # 计算价值
            value = self.value_network(state_tensor)
            
            # 缩放到实际动作范围
            action_scaled = (action + 1) * (self.action_high - self.action_low) / 2 + self.action_low
            action_np = action_scaled.cpu().numpy()[0]
            
            info = {
                "log_prob": log_prob.item() if log_prob is not None else 0.0,
                "value": value.item(),
                "mean": mean.cpu().numpy()[0] if not deterministic else None,
                "action_raw": action.cpu().numpy()[0]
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
        if info is None:
            info = {}
        
        # 将动作缩放到[-1, 1]范围
        action_normalized = 2 * (action - self.action_low.cpu().numpy()) / (self.action_high.cpu().numpy() - self.action_low.cpu().numpy()) - 1
        
        # 存储到PPO缓冲区
        self.buffer.store(
            state=state,
            action=action_normalized,
            reward=reward,
            next_state=next_state,
            done=done,
            value=info.get("value", 0.0),
            log_prob=info.get("log_prob", 0.0)
        )
    
    def update(self, batch: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, float]:
        """更新网络参数"""
        if len(self.buffer) < self.mini_batch_size:
            return {"buffer_size": len(self.buffer)}
        
        # 完成当前轨迹并计算GAE
        last_value = 0.0
        if hasattr(self.buffer, 'finish_path'):
            self.buffer.finish_path(last_value)
        
        # 从缓冲区获取数据
        states, actions, old_log_probs, returns, advantages = self.buffer.get()
        
        if len(states) == 0:
            return {"error": "no_data"}
        
        # 训练统计
        policy_losses = []
        value_losses = []
        entropy_losses = []
        
        # PPO更新轮次
        for epoch in range(self.ppo_epochs):
            # 随机打乱数据
            indices = torch.randperm(len(states))
            
            # 小批量训练
            for start_idx in range(0, len(states), self.mini_batch_size):
                end_idx = min(start_idx + self.mini_batch_size, len(states))
                batch_indices = indices[start_idx:end_idx]
                
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_returns = returns[batch_indices]
                batch_advantages = advantages[batch_indices]
                
                # 计算新策略的log概率和熵
                _, new_log_probs, entropy = self.policy_network(
                    batch_states, 
                    batch_actions,
                    deterministic=False,
                    with_logprob=True
                )
                
                # 计算概率比
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                
                # 裁剪的PPO目标
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # 价值损失
                values = self.value_network(batch_states)
                value_loss = F.mse_loss(values, batch_returns)
                
                # 熵损失
                entropy_loss = -entropy.mean()
                
                # 总损失
                total_policy_loss = policy_loss + self.entropy_coef * entropy_loss
                
                # 更新策略网络
                self.policy_optimizer.zero_grad()
                total_policy_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy_network.parameters(), 0.5)
                self.policy_optimizer.step()
                
                # 更新价值网络
                self.value_optimizer.zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.value_network.parameters(), 0.5)
                self.value_optimizer.step()
                
                # 记录损失
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropy_losses.append(entropy.mean().item())
        
        # 清空缓冲区
        self.buffer.clear()
        self.total_updates += 1
        
        return {
            "policy_loss": np.mean(policy_losses) if policy_losses else 0.0,
            "value_loss": np.mean(value_losses) if value_losses else 0.0,
            "entropy": np.mean(entropy_losses) if entropy_losses else 0.0,
            "total_updates": self.total_updates,
            "buffer_size": len(self.buffer)
        }
    
    def save(self, path: str):
        """保存模型"""
        torch.save({
            'policy_network_state_dict': self.policy_network.state_dict(),
            'value_network_state_dict': self.value_network.state_dict(),
            'policy_optimizer_state_dict': self.policy_optimizer.state_dict(),
            'value_optimizer_state_dict': self.value_optimizer.state_dict(),
            'config': self.config,
            'train_step': self.train_step,
            'total_updates': self.total_updates
        }, path)
    
    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_network.load_state_dict(checkpoint['policy_network_state_dict'])
        self.value_network.load_state_dict(checkpoint['value_network_state_dict'])
        self.policy_optimizer.load_state_dict(checkpoint['policy_optimizer_state_dict'])
        self.value_optimizer.load_state_dict(checkpoint['value_optimizer_state_dict'])
        self.train_step = checkpoint.get('train_step', 0)
        self.total_updates = checkpoint.get('total_updates', 0)
        self._synchronize_devices()