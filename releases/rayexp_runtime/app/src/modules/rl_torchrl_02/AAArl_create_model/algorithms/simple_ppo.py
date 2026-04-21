# /workspace/rl_torchrl/AAArl_create_model/algorithms/simple_ppo.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Tuple, Optional


class SimplePPOAgent:
    """简化版PPO智能体（修复设备问题）"""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: Dict[str, Any],
        device: str = "cuda"
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config
        
        # 设置设备
        if device == "cuda" and torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        
        # 从配置中提取参数
        self.model_config = config.get("model_config", {})
        self.training_config = config.get("training_config", {})
        
        # 创建策略网络并移动到设备
        policy_params = self.model_config.get("policy_network_params", {})
        self.policy_network = self._create_policy_network(policy_params)
        self.policy_network.to(self.device)
        
        # 创建价值网络并移动到设备
        value_params = self.model_config.get("value_network_params", {})
        self.value_network = self._create_value_network(value_params)
        self.value_network.to(self.device)
        
        # 优化器
        self.learning_rate = self.training_config.get("learning_rate", 0.0003)
        self.optimizer = torch.optim.Adam(
            list(self.policy_network.parameters()) + list(self.value_network.parameters()),
            lr=self.learning_rate
        )
        
        # 训练状态
        self.train_step = 0
        self.training_mode = True
    
    def _create_policy_network(self, params: Dict[str, Any]) -> nn.Module:
        """创建策略网络"""
        from networks.mlp import MLPNetwork
        
        hidden_sizes = params.get("hidden_sizes", [256, 256])
        activation = params.get("activation", "relu")
        
        # 使用MLPNetwork，输出为动作维度
        network = MLPNetwork(
            input_dim=self.state_dim,
            output_dim=self.action_dim,
            hidden_sizes=hidden_sizes,
            activation=activation,
            output_activation="tanh"  # 动作在[-1, 1]范围
        )
        
        return network
    
    def _create_value_network(self, params: Dict[str, Any]) -> nn.Module:
        """创建价值网络"""
        from networks.mlp import MLPNetwork
        
        hidden_sizes = params.get("hidden_sizes", [256, 256])
        activation = params.get("activation", "relu")
        
        # 价值网络输出维度为1
        network = MLPNetwork(
            input_dim=self.state_dim,
            output_dim=1,
            hidden_sizes=hidden_sizes,
            activation=activation,
            output_activation=None  # 价值网络不需要输出激活
        )
        
        return network
    
    def select_action(self, state: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, Dict]:
        """选择动作"""
        # 将状态移动到正确的设备
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            # 策略网络输出动作
            action = self.policy_network(state_tensor)
            
            # 计算价值
            value = self.value_network(state_tensor)
            
            # 对于连续动作，直接使用网络输出
            action_np = action.cpu().numpy()[0]
            
            info = {
                "value": value.item(),
                "action_mean": action.mean().item(),
                "action_std": action.std().item()
            }
        
        return action_np, info
    
    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """更新网络（简化版）"""
        # 确保所有数据都在正确的设备上
        for key in batch:
            if isinstance(batch[key], torch.Tensor):
                batch[key] = batch[key].to(self.device)
        
        # 这里实现简化的PPO更新逻辑
        states = batch.get("states")
        actions = batch.get("actions")
        returns = batch.get("returns")
        
        if states is None:
            return {}
        
        # 计算策略损失
        actions_pred = self.policy_network(states)
        policy_loss = F.mse_loss(actions_pred, actions)
        
        # 计算价值损失
        values_pred = self.value_network(states)
        value_loss = F.mse_loss(values_pred, returns)
        
        # 总损失
        total_loss = policy_loss + value_loss
        
        # 优化
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()
        
        self.train_step += 1
        
        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "total_loss": total_loss.item(),
            "train_step": self.train_step
        }
    
    def save(self, path: str):
        """保存模型"""
        torch.save({
            'policy_state_dict': self.policy_network.state_dict(),
            'value_state_dict': self.value_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'train_step': self.train_step,
            'device': str(self.device)
        }, path)
    
    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_network.load_state_dict(checkpoint['policy_state_dict'])
        self.value_network.load_state_dict(checkpoint['value_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_step = checkpoint.get('train_step', 0)
    
    def train(self):
        """设置为训练模式"""
        self.training_mode = True
        self.policy_network.train()
        self.value_network.train()
    
    def eval(self):
        """设置为评估模式"""
        self.training_mode = False
        self.policy_network.eval()
        self.value_network.eval()
    
    def get_config(self) -> Dict[str, Any]:
        """获取配置"""
        return {
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "config": self.config,
            "device": str(self.device),
            "train_step": self.train_step
        }