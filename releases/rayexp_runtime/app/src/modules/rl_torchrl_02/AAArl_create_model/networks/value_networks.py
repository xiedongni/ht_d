# /workspace/rl_torchrl/AAArl_create_model/networks/value_networks.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

from .mlp import MLPNetwork


class QNetwork(nn.Module):
    """Q网络（状态-动作价值网络）"""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_sizes: list = [256, 256],
        activation: str = "relu",
        dropout_rate: float = 0.0,
        layer_norm: bool = False
    ):
        super().__init__()
        # 将状态和动作连接作为输入
        self.net = MLPNetwork(
            input_dim=state_dim + action_dim,
            output_dim=1,
            hidden_sizes=hidden_sizes,
            activation=activation,
            dropout_rate=dropout_rate,
            layer_norm=layer_norm
        )
    
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state, action], dim=-1)
        return self.net(x)


class DoubleQNetwork(nn.Module):
    """双Q网络（用于SAC、TD3等）"""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_sizes: list = [256, 256],
        activation: str = "relu",
        dropout_rate: float = 0.0,
        layer_norm: bool = False
    ):
        super().__init__()
        self.q1_net = QNetwork(state_dim, action_dim, hidden_sizes, activation, dropout_rate, layer_norm)
        self.q2_net = QNetwork(state_dim, action_dim, hidden_sizes, activation, dropout_rate, layer_norm)
    
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q1 = self.q1_net(state, action)
        q2 = self.q2_net(state, action)
        return q1, q2


class DuelingQNetwork(nn.Module):
    """决斗Q网络（Dueling DQN）"""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_sizes: list = [256, 256],
        activation: str = "relu",
        dropout_rate: float = 0.0,
        layer_norm: bool = False
    ):
        super().__init__()
        # 状态价值流
        self.value_stream = MLPNetwork(
            input_dim=state_dim,
            output_dim=1,
            hidden_sizes=hidden_sizes,
            activation=activation,
            dropout_rate=dropout_rate,
            layer_norm=layer_norm
        )
        
        # 优势流
        self.advantage_stream = MLPNetwork(
            input_dim=state_dim,
            output_dim=action_dim,
            hidden_sizes=hidden_sizes,
            activation=activation,
            dropout_rate=dropout_rate,
            layer_norm=layer_norm
        )
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        value = self.value_stream(state)
        advantage = self.advantage_stream(state)
        
        # Q(s,a) = V(s) + A(s,a) - mean(A(s,a))
        q_values = value + advantage - advantage.mean(dim=-1, keepdim=True)
        
        return q_values