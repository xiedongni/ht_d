# /workspace/rl_torchrl/AAArl_create_model/networks/__init__.py
from .base_network import BaseNetwork, PolicyNetwork, ValueNetwork, QNetwork, GaussianPolicy
from .mlp import (
    MLPNetwork, 
    MLPPolicy, 
    MLPValue, 
    MLPQ, 
    GaussianMLPPolicy,
    ResidualBlock
)
from .value_networks import QNetwork, DoubleQNetwork, DuelingQNetwork
from .custom_networks import (
    UNetWrapper,
    GANWrapper,
    TransformerNetwork,
    EnsembleNetwork,
    MultiHeadNetwork,
    AttentionMLP,
    ResidualMLP
)

__all__ = [
    # 基础网络类
    'BaseNetwork',
    'PolicyNetwork',
    'ValueNetwork',
    'QNetwork',
    'GaussianPolicy',
    
    # MLP网络
    'MLPNetwork',
    'MLPPolicy',
    'MLPValue',
    'MLPQ',
    'GaussianMLPPolicy',
    'ResidualBlock',
    
    # 价值网络
    'QNetwork',
    'DoubleQNetwork',
    'DuelingQNetwork',
    
    # 自定义网络
    'UNetWrapper',
    'GANWrapper',
    'TransformerNetwork',
    'EnsembleNetwork',
    'MultiHeadNetwork',
    'AttentionMLP',
    'ResidualMLP'
]