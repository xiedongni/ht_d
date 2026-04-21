# /workspace/rl_torchrl/AAArl_create_model/networks/mlp_fixed.py
"""
修复版本的MLP网络，解决继承问题
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Union, Dict, Any, Tuple
import math

# 重新实现基础的MLPNetwork，避免复杂的继承
class FixedMLPNetwork(nn.Module):
    """修复的MLP网络"""
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_sizes: List[int] = [256, 256],
        activation: str = "relu",
        output_activation: Optional[str] = None,
        dropout_rate: Union[float, List[float]] = 0.0,
        layer_norm: bool = False,
        batch_norm: bool = False,
        initialization: str = "xavier",
        use_bias: bool = True,
        **kwargs
    ):
        super().__init__()
        
        # 存储参数
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_sizes = hidden_sizes
        self.activation = activation
        self.output_activation = output_activation
        
        # 处理dropout_rate
        if isinstance(dropout_rate, (int, float)):
            self.dropout_rate = [float(dropout_rate)] * (len(hidden_sizes) + 1)
        elif isinstance(dropout_rate, list):
            self.dropout_rate = dropout_rate
            if len(self.dropout_rate) < len(hidden_sizes) + 1:
                self.dropout_rate.extend([0.0] * (len(hidden_sizes) + 1 - len(self.dropout_rate)))
        else:
            self.dropout_rate = [0.0] * (len(hidden_sizes) + 1)
        
        self.layer_norm = layer_norm
        self.batch_norm = batch_norm
        self.initialization = initialization
        self.use_bias = use_bias
        
        # 构建网络
        self.layers = self._build_layers()
        
        # 初始化权重
        self._initialize_weights()
    
    def _build_layers(self) -> nn.Sequential:
        """构建网络层"""
        layers = []
        prev_size = self.input_dim
        
        # 隐藏层
        for i, size in enumerate(self.hidden_sizes):
            # 线性层
            layers.append(nn.Linear(prev_size, size, bias=self.use_bias))
            
            # 批归一化
            if self.batch_norm:
                layers.append(nn.BatchNorm1d(size))
            
            # 激活函数
            layers.append(self._get_activation(self.activation))
            
            # 层归一化
            if self.layer_norm:
                layers.append(nn.LayerNorm(size))
            
            # Dropout
            if self.dropout_rate[i] > 0:
                layers.append(nn.Dropout(self.dropout_rate[i]))
            
            prev_size = size
        
        # 输出层
        layers.append(nn.Linear(prev_size, self.output_dim, bias=self.use_bias))
        
        # 输出激活函数
        if self.output_activation:
            layers.append(self._get_activation(self.output_activation))
        
        return nn.Sequential(*layers)
    
    def _get_activation(self, activation: str) -> nn.Module:
        """获取激活函数"""
        activations = {
            "relu": nn.ReLU(),
            "leaky_relu": nn.LeakyReLU(0.2),
            "tanh": nn.Tanh(),
            "sigmoid": nn.Sigmoid(),
            "softmax": nn.Softmax(dim=-1),
            "gelu": nn.GELU(),
            "silu": nn.SiLU(),
            "none": nn.Identity(),
        }
        return activations.get(activation.lower(), nn.ReLU())
    
    def _initialize_weights(self):
        """初始化权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                if self.initialization == "xavier":
                    nn.init.xavier_uniform_(module.weight)
                elif self.initialization == "he":
                    nn.init.kaiming_uniform_(module.weight, nonlinearity='relu')
                elif self.initialization == "orthogonal":
                    nn.init.orthogonal_(module.weight)
                else:
                    nn.init.normal_(module.weight, mean=0.0, std=0.01)
                
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        return self.layers(x)


class FixedGaussianMLPPolicy(FixedMLPNetwork):
    """修复的高斯MLP策略网络"""
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_sizes: List[int] = [256, 256],
        activation: str = "relu",
        dropout_rate: Union[float, List[float]] = 0.0,
        layer_norm: bool = False,
        batch_norm: bool = False,
        initialization: str = "xavier",
        log_std_min: float = -20,
        log_std_max: float = 2,
        action_low: float = -1.0,
        action_high: float = 1.0,
        fixed_log_std: Optional[float] = None,
        **kwargs
    ):
        # 保存高斯策略参数
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.action_low = action_low
        self.action_high = action_high
        self.fixed_log_std = fixed_log_std
        
        # 调用父类初始化（输出维度为2倍，用于均值和log_std）
        super().__init__(
            input_dim=input_dim,
            output_dim=output_dim * 2,
            hidden_sizes=hidden_sizes,
            activation=activation,
            output_activation=None,  # 高斯策略不需要输出激活
            dropout_rate=dropout_rate,
            layer_norm=layer_norm,
            batch_norm=batch_norm,
            initialization=initialization,
            **kwargs
        )
        
        # 设置动作维度
        self.action_dim = output_dim
    
    def forward(self, x: torch.Tensor, deterministic: bool = False, 
               with_logprob: bool = True, action: Optional[torch.Tensor] = None):
        """
        前向传播
        
        Args:
            x: 输入状态
            deterministic: 是否确定性策略
            with_logprob: 是否计算log概率
            action: 可选的动作（用于计算该动作的概率）
            
        Returns:
            action: 动作
            log_prob: log概率
            mean: 均值
        """
        # 网络输出
        net_output = super().forward(x)
        
        # 分割均值和log标准差
        mean, log_std = torch.chunk(net_output, 2, dim=-1)
        
        # 处理log标准差
        if self.fixed_log_std is not None:
            log_std = torch.ones_like(mean) * self.fixed_log_std
        else:
            log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        
        std = torch.exp(log_std)
        
        # 如果提供了动作，计算其log概率
        if action is not None:
            normal = torch.distributions.Normal(mean, std)
            log_prob = normal.log_prob(action).sum(dim=-1, keepdim=True)
            # 调整tanh变换
            log_prob = log_prob - torch.log(1 - torch.tanh(action).pow(2) + 1e-6).sum(dim=-1, keepdim=True)
            return action, log_prob, mean
        
        # 采样动作
        if deterministic:
            action_tanh = torch.tanh(mean)
            return action_tanh, None, mean
        else:
            normal = torch.distributions.Normal(mean, std)
            action = normal.rsample()
            action_tanh = torch.tanh(action)
            
            if with_logprob:
                log_prob = normal.log_prob(action).sum(dim=-1, keepdim=True)
                log_prob = log_prob - torch.log(1 - action_tanh.pow(2) + 1e-6).sum(dim=-1, keepdim=True)
                return action_tanh, log_prob, mean
            else:
                return action_tanh, None, mean