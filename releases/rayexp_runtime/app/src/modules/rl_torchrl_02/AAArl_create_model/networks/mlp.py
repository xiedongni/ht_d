# /workspace/rl_torchrl/AAArl_create_model/networks/mlp.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, List, Optional, Tuple, Union, Callable
import math

from .base_network import BaseNetwork, PolicyNetwork, ValueNetwork, QNetwork, GaussianPolicy


class MLPNetwork(BaseNetwork):
    """多层感知机网络"""
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_sizes: List[int] = [256, 256],
        activation: str = "relu",
        output_activation: str = None,
        dropout_rate: Union[float, List[float]] = 0.0,
        layer_norm: bool = False,
        batch_norm: bool = False,
        initialization: str = "xavier",
        use_bias: bool = True,
        residual: bool = False,
        **kwargs
    ):
        # 首先初始化BaseNetwork以设置基本属性
        super().__init__(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_sizes=hidden_sizes,
            activation=activation,
            output_activation=output_activation,
            dropout_rate=dropout_rate,
            layer_norm=layer_norm,
            batch_norm=batch_norm,
            initialization=initialization,
            use_bias=use_bias,
            residual=residual,
            **kwargs
        )
        
        # 将参数存储为实例属性
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_sizes = hidden_sizes
        self.activation = activation
        self.output_activation = output_activation
        self.dropout_rate = dropout_rate
        self.layer_norm = layer_norm
        self.batch_norm = batch_norm
        self.initialization = initialization
        self.use_bias = use_bias
        self.residual = residual
        
        # 验证并处理参数
        self._validate_and_process_params()
        
        # 构建网络层
        self.layers = self._build_layers()
        
        # 初始化权重
        if initialization:
            self.initialize_weights(initialization)
    
    def _validate_and_process_params(self):
        """验证和处理参数"""
        # 验证输入输出维度
        if self.input_dim <= 0:
            raise ValueError(f"输入维度必须为正数: {self.input_dim}")
        
        if self.output_dim <= 0:
            raise ValueError(f"输出维度必须为正数: {self.output_dim}")
        
        # 处理dropout率
        if isinstance(self.dropout_rate, (int, float)):
            # 如果是单个值，扩展到所有层
            self.dropout_rate = [float(self.dropout_rate)] * (len(self.hidden_sizes) + 1)
        elif isinstance(self.dropout_rate, list):
            # 如果列表长度不够，用0填充
            if len(self.dropout_rate) < len(self.hidden_sizes) + 1:
                self.dropout_rate = self.dropout_rate + [0.0] * (len(self.hidden_sizes) + 1 - len(self.dropout_rate))
        else:
            raise TypeError(f"dropout_rate必须是float或list, 而不是 {type(self.dropout_rate)}")
    
    def _build_layers(self) -> nn.Module:
        """构建网络层"""
        layers = []
        prev_size = self.input_dim
        
        # 构建隐藏层
        for i, size in enumerate(self.hidden_sizes):
            # 线性层
            linear_layer = nn.Linear(prev_size, size, bias=self.use_bias)
            layers.append(linear_layer)
            
            # 批归一化
            if self.batch_norm:
                layers.append(nn.BatchNorm1d(size))
            
            # 激活函数
            activation_layer = self.get_activation_fn(self.activation)
            layers.append(activation_layer)
            
            # 层归一化
            if self.layer_norm:
                layers.append(nn.LayerNorm(size))
            
            # Dropout
            if self.dropout_rate[i] > 0:
                layers.append(nn.Dropout(self.dropout_rate[i]))
            
            prev_size = size
        
        # 输出层
        output_layer = nn.Linear(prev_size, self.output_dim, bias=self.use_bias)
        layers.append(output_layer)
        
        # 输出激活函数
        if self.output_activation:
            output_activation_layer = self.get_activation_fn(self.output_activation)
            layers.append(output_activation_layer)
        
        return nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        # 确保输入是2D (batch_size, features)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        elif x.dim() > 2:
            x = x.view(x.size(0), -1)
        
        return self.layers(x)


class MLPPolicy(MLPNetwork, PolicyNetwork):
    """MLP策略网络"""
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_sizes: List[int] = [256, 256],
        activation: str = "relu",
        output_activation: str = "tanh",
        dropout_rate: Union[float, List[float]] = 0.0,
        layer_norm: bool = False,
        batch_norm: bool = False,
        initialization: str = "xavier",
        action_space: str = "continuous",
        log_std_min: float = -20,
        log_std_max: float = 2,
        action_low: float = -1.0,
        action_high: float = 1.0,
        **kwargs
    ):
        # 先初始化MLPNetwork
        MLPNetwork.__init__(
            self,
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_sizes=hidden_sizes,
            activation=activation,
            output_activation=output_activation,
            dropout_rate=dropout_rate,
            layer_norm=layer_norm,
            batch_norm=batch_norm,
            initialization=initialization,
            **kwargs
        )
        
        # 然后初始化PolicyNetwork
        PolicyNetwork.__init__(
            self,
            action_space=action_space,
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            action_low=action_low,
            action_high=action_high,
            **kwargs
        )
    
    def get_action_distribution(self, x: torch.Tensor) -> torch.distributions.Distribution:
        """获取动作分布"""
        logits = self.forward(x)
        
        if self.action_space == 'discrete':
            # 离散动作：分类分布
            probs = F.softmax(logits, dim=-1)
            return torch.distributions.Categorical(probs=probs)
        else:
            # 连续动作：高斯分布
            mean = logits
            log_std = torch.zeros_like(mean)
            std = torch.exp(torch.clamp(log_std, self.log_std_min, self.log_std_max))
            return torch.distributions.Normal(mean, std)


class MLPValue(MLPNetwork, ValueNetwork):
    """MLP价值网络"""
    
    def __init__(
        self,
        input_dim: int,
        hidden_sizes: List[int] = [256, 256],
        activation: str = "relu",
        dropout_rate: Union[float, List[float]] = 0.0,
        layer_norm: bool = False,
        batch_norm: bool = False,
        initialization: str = "xavier",
        **kwargs
    ):
        # 价值网络输出维度固定为1
        output_dim = 1
        
        # 调用父类初始化
        super().__init__(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_sizes=hidden_sizes,
            activation=activation,
            output_activation=None,  # 价值网络通常不需要输出激活
            dropout_rate=dropout_rate,
            layer_norm=layer_norm,
            batch_norm=batch_norm,
            initialization=initialization,
            **kwargs
        )


class MLPQ(MLPNetwork, QNetwork):
    """MLP Q网络（状态-动作价值网络）"""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_sizes: List[int] = [256, 256],
        activation: str = "relu",
        dropout_rate: Union[float, List[float]] = 0.0,
        layer_norm: bool = False,
        batch_norm: bool = False,
        initialization: str = "xavier",
        **kwargs
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Q网络输入为状态+动作
        input_dim = state_dim + action_dim
        
        # Q网络输出维度为1
        output_dim = 1
        
        # 调用父类初始化
        super().__init__(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_sizes=hidden_sizes,
            activation=activation,
            output_activation=None,  # Q网络不需要输出激活
            dropout_rate=dropout_rate,
            layer_norm=layer_norm,
            batch_norm=batch_norm,
            initialization=initialization,
            **kwargs
        )
    
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        # 拼接状态和动作
        x = torch.cat([state, action], dim=-1)
        return super().forward(x)


class GaussianMLPPolicy(PolicyNetwork):
    """高斯MLP策略网络 - 独立实现版本"""
    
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
        # 初始化PolicyNetwork
        PolicyNetwork.__init__(
            self,
            action_space='continuous',
            log_std_min=log_std_min,
            log_std_max=log_std_max,
            action_low=action_low,
            action_high=action_high,
            **kwargs
        )
        
        # 存储参数
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_sizes = hidden_sizes
        self.activation = activation
        self.dropout_rate = dropout_rate
        self.layer_norm = layer_norm
        self.batch_norm = batch_norm
        self.initialization = initialization
        self.fixed_log_std = fixed_log_std
        
        # 处理dropout率
        if isinstance(self.dropout_rate, (int, float)):
            self.dropout_rate = [float(self.dropout_rate)] * (len(self.hidden_sizes) + 1)
        elif isinstance(self.dropout_rate, list):
            if len(self.dropout_rate) < len(self.hidden_sizes) + 1:
                self.dropout_rate = self.dropout_rate + [0.0] * (len(self.hidden_sizes) + 1 - len(self.dropout_rate))
        
        # 构建网络
        self.mean_network = self._build_network()
        self.log_std_network = self._build_network()
        
        # 初始化权重
        if initialization:
            self.initialize_weights(initialization)
    
    def _build_network(self) -> nn.Sequential:
        """构建网络"""
        layers = []
        prev_size = self.input_dim
        
        # 隐藏层
        for i, size in enumerate(self.hidden_sizes):
            # 线性层
            layers.append(nn.Linear(prev_size, size))
            
            # 批归一化
            if self.batch_norm:
                layers.append(nn.BatchNorm1d(size))
            
            # 激活函数
            activation_fn = self.get_activation_fn(self.activation)
            layers.append(activation_fn)
            
            # 层归一化
            if self.layer_norm:
                layers.append(nn.LayerNorm(size))
            
            # Dropout
            if self.dropout_rate[i] > 0:
                layers.append(nn.Dropout(self.dropout_rate[i]))
            
            prev_size = size
        
        # 输出层
        layers.append(nn.Linear(prev_size, self.output_dim))
        
        return nn.Sequential(*layers)
    
    def get_action_distribution(self, x: torch.Tensor) -> torch.distributions.Normal:
        """获取动作分布"""
        mean = self.mean_network(x)
        log_std = self.log_std_network(x)
        
        # 处理log标准差
        if self.fixed_log_std is not None:
            log_std = torch.ones_like(mean) * self.fixed_log_std
        else:
            log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        
        std = torch.exp(log_std)
        
        return torch.distributions.Normal(mean, std)
    
    def forward(self, x: torch.Tensor, deterministic: bool = False, 
               with_logprob: bool = True, action: Optional[torch.Tensor] = None):
        """
        前向传播
        
        Args:
            x: 输入状态
            deterministic: 是否使用确定性策略
            with_logprob: 是否计算log概率
            action: 可选的动作（用于计算该动作的概率）
            
        Returns:
            action: 动作
            log_prob: log概率
            mean: 均值
        """
        dist = self.get_action_distribution(x)
        
        if action is not None:
            # 计算给定动作的log概率
            log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
            # 调整tanh变换
            log_prob = log_prob - torch.log(1 - torch.tanh(action).pow(2) + 1e-6).sum(dim=-1, keepdim=True)
            return action, log_prob, dist.mean
        
        if deterministic:
            action = dist.mean
            action_tanh = torch.tanh(action)
            return action_tanh, None, dist.mean
        else:
            action = dist.rsample() if hasattr(dist, 'rsample') else dist.sample()
            action_tanh = torch.tanh(action)
            
            if with_logprob:
                log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
                log_prob = log_prob - torch.log(1 - action_tanh.pow(2) + 1e-6).sum(dim=-1, keepdim=True)
                return action_tanh, log_prob, dist.mean
            else:
                return action_tanh, None, dist.mean
    
    def initialize_weights(self, initialization: str = "xavier", gain: float = 1.0):
        """初始化权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                if initialization == "xavier":
                    nn.init.xavier_uniform_(module.weight, gain=gain)
                elif initialization == "xavier_normal":
                    nn.init.xavier_normal_(module.weight, gain=gain)
                elif initialization == "he":
                    nn.init.kaiming_uniform_(module.weight, nonlinearity='relu')
                elif initialization == "he_normal":
                    nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                elif initialization == "orthogonal":
                    nn.init.orthogonal_(module.weight, gain=gain)
                elif initialization == "normal":
                    nn.init.normal_(module.weight, mean=0.0, std=0.01)
                elif initialization == "uniform":
                    nn.init.uniform_(module.weight, a=-0.1, b=0.1)
                elif initialization == "zeros":
                    nn.init.zeros_(module.weight)
                elif initialization == "ones":
                    nn.init.ones_(module.weight)
                else:
                    raise ValueError(f"不支持的初始化方法: {initialization}")
                
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
    
    def get_activation_fn(self, activation: str) -> nn.Module:
        """获取激活函数"""
        activation_fns = {
            "relu": nn.ReLU(),
            "leaky_relu": nn.LeakyReLU(0.2),
            "tanh": nn.Tanh(),
            "sigmoid": nn.Sigmoid(),
            "softmax": nn.Softmax(dim=-1),
            "log_softmax": nn.LogSoftmax(dim=-1),
            "elu": nn.ELU(),
            "selu": nn.SELU(),
            "gelu": nn.GELU(),
            "swish": nn.SiLU(),
            "silu": nn.SiLU(),
            "mish": nn.Mish(),
            "none": nn.Identity(),
            "identity": nn.Identity(),
            None: nn.Identity()
        }
        
        if activation.lower() not in activation_fns:
            raise ValueError(f"不支持的激活函数: {activation}。可用选项: {list(activation_fns.keys())}")
        
        return activation_fns[activation.lower()]


# 添加简单的残差块类
class ResidualBlock(nn.Module):
    """简单的残差块"""
    
    def __init__(self, hidden_size, activation="relu", dropout_rate=0.0):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.activation = nn.ReLU() if activation == "relu" else nn.Tanh()
        self.dropout = nn.Dropout(dropout_rate)
        
    def forward(self, x):
        identity = x
        out = self.fc1(x)
        out = self.activation(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.activation(out)
        out = self.dropout(out)
        return out + identity
    """残差块"""
    
    def __init__(self, hidden_size, activation="relu", dropout_rate=0.0):
        super().__init__()
        self.linear1 = nn.Linear(hidden_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, hidden_size)
        self.activation = nn.ReLU() if activation == "relu" else getattr(nn, activation)()
        self.dropout = nn.Dropout(dropout_rate)
        
    def forward(self, x):
        identity = x
        out = self.linear1(x)
        out = self.activation(out)
        out = self.dropout(out)
        out = self.linear2(out)
        out = self.activation(out)
        out = self.dropout(out)
        return out + identity