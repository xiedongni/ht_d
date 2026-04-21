# /workspace/rl_torchrl/AAArl_create_model/networks/base_network.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Tuple, Union, Callable
import math
import numpy as np


class BaseNetwork(nn.Module, ABC):
    """神经网络基类"""
    
    def __init__(self, **kwargs):
        """
        初始化基础网络
        
        Args:
            **kwargs: 网络配置参数
        """
        super().__init__()
        self.config = kwargs.copy()
        
        # 存储输入输出维度
        self.input_dim = kwargs.get('input_dim')
        self.output_dim = kwargs.get('output_dim')
        
    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量
            
        Returns:
            输出张量
        """
        raise NotImplementedError("子类必须实现forward方法")
    
    def get_num_params(self) -> int:
        """
        获取参数数量
        
        Returns:
            可训练参数数量
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def initialize_weights(self, initialization: str = "xavier", gain: float = 1.0):
        """
        初始化权重
        
        Args:
            initialization: 初始化方法 ('xavier', 'he', 'orthogonal', 'normal', 'uniform')
            gain: 增益系数
        """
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
            
            elif isinstance(module, nn.Conv2d):
                if initialization == "xavier":
                    nn.init.xavier_uniform_(module.weight, gain=gain)
                elif initialization == "he":
                    nn.init.kaiming_uniform_(module.weight, nonlinearity='relu')
                elif initialization == "orthogonal":
                    nn.init.orthogonal_(module.weight, gain=gain)
                else:
                    nn.init.normal_(module.weight, mean=0.0, std=0.01)
                
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)
            
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)
            
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1.0)
                nn.init.constant_(module.bias, 0.0)
    
    @staticmethod
    def get_activation_fn(activation: str) -> nn.Module:
        """
        获取激活函数
        
        Args:
            activation: 激活函数名称
            
        Returns:
            激活函数模块
        """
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
    
    @staticmethod
    def get_activation_class(activation: str) -> nn.Module:
        """
        获取激活函数类（用于构建Sequential）
        
        Args:
            activation: 激活函数名称
            
        Returns:
            激活函数类
        """
        activation_classes = {
            "relu": nn.ReLU,
            "leaky_relu": nn.LeakyReLU,
            "tanh": nn.Tanh,
            "sigmoid": nn.Sigmoid,
            "softmax": nn.Softmax,
            "log_softmax": nn.LogSoftmax,
            "elu": nn.ELU,
            "selu": nn.SELU,
            "gelu": nn.GELU,
            "swish": nn.SiLU,
            "silu": nn.SiLU,
            "mish": nn.Mish,
            "none": nn.Identity,
            "identity": nn.Identity,
        }
        
        if activation.lower() not in activation_classes:
            raise ValueError(f"不支持的激活函数: {activation}。可用选项: {list(activation_classes.keys())}")
        
        return activation_classes[activation.lower()]
    
    def summary(self) -> Dict[str, Any]:
        """
        获取网络摘要
        
        Returns:
            网络摘要字典
        """
        total_params = self.get_num_params()
        trainable_params = total_params
        
        # 计算各层参数
        layer_info = []
        for name, module in self.named_modules():
            if name == "":
                continue
                
            num_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
            if num_params > 0:
                layer_info.append({
                    "name": name,
                    "type": module.__class__.__name__,
                    "params": num_params,
                    "shape": str([p.shape for p in module.parameters()])
                })
        
        return {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "layers": layer_info,
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "config": self.config
        }
    
    def print_summary(self):
        """打印网络摘要"""
        summary = self.summary()
        print("=" * 80)
        print(f"网络架构: {self.__class__.__name__}")
        print(f"输入维度: {summary['input_dim']}")
        print(f"输出维度: {summary['output_dim']}")
        print(f"总参数数: {summary['total_params']:,}")
        print(f"可训练参数: {summary['trainable_params']:,}")
        print("-" * 80)
        
        if summary["layers"]:
            print("层详细信息:")
            for layer in summary["layers"]:
                print(f"  {layer['name']:20s} | {layer['type']:15s} | {layer['params']:8,d} 参数")
        print("=" * 80)
    
    def to_device(self, device: Union[str, torch.device]):
        """
        移动网络到指定设备
        
        Args:
            device: 目标设备
        """
        if isinstance(device, str):
            device = torch.device(device)
        self.to(device)
    
    def save(self, path: str):
        """
        保存网络
        
        Args:
            path: 保存路径
        """
        torch.save({
            'state_dict': self.state_dict(),
            'config': self.config,
            'class_name': self.__class__.__name__
        }, path)
    
    @classmethod
    def load(cls, path: str, device: str = None):
        """
        加载网络
        
        Args:
            path: 加载路径
            device: 设备
            
        Returns:
            加载的网络实例
        """
        checkpoint = torch.load(path, map_location=device)
        
        # 创建网络实例
        network = cls(**checkpoint['config'])
        network.load_state_dict(checkpoint['state_dict'])
        
        if device:
            network.to_device(device)
        
        return network


class PolicyNetwork(BaseNetwork, ABC):
    """策略网络基类"""
    
    def __init__(self, **kwargs):
        """
        初始化策略网络
        
        Args:
            **kwargs: 网络配置参数
        """
        super().__init__(**kwargs)
        
        # 策略网络特定参数
        self.action_space = kwargs.get('action_space', 'continuous')
        self.log_std_min = kwargs.get('log_std_min', -20)
        self.log_std_max = kwargs.get('log_std_max', 2)
        
        # 动作边界
        self.action_low = kwargs.get('action_low', -1.0)
        self.action_high = kwargs.get('action_high', 1.0)
    
    @abstractmethod
    def get_action_distribution(self, x: torch.Tensor) -> torch.distributions.Distribution:
        """
        获取动作分布
        
        Args:
            x: 输入状态
            
        Returns:
            动作分布
        """
        raise NotImplementedError("子类必须实现get_action_distribution方法")
    
    def forward(self, x: torch.Tensor, deterministic: bool = False, 
               with_logprob: bool = True) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        前向传播
        
        Args:
            x: 输入状态
            deterministic: 是否使用确定性策略
            with_logprob: 是否计算log概率
            
        Returns:
            action: 动作
            log_prob: log概率
        """
        dist = self.get_action_distribution(x)
        
        if deterministic:
            if hasattr(dist, 'mean'):
                action = dist.mean
            elif hasattr(dist, 'mode'):
                action = dist.mode
            else:
                action = dist.sample()
            log_prob = None
        else:
            action = dist.rsample() if hasattr(dist, 'rsample') else dist.sample()
            log_prob = dist.log_prob(action) if with_logprob else None
            
            # 对于连续动作，可能需要调整log概率
            if self.action_space == 'continuous' and hasattr(dist, 'has_rsample') and log_prob is not None:
                # 确保log概率是正确的
                log_prob = log_prob.sum(dim=-1, keepdim=True)
        
        # 限制动作范围
        if self.action_space == 'continuous':
            action = torch.tanh(action)  # 假设动作在[-1, 1]范围内
            if log_prob is not None:
                # 调整log概率以适应tanh变换
                log_prob = log_prob - torch.log(1 - action.pow(2) + 1e-6).sum(dim=-1, keepdim=True)
            
            # 缩放到指定范围
            action = (action + 1) * (self.action_high - self.action_low) / 2 + self.action_low
        
        return action, log_prob


class ValueNetwork(BaseNetwork, ABC):
    """价值网络基类"""
    
    def __init__(self, **kwargs):
        """
        初始化价值网络
        
        Args:
            **kwargs: 网络配置参数
        """
        super().__init__(**kwargs)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入状态
            
        Returns:
            价值估计
        """
        raise NotImplementedError("子类必须实现forward方法")


class QNetwork(ValueNetwork, ABC):
    """Q网络基类（状态-动作价值网络）"""
    
    def __init__(self, **kwargs):
        """
        初始化Q网络
        
        Args:
            **kwargs: 网络配置参数
        """
        super().__init__(**kwargs)
    
    @abstractmethod
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            state: 状态
            action: 动作
            
        Returns:
            Q值估计
        """
        raise NotImplementedError("子类必须实现forward方法")


class GaussianPolicy(PolicyNetwork, ABC):
    """高斯策略网络基类"""
    
    def __init__(self, **kwargs):
        """
        初始化高斯策略网络
        
        Args:
            **kwargs: 网络配置参数
        """
        super().__init__(**kwargs)
        
    @abstractmethod
    def get_action_distribution(self, x: torch.Tensor) -> torch.distributions.Normal:
        """
        获取高斯动作分布
        
        Args:
            x: 输入状态
            
        Returns:
            高斯分布
        """
        pass