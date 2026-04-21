# /workspace/rl_torchrl/AAArl_create_model/core/base_agent.py
import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import warnings


class BaseRLAgent(ABC):
    """强化学习智能体的抽象基类"""
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: Dict[str, Any],
        device: str = "auto"
    ):
        """
        初始化智能体
        
        Args:
            state_dim: 状态维度
            action_dim: 动作维度
            config: 配置字典
            device: 计算设备 ('auto', 'cuda', 'cpu')
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config
        
        # 设备设置
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        # 提取配置
        self.model_config = config.get("model_config", {})
        self.training_config = config.get("training_config", {})
        self.algorithm_config = config.get("algorithm_config", {})
        self.data_config = config.get("data_config", {})
        
        # 训练参数
        self.gamma = self.training_config.get("gamma", 0.99)
        self.learning_rate = self.training_config.get("learning_rate", 3e-4)
        self.batch_size = self.training_config.get("batch_size", 256)
        
        # 训练状态
        self.training_mode = True
        self.train_step = 0
        self.episode = 0
        self.total_updates = 0
        
        # 初始化网络
        self._init_networks()
        
        # 初始化优化器
        self._init_optimizers()
    
    @abstractmethod
    def _init_networks(self):
        """初始化神经网络（由子类实现）"""
        pass
    
    @abstractmethod
    def _init_optimizers(self):
        """初始化优化器（由子类实现）"""
        pass
    
    @abstractmethod
    def select_action(
        self, 
        state: np.ndarray, 
        deterministic: bool = False
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        选择动作
        
        Args:
            state: 当前状态
            deterministic: 是否使用确定性策略
            
        Returns:
            action: 选择的动作
            info: 附加信息
        """
        pass
    
    @abstractmethod
    def update(self, batch: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, float]:
        """
        更新智能体参数
        
        Args:
            batch: 训练批次数据
            
        Returns:
            训练统计信息字典
        """
        pass
    
    def store_transition(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        info: Dict[str, Any] = None
    ):
        """
        存储转移经验
        
        Args:
            state: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            next_state: 下一个状态
            done: 是否终止
            info: 附加信息
        """
        pass
    
    @abstractmethod
    def save(self, path: str):
        """保存模型到文件"""
        pass
    
    @abstractmethod
    def load(self, path: str):
        """从文件加载模型"""
        pass
    
    def train_mode(self):
        """设置为训练模式"""
        self.training_mode = True
        for module in self._get_trainable_modules():
            module.train()
    
    def eval_mode(self):
        """设置为评估模式"""
        self.training_mode = False
        for module in self._get_trainable_modules():
            module.eval()
    
    def _get_trainable_modules(self) -> List[nn.Module]:
        """获取所有可训练模块"""
        trainable_modules = []
        for attr_name in dir(self):
            attr = getattr(self, attr_name)
            if isinstance(attr, nn.Module):
                trainable_modules.append(attr)
        return trainable_modules
    
    def get_config(self) -> Dict[str, Any]:
        """获取智能体配置"""
        return {
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "model_config": self.model_config,
            "training_config": self.training_config,
            "algorithm_config": self.algorithm_config,
            "data_config": self.data_config,
            "device": str(self.device)
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """获取智能体统计信息"""
        return {
            "train_step": self.train_step,
            "episode": self.episode,
            "total_updates": self.total_updates,
            "training_mode": self.training_mode
        }
    
    def _synchronize_devices(self):
        """确保所有模块在正确的设备上"""
        for module in self._get_trainable_modules():
            module.to(self.device)