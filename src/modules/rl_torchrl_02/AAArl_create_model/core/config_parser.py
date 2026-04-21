# /workspace/rl_torchrl/AAArl_create_model/core/config_parser.py
import yaml
import json
from typing import Dict, Any, Union, List, Optional
from dataclasses import dataclass, field, asdict, fields


@dataclass
class ModelConfig:
    """模型配置"""
    model_type: str = "mlp"
    model_params: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrainingConfig:
    """训练配置"""
    learning_rate: float = 3e-4
    batch_size: int = 256
    gamma: float = 0.99
    buffer_size: int = 100000
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AlgorithmConfig:
    """算法配置"""
    # PPO参数
    clip_epsilon: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    ppo_epochs: int = 10
    gae_lambda: float = 0.95
    
    # SAC参数
    tau: float = 0.005
    alpha: float = 0.2
    target_entropy: Union[str, float] = "auto"
    reward_scale: float = 1.0
    
    # DQN参数
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: int = 10000
    target_update_freq: int = 1000
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass 
class FullConfig:
    """完整配置"""
    algorithm: str = "ppo"
    state_dim: int = None
    action_dim: int = None
    model_config: ModelConfig = field(default_factory=ModelConfig)
    training_config: TrainingConfig = field(default_factory=TrainingConfig)
    algorithm_config: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "model_config": self.model_config.to_dict(),
            "training_config": self.training_config.to_dict(),
            "algorithm_config": self.algorithm_config.to_dict()
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'FullConfig':
        # 获取基本配置
        algorithm = data.get("algorithm", "ppo")
        state_dim = data.get("state_dim")
        action_dim = data.get("action_dim")
        
        # 处理model_config - 只传递ModelConfig期望的参数
        model_config_data = data.get("model_config", {})
        model_params = model_config_data.get("model_params", {})
        model_config = ModelConfig(
            model_type=model_config_data.get("model_type", "mlp"),
            model_params=model_params
        )
        
        # 处理training_config - 过滤掉TrainingConfig不期望的参数
        training_config_data = data.get("training_config", {})
        # 只提取TrainingConfig类中定义的字段
        training_fields = {f.name for f in fields(TrainingConfig)}
        filtered_training_data = {k: v for k, v in training_config_data.items() if k in training_fields}
        training_config = TrainingConfig(**filtered_training_data)
        
        # 处理algorithm_config
        algorithm_config_data = data.get("algorithm_config", {})
        algorithm_config = AlgorithmConfig(**algorithm_config_data)
        
        return cls(
            algorithm=algorithm,
            state_dim=state_dim,
            action_dim=action_dim,
            model_config=model_config,
            training_config=training_config,
            algorithm_config=algorithm_config
        )


class ConfigParser:
    """配置解析器"""
    
    @staticmethod
    def parse_yaml(yaml_path: str) -> FullConfig:
        with open(yaml_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
        return FullConfig.from_dict(config_dict)
    
    @staticmethod
    def parse_dict(config_dict: Dict[str, Any]) -> FullConfig:
        return FullConfig.from_dict(config_dict)