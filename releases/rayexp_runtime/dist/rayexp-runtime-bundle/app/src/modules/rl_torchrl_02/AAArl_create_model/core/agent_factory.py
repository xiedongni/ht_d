# /workspace/rl_torchrl/AAArl_create_model/core/agent_factory.py
import torch
from typing import Dict, Any, Optional
import warnings

# 尝试导入算法
try:
    from algorithms.ppo_agent import PPOAgent
    from algorithms.sac_agent import SACAgent
    from algorithms.dqn_agent import DQNAgent
    from algorithms.ddpg_agent import DDPGAgent  # 添加这行
    #from algorithms.td3_agent import TD3Agent
    ALGORITHMS_AVAILABLE = True
except ImportError:
    ALGORITHMS_AVAILABLE = False
    warnings.warn("算法模块不可用，请确保algorithms目录存在")


class AgentFactory:
    """强化学习智能体工厂"""
    
    SUPPORTED_ALGORITHMS = ['ppo', 'sac', 'dqn', 'ddpg', 'td3']
    
    @staticmethod
    def create_agent(
        algorithm: str,
        state_dim: int,
        action_dim: int,
        config: Dict[str, Any],
        device: str = "auto"
    ):
        """
        创建强化学习智能体
        
        Args:
            algorithm: 算法名称 (ppo, sac, dqn, ddpg, td3)
            state_dim: 状态维度
            action_dim: 动作维度
            config: 配置字典
            device: 计算设备
            
        Returns:
            强化学习智能体实例
        """
        algorithm = algorithm.lower()
        
        if not ALGORITHMS_AVAILABLE:
            raise ImportError("算法模块不可用，请检查algorithms目录")
        
        if algorithm not in AgentFactory.SUPPORTED_ALGORITHMS:
            raise ValueError(f"不支持的算法: {algorithm}。支持: {AgentFactory.SUPPORTED_ALGORITHMS}")
        
        # 自动选择设备
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print(f"创建 {algorithm.upper()} 智能体，使用设备: {device}")
        
        # 根据算法类型创建智能体
        if algorithm == "ppo":
            return PPOAgent(
                state_dim=state_dim,
                action_dim=action_dim,
                config=config,
                device=device
            )
        elif algorithm == "sac":
            return SACAgent(
                state_dim=state_dim,
                action_dim=action_dim,
                config=config,
                device=device
            )
        elif algorithm == "dqn":
            return DQNAgent(
                state_dim=state_dim,
                action_dim=action_dim,
                config=config,
                device=device
            )
        elif algorithm == "ddpg":
            return DDPGAgent(
                state_dim=state_dim,
                action_dim=action_dim,
                config=config,
                device=device
            )
        elif algorithm == "td3":
            raise NotImplementedError("TD3算法暂未实现")
            # return TD3Agent(
            #     state_dim=state_dim,
            #     action_dim=action_dim,
            #     config=config,
            #     device=device
            # )
    
    @staticmethod
    def create_agent_from_full_config(
        config: Dict[str, Any],
        state_dim: Optional[int] = None,
        action_dim: Optional[int] = None,
        device: str = "auto"
    ):
        """
        从完整配置创建智能体
        
        Args:
            config: 完整配置字典
            state_dim: 状态维度
            action_dim: 动作维度
            device: 计算设备
            
        Returns:
            强化学习智能体实例
        """
        # 提取算法名称
        algorithm = config.get("algorithm", "ppo")
        
        if state_dim is None:
            state_dim = config.get("state_dim")
            if state_dim is None:
                raise ValueError("必须提供state_dim参数或在配置中指定state_dim")
        
        if action_dim is None:
            action_dim = config.get("action_dim")
            if action_dim is None:
                raise ValueError("必须提供action_dim参数或在配置中指定action_dim")
        
        # 创建智能体
        return AgentFactory.create_agent(
            algorithm=algorithm,
            state_dim=state_dim,
            action_dim=action_dim,
            config=config,
            device=device
        )
    
    @staticmethod
    def get_default_config(algorithm: str) -> Dict[str, Any]:
        """获取算法的默认配置"""
        algorithm = algorithm.lower()
        
        if algorithm == "ppo":
            return {
                "algorithm": "ppo",
                "model_config": {
                    "policy_network_type": "mlp",
                    "value_network_type": "mlp",
                    "policy_network_params": {
                        "hidden_sizes": [256, 256],
                        "activation": "relu"
                    },
                    "value_network_params": {
                        "hidden_sizes": [256, 256],
                        "activation": "relu"
                    }
                },
                "training_config": {
                    "learning_rate": 3e-4,
                    "batch_size": 256,
                    "gamma": 0.99,
                    "buffer_size": 100000
                },
                "algorithm_config": {
                    "clip_epsilon": 0.2,
                    "entropy_coef": 0.01,
                    "value_coef": 0.5,
                    "ppo_epochs": 10,
                    "gae_lambda": 0.95
                }
            }
        elif algorithm == "sac":
            return {
                "algorithm": "sac",
                "model_config": {
                    "policy_network_type": "mlp",
                    "value_network_type": "mlp",
                    "policy_network_params": {
                        "hidden_sizes": [256, 256],
                        "activation": "relu"
                    },
                    "value_network_params": {
                        "hidden_sizes": [256, 256],
                        "activation": "relu"
                    }
                },
                "training_config": {
                    "learning_rate": 3e-4,
                    "batch_size": 256,
                    "gamma": 0.99,
                    "buffer_size": 1000000
                },
                "algorithm_config": {
                    "tau": 0.005,
                    "alpha": 0.2,
                    "target_entropy": "auto",
                    "reward_scale": 1.0
                }
            }
        elif algorithm == "dqn":
            return {
                "algorithm": "dqn",
                "model_config": {
                    "q_network_type": "mlp",
                    "q_network_params": {
                        "hidden_sizes": [256, 256],
                        "activation": "relu"
                    },
                    "action_space": "discrete"
                },
                "training_config": {
                    "learning_rate": 1e-4,
                    "batch_size": 32,
                    "gamma": 0.99,
                    "buffer_size": 100000
                },
                "algorithm_config": {
                    "epsilon_start": 1.0,
                    "epsilon_end": 0.01,
                    "epsilon_decay": 10000,
                    "target_update_freq": 1000,
                    "tau": 1.0
                }
            }
        elif algorithm == "ddpg":
            return {
                "algorithm": "ddpg",
                "model_config": {
                    "policy_network_type": "mlp",
                    "value_network_type": "mlp",
                    "policy_network_params": {
                        "hidden_sizes": [256, 256],
                        "activation": "relu",
                        "output_activation": "tanh"
                    },
                    "value_network_params": {
                        "hidden_sizes": [256, 256],
                        "activation": "relu"
                    }
                },
                "training_config": {
                    "learning_rate": 1e-4,
                    "batch_size": 128,
                    "gamma": 0.99,
                    "buffer_size": 1000000
                },
                "algorithm_config": {
                    "tau": 0.005,
                    "policy_noise": 0.2,
                    "noise_clip": 0.5,
                    "policy_freq": 2,
                    "exploration_noise": 0.1
                }
            }
        else:
            raise ValueError(f"不支持的算法: {algorithm}")