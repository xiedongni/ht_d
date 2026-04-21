# /workspace/rl_torchrl/AAArl_create_model/core/network_factory.py
import torch
import torch.nn as nn
from typing import Dict, Any, Optional, Union, List
import warnings


try:
    from networks.mlp import MLPNetwork, GaussianMLPPolicy, MLPValue, MLPQ
    from networks.custom_networks import TransformerNetwork, EnsembleNetwork
    NETWORKS_AVAILABLE = True
except ImportError:
    NETWORKS_AVAILABLE = False
    warnings.warn("网络模块不可用，请确保networks目录存在")


class NetworkFactory:
    """神经网络工厂"""
    
    @staticmethod
    def create_network(
        network_type: str,
        network_params: Dict[str, Any],
        input_dim: Optional[int] = None,
        output_dim: Optional[int] = None
    ) -> nn.Module:
        """
        创建神经网络
        
        Args:
            network_type: 网络类型 (mlp, transformer, ensemble, etc.)
            network_params: 网络参数
            input_dim: 输入维度
            output_dim: 输出维度
            
        Returns:
            神经网络模块
        """
        if not NETWORKS_AVAILABLE:
            raise ImportError("网络模块不可用，请检查networks目录")
        
        network_type = network_type.lower()
        
        # 确保输入输出维度
        if input_dim is not None:
            network_params["input_dim"] = input_dim
        if output_dim is not None:
            network_params["output_dim"] = output_dim
        
        # 创建网络
        if network_type == "mlp":
            return MLPNetwork(**network_params)
        elif network_type == "transformer":
            return TransformerNetwork(**network_params)
        elif network_type == "ensemble":
            return EnsembleNetwork(**network_params)
        else:
            raise ValueError(f"不支持的网络类型: {network_type}")
    
    @staticmethod
    def create_policy_network(
        state_dim: int,
        action_dim: int,
        model_config: Dict[str, Any],
        network_type: str = None,
        policy_type: str = "gaussian"  # gaussian, deterministic, categorical
    ) -> nn.Module:
        """创建策略网络"""
        if network_type is None:
            network_type = model_config.get("policy_network_type", "mlp")
        
        network_params = model_config.get("policy_network_params", {})
        
        # 根据策略类型创建网络
        if policy_type == "gaussian":
            # 高斯策略（用于PPO、SAC等）
            return GaussianMLPPolicy(
                input_dim=state_dim,
                output_dim=action_dim,
                **network_params
            )
        elif policy_type == "deterministic":
            # 确定性策略（用于DDPG、TD3等）
            network_params["output_activation"] = "tanh"
            return MLPNetwork(
                input_dim=state_dim,
                output_dim=action_dim,
                **network_params
            )
        elif policy_type == "categorical":
            # 分类策略（用于离散动作）
            network_params["output_activation"] = "softmax"
            return MLPNetwork(
                input_dim=state_dim,
                output_dim=action_dim,
                **network_params
            )
        else:
            raise ValueError(f"不支持的策略类型: {policy_type}")
    
    @staticmethod
    def create_value_network(
        state_dim: int,
        action_dim: int = 0,
        model_config: Dict[str, Any] = None,
        network_type: str = None,
        is_critic: bool = False
    ) -> nn.Module:
        """创建价值网络"""
        if model_config is None:
            model_config = {}
        
        if network_type is None:
            network_type = model_config.get("value_network_type", "mlp")
        
        network_params = model_config.get("value_network_params", {})
        
        # 计算输入维度
        if is_critic:
            # Critic网络输入为状态+动作
            input_dim = state_dim + action_dim
            output_dim = 1
            return MLPQ(
                state_dim=state_dim,
                action_dim=action_dim,
                **network_params
            )
        else:
            # Value网络只输入状态
            input_dim = state_dim
            output_dim = 1
            return MLPValue(
                input_dim=input_dim,
                **network_params
            )
    
    @staticmethod
    def create_q_network(
        state_dim: int,
        action_dim: int,
        model_config: Dict[str, Any],
        network_type: str = None,
        dueling: bool = False
    ) -> nn.Module:
        """创建Q网络"""
        if network_type is None:
            network_type = model_config.get("q_network_type", "mlp")
        
        network_params = model_config.get("q_network_params", {})
        

    
        if dueling:
            # 决斗网络结构
            # 决斗网络结构 - 从network_params中移除dueling参数
            if 'dueling' in network_params:
                del network_params['dueling']
            from networks.value_networks import DuelingQNetwork
            return DuelingQNetwork(
                state_dim=state_dim,
                action_dim=action_dim,
                **network_params
            )
        else:
            # 普通Q网络
            return MLPQ(
                state_dim=state_dim,
                action_dim=action_dim,
                **network_params
            )