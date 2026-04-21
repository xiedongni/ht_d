# /workspace/rl_torchrl/test_interface.py
#!/usr/bin/env python3
"""
测试接口：通过参数指定强化学习算法和神经网络架构
"""
import torch
import numpy as np
import sys
import os

# 添加项目路径
sys.path.append('/workspace/rl_torchrl/AAArl_create_model')

from core.agent_factory import AgentFactory
from core.config_parser import ConfigParser


def test_interface():
    """测试接口功能"""
    print("=" * 60)
    print("测试强化学习接口")
    print("=" * 60)
    
    # 示例1：创建PPO智能体，使用MLP网络
    print("\n1. 创建PPO智能体（MLP网络）:")
    
    ppo_config = {
        "algorithm": "ppo",
        "state_dim": 17,
        "action_dim": 3,
        
        "model_config": {
            "policy_network_type": "mlp",
            "value_network_type": "mlp",
            "policy_network_params": {
                "hidden_sizes": [512, 256, 128],
                "activation": "leaky_relu",
                "dropout_rate": 0.2,
                "layer_norm": True,
                "batch_norm": False
            },
            "value_network_params": {
                "hidden_sizes": [512, 256],
                "activation": "relu",
                "dropout_rate": 0.1
            }
        },
        
        "training_config": {
            "learning_rate": 0.0003,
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
    
    ppo_agent = AgentFactory.create_agent_from_full_config(ppo_config)
    print(f"✅ PPO智能体创建成功")
    print(f"   智能体类型: {type(ppo_agent).__name__}")
    print(f"   网络架构: MLP")
    print(f"   隐藏层: {ppo_config['model_config']['policy_network_params']['hidden_sizes']}")
    
    # 测试动作选择
    test_state = np.random.randn(17).astype(np.float32)
    action, info = ppo_agent.select_action(test_state)
    print(f"   动作测试: {action.shape}")
    
    # 示例2：创建DDPG智能体，使用MLP网络（先不用Transformer）
    # 在test_interface.py中添加DDPG测试部分
    # 在示例2的位置替换为DDPG测试：

    print("\n2. 创建DDPG智能体（MLP网络）:")
        
    ddpg_config = {
        "algorithm": "ddpg",
        "state_dim": 17,
        "action_dim": 3,
        
        "model_config": {
            "policy_network_type": "mlp",
            "value_network_type": "mlp",
            "policy_network_params": {
                "hidden_sizes": [256, 256, 128],
                "activation": "relu",
                "output_activation": "tanh"
            },
            "value_network_params": {
                "hidden_sizes": [256, 256],
                "activation": "relu"
            }
        },
        
        "training_config": {
            "learning_rate": 0.0001,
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

    try:
        ddpg_agent = AgentFactory.create_agent_from_full_config(ddpg_config)
        print(f"✅ DDPG智能体创建成功")
        print(f"   智能体类型: {type(ddpg_agent).__name__}")
        print(f"   网络架构: MLP")
        print(f"   隐藏层: {ddpg_config['model_config']['policy_network_params']['hidden_sizes']}")
        
        # 测试动作选择
        action, info = ddpg_agent.select_action(test_state)
        print(f"   动作测试: {action.shape}")
    except Exception as e:
        print(f"❌ DDPG智能体创建失败: {e}")
        import traceback
        traceback.print_exc()
    
    # 示例3：创建DQN智能体，使用决斗网络
    print("\n3. 创建DQN智能体（决斗网络）:")
    
    dqn_config = {
        "algorithm": "dqn",
        "state_dim": 17,
        "action_dim": 3,
        
        "model_config": {
            "q_network_type": "mlp",
            "q_network_params": {
                "hidden_sizes": [256, 256, 128],
                "activation": "relu",
                "dueling": True  # 启用决斗架构
            },
            "action_space": "discrete"
        },
        
        "training_config": {
            "learning_rate": 0.0001,
            "batch_size": 64,
            "gamma": 0.99,
            "buffer_size": 100000
        },
        
        "algorithm_config": {
            "epsilon_start": 1.0,
            "epsilon_end": 0.01,
            "epsilon_decay": 50000,
            "target_update_freq": 1000
        }
    }
    
    try:
        dqn_agent = AgentFactory.create_agent_from_full_config(dqn_config)
        print(f"✅ DQN智能体创建成功")
        print(f"   智能体类型: {type(dqn_agent).__name__}")
        print(f"   网络架构: Dueling MLP")
        print(f"   离散动作数: {dqn_agent.num_discrete_actions}")
    except Exception as e:
        print(f"❌ DQN智能体创建失败: {e}")
    
    # 示例4：使用配置解析器
    print("\n4. 使用配置解析器:")
    
    # 从字典创建配置 - 修复：使用正确的字段名
    config_dict = {
        "algorithm": "ppo",
        "state_dim": 17,
        "action_dim": 3,
        "model_config": {
            "model_type": "mlp",
            "model_params": {
                "input_size": 17,
                "output_size": 3,
                "hidden_sizes": [256, 128],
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
            "ppo_epochs": 10
        }
    }
    
    try:
        full_config = ConfigParser.parse_dict(config_dict)
        print(f"✅ 配置解析成功")
        print(f"   算法: {full_config.algorithm}")
        print(f"   网络类型: {full_config.model_config.model_type}")
        print(f"   状态维度: {full_config.state_dim}")
        print(f"   动作维度: {full_config.action_dim}")
    except Exception as e:
        print(f"❌ 配置解析失败: {e}")
    
    # 示例5：测试不同网络架构组合
    print("\n5. 测试不同网络架构组合:")
    
    network_combinations = [
        {"name": "深度残差MLP", "hidden_sizes": [512, 512, 256, 256], "residual": True},
        {"name": "宽MLP", "hidden_sizes": [1024, 512], "dropout_rate": 0.3},
        {"name": "浅层MLP", "hidden_sizes": [128, 64], "layer_norm": True}
    ]
    
    for combo in network_combinations:
        print(f"\n   测试 {combo['name']}:")
        config = {
            "algorithm": "ppo",
            "state_dim": 17,
            "action_dim": 3,
            "model_config": {
                "policy_network_type": "mlp",
                "policy_network_params": combo
            }
        }
        
        try:
            agent = AgentFactory.create_agent_from_full_config(config)
            action, _ = agent.select_action(test_state)
            print(f"      ✅ 创建成功，动作: {action.shape}")
        except Exception as e:
            print(f"      ❌ 失败: {e}")
    
    print("\n" + "=" * 60)
    print("接口测试完成!")
    print("=" * 60)
    
    return {
        "ppo": ppo_agent,
        "dqn": dqn_agent
    }


if __name__ == "__main__":
    try:
        agents = test_interface()
    except Exception as e:
        print(f"测试过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
    
    print("""
🎯 使用方法总结:

1. 创建智能体:
   from core.agent_factory import AgentFactory
   
   config = {
       "algorithm": "ppo",  # 或 "sac", "dqn"
       "state_dim": 17,
       "action_dim": 3,
       "model_config": {...},  # 网络架构配置
       "training_config": {...},  # 训练参数
       "algorithm_config": {...}  # 算法特定参数
   }
   
   agent = AgentFactory.create_agent_from_full_config(config)

2. 支持的算法:
   - PPO: 连续动作空间，支持高斯策略
   - SAC: 连续动作空间，最大熵强化学习
   - DQN: 离散动作空间，支持决斗网络

3. 支持的神经网络:
   - MLP: 多层感知机
   - Transformer: 自注意力网络
   - Ensemble: 集成网络

4. 配置灵活性:
   - 隐藏层大小: [256, 128, 64]
   - 激活函数: relu, leaky_relu, tanh, gelu
   - 正则化: dropout, layer_norm, batch_norm
   - 网络类型: mlp, transformer, ensemble
    """)