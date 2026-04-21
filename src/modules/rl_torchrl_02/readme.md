## 安装依赖

```bash
# 基础依赖
pip install torch numpy

# 可选：如需使用环境
pip install gym

# 可选：如需YAML配置支持
pip install pyyaml
```

## 基础功能

### 支持的算法
- **PPO** (Proximal Policy Optimization) - 连续动作空间算法
- **DDPG** (Deep Deterministic Policy Gradient) - 连续动作空间算法  
- **DQN** (Deep Q-Network) - 离散动作空间算法

### 支持的神经网络架构
- **MLP** (多层感知机) - 基础的神经网络
- **Transformer** - 自注意力网络架构
- **Ensemble** - 集成网络，提高稳定性
- **Dueling Networks** - DQN专用，状态价值和优势分离

### 配置驱动
- 通过JSON/YAML配置文件定义所有参数
- 支持算法参数、网络架构、训练参数的灵活配置
- 自动设备选择（CPU/GPU）

## 项目结构

```
AAArl_create_model/
├── algorithms/              # 算法实现 (PPO, DDPG, DQN)
├── core/                   # 核心模块 (工厂类, 基类)
├── networks/               # 神经网络实现
├── environments/           # 环境定义
├── replay/                 # 经验回放
└── test_interface.py      # 测试脚本
```

## 测试验证

运行测试脚本验证安装：
```bash
python test_interface.py
```


# 项目现有接口使用指南

## 📋 核心接口概览

### 1. **智能体创建接口（主要接口）**
```python
from core.agent_factory import AgentFactory

# 主要接口方法：
agent = AgentFactory.create_agent(algorithm, state_dim, action_dim, config, device)
agent = AgentFactory.create_agent_from_full_config(config, state_dim, action_dim, device)

# 配置模板获取：
default_config = AgentFactory.get_default_config("ppo")  # 获取默认配置
```

### 2. **配置解析接口**
```python
from core.config_parser import ConfigParser, FullConfig

# 配置解析：
config = ConfigParser.parse_yaml("config.yaml")  # 从YAML文件解析
config = ConfigParser.parse_dict(config_dict)     # 从字典解析

# 配置对象转换：
config_dict = full_config.to_dict()  # FullConfig对象转字典
```

### 3. **神经网络创建接口**
```python
from core.network_factory import NetworkFactory

# 创建通用网络：
network = NetworkFactory.create_network(network_type, network_params, input_dim, output_dim)

# 创建特定网络：
policy_net = NetworkFactory.create_policy_network(state_dim, action_dim, model_config, network_type, policy_type)
value_net = NetworkFactory.create_value_network(state_dim, action_dim, model_config, network_type, is_critic)
q_network = NetworkFactory.create_q_network(state_dim, action_dim, model_config, network_type, dueling)
```

## 🎯 具体使用示例

### 示例1：使用默认配置创建PPO智能体
```python
from core.agent_factory import AgentFactory

# 获取默认配置并修改
config = AgentFactory.get_default_config("ppo")
config["state_dim"] = 17
config["action_dim"] = 3

# 创建智能体
agent = AgentFactory.create_agent_from_full_config(config)
```

### 示例2：自定义网络架构
```python
config = {
    "algorithm": "ppo",
    "state_dim": 17,
    "action_dim": 3,
    "model_config": {
        "policy_network_type": "mlp",
        "policy_network_params": {
            "hidden_sizes": [512, 256, 128],  # 自定义隐藏层
            "activation": "leaky_relu",       # 自定义激活函数
            "layer_norm": True,               # 启用层归一化
            "dropout_rate": 0.2               # Dropout率
        }
    },
    "training_config": {
        "learning_rate": 0.0001,              # 自定义学习率
        "batch_size": 128                     # 自定义批次大小
    }
}

agent = AgentFactory.create_agent_from_full_config(config)
```

### 示例3：使用Transformer网络
```python
config = {
    "algorithm": "ppo",
    "state_dim": 17,
    "action_dim": 3,
    "model_config": {
        "policy_network_type": "transformer",
        "policy_network_params": {
            "d_model": 128,           # Transformer维度
            "nhead": 8,               # 注意力头数
            "num_layers": 4,          # Transformer层数
            "dropout": 0.1            # Dropout率
        }
    }
}
```

### 示例4：使用决斗网络（DQN专用）
```python
config = {
    "algorithm": "dqn",
    "state_dim": 17,
    "action_dim": 3,
    "model_config": {
        "q_network_type": "mlp",
        "q_network_params": {
            "hidden_sizes": [256, 256],
            "dueling": True  # 启用决斗网络
        },
        "action_space": "discrete"
    },
    "algorithm_config": {
        "epsilon_start": 1.0,
        "epsilon_end": 0.01,
        "epsilon_decay": 10000
    }
}
```

## 🔧 可配置参数列表

### A. 算法选择
```python
# 可选算法：
"ppo"    # Proximal Policy Optimization
"ddpg"   # Deep Deterministic Policy Gradient  
"dqn"    # Deep Q-Network
```

### B. 网络架构参数
```python
"model_config": {
    # 网络类型（可选）：
    "policy_network_type": "mlp",           # mlp, transformer, ensemble
    "value_network_type": "mlp",            # mlp, transformer
    "q_network_type": "mlp",                # mlp
    
    # 网络参数：
    "policy_network_params": {
        "hidden_sizes": [256, 256],         # 隐藏层维度列表
        "activation": "relu",               # relu, leaky_relu, tanh, gelu, silu
        "output_activation": "tanh",        # 输出层激活函数
        "dropout_rate": 0.0,                # Dropout率
        "layer_norm": False,                # 层归一化
        "batch_norm": False,                # 批归一化
        "initialization": "xavier"          # 权重初始化方法
    }
}
```

### C. 训练参数
```python
"training_config": {
    "learning_rate": 3e-4,                  # 学习率
    "batch_size": 256,                      # 批次大小
    "gamma": 0.99,                          # 折扣因子
    "buffer_size": 100000,                  # 经验缓冲区大小
    "tau": 0.005,                           # 目标网络更新系数
    "train_frequency": 1,                   # 训练频率
    "gradient_steps": 1                     # 梯度步数
}
```

### D. 算法特定参数

#### PPO参数：
```python
"algorithm_config": {
    "clip_epsilon": 0.2,                    # PPO裁剪参数
    "entropy_coef": 0.01,                   # 熵系数
    "value_coef": 0.5,                      # 价值损失系数
    "ppo_epochs": 10,                       # PPO更新轮次
    "gae_lambda": 0.95,                     # GAE λ参数
    "mini_batch_size": 64                   # PPO小批次大小
}
```

#### DDPG参数：
```python
"algorithm_config": {
    "tau": 0.005,                           # 目标网络软更新系数
    "policy_noise": 0.2,                    # 策略噪声
    "noise_clip": 0.5,                      # 噪声裁剪
    "policy_freq": 2,                       # 策略更新频率
    "exploration_noise": 0.1                # 探索噪声
}
```

#### DQN参数：
```python
"algorithm_config": {
    "epsilon_start": 1.0,                   # 初始探索率
    "epsilon_end": 0.01,                    # 最终探索率
    "epsilon_decay": 10000,                 # 探索率衰减
    "target_update_freq": 1000,             # 目标网络更新频率
    "tau": 1.0                              # 硬更新（1.0）或软更新
}
```

## 📁 现成的配置文件模板

### 1. 测试接口文件
```bash
# 查看现有配置示例：
python test_interface.py
# 这个文件展示了各种配置组合的创建方法
```

### 2. 预定义的智能体
```python
# 可以直接导入的智能体类：
from algorithms.ppo_agent import PPOAgent
from algorithms.ddpg_agent import DDPGAgent
from algorithms.dqn_agent import DQNAgent
```

### 3. 预定义的网络架构
```python
from networks import (
    MLPNetwork,           # 基础MLP
    GaussianMLPPolicy,    # 高斯策略MLP
    TransformerNetwork,   # Transformer网络
    DuelingQNetwork,      # 决斗Q网络
    EnsembleNetwork       # 集成网络
)
```
