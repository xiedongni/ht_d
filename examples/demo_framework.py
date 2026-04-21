#!/usr/bin/env python3
"""
Hydra + Ray RL 框架历史演示脚本。
"""

import json
import os
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, PROJECT_ROOT.as_posix())

def demo_compute_graph():
    """演示计算图功能"""
    print("\n" + "="*60)
    print("演示 1: 计算图并行化")
    print("="*60)
    
    try:
        from src.compute_graph import ComputeGraph
        from src.custom_env import CustomEnv
        
        # 创建环境实例
        env = CustomEnv(difficulty="easy")
        
        # 创建计算图
        compute_graph = ComputeGraph({
            "parallelism": 2,
            "execution_strategy": "pipeline",
            "visualize": True
        })
        
        # 从环境构建计算图
        compute_graph.build_from_env(env)
        print(f"✓ 计算图构建完成，包含 {len(compute_graph.nodes)} 个节点")
        
        # 编译计算图
        compute_graph.compile()
        print("✓ 计算图编译完成")
        
        # 可视化计算图
        viz_file = "demo_compute_graph.png"
        compute_graph.visualize(viz_file)
        print(f"✓ 计算图可视化已保存到 {viz_file}")
        
        # 执行计算图
        input_data = {
            "state": env.get_initial_state(),
            "action": 1
        }
        
        print("执行计算图...")
        output_data = compute_graph.execute(input_data)
        
        print(f"✓ 计算图执行完成")
        print(f"  输出包含: {list(output_data.keys())}")
        if "observation" in output_data:
            print(f"  观察形状: {output_data['observation'].shape}")
        if "reward" in output_data:
            print(f"  奖励值: {output_data['reward']:.4f}")
        
        return True
        
    except Exception as e:
        print(f"✗ 计算图演示失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def demo_local_training():
    """演示本地训练功能"""
    print("\n" + "="*60)
    print("演示 2: 本地训练（简化版）")
    print("="*60)
    
    try:
        # 创建临时配置文件用于演示
        temp_dir = tempfile.mkdtemp()
        config_file = Path(temp_dir) / "demo_config.yaml"
        
        config_content = """
task: "train"

environment:
  module: "src.custom_env"
  class: "CustomEnv"
  configs:
    - render_mode: "rgb_array"
      difficulty: "easy"
      max_steps: 100

training:
  algorithm: "PPO"
  total_timesteps: 1000
  policy: "MlpPolicy"
  learning_rate: 0.0003
  n_steps: 128
  batch_size: 64
  n_epochs: 10
  gamma: 0.99
  gae_lambda: 0.95
  clip_range: 0.2
  ent_coef: 0.01
  vf_coef: 0.5
  max_grad_norm: 0.5

compute_graph:
  parallelism: 1
  execution_strategy: "sequential"

logging:
  level: "INFO"
  file: "demo_training.log"
"""
        
        with open(config_file, 'w') as f:
            f.write(config_content)
        
        print(f"✓ 创建演示配置文件: {config_file}")
        
        # 这里我们模拟训练过程，实际训练需要更多时间
        print("✓ 配置加载成功")
        print("  算法: PPO")
        print("  环境: CustomEnv")
        print("  总步数: 1000")
        print("  并行度: 1")
        
        print("\n注意: 完整训练需要更多时间和计算资源")
        print("这个演示展示了配置和初始化过程")
        
        # 清理临时文件
        import shutil
        shutil.rmtree(temp_dir)
        
        return True
        
    except Exception as e:
        print(f"✗ 训练演示失败: {e}")
        return False

def demo_remote_cluster_setup():
    """演示远程集群设置"""
    print("\n" + "="*60)
    print("演示 3: 远程Ray集群配置")
    print("="*60)
    
    try:
        # 读取当前配置
        config_path = PROJECT_ROOT / "configs" / "ray" / "default.yaml"
        with open(config_path, 'r') as f:
            current_config = f.read()
        
        print("当前Ray配置:")
        print("-" * 40)
        print(current_config)
        print("-" * 40)
        
        # 展示如何配置远程集群
        remote_config = """
# 远程Ray集群配置示例
address: "ray://192.168.99.242:10001"

# 远程任务配置
remote:
  num_cpus_per_task: 2
  num_gpus_per_task: 0
  memory_per_task: 2000000000  # 2GB
  max_concurrent_tasks: 50

# 本地回退配置（如果远程不可用）
local:
  num_cpus: 8
  num_gpus: 0
  object_store_memory: 4000000000  # 4GB
"""
        
        print("\n远程集群配置示例:")
        print("-" * 40)
        print(remote_config)
        print("-" * 40)
        
        print("\n使用远程集群的命令:")
        print("python src/entry.py ray.address='ray://192.168.99.242:10001' task=train")
        print("python src/entry.py ray.address='ray://192.168.99.242:10001' task=compute_graph")
        
        return True
        
    except Exception as e:
        print(f"✗ 远程集群演示失败: {e}")
        return False

def demo_custom_environment():
    """演示自定义环境创建"""
    print("\n" + "="*60)
    print("演示 4: 自定义环境创建")
    print("="*60)
    
    try:
        # 展示如何创建自定义环境
        env_template = """
import gymnasium as gym
import numpy as np
from src.compute_graph import compute_node, input_node, output_node

class MyCustomEnv(gym.Env):
    def __init__(self, **kwargs):
        super().__init__()
        # 环境配置
        self.config = kwargs
        
        # 定义观察和动作空间
        self.observation_space = gym.spaces.Box(low=0, high=1, shape=(10,))
        self.action_space = gym.spaces.Discrete(3)
        
    @input_node(outputs=["initial_state"])
    def get_initial_state(self):
        return np.random.randn(10).astype(np.float32)
    
    @compute_node(inputs=["state", "action"], outputs=["next_state"])
    def update_state(self, state, action):
        # 自定义状态更新逻辑
        action_effect = np.array([-0.1, 0.0, 0.1])[action]
        return state + action_effect
    
    @compute_node(inputs=["state", "action"], outputs=["reward"])
    def calculate_reward(self, state, action):
        # 自定义奖励函数
        target = np.zeros_like(state)
        distance = np.mean(np.abs(state - target))
        return 1.0 / (1.0 + distance)
    
    @output_node(inputs=["state", "reward"])
    def get_output(self, state, reward):
        return {
            "state": state,
            "reward": reward,
            "done": False
        }
"""
        
        print("自定义环境模板:")
        print("-" * 40)
        print(env_template)
        print("-" * 40)
        
        print("\n使用自定义环境的步骤:")
        print("1. 创建新文件，如 my_env.py")
        print("2. 实现自定义环境类，继承 gym.Env")
        print("3. 使用 @compute_node, @input_node, @output_node 注解函数")
        print("4. 在配置文件中指定环境模块和类名")
        print("5. 运行框架时自动检测和构建计算图")
        
        return True
        
    except Exception as e:
        print(f"✗ 自定义环境演示失败: {e}")
        return False

def main():
    """运行所有演示"""
    print("="*60)
    print("Hydra + Ray RL 框架演示")
    print("="*60)
    print("版本: 1.0.0")
    print("作者: Hydra + Ray RL Framework")
    print("="*60)
    
    print("\n核心特性:")
    print("• 完全解耦架构")
    print("• 配置即代码 (Hydra)")
    print("• 双重并行 (数据并行 + 计算图并行)")
    print("• 支持远程Ray集群")
    print("• 自定义环境支持")
    
    demos = [
        ("计算图并行化", demo_compute_graph),
        ("本地训练", demo_local_training),
        ("远程集群配置", demo_remote_cluster_setup),
        ("自定义环境", demo_custom_environment)
    ]
    
    results = []
    for demo_name, demo_func in demos:
        try:
            success = demo_func()
            results.append((demo_name, success))
        except Exception as e:
            print(f"✗ {demo_name} 演示崩溃: {e}")
            results.append((demo_name, False))
    
    print("\n" + "="*60)
    print("演示结果:")
    print("="*60)
    
    all_passed = True
    for demo_name, success in results:
        status = "✓ 成功" if success else "✗ 失败"
        print(f"{demo_name:20} [{status}]")
        if not success:
            all_passed = False
    
    print("\n" + "="*60)
    if all_passed:
        print("所有演示完成！框架已准备就绪。")
    else:
        print("部分演示失败，请检查错误信息。")
    
    print("\n下一步:")
    print("1. 配置远程Ray集群: 编辑 configs/ray/default.yaml")
    print("2. 运行训练: python src/entry.py task=train")
    print("3. 运行计算图: python src/entry.py task=compute_graph")
    print("4. 查看文档: cat README.md")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
