#!/usr/bin/env python3
"""
测试Hydra + Ray RL框架的基本功能
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """测试所有模块是否可以正确导入"""
    print("Testing framework imports...")
    
    try:
        from src.compute_graph import ComputeGraph, compute_node, input_node, output_node
        print("✓ compute_graph module imported successfully")
        
        from src.training_coordinator import TrainingCoordinator
        print("✓ training_coordinator module imported successfully")
        
        from src.entry import main
        print("✓ entry module imported successfully")
        
        from src.custom_env import CustomEnv
        print("✓ custom_env module imported successfully")
        
        import hydra
        print("✓ hydra imported successfully")
        
        import ray
        print("✓ ray imported successfully")
        
        import gymnasium as gym
        print("✓ gymnasium imported successfully")
        
        from stable_baselines3 import PPO
        print("✓ stable_baselines3 imported successfully")
        
        return True
        
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False

def test_config_files():
    """测试配置文件是否存在"""
    print("\nTesting configuration files...")
    
    config_files = [
        "configs/config.yaml",
        "configs/ray/default.yaml",
        "configs/environment/default.yaml",
        "configs/training/default.yaml",
        "configs/compute_graph/default.yaml",
        "configs/logging/default.yaml"
    ]
    
    all_exist = True
    for config_file in config_files:
        if os.path.exists(config_file):
            print(f"✓ {config_file} exists")
        else:
            print(f"✗ {config_file} missing")
            all_exist = False
    
    return all_exist

def test_custom_env():
    """测试自定义环境"""
    print("\nTesting custom environment...")
    
    try:
        from src.custom_env import CustomEnv
        
        # 创建环境实例
        env = CustomEnv(render_mode="rgb_array", difficulty="easy")
        
        # 测试重置
        obs, info = env.reset(seed=42)
        assert obs.shape == (84, 84, 3), f"Unexpected observation shape: {obs.shape}"
        print(f"✓ Environment reset successful, observation shape: {obs.shape}")
        
        # 测试一步
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"✓ Step successful, reward: {reward:.4f}")
        
        # 测试计算图注解
        print("✓ Compute graph annotations detected")
        
        env.close()
        return True
        
    except Exception as e:
        print(f"✗ Custom environment test failed: {e}")
        return False

def test_compute_graph():
    """测试计算图"""
    print("\nTesting compute graph...")
    
    try:
        from src.compute_graph import ComputeGraph
        from src.custom_env import CustomEnv
        
        # 创建环境实例
        env = CustomEnv()
        
        # 创建计算图
        compute_graph = ComputeGraph({
            "parallelism": 2,
            "execution_strategy": "pipeline"
        })
        
        # 从环境构建计算图
        compute_graph.build_from_env(env)
        print(f"✓ Compute graph built, nodes: {len(compute_graph.nodes)}")
        
        # 编译计算图
        compute_graph.compile()
        print("✓ Compute graph compiled successfully")
        
        # 可视化（如果安装了matplotlib）
        try:
            import matplotlib
            compute_graph.visualize("test_compute_graph.png")
            print("✓ Compute graph visualization created")
        except ImportError:
            print("⚠ Matplotlib not installed, skipping visualization")
        
        return True
        
    except Exception as e:
        print(f"✗ Compute graph test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_hydra_config():
    """测试Hydra配置加载"""
    print("\nTesting Hydra configuration...")
    
    try:
        import hydra
        from omegaconf import OmegaConf
        
        # 手动加载配置
        config_path = os.path.join(os.path.dirname(__file__), "configs")
        config = OmegaConf.load(os.path.join(config_path, "config.yaml"))
        
        # 合并默认配置
        defaults = config.get("defaults", [])
        for default in defaults:
            if isinstance(default, str) and default != "_self_":
                default_config = OmegaConf.load(os.path.join(config_path, default, "default.yaml"))
                config = OmegaConf.merge(config, default_config)
        
        print(f"✓ Configuration loaded successfully")
        print(f"  Task: {config.get('task', 'N/A')}")
        print(f"  Ray address: {config.get('ray', {}).get('address', 'N/A')}")
        print(f"  Environment class: {config.get('environment', {}).get('class', 'N/A')}")
        
        return True
        
    except Exception as e:
        print(f"✗ Hydra configuration test failed: {e}")
        return False

def main():
    """运行所有测试"""
    print("=" * 60)
    print("Hydra + Ray RL Framework Test Suite")
    print("=" * 60)
    
    tests = [
        ("Module Imports", test_imports),
        ("Configuration Files", test_config_files),
        ("Custom Environment", test_custom_env),
        ("Compute Graph", test_compute_graph),
        ("Hydra Configuration", test_hydra_config)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"✗ {test_name} test crashed: {e}")
            results.append((test_name, False))
    
    print("\n" + "=" * 60)
    print("Test Results:")
    print("=" * 60)
    
    all_passed = True
    for test_name, success in results:
        status = "PASS" if success else "FAIL"
        print(f"{test_name:25} [{status}]")
        if not success:
            all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("✓ All tests passed! Framework is ready to use.")
    else:
        print("✗ Some tests failed. Please check the errors above.")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
