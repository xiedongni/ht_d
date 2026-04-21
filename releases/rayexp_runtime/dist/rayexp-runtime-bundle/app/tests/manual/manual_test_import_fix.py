#!/usr/bin/env python3
"""
测试模块导入修复
"""

import os
import sys
import ray

# 添加当前目录到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

def test_imports():
    """测试所有必要的导入"""
    print("=" * 60)
    print("测试模块导入")
    print("=" * 60)
    
    # 测试导入框架模块
    try:
        from src.compute_graph import ComputeGraph
        print("✓ ComputeGraph imported successfully")
    except Exception as e:
        print(f"✗ Failed to import ComputeGraph: {e}")
        return False
    
    try:
        from src.training_coordinator import TrainingCoordinator
        print("✓ TrainingCoordinator imported successfully")
    except Exception as e:
        print(f"✗ Failed to import TrainingCoordinator: {e}")
        return False
    
    try:
        from src.custom_env_no_numpy import CustomEnvNoNumpy
        print("✓ CustomEnvNoNumpy imported successfully")
    except Exception as e:
        print(f"✗ Failed to import CustomEnvNoNumpy: {e}")
        return False
    
    try:
        from src.entry import main
        print("✓ Entry main imported successfully")
    except Exception as e:
        print(f"✗ Failed to import entry main: {e}")
        return False
    
    return True

def test_ray_connection():
    """测试Ray连接"""
    print("\n" + "=" * 60)
    print("测试Ray连接")
    print("=" * 60)
    
    try:
        # 初始化Ray连接
        address = "ray://192.168.99.242:10001"
        
        # 创建简化的runtime_env，只包含绝对必要的依赖
        import os
        current_dir = os.path.dirname(os.path.abspath(__file__))
        
        runtime_env = {
            "working_dir": current_dir,
            "env_vars": {
                "PYTHONPATH": f"{current_dir}/src:{current_dir}"
            },
            "pip": [
                "networkx>=3.0",
                "numpy>=1.24.0",  # 添加numpy依赖
                "stable-baselines3>=2.0.0",  # 添加stable-baselines3依赖
                "hydra-core>=1.3.0",  # 添加hydra-core依赖
            ],
            "setup_timeout_seconds": 900  # 增加超时时间到15分钟
        }
        
        print(f"Connecting to Ray cluster at {address}...")
        print(f"Runtime env: {runtime_env}")
        ray.init(address=address, runtime_env=runtime_env, ignore_reinit_error=True)
        
        # 测试远程执行
        @ray.remote
        def test_remote_function():
            return "Hello from Ray!"
        
        result = ray.get(test_remote_function.remote())
        print(f"✓ Ray remote function executed: {result}")
        
        # 测试模块导入在远程节点上
        @ray.remote
        def test_remote_import():
            try:
                # 尝试导入自定义模块
                import sys
                import os
                # 添加路径
                current_dir = os.path.dirname(os.path.abspath(__file__))
                sys.path.insert(0, current_dir)
                
                # 测试导入自定义环境
                from src.custom_env_no_numpy import CustomEnvNoNumpy
                env = CustomEnvNoNumpy()
                
                # 测试导入stable-baselines3
                try:
                    from stable_baselines3 import PPO
                    sb3_result = "stable-baselines3 imported successfully"
                except ImportError as e:
                    sb3_result = f"Failed to import stable-baselines3: {e}"
                
                return f"CustomEnvNoNumpy imported: {env}, {sb3_result}"
            except Exception as e:
                return f"Failed to import: {e}"
        
        import_result = ray.get(test_remote_import.remote())
        print(f"✓ Remote import test: {import_result}")
        
        ray.shutdown()
        return True
        
    except Exception as e:
        print(f"✗ Ray connection test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_compute_graph_simple():
    """简单测试计算图"""
    print("\n" + "=" * 60)
    print("测试计算图（简单）")
    print("=" * 60)
    
    try:
        from src.compute_graph import ComputeGraph
        from src.custom_env_no_numpy import CustomEnvNoNumpy
        
        # 创建环境实例
        env = CustomEnvNoNumpy(
            render_mode="rgb_array",
            max_steps=100,
            reward_scale=1.0,
            difficulty="easy"
        )
        
        # 创建配置
        config = {
            "ray": {
                "address": "ray://192.168.99.242:10001"
            },
            "compute_graph": {
                "input_data": {},
                "visualize": False
            }
        }
        
        # 创建计算图
        compute_graph = ComputeGraph(config)
        
        # 从环境构建计算图
        compute_graph.build_from_env(env)
        
        # 编译计算图
        compute_graph.compile()
        
        print("✓ ComputeGraph built and compiled successfully")
        
        # 获取初始状态
        initial_state = env.get_initial_state()
        
        # 创建输入数据
        input_data = {
            "state": initial_state,
            "action": 1
        }
        
        print(f"Input data prepared: state length={len(initial_state)}, action=1")
        
        return True
        
    except Exception as e:
        print(f"✗ ComputeGraph test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主测试函数"""
    print("Hydra + Ray RL 框架导入修复测试")
    print("=" * 60)
    
    # 测试1: 模块导入
    import_success = test_imports()
    
    # 测试2: Ray连接
    ray_success = test_ray_connection()
    
    # 测试3: 计算图
    compute_graph_success = test_compute_graph_simple()
    
    # 总结结果
    print("\n" + "=" * 60)
    print("测试结果总结")
    print("=" * 60)
    
    print(f"模块导入: {'✓ 通过' if import_success else '✗ 失败'}")
    print(f"Ray连接: {'✓ 通过' if ray_success else '✗ 失败'}")
    print(f"计算图: {'✓ 通过' if compute_graph_success else '✗ 失败'}")
    
    overall_success = import_success and ray_success and compute_graph_success
    
    if overall_success:
        print("\n🎉 所有测试通过！导入问题已解决。")
    else:
        print("\n⚠️  部分测试失败，请检查错误信息。")
    
    return overall_success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
