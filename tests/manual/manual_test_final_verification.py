#!/usr/bin/env python3
"""
最终验证脚本：测试修复后的框架是否能在远程Ray集群上正常运行
"""

import sys
import os
import subprocess
import time

def test_module_import():
    """测试模块导入"""
    print("=" * 60)
    print("测试模块导入...")
    print("=" * 60)
    
    modules_to_test = [
        "src.compute_graph",
        "src.training_coordinator",
        "src.custom_env_no_numpy",
        "src.entry"
    ]
    
    for module_name in modules_to_test:
        try:
            __import__(module_name)
            print(f"✓ 成功导入模块: {module_name}")
        except ImportError as e:
            print(f"✗ 导入模块失败: {module_name}")
            print(f"  错误信息: {e}")
            return False
    
    print("\n所有模块导入成功！")
    return True

def test_compute_graph():
    """测试计算图功能"""
    print("\n" + "=" * 60)
    print("测试计算图功能...")
    print("=" * 60)
    
    try:
        # 导入必要的模块
        from src.custom_env_no_numpy import CustomEnvNoNumpy
        from src.compute_graph import ComputeGraph
        
        # 创建环境实例
        env = CustomEnvNoNumpy()
        
        # 创建计算图
        config = {
            "compute_graph": {
                "parallelism": {
                    "max_workers": 2,
                    "batch_size": 10
                },
                "ray": {
                    "remote_function": {
                        "num_cpus": 0.1,
                        "num_gpus": 0
                    }
                }
            }
        }
        
        compute_graph = ComputeGraph(config)
        
        # 从环境构建计算图
        compute_graph.build_from_env(env)
        
        # 编译计算图
        compute_graph.compile()
        
        # 执行计算图
        input_data = {
            "state": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]],
            "action": 1  # 添加action参数
        }
        
        output_data = compute_graph.execute(input_data)
        
        print(f"✓ 计算图执行成功")
        print(f"  输出数据: {output_data}")
        
        # 可视化计算图
        compute_graph.visualize("test_compute_graph.png")
        print(f"✓ 计算图可视化已保存到: test_compute_graph.png")
        
        return True
        
    except Exception as e:
        print(f"✗ 计算图测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_remote_ray_connection():
    """测试远程Ray集群连接"""
    print("\n" + "=" * 60)
    print("测试远程Ray集群连接...")
    print("=" * 60)
    
    try:
        import ray
        import os
        
        # 设置环境变量，防止文件包被过早删除
        os.environ["RAY_RUNTIME_ENV_TEMPORARY_REFERENCE_EXPIRATION_S"] = "3600"  # 1小时
        
        # 检查Ray是否已经初始化
        if ray.is_initialized():
            ray.shutdown()
            print("已关闭现有的Ray连接")
        
        # 尝试连接到远程Ray集群
        ray_address = "ray://192.168.99.242:10001"
        print(f"尝试连接到Ray集群: {ray_address}")
        
        # 创建runtime_env配置
        current_dir = os.path.dirname(os.path.abspath(__file__))
        
        runtime_env = {
            "working_dir": current_dir,
            "env_vars": {
                "PYTHONPATH": f"{current_dir}/src:{current_dir}"
            },
            "pip": [
                "networkx>=3.0",
                "numpy>=1.24.0",
                "stable-baselines3>=2.0.0",
                "hydra-core>=1.3.0",
                "omegaconf>=2.3.0",
                "gymnasium>=0.29.0",
            ],
            "setup_timeout_seconds": 1800,  # 增加超时时间到30分钟
            "py_modules": [os.path.join(current_dir, "src")]
        }
        
        # 初始化Ray连接，增加连接超时时间
        ray.init(
            address=ray_address, 
            runtime_env=runtime_env,
            _temp_dir="/tmp/ray_temp"  # 指定临时目录
        )
        
        # 检查连接状态
        if ray.is_initialized():
            print(f"✓ 成功连接到Ray集群: {ray_address}")
            
            # 测试远程函数执行
            @ray.remote
            def test_remote_function(x):
                return x * 2
            
            # 执行远程函数
            result = ray.get(test_remote_function.remote(21))
            print(f"✓ 远程函数测试成功: 21 * 2 = {result}")
            
            # 获取集群信息
            cluster_resources = ray.cluster_resources()
            print(f"✓ 集群资源: {cluster_resources}")
            
            # 关闭连接
            ray.shutdown()
            print("✓ 已关闭Ray连接")
            
            return True
        else:
            print("✗ Ray连接失败")
            return False
            
    except Exception as e:
        print(f"✗ 远程Ray连接测试失败: {e}")
        import traceback
        traceback.print_exc()
        
        # 确保Ray连接被关闭
        try:
            if ray.is_initialized():
                ray.shutdown()
        except:
            pass
            
        return False

def test_training_coordinator():
    """测试训练协调器"""
    print("\n" + "=" * 60)
    print("测试训练协调器...")
    print("=" * 60)
    
    try:
        from src.training_coordinator import TrainingCoordinator
        
        # 创建测试配置
        config = {
            "ray": {
                "address": "ray://192.168.99.242:10001"
            },
            "environment": {
                "module": "custom_env_no_numpy",
                "class": "CustomEnvNoNumpy",
                "configs": [
                    {"id": 0, "max_steps": 100},
                    {"id": 1, "max_steps": 100}
                ]
            },
            "training": {
                "algorithm": "PPO",
                "policy": "MlpPolicy",
                "total_timesteps": 1000,
                "n_envs": 2,
                "learning_rate": 3e-4,
                "verbose": 1,
                "log_dir": "./test_logs",
                "checkpoint_dir": "./test_checkpoints"
            }
        }
        
        print("创建训练协调器...")
        coordinator = TrainingCoordinator(config)
        print("✓ 训练协调器创建成功")
        
        # 导入环境类
        from src.custom_env_no_numpy import CustomEnvNoNumpy
        
        # 构建环境
        env_configs = config["environment"]["configs"]
        coordinator.build_env(CustomEnvNoNumpy, env_configs)
        print("✓ 环境构建成功")
        
        # 构建算法
        coordinator.build_algorithm()
        print("✓ 算法构建成功")
        
        # 注意：这里不实际运行训练，因为需要较长时间
        # 只是验证所有组件都能正确初始化
        
        # 清理资源
        coordinator.close()
        print("✓ 资源清理成功")
        
        return True
        
    except Exception as e:
        print(f"✗ 训练协调器测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_entry_file():
    """测试入口文件"""
    print("\n" + "=" * 60)
    print("测试入口文件...")
    print("=" * 60)
    
    try:
        # 测试计算图任务
        print("测试计算图任务...")
        cmd = [
            "python", "src/entry.py",
            "task=compute_graph",
            "++compute_graph.visualize=true",
            "++environment.module=custom_env_no_numpy",
            "++environment.class=CustomEnvNoNumpy",
            "--config-dir=configs",
            "--config-name=config"
        ]
        
        print(f"执行命令: {' '.join(cmd)}")
        
        # 运行命令
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60
        )
        
        if result.returncode == 0:
            print("✓ 计算图任务执行成功")
            print(f"输出:\n{result.stdout[:500]}...")  # 只显示前500个字符
        else:
            print(f"✗ 计算图任务执行失败，返回码: {result.returncode}")
            print(f"标准错误:\n{result.stderr}")
            return False
        
        return True
        
    except subprocess.TimeoutExpired:
        print("✗ 命令执行超时")
        return False
    except Exception as e:
        print(f"✗ 入口文件测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """主函数"""
    print("Hydra + Ray RL Framework 最终验证")
    print("=" * 60)
    
    # 添加当前目录到Python路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, current_dir)
    
    # 运行测试
    tests = [
        ("模块导入", test_module_import),
        ("计算图功能", test_compute_graph),
        ("远程Ray连接", test_remote_ray_connection),
        ("训练协调器", test_training_coordinator),
        ("入口文件", test_entry_file),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"✗ 测试 '{test_name}' 发生异常: {e}")
            results.append((test_name, False))
        
        # 添加延迟，避免太快
        time.sleep(1)
    
    # 打印测试结果摘要
    print("\n" + "=" * 60)
    print("测试结果摘要")
    print("=" * 60)
    
    passed = 0
    failed = 0
    
    for test_name, success in results:
        status = "✓ 通过" if success else "✗ 失败"
        print(f"{test_name}: {status}")
        
        if success:
            passed += 1
        else:
            failed += 1
    
    print(f"\n总计: {len(results)} 个测试")
    print(f"通过: {passed}")
    print(f"失败: {failed}")
    
    if failed == 0:
        print("\n🎉 所有测试通过！框架已准备好使用。")
        return 0
    else:
        print(f"\n⚠️  有 {failed} 个测试失败，需要进一步调试。")
        return 1

if __name__ == "__main__":
    sys.exit(main())
