#!/usr/bin/env python3
"""
测试完整的训练任务
使用较少的训练步数来快速验证框架功能
"""

import os
import sys
import tempfile
import shutil
from pathlib import Path

# 添加当前目录到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

# 导入Hydra和框架组件
import hydra
from omegaconf import DictConfig, OmegaConf
import ray

# 导入框架组件
from src.entry import main as entry_main
from src.training_coordinator import TrainingCoordinator


def test_training_with_minimal_steps():
    """使用最小训练步数测试训练功能"""
    print("=" * 60)
    print("测试完整训练任务（最小步数）")
    print("=" * 60)
    
    # 创建临时目录用于测试
    temp_dir = tempfile.mkdtemp(prefix="rayrl_test_")
    print(f"使用临时目录: {temp_dir}")
    
    try:
        # 创建测试配置
        test_config = {
            "task": "train",
            "ray": {
                "address": "ray://192.168.99.242:10001"
            },
            "environment": {
                "module": "custom_env_no_numpy",
                "class": "CustomEnvNoNumpy",
                "configs": [
                    {
                        "id": 0,
                        "render_mode": "rgb_array",
                        "max_steps": 100,
                        "reward_scale": 1.0,
                        "difficulty": "easy"
                    }
                ],
                "parallel": {
                    "num_envs": 1,
                    "vectorized": True,
                    "async_reset": True
                }
            },
            "training": {
                "algorithm": "PPO",
                "policy": "MlpPolicy",
                "total_timesteps": 1000,  # 非常少的步数用于快速测试
                "n_envs": 1,
                "learning_rate": 3e-4,
                "verbose": 1,
                "tensorboard_log": None,
                "save_freq": 500,
                "checkpoint_dir": f"{temp_dir}/checkpoints",
                "evaluate_after_training": True,
                "n_eval_episodes": 2,
                "log_dir": f"{temp_dir}/logs"
            },
            "compute_graph": {
                "visualize": False
            },
            "logging": {
                "level": "INFO",
                "file": "test_training.log",
                "dir": f"{temp_dir}/logs"
            }
        }
        
        # 创建配置目录结构
        config_dir = Path(temp_dir) / "configs"
        config_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建配置文件
        config_file = config_dir / "config.yaml"
        with open(config_file, 'w') as f:
            import yaml
            yaml.dump(test_config, f, default_flow_style=False)
        
        print(f"创建配置文件: {config_file}")
        
        # 创建Hydra输出目录
        hydra_output_dir = Path(temp_dir) / "outputs"
        hydra_output_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建日志目录
        log_dir = Path(temp_dir) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建检查点目录
        checkpoint_dir = Path(temp_dir) / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # 设置环境变量
        os.environ["HYDRA_CONFIG_PATH"] = str(config_dir)
        
        # 使用Hydra运行训练
        print("\n开始训练...")
        
        # 直接调用entry_main函数
        import sys
        sys.argv = [sys.argv[0], f"hydra.run.dir={hydra_output_dir}"]
        
        # 使用Hydra上下文运行
        @hydra.main(version_base=None, config_path=str(config_dir), config_name="config")
        def test_main(cfg: DictConfig):
            # 将配置转换为字典
            config_dict = OmegaConf.to_container(cfg, resolve=True)
            
            print(f"配置:\n{OmegaConf.to_yaml(cfg)}")
            
            # 创建训练协调器
            coordinator = TrainingCoordinator(config_dict)
            
            # 导入环境类
            env_config = config_dict.get("environment", {})
            env_module = env_config.get("module", "custom_env_no_numpy")
            env_class_name = env_config.get("class", "CustomEnvNoNumpy")
            
            import importlib
            import sys
            
            # 添加src目录到Python路径
            src_dir = os.path.join(current_dir, "src")
            if src_dir not in sys.path:
                sys.path.insert(0, src_dir)
            
            # 尝试导入模块
            try:
                # 首先尝试直接导入
                env_module_obj = importlib.import_module(env_module)
            except ModuleNotFoundError as e:
                print(f"Module import error: {e}")
                print(f"Trying alternative import methods...")
                
                # 尝试从src目录导入
                try:
                    if env_module == "custom_env_no_numpy":
                        from src.custom_env_no_numpy import CustomEnvNoNumpy
                        env_class = CustomEnvNoNumpy
                    else:
                        # 尝试相对导入
                        env_module_obj = importlib.import_module(f"src.{env_module}")
                        env_class = getattr(env_module_obj, env_class_name)
                except Exception as e2:
                    print(f"Alternative import also failed: {e2}")
                    raise
            
            if not 'env_class' in locals():
                env_class = getattr(env_module_obj, env_class_name)
            
            # 构建环境
            env_configs = env_config.get("configs", [{}])
            coordinator.build_env(env_class, env_configs)
            
            # 构建算法
            coordinator.build_algorithm()
            
            # 执行训练
            coordinator.train()
            
            # 评估模型
            evaluation_results = coordinator.evaluate()
            print(f"评估结果: {evaluation_results}")
            
            # 保存模型
            coordinator.save_model()
            
            # 关闭资源
            coordinator.close()
            
            return True
        
        # 运行测试
        success = test_main()
        
        if success:
            print("\n✓ 训练测试成功完成！")
            
            # 检查生成的文件
            checkpoint_dir = Path(temp_dir) / "checkpoints"
            if checkpoint_dir.exists():
                checkpoints = list(checkpoint_dir.glob("*.zip"))
                print(f"生成的检查点: {len(checkpoints)} 个")
                for cp in checkpoints:
                    print(f"  - {cp.name}")
            
            log_dir = Path(temp_dir) / "logs"
            if log_dir.exists():
                log_files = list(log_dir.glob("*.log"))
                print(f"生成的日志文件: {len(log_files)} 个")
                for lf in log_files:
                    print(f"  - {lf.name}")
        else:
            print("\n✗ 训练测试失败！")
            
    except Exception as e:
        print(f"\n✗ 测试过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        success = False
        
    finally:
        # 清理临时目录
        if os.path.exists(temp_dir):
            print(f"\n清理临时目录: {temp_dir}")
            shutil.rmtree(temp_dir, ignore_errors=True)
    
    return success


def test_compute_graph_only():
    """仅测试计算图功能"""
    print("\n" + "=" * 60)
    print("测试计算图功能")
    print("=" * 60)
    
    try:
        # 导入必要的模块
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
        
        # 获取初始状态作为输入
        initial_state = env.get_initial_state()
        
        # 创建输入数据
        input_data = {
            "state": initial_state,
            "action": 1  # 选择一个动作
        }
        
        # 执行计算图
        output_data = compute_graph.execute(input_data)
        
        print(f"计算图执行成功！")
        print(f"输出数据: {list(output_data.keys())}")
        
        # 检查输出
        if "observation" in output_data:
            obs = output_data["observation"]
            print(f"观察空间: {len(obs) if hasattr(obs, '__len__') else 'N/A'}")
        
        if "reward" in output_data:
            print(f"奖励: {output_data['reward']}")
        
        if "terminated" in output_data:
            print(f"终止状态: {output_data['terminated']}")
        
        print("✓ 计算图测试成功！")
        return True
        
    except Exception as e:
        print(f"✗ 计算图测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """主测试函数"""
    print("Hydra + Ray RL 框架完整测试")
    print("=" * 60)
    
    # 测试1: 计算图功能
    compute_graph_success = test_compute_graph_only()
    
    # 测试2: 完整训练功能
    training_success = test_training_with_minimal_steps()
    
    # 总结结果
    print("\n" + "=" * 60)
    print("测试结果总结")
    print("=" * 60)
    
    if compute_graph_success:
        print("✓ 计算图功能: 通过")
    else:
        print("✗ 计算图功能: 失败")
    
    if training_success:
        print("✓ 训练功能: 通过")
    else:
        print("✗ 训练功能: 失败")
    
    overall_success = compute_graph_success and training_success
    
    if overall_success:
        print("\n🎉 所有测试通过！框架功能正常。")
    else:
        print("\n⚠️  部分测试失败，请检查错误信息。")
    
    return overall_success


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
