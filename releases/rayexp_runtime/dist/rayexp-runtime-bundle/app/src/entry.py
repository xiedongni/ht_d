import hydra
from omegaconf import DictConfig, OmegaConf
import ray
import logging
import sys
import os
from pathlib import Path
from typing import Dict, Any, Optional
import json
import numpy as np

import pathlib
import sys
import os

folder = pathlib.Path(__file__).parent
sys.path.insert(0, str(folder.parent))
sys.path.insert(1, str(folder.parent.parent))
__package__ = folder.name
from src.engine.compute_graph import ComputeGraph
import src.engine.compute_graph as cg
from src.engine.training_coordinator import TrainingCoordinator
import src.engine.training_coordinator as tc
import src.ray_manager as rm
from src.logging_utils import setup_logging

class NumpyJSONEncoder(json.JSONEncoder):
    """自定义JSON编码器，支持numpy数组和其他非标准类型"""
    
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        obj_dict = getattr(obj, "__dict__", None)
        if obj_dict is not None:
            return obj_dict
        try:
            return super().default(obj)
        except TypeError:
            return str(obj)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """
    主入口函数
    
    Args:
        cfg: Hydra配置对象
    """
    # 将配置转换为字典
    config_dict = OmegaConf.to_container(cfg, resolve=True)
    
    # 设置日志
    logger = setup_logging(config_dict)
    
    logger.info("Starting Hydra + Ray RL Framework")
    logger.info(f"Configuration:\n{OmegaConf.to_yaml(cfg)}")

    init_ray_connect(config_dict, logger)
    
    try:
        # 根据任务类型执行相应操作
        task = config_dict.get("task", "train")
        
        if task == "train":
            run_training(config_dict, logger)
        elif task == "evaluate":
            run_evaluation(config_dict, logger)
        elif task == "compute_graph":
            run_compute_graph(config_dict, logger)
        elif task == "visualize":
            run_visualization(config_dict, logger)
        else:
            raise ValueError(f"Unknown task: {task}")
            
    except Exception as e:
        logger.error(f"Task execution failed: {e}")
        raise
    finally:
        # 清理资源
        cleanup_resources(config_dict, logger)
        
    logger.info("Task completed successfully")

def run_training(config: Dict[str, Any], logger: logging.Logger) -> None:
    """
    运行训练任务
    
    Args:
        config: 配置字典
        logger: 日志器
    """
    logger.info("Starting training task")
    
    # 导入环境类
    env_config = config.get("environment", {})
    # env_module = env_config.get("module", "custom_env")
    # env_class_name = env_config.get("class", "CustomEnv")
    
    # try:
    #     # 动态导入环境类
    #     import importlib
    #     env_module_obj = importlib.import_module(env_module)
    #     env_class = getattr(env_module_obj, env_class_name)
    # except ImportError as e:
    #     logger.error(f"Failed to import environment module: {e}")
    #     raise
    # except AttributeError as e:
    #     logger.error(f"Environment class {env_class_name} not found: {e}")
    #     raise
    
    # 创建训练协调器
    coordinator = TrainingCoordinator(config)
    
    # 构建环境
    # env_configs = env_config.get("configs", [{}])
    coordinator.build_env(env_config)
    
    # 构建算法
    # coordinator.build_algorithm()
    
    # 添加回调函数
    try:
        from .training_coordinator import TensorboardCallback, CheckpointCallback
    except ImportError:
        from training_coordinator import TensorboardCallback, CheckpointCallback
    
    training_config = config.get("training", {})
    
    # TensorBoard回调
    if training_config.get("tensorboard_log"):
        coordinator.add_callback(TensorboardCallback())
    
    # 检查点回调
    save_freq = training_config.get("save_freq", 10000)
    checkpoint_dir = training_config.get("checkpoint_dir", "./checkpoints")
    coordinator.add_callback(CheckpointCallback(save_freq, checkpoint_dir))
    
    # 执行训练
    # train_success = ray.get(tc.train.remote(coordinator))
    # train_success = ray.get(coordinator.train.remote(coordinator))
    train_success = coordinator.train()
    
    # 评估模型
    if train_success and config.get("evaluate_after_training", True):
        evaluation_results = coordinator.evaluate()
        logger.info(f"Evaluation results: {evaluation_results}")
        pass
    
    # 保存最终模型
    coordinator.save_model()
    
    logger.info("Training task completed")


def run_evaluation(config: Dict[str, Any], logger: logging.Logger) -> None:
    """
    运行评估任务
    
    Args:
        config: 配置字典
        logger: 日志器
    """
    logger.info("Starting evaluation task")
    
    # 导入环境类
    env_config = config.get("environment", {})
    env_module = env_config.get("module", "src.envs.custom_env")
    env_class_name = env_config.get("class", "CustomEnv")
    
    try:
        import importlib
        env_module_obj = importlib.import_module(env_module)
        env_class = getattr(env_module_obj, env_class_name)
    except (ImportError, AttributeError) as e:
        logger.error(f"Failed to import environment: {e}")
        raise
    
    # 创建训练协调器
    coordinator = TrainingCoordinator(config)
    
    # 构建环境
    env_configs = env_config.get("configs", [{}])
    coordinator.build_env(env_class, env_configs)
    
    # 构建算法
    coordinator.build_algorithm()
    
    # 加载模型
    model_path = config.get("model_path", "./checkpoints/model.zip")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    coordinator.load_model(model_path)
    
    # 执行评估
    evaluation_results = coordinator.evaluate()
    
    logger.info(f"Evaluation completed. Results: {evaluation_results}")
    
    # 保存评估结果
    eval_dir = Path(config.get("evaluation", {}).get("output_dir", "./evaluation"))
    eval_dir.mkdir(parents=True, exist_ok=True)
    
    results_file = eval_dir / "evaluation_results.json"
    with open(results_file, 'w') as f:
        json.dump(evaluation_results, f, indent=2, cls=NumpyJSONEncoder)
    
    logger.info(f"Evaluation results saved to {results_file}")


def run_compute_graph(config: Dict[str, Any], logger: logging.Logger) -> None:
    """
    运行计算图任务
    
    Args:
        config: 配置字典
        logger: 日志器
    """
    logger.info("Starting compute graph task")
    
    # 在导入环境之前，确保当前目录在Python路径中
    # 这对于远程Ray集群执行非常重要
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    
    # 导入环境类
    env_config = config.get("environment", {})
    env_module = env_config.get("module", "src.envs.custom_env")
    env_class_name = env_config.get("class", "CustomEnv")
    
    try:
        import importlib
        env_module_obj = importlib.import_module(env_module)
        env_class = getattr(env_module_obj, env_class_name)
    except (ImportError, AttributeError) as e:
        logger.error(f"Failed to import environment: {e}")
        raise
    
    # 创建环境实例
    env_instance = env_class(**env_config.get("config", {}))
    
    # 创建计算图 - 传递完整配置，而不仅仅是compute_graph配置
    compute_graph_config = config.get("compute_graph", {})
    compute_graph = ComputeGraph(config)  # 传递完整配置
    
    # 从环境构建计算图
    compute_graph.build_from_env(env_instance)
    
    # 编译计算图
    compute_graph.compile()
    
    # 执行计算图
    input_data = compute_graph_config.get("input_data", {})
    output_data = compute_graph.execute(input_data)
    
    logger.info(f"Compute graph execution completed. Output: {output_data}")
    
    # 保存结果
    output_dir = Path(compute_graph_config.get("output_dir", "./compute_graph_output"))
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_file = output_dir / "compute_graph_results.json"
    with open(results_file, 'w') as f:
        json.dump(output_data, f, indent=2, cls=NumpyJSONEncoder)
    
    logger.info(f"Results saved to {results_file}")
    
    # 可视化计算图
    if compute_graph_config.get("visualize", False):
        viz_file = output_dir / "compute_graph.png"
        compute_graph.visualize(str(viz_file))
        logger.info(f"Compute graph visualization saved to {viz_file}")


def run_visualization(config: Dict[str, Any], logger: logging.Logger) -> None:
    """
    运行可视化任务
    
    Args:
        config: 配置字典
        logger: 日志器
    """
    logger.info("Starting visualization task")
    
    # 这里可以添加各种可视化功能
    # 例如：训练曲线可视化、计算图可视化、策略可视化等
    
    viz_config = config.get("visualization", {})
    viz_type = viz_config.get("type", "training_curves")
    
    if viz_type == "training_curves":
        visualize_training_curves(config, logger)
    elif viz_type == "compute_graph":
        visualize_compute_graph(config, logger)
    elif viz_type == "policy":
        visualize_policy(config, logger)
    else:
        logger.warning(f"Unknown visualization type: {viz_type}")
    
    logger.info("Visualization task completed")


def visualize_training_curves(config: Dict[str, Any], logger: logging.Logger) -> None:
    """可视化训练曲线"""
    try:
        import matplotlib.pyplot as plt
        import pandas as pd
        import numpy as np
        
        log_dir = config.get("training", {}).get("log_dir", "./logs")
        log_file = Path(log_dir) / "training.log"
        
        if not log_file.exists():
            logger.warning(f"Training log file not found: {log_file}")
            return
        
        # 这里简化处理，实际需要解析训练日志
        logger.info(f"Visualizing training curves from {log_file}")
        
        # 创建示例图表
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # 示例数据
        episodes = list(range(1, 101))
        rewards = [10 + i * 0.5 + np.random.normal(0, 2) for i in episodes]
        losses = [2.0 / (i ** 0.5) + np.random.normal(0, 0.1) for i in episodes]
        
        axes[0, 0].plot(episodes, rewards)
        axes[0, 0].set_title("Episode Rewards")
        axes[0, 0].set_xlabel("Episode")
        axes[0, 0].set_ylabel("Reward")
        
        axes[0, 1].plot(episodes, losses)
        axes[0, 1].set_title("Training Loss")
        axes[0, 1].set_xlabel("Episode")
        axes[0, 1].set_ylabel("Loss")
        
        axes[1, 0].hist(rewards, bins=20, alpha=0.7)
        axes[1, 0].set_title("Reward Distribution")
        axes[1, 0].set_xlabel("Reward")
        axes[1, 0].set_ylabel("Frequency")
        
        axes[1, 1].scatter(episodes, rewards, alpha=0.5)
        axes[1, 1].set_title("Reward Scatter")
        axes[1, 1].set_xlabel("Episode")
        axes[1, 1].set_ylabel("Reward")
        
        plt.tight_layout()
        
        # 保存图表
        output_dir = Path(config.get("visualization", {}).get("output_dir", "./visualization"))
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_file = output_dir / "training_curves.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Training curves saved to {output_file}")
        
    except ImportError:
        logger.warning("Matplotlib not installed. Skipping visualization.")
    except Exception as e:
        logger.error(f"Failed to visualize training curves: {e}")


def visualize_compute_graph(config: Dict[str, Any], logger: logging.Logger) -> None:
    """可视化计算图"""
    logger.info("Visualizing compute graph")
    # 这里可以调用ComputeGraph的visualize方法
    # 具体实现取决于配置


def visualize_policy(config: Dict[str, Any], logger: logging.Logger) -> None:
    """可视化策略"""
    logger.info("Visualizing policy")
    # 这里可以实现策略可视化


def init_ray_connect(config: Dict[str, Any], logger: logging.Logger) -> None:
    """初始化Ray连接"""
    ray_config = config.get("ray", {})
    address = ray_config.get("address")
    rm.init_ray_connect(ray_address=address)

def cleanup_resources(config: Dict[str, Any], logger: logging.Logger) -> None:
    """
    清理资源
    
    Args:
        config: 配置字典
        logger: 日志器
    """
    logger.info("Cleaning up resources")
    
    # 关闭Ray连接
    if rm.close_ray():
        logger.info("Ray connection closed")
    
    # 其他资源清理
    logger.info("Resource cleanup completed")


if __name__ == "__main__":
    # 添加当前目录和父目录到Python路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    
    # 确保src目录在Python路径中
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
    
    # 运行主函数
    main()
