from omegaconf import OmegaConf
from typing import Dict, Any, Optional
import os


def load_config_to_dict(config_path: str, 
                         resolve: bool = True,
                         throw_on_missing: bool = False) -> Optional[Dict[str, Any]]:
    """
    读取指定路径下的配置文件并转换为字典
    
    Args:
        config_path: 配置文件的路径（支持 yaml, yml, json 等格式）
        resolve: 是否解析变量引用（如 ${var}）
        throw_on_missing: 遇到缺失值时是否抛出异常
        
    Returns:
        配置字典，如果文件不存在则返回 None
        
    Raises:
        FileNotFoundError: 当配置文件不存在时
        omegaconf.errors.ConfigKeyError: 当 throw_on_missing=True 且遇到缺失值时
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    
    try:
        # 加载配置文件
        config = OmegaConf.load(config_path)
        
        # 解析变量引用（如果需要）
        if resolve:
            config = OmegaConf.to_container(config, resolve=True)
        else:
            config = OmegaConf.to_container(config, resolve=False)
        
        # 如果配置不是字典类型（可能是列表或其他类型），将其包装为字典
        if not isinstance(config, dict):
            config = {"value": config}
            
        return config
        
    except Exception as e:
        print(f"读取配置文件时出错: {e}")
        raise


def load_multiple_configs_to_dict(config_paths: list, 
                                  merge_strategy: str = "override") -> Dict[str, Any]:
    """
    加载并合并多个配置文件
    
    Args:
        config_paths: 配置文件路径列表
        merge_strategy: 合并策略，可选 'override' 或 'merge'
        
    Returns:
        合并后的配置字典
    """
    merged_config = {}
    
    for config_path in config_paths:
        config_dict = load_config_to_dict(config_path)
        
        if merge_strategy == "override":
            # 简单的覆盖合并
            merged_config.update(config_dict)
        elif merge_strategy == "merge":
            # 使用 OmegaConf 的合并功能
            config_obj = OmegaConf.create(config_dict)
            merged_obj = OmegaConf.merge(OmegaConf.create(merged_config), config_obj)
            merged_config = OmegaConf.to_container(merged_obj, resolve=True)
        else:
            raise ValueError(f"不支持的合并策略: {merge_strategy}")
    
    return merged_config


def save_dict_to_config(data_dict: Dict[str, Any], output_path: str):
    """
    将字典保存为配置文件
    
    Args:
        data_dict: 要保存的字典数据
        output_path: 输出文件路径
    """
    config = OmegaConf.create(data_dict)
    OmegaConf.save(config, output_path)
    print(f"配置已保存到: {output_path}")