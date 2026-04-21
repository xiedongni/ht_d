#!/usr/bin/env python3
"""
测试模块导入问题
"""

import os
import sys
import ray

# 添加当前目录到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

def test_remote_import():
    """测试远程导入"""
    print("测试远程模块导入...")
    
    # 创建runtime_env，包含本地代码
    runtime_env = {
        "working_dir": current_dir,
        "env_vars": {
            "PYTHONPATH": f"{current_dir}/src:{current_dir}"
        },
        "py_modules": [
            os.path.join(current_dir, "src", "custom_env_no_numpy.py"),
            os.path.join(current_dir, "src", "compute_graph.py"),
            os.path.join(current_dir, "src", "training_coordinator.py"),
        ]
    }
    
    print(f"Runtime env: {runtime_env}")
    
    # 连接到远程Ray集群
    address = "ray://192.168.99.242:10001"
    print(f"Connecting to Ray cluster at {address}")
    
    try:
        # 如果Ray已经初始化，先关闭
        if ray.is_initialized():
            ray.shutdown()
        
        # 初始化Ray连接
        ray.init(address=address, runtime_env=runtime_env)
        print("Ray initialized successfully")
        
        # 测试远程函数
        @ray.remote
        def test_import():
            try:
                import custom_env_no_numpy
                return f"Successfully imported custom_env_no_numpy: {custom_env_no_numpy.__file__}"
            except Exception as e:
                return f"Failed to import custom_env_no_numpy: {e}"
        
        # 执行远程函数
        result = ray.get(test_import.remote())
        print(f"Remote import test result: {result}")
        
        # 测试从src导入
        @ray.remote
        def test_src_import():
            try:
                from src.custom_env_no_numpy import CustomEnvNoNumpy
                return f"Successfully imported CustomEnvNoNumpy from src"
            except Exception as e:
                return f"Failed to import from src: {e}"
        
        result2 = ray.get(test_src_import.remote())
        print(f"Remote src import test result: {result2}")
        
        # 测试直接导入
        @ray.remote
        def test_direct_import():
            try:
                # 尝试直接导入文件
                import importlib.util
                spec = importlib.util.spec_from_file_location(
                    "custom_env_no_numpy",
                    "/workspace/RayRL/src/custom_env_no_numpy.py"
                )
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return f"Successfully imported via spec"
            except Exception as e:
                return f"Failed to import via spec: {e}"
        
        result3 = ray.get(test_direct_import.remote())
        print(f"Remote direct import test result: {result3}")
        
        ray.shutdown()
        return True
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_remote_import()
    if success:
        print("\n✓ 模块导入测试成功！")
    else:
        print("\n✗ 模块导入测试失败！")
