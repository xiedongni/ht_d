#!/usr/bin/env python3
"""
测试远程Ray集群连接
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ray
from src.custom_env import CustomEnv
from src.compute_graph import ComputeGraph

def test_remote_connection():
    """测试远程Ray集群连接"""
    print("Testing remote Ray cluster connection...")
    
    # 远程Ray集群地址
    remote_address = "ray://192.168.99.242:10001"
    
    try:
        print(f"Connecting to Ray cluster at {remote_address}...")
        
        # 初始化Ray连接
        ray.init(address=remote_address)
        
        print("✓ Successfully connected to remote Ray cluster")
        
        # 测试远程任务执行
        @ray.remote
        def remote_task(x):
            return x * 2
        
        # 执行远程任务
        result_ref = remote_task.remote(21)
        result = ray.get(result_ref)
        
        print(f"✓ Remote task executed successfully: 21 * 2 = {result}")
        
        # 测试环境创建
        print("\nTesting environment creation...")
        env = CustomEnv(difficulty="easy")
        print(f"✓ Environment created: {env}")
        
        # 测试计算图构建
        print("\nTesting compute graph building...")
        compute_graph = ComputeGraph({
            "ray": {
                "address": remote_address
            },
            "parallelism": 2,
            "execution_strategy": "pipeline"
        })
        
        compute_graph.build_from_env(env)
        print(f"✓ Compute graph built with {len(compute_graph.nodes)} nodes")
        
        # 编译计算图
        compute_graph.compile()
        print("✓ Compute graph compiled")
        
        # 测试计算图执行（简化版）
        print("\nTesting compute graph execution...")
        try:
            # 获取初始状态
            initial_state = env.get_initial_state()
            print(f"✓ Got initial state: shape={initial_state.shape}")
            
            # 执行计算图
            input_data = {
                "state": initial_state,
                "action": 1
            }
            
            output_data = compute_graph.execute(input_data)
            print(f"✓ Compute graph executed successfully")
            print(f"  Output keys: {list(output_data.keys())}")
            
        except Exception as e:
            print(f"✗ Compute graph execution failed: {e}")
            import traceback
            traceback.print_exc()
        
        # 关闭Ray连接
        ray.shutdown()
        print("\n✓ Ray connection closed")
        
        return True
        
    except Exception as e:
        print(f"✗ Failed to connect to remote Ray cluster: {e}")
        import traceback
        traceback.print_exc()
        
        # 尝试回退到本地Ray
        print("\nTrying local Ray as fallback...")
        try:
            ray.init()
            print("✓ Connected to local Ray")
            
            # 测试本地任务
            @ray.remote
            def local_task(x):
                return x + 1
            
            result_ref = local_task.remote(10)
            result = ray.get(result_ref)
            print(f"✓ Local task executed: 10 + 1 = {result}")
            
            ray.shutdown()
            return False  # 远程连接失败，但本地成功
            
        except Exception as e2:
            print(f"✗ Local Ray also failed: {e2}")
            return False

def main():
    """主函数"""
    print("=" * 60)
    print("Remote Ray Cluster Connection Test")
    print("=" * 60)
    
    success = test_remote_connection()
    
    print("\n" + "=" * 60)
    if success:
        print("✓ Remote Ray cluster test PASSED!")
    else:
        print("✗ Remote Ray cluster test FAILED")
        print("\nTroubleshooting tips:")
        print("1. Check if the remote Ray cluster is running")
        print("2. Verify the IP address and port (192.168.99.242:10001)")
        print("3. Check network connectivity")
        print("4. Ensure Ray version compatibility")
    
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
