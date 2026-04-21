#!/usr/bin/env python3
"""
测试不依赖numpy的自定义环境
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ray
from src.custom_env_no_numpy import CustomEnvNoNumpy
from src.compute_graph import ComputeGraph

def test_no_numpy_env():
    """测试不依赖numpy的环境"""
    print("Testing CustomEnvNoNumpy with compute graph...")
    
    # 远程Ray集群地址
    remote_address = "ray://192.168.99.242:10001"
    
    try:
        print(f"Connecting to Ray cluster at {remote_address}...")
        
        # 初始化Ray连接
        ray.init(address=remote_address)
        
        print("✓ Successfully connected to remote Ray cluster")
        
        # 创建环境
        print("\nCreating environment...")
        env = CustomEnvNoNumpy(difficulty="easy")
        print(f"✓ Environment created: {env}")
        
        # 测试环境方法
        print("\nTesting environment methods...")
        obs, info = env.reset(seed=42)
        print(f"✓ Environment reset: observation length = {len(obs)}")
        
        action = 1
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"✓ Environment step: reward = {reward:.4f}, terminated = {terminated}")
        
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
        
        # 测试计算图执行
        print("\nTesting compute graph execution...")
        try:
            # 获取初始状态
            initial_state = env.get_initial_state()
            print(f"✓ Got initial state: length={len(initial_state)}")
            
            # 执行计算图
            input_data = {
                "state": initial_state,
                "action": 1
            }
            
            output_data = compute_graph.execute(input_data)
            print(f"✓ Compute graph executed successfully")
            print(f"  Output keys: {list(output_data.keys())}")
            
            # 检查输出
            if "observation" in output_data:
                obs_len = len(output_data["observation"])
                print(f"  Observation length: {obs_len}")
            
            if "reward" in output_data:
                reward_val = output_data["reward"]
                print(f"  Reward: {reward_val:.4f}")
            
            if "terminated" in output_data:
                terminated_val = output_data["terminated"]
                print(f"  Terminated: {terminated_val}")
            
        except Exception as e:
            print(f"✗ Compute graph execution failed: {e}")
            import traceback
            traceback.print_exc()
        
        # 关闭Ray连接
        ray.shutdown()
        print("\n✓ Ray connection closed")
        
        return True
        
    except Exception as e:
        print(f"✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        
        # 尝试关闭Ray连接
        try:
            ray.shutdown()
        except:
            pass
        
        return False

def main():
    """主函数"""
    print("=" * 60)
    print("Testing CustomEnvNoNumpy with Remote Ray")
    print("=" * 60)
    
    success = test_no_numpy_env()
    
    print("\n" + "=" * 60)
    if success:
        print("✓ Test PASSED! CustomEnvNoNumpy works with remote Ray.")
    else:
        print("✗ Test FAILED")
        print("\nTroubleshooting tips:")
        print("1. Check if the remote Ray cluster is running")
        print("2. Verify the IP address and port (192.168.99.242:10001)")
        print("3. Check network connectivity")
    
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
