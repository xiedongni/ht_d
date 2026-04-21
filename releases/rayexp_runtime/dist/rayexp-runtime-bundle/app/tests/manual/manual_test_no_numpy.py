#!/usr/bin/env python3
"""
测试不依赖numpy的远程Ray任务
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ray

def test_simple_remote_task():
    """测试简单的远程任务，不依赖numpy"""
    print("Testing simple remote task without numpy...")
    
    # 远程Ray集群地址
    remote_address = "ray://192.168.99.242:10001"
    
    try:
        print(f"Connecting to Ray cluster at {remote_address}...")
        
        # 初始化Ray连接
        ray.init(address=remote_address)
        
        print("✓ Successfully connected to remote Ray cluster")
        
        # 定义一个完全不依赖numpy的简单函数
        @ray.remote
        def simple_task(x, y):
            """简单的加法任务，不依赖任何外部库"""
            return x + y
        
        # 执行远程任务
        result_ref = simple_task.remote(10, 20)
        result = ray.get(result_ref)
        
        print(f"✓ Simple remote task executed successfully: 10 + 20 = {result}")
        
        # 测试更复杂的函数，但仍然不依赖numpy
        @ray.remote
        def process_data(data):
            """处理数据，使用纯Python"""
            if isinstance(data, list):
                # 计算平均值
                return sum(data) / len(data) if data else 0
            elif isinstance(data, dict):
                # 返回键值对数量
                return len(data)
            else:
                return str(data)
        
        # 测试列表处理
        list_result = ray.get(process_data.remote([1, 2, 3, 4, 5]))
        print(f"✓ List processing: average of [1,2,3,4,5] = {list_result}")
        
        # 测试字典处理
        dict_result = ray.get(process_data.remote({"a": 1, "b": 2, "c": 3}))
        print(f"✓ Dict processing: length of {{'a':1,'b':2,'c':3}} = {dict_result}")
        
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

def test_custom_env_without_numpy():
    """测试不使用numpy的自定义环境"""
    print("\n" + "=" * 60)
    print("Testing custom environment without numpy...")
    
    # 创建一个简单的环境类，不依赖numpy
    class SimpleEnv:
        def __init__(self, difficulty="easy"):
            self.difficulty = difficulty
            self.difficulty_map = {
                "easy": 0.5,
                "medium": 1.0,
                "hard": 2.0
            }
            self.difficulty_factor = self.difficulty_map.get(difficulty, 1.0)
            self.state = [0.0, 0.0, 0.0, 0.0]  # 使用列表而不是numpy数组
            self.steps = 0
            self.max_steps = 1000
        
        def reset(self):
            """重置环境"""
            self.state = [0.0, 0.0, 0.0, 0.0]
            self.steps = 0
            return self.state.copy()
        
        def step(self, action):
            """执行一步"""
            self.steps += 1
            
            # 简单的状态更新，使用纯Python
            action_effects = [-0.1, 0.1, -0.05, 0.05]
            if 0 <= action < len(action_effects):
                effect = action_effects[action] * self.difficulty_factor
                self.state = [s + effect for s in self.state]
            
            # 简单的奖励计算
            target = [0.0, 0.0, 0.0, 0.0]
            distance = sum(abs(s - t) for s, t in zip(self.state, target)) / len(self.state)
            reward = 1.0 / (1.0 + distance)
            
            # 动作惩罚
            action_penalty = 0.01 * abs(action - 1)
            
            # 检查终止
            terminated = distance < 0.1
            truncated = self.steps >= self.max_steps
            
            info = {
                "steps": self.steps,
                "action": action,
                "reward": reward,
                "difficulty": self.difficulty
            }
            
            return self.state.copy(), reward - action_penalty, terminated, truncated, info
        
        def get_initial_state(self):
            """获取初始状态"""
            import random
            return [random.uniform(-1, 1) for _ in range(4)]
    
    # 测试环境
    env = SimpleEnv(difficulty="medium")
    print("✓ Created SimpleEnv without numpy")
    
    # 测试环境方法
    state = env.reset()
    print(f"✓ Reset environment: state = {state}")
    
    action = 1
    next_state, reward, terminated, truncated, info = env.step(action)
    print(f"✓ Step with action {action}: reward = {reward:.4f}, terminated = {terminated}")
    
    # 测试远程执行环境方法
    try:
        # 连接到Ray
        remote_address = "ray://192.168.99.242:10001"
        ray.init(address=remote_address)
        
        print("\nTesting remote execution of environment methods...")
        
        # 创建远程任务
        @ray.remote
        def remote_env_step(env_state, action, difficulty_factor):
            """远程执行环境步骤"""
            # 简单的状态更新
            action_effects = [-0.1, 0.1, -0.05, 0.05]
            if 0 <= action < len(action_effects):
                effect = action_effects[action] * difficulty_factor
                next_state = [s + effect for s in env_state]
            else:
                next_state = env_state.copy()
            
            # 简单的奖励计算
            target = [0.0, 0.0, 0.0, 0.0]
            distance = sum(abs(s - t) for s, t in zip(next_state, target)) / len(next_state)
            reward = 1.0 / (1.0 + distance)
            
            # 动作惩罚
            action_penalty = 0.01 * abs(action - 1)
            
            # 检查终止
            terminated = distance < 0.1
            
            return next_state, reward - action_penalty, terminated
        
        # 执行远程任务
        initial_state = env.get_initial_state()
        result_ref = remote_env_step.remote(initial_state, 2, env.difficulty_factor)
        remote_state, remote_reward, remote_terminated = ray.get(result_ref)
        
        print(f"✓ Remote env step executed successfully")
        print(f"  Initial state: {initial_state}")
        print(f"  Next state: {remote_state}")
        print(f"  Reward: {remote_reward:.4f}")
        print(f"  Terminated: {remote_terminated}")
        
        ray.shutdown()
        return True
        
    except Exception as e:
        print(f"✗ Remote execution failed: {e}")
        import traceback
        traceback.print_exc()
        
        try:
            ray.shutdown()
        except:
            pass
        
        return False

def main():
    """主函数"""
    print("=" * 60)
    print("Testing Remote Ray Without Numpy")
    print("=" * 60)
    
    # 测试简单任务
    success1 = test_simple_remote_task()
    
    # 测试自定义环境
    success2 = test_custom_env_without_numpy()
    
    print("\n" + "=" * 60)
    if success1 and success2:
        print("✓ All tests PASSED! Remote Ray works without numpy.")
    else:
        print("✗ Some tests FAILED")
        
        if not success1:
            print("  - Simple remote task test failed")
        if not success2:
            print("  - Custom environment test failed")
    
    return success1 and success2

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
