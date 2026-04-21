"""
不依赖numpy的自定义环境版本
用于在远程Ray集群上运行，该集群可能没有安装numpy
"""

import random
from typing import Dict, Any, Tuple, Optional, List
import gymnasium as gym
# 导入计算图装饰器
from src.compute_graph import compute_node, input_node, output_node


class CustomEnvNoNumpy(gym.Env):
    """
    不依赖numpy的自定义环境
    
    这个版本使用纯Python实现，可以在没有安装numpy的远程Ray集群上运行。
    """
    
    def __init__(self, **kwargs):
        """
        初始化环境
        
        Args:
            **kwargs: 环境配置参数
        """
        # 从配置中提取参数
        self.render_mode = kwargs.get("render_mode", "human")
        self.max_steps = kwargs.get("max_steps", 1000)
        self.reward_scale = kwargs.get("reward_scale", 1.0)
        self.difficulty = kwargs.get("difficulty", "medium")
        
        # 设置难度系数
        self.difficulty_map = {
            "easy": 0.5,
            "medium": 1.0,
            "hard": 2.0
        }
        self.difficulty_factor = self.difficulty_map.get(self.difficulty, 1.0)
        
        # 定义观察空间和动作空间（使用简单的表示）
        self.observation_shape = (84, 84, 3)
        self.action_space_size = 4
        
        # 环境状态
        self.state = None
        self.steps = 0
        self.seed_value = None
        
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[List, Dict]:
        """
        重置环境
        
        Args:
            seed: 随机种子
            options: 重置选项
            
        Returns:
            初始观察和信息字典
        """
        if seed is not None:
            self.seed_value = seed
            random.seed(seed)
        
        # 初始化状态 - 使用嵌套列表而不是numpy数组
        self.state = self._create_random_state()
        self.steps = 0
        
        # 将状态转换为观察
        # 首先展平状态，因为_process_state期望展平的1D列表
        flattened_state = self._flatten_state(self.state)
        observation = self._process_state(flattened_state)
        
        info = {
            "difficulty": self.difficulty,
            "max_steps": self.max_steps,
            "seed": seed
        }
        
        return observation, info
    
    def render(self) -> Optional[List]:
        """
        渲染环境
        
        Returns:
            渲染图像或None
        """
        if self.render_mode == "rgb_array":
            return self._render_rgb_array()
        elif self.render_mode == "human":
            self._render_human()
            return None
        else:
            return None
    
    def close(self):
        """关闭环境"""
        pass
    
    def seed(self, seed: Optional[int] = None):
        """设置随机种子"""
        self.seed_value = seed
        if seed is not None:
            random.seed(seed)
    
    # ========== 工具函数 ==========
    
    def _create_random_state(self) -> List:
        """创建随机状态（嵌套列表）"""
        height, width, channels = self.observation_shape
        state = []
        for i in range(height):
            row = []
            for j in range(width):
                pixel = []
                for k in range(channels):
                    pixel.append(random.uniform(-1.0, 1.0))
                row.append(pixel)
            state.append(row)
        return state
    
    def _flatten_state(self, state: List) -> List:
        """展平状态为1D列表"""
        flattened = []
        for row in state:
            for pixel in row:
                flattened.extend(pixel)
        return flattened
    
    def _unflatten_state(self, flattened: List, shape: Tuple[int, int, int]) -> List:
        """将1D列表恢复为嵌套列表状态"""
        height, width, channels = shape
        state = []
        idx = 0
        for i in range(height):
            row = []
            for j in range(width):
                pixel = []
                for k in range(channels):
                    pixel.append(flattened[idx])
                    idx += 1
                row.append(pixel)
            state.append(row)
        return state
    
    # ========== 计算图注解函数 ==========
    
    @input_node(outputs=["action2"])
    def _start(self, action: int) -> List:
        return {"action2": action}
    
    # observation, reward, terminated, truncated, info, done
    @output_node(inputs= ["action2"])
    def _update_state(self, action2: int) -> List:
        
        return {"observation": self.state, "reward": sum(action2)}
    
    # @input_node(outputs=["next_state"])
    # def _update_state(self, action: int) -> List:
    #     """
    #     更新状态（计算节点）
        
    #     Args:
    #         state: 当前状态（展平的1D列表）
    #         action: 动作
            
    #     Returns:
    #         下一个状态（展平的1D列表）
    #     """
    #     state_3d = self.state
        
    #     # 简单的状态更新逻辑
    #     action_effects = [-0.1, 0.1, -0.05, 0.05]
    #     if 0 <= action < len(action_effects):
    #         effect = action_effects[action] * self.difficulty_factor
            
    #         # 应用效果到每个元素
    #         new_state_3d = []
    #         for row in state_3d:
    #             new_row = []
    #             for pixel in row:
    #                 new_pixel = [max(min(channel + effect, 1.0), -1.0) for channel in pixel]
    #                 new_row.append(new_pixel)
    #             new_state_3d.append(new_row)
    #     else:
    #         new_state_3d = state_3d
        
    #     # 展平返回
    #     return {'next_state': self._flatten_state(new_state_3d)}
    
    # @compute_node(inputs=["state", "action"], outputs=["reward"])
    # def _calculate_reward(self, state: List, action: int) -> float:
    #     """
    #     计算奖励（计算节点）
        
    #     Args:
    #         state: 状态（展平的1D列表）
    #         action: 动作
            
    #     Returns:
    #         奖励值
    #     """
    #     # 简单的奖励函数
    #     target = [0.0] * len(state)
        
    #     # 计算平均距离
    #     total_distance = 0.0
    #     for s, t in zip(state, target):
    #         total_distance += abs(s - t)
    #     distance = total_distance / len(state) if state else 0.0
        
    #     reward = 1.0 / (1.0 + distance)
        
    #     # 动作惩罚
    #     action_penalty = 0.01 * abs(action - 1)  # 鼓励动作1
        
    #     return reward - action_penalty
    
    # @compute_node(inputs=["state"], outputs=["terminated"])
    # def _check_termination(self, state: List) -> bool:
    #     """
    #     检查终止条件（计算节点）
        
    #     Args:
    #         state: 状态（展平的1D列表）
            
    #     Returns:
    #         是否终止
    #     """
    #     # 检查是否达到目标
    #     target = [0.0] * len(state)
        
    #     # 计算平均距离
    #     total_distance = 0.0
    #     for s, t in zip(state, target):
    #         total_distance += abs(s - t)
    #     distance = total_distance / len(state) if state else 0.0
        
    #     return distance < 0.1
    
    # @compute_node(inputs=["state"], outputs=["observation"])
    # def _process_state(self, state: List) -> List:
    #     """
    #     处理状态为观察（计算节点）
        
    #     Args:
    #         state: 状态（展平的1D列表）
            
    #     Returns:
    #         观察（展平的1D列表，值在0-255之间）
    #     """
    #     # 将状态转换为uint8观察
    #     observation = []
    #     for value in state:
    #         # 将[-1, 1]映射到[0, 255]
    #         mapped_value = int((value + 1.0) * 127.5)
    #         # 裁剪到[0, 255]
    #         clipped_value = max(0, min(255, mapped_value))
    #         observation.append(clipped_value)
        
    #     return observation
    
    # @output_node(inputs=["observation", "reward", "terminated"])
    # def get_output(self, observation: List, reward: float, terminated: bool) -> Dict[str, Any]:
    #     """
    #     获取输出（输出节点）
        
    #     Args:
    #         observation: 观察
    #         reward: 奖励
    #         terminated: 终止标志
            
    #     Returns:
    #         输出字典
    #     """
    #     return {
    #         "observation": observation,
    #         "reward": reward,
    #         "terminated": terminated,
    #         "steps": self.steps
    #     }
    
    # ========== 渲染函数 ==========
    
    def _render_rgb_array(self) -> List:
        """渲染为RGB数组（嵌套列表）"""
        if self.state is None:
            # 返回黑色图像
            height, width, channels = self.observation_shape
            return [[[0 for _ in range(channels)] for _ in range(width)] for _ in range(height)]
        
        # 将状态转换为图像
        state_3d = self._unflatten_state(self._flatten_state(self.state), self.observation_shape)
        
        img = []
        for row in state_3d:
            img_row = []
            for pixel in row:
                img_pixel = [max(0, min(255, int((ch + 1.0) * 127.5))) for ch in pixel]
                img_row.append(img_pixel)
            img.append(img_row)
        
        return img
    
    def _render_human(self):
        """渲染到人类可读显示"""
        # 这里可以添加实际渲染逻辑
        # 目前只是打印状态信息
        if self.state is None:
            print(f"Step: {self.steps}, State: None")
        else:
            flat_state = self._flatten_state(self.state)
            print(f"Step: {self.steps}, State length: {len(flat_state)}, First few values: {flat_state[:5]}")
    
    # ========== 配置函数 ==========
    
    def get_config(self) -> Dict[str, Any]:
        """获取环境配置"""
        return {
            "render_mode": self.render_mode,
            "max_steps": self.max_steps,
            "reward_scale": self.reward_scale,
            "difficulty": self.difficulty,
            "difficulty_factor": self.difficulty_factor,
            "observation_shape": self.observation_shape,
            "action_space_size": self.action_space_size
        }
    
    def __str__(self) -> str:
        """环境字符串表示"""
        return f"CustomEnvNoNumpy(render_mode={self.render_mode}, difficulty={self.difficulty}, max_steps={self.max_steps})"


# 环境创建函数
def make_env_no_numpy(**kwargs):
    """
    创建不依赖numpy的环境实例的函数
    
    Args:
        **kwargs: 环境配置
        
    Returns:
        环境创建函数
    """
    def _init():
        env = CustomEnvNoNumpy(**kwargs)
        return env
    
    return _init


if __name__ == "__main__":
    # 测试环境
    print("Testing CustomEnvNoNumpy...")
    env = CustomEnvNoNumpy(render_mode="human", difficulty="medium")
    
    # 测试重置
    obs, info = env.reset(seed=42)
    print(f"✓ Reset environment")
    print(f"  Observation length: {len(obs)}")
    print(f"  Info: {info}")
    
    # 测试一步
    action = 1
    obs, reward, terminated, truncated, info = env.step(action)
    print(f"✓ Step with action {action}")
    print(f"  Reward: {reward:.4f}")
    print(f"  Terminated: {terminated}")
    print(f"  Truncated: {truncated}")
    print(f"  Info: {info}")
    
    # 测试计算图注解
    print("\nTesting compute graph annotations:")
    for attr_name in dir(env):
        attr = getattr(env, attr_name)
        if callable(attr) and hasattr(attr, '_compute_node_info'):
            node_info = getattr(attr, '_compute_node_info')
            print(f"  {attr_name}: {node_info}")
    
    env.close()
    print("\n✓ Environment test completed successfully")
