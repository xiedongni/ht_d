import gymnasium as gym
import numpy as np
from typing import Dict, Any, Tuple, Optional

from src.compute_graph import compute_node, input_node, output_node


class CustomEnv(gym.Env):
    """
    自定义环境示例
    
    用户可以通过继承此类并添加计算图注解来创建自己的环境。
    系统会自动检测带有注解的函数并构建计算图。
    """
    
    def __init__(self, **kwargs):
        """
        初始化环境
        
        Args:
            **kwargs: 环境配置参数
        """
        super().__init__()
        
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
        
        # 定义观察空间和动作空间
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(84, 84, 3), dtype=np.uint8
        )
        self.action_space = gym.spaces.Discrete(4)
        
        # 环境状态
        self.state = None
        self.steps = 0
        self.seed_value = None
        
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """
        重置环境
        
        Args:
            seed: 随机种子
            options: 重置选项
            
        Returns:
            初始观察和信息字典
        """
        super().reset(seed=seed)
        
        if seed is not None:
            self.seed_value = seed
            np.random.seed(seed)
        
        # 初始化状态
        self.state = np.random.randn(84, 84, 3).astype(np.float32)
        self.steps = 0
        
        # 将状态转换为观察
        observation = self._process_state(self.state)
        
        info = {
            "difficulty": self.difficulty,
            "max_steps": self.max_steps,
            "seed": seed
        }
        
        return observation, info
    
    
    def render(self) -> Optional[np.ndarray]:
        pass
    
    def close(self):
        """关闭环境"""
        pass
    
    def seed(self, seed: Optional[int] = None):
        """设置随机种子"""
        self.seed_value = seed
        if seed is not None:
            np.random.seed(seed)
    
    # ========== 计算图注解函数 ==========
    

    
    @input_node(outputs=["next_state"])
    def _update_state(self, action: int) -> np.ndarray:
        """
        更新状态（计算节点）
        
        Args:
            state: 当前状态
            action: 动作
            
        Returns:
            下一个状态
        """
        # 简单的状态更新逻辑
        action_effect = np.array([-0.1, 0.1, -0.05, 0.05])[action]
        next_state = self.state + action_effect * self.difficulty_factor
        return {"next_state": next_state}
    
    @compute_node(outputs=["reward"])
    def _calculate_reward(self, state: np.ndarray, action: int) -> float:
        """
        计算奖励（计算节点）
        
        Args:
            state: 状态
            action: 动作
            
        Returns:
            奖励值
        """
        # 简单的奖励函数
        target = np.zeros_like(state)
        distance = np.mean(np.abs(state - target))
        reward = 1.0 / (1.0 + distance)
        
        # 动作惩罚
        action_penalty = 0.01 * abs(action - 1)  # 鼓励动作1
        
        return {"reward": reward - action_penalty}
    
    @compute_node(inputs=["state"], outputs=["terminated"])
    def _check_termination(self, state: np.ndarray) -> bool:
        """
        检查终止条件（计算节点）
        
        Args:
            state: 状态
            
        Returns:
            是否终止
        """
        # 检查是否达到目标
        target = np.zeros_like(state)
        distance = np.mean(np.abs(state - target))
        return distance < 0.1
    
    @compute_node(inputs=["state"], outputs=["observation"])
    def _process_state(self, state) -> np.ndarray:
        """
        处理状态为观察（计算节点）
        
        Args:
            state: 状态（可以是列表或numpy数组）
            
        Returns:
            观察
        """
        # 确保状态是numpy数组
        if not isinstance(state, np.ndarray):
            state = np.array(state, dtype=np.float32)
        
        # 将状态转换为uint8观察
        observation = ((state + 1.0) * 127.5).astype(np.uint8)
        return np.clip(observation, 0, 255)
    
    @output_node(inputs=["observation", "reward", "terminated"])
    def get_output(self, observation: np.ndarray, reward: float, terminated: bool) -> Dict[str, Any]:
        """
        获取输出（输出节点）
        
        Args:
            observation: 观察
            reward: 奖励
            terminated: 终止标志
            
        Returns:
            输出字典
        """
        return {
            "observation": observation,
            "reward": reward,
            "terminated": terminated,
            "steps": self.steps
        }
    
    # ========== 渲染函数 ==========
    
    def _render_rgb_array(self) -> np.ndarray:
        """渲染为RGB数组"""
        if self.state is None:
            return np.zeros((84, 84, 3), dtype=np.uint8)
        
        # 将状态转换为图像
        img = ((self.state + 1.0) * 127.5).astype(np.uint8)
        return np.clip(img, 0, 255)
    
    def _render_human(self):
        """渲染到人类可读显示"""
        # 这里可以添加实际渲染逻辑
        # 目前只是打印状态信息
        print(f"Step: {self.steps}, State shape: {self.state.shape if self.state is not None else 'None'}")
    
    # ========== 工具函数 ==========
    
    def get_config(self) -> Dict[str, Any]:
        """获取环境配置"""
        return {
            "render_mode": self.render_mode,
            "max_steps": self.max_steps,
            "reward_scale": self.reward_scale,
            "difficulty": self.difficulty,
            "difficulty_factor": self.difficulty_factor
        }
    
    def __str__(self) -> str:
        """环境字符串表示"""
        return f"CustomEnv(render_mode={self.render_mode}, difficulty={self.difficulty}, max_steps={self.max_steps})"


# 环境创建函数，用于向量化环境
def make_env(**kwargs):
    """
    创建环境实例的函数
    
    Args:
        **kwargs: 环境配置
        
    Returns:
        环境创建函数
    """
    def _init():
        env = CustomEnv(**kwargs)
        return env
    
    return _init


# 环境注册（可选）
def register_custom_env():
    """注册自定义环境到gym"""
    try:
        gym.register(
            id="CustomEnv-v0",
            entry_point="custom_env:CustomEnv",
            max_episode_steps=1000,
            reward_threshold=100.0,
        )
        print("CustomEnv registered successfully")
    except Exception as e:
        print(f"Failed to register CustomEnv: {e}")


if __name__ == "__main__":
    # 测试环境
    env = CustomEnv(render_mode="human", difficulty="medium")
    obs, info = env.reset(seed=42)
    print(f"Initial observation shape: {obs.shape}")
    print(f"Info: {info}")
    
    # 测试一步
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print(f"Step reward: {reward}, terminated: {terminated}, truncated: {truncated}")
    
    # 测试计算图注解
    print("\nTesting compute graph annotations:")
    for attr_name in dir(env):
        attr = getattr(env, attr_name)
        if callable(attr) and hasattr(attr, '_compute_node_info'):
            node_info = getattr(attr, '_compute_node_info')
            print(f"  {attr_name}: {node_info}")
    
    env.close()
    print("\nEnvironment test completed successfully")
