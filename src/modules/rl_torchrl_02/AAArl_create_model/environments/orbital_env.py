# environments/orbital_env.py
import numpy as np
import torch
import gym
from gym import spaces
import math
from typing import Dict, Tuple, Optional, Any
import warnings

class TorchOrbitalRendezvousEnv(gym.Env):
    """基于PyTorch的轨道交会环境"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        
        # 从配置加载参数
        self.max_steps = config.get("max_steps", 50)
        self.dt = config.get("dt", 120.0)
        self.dvA_step_max = config.get("dvA_step_max", 3.0)
        self.dvB_step_max = config.get("dvB_step_max", 1.0)
        self.R_cap = config.get("R_cap", 3000.0)
        self.n = config.get("n", 0.0000727)
        
        # 场景配置
        scenario_config = config.get("scenario", {})
        self.fixed_initial_distance = scenario_config.get("initial_distance")
        self.fixed_have_sun = scenario_config.get("have_sun")
        self.fixed_have_fuel_constraint = scenario_config.get("have_fuel_constraint")
        self.fixed_max_fuel = scenario_config.get("max_fuel", 100.0)
        
        # 奖励权重
        self.w_cap = config.get("w_cap", 1e-3)
        self.lambda_A = config.get("lambda_A", 0.1)
        self.beta_tau = config.get("beta_tau", 0.01)
        
        # 状态空间: 17维
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(17,), dtype=np.float32
        )
        
        # 动作空间: [magnitude, theta, phi]
        self.action_space = spaces.Box(
            low=np.array([0.0, -np.pi/2, 0.0]),
            high=np.array([self.dvA_step_max, np.pi/2, 2*np.pi]),
            dtype=np.float32
        )
        
        # 环境状态
        self.current_step = 0
        self.total_fuel_used = 0.0
        self.consecutive_violations = 0
        self.sun_angle = 0.0
        self.min_distance = float('inf')
        
        # 当前轨迹状态
        self.state_a = None  # [rx, ry, rz, vx, vy, vz]
        self.state_b = None
        self.time = 0.0
        
        # 场景变量
        self.initial_distance = None
        self.have_sun = None
        self.have_fuel_constraint = None
        self.max_fuel = None
        self.Phi = None  # 太阳初始相位
        
    def reset(self) -> np.ndarray:
        """重置环境状态"""
        # 随机生成或使用固定场景配置
        self._generate_scenario()
        
        # 生成初始状态
        self._generate_initial_state()
        
        # 重置环境变量
        self.current_step = 0
        self.total_fuel_used = 0.0
        self.consecutive_violations = 0
        self.sun_angle = self.Phi if self.have_sun else 0.0
        self.time = 0.0
        self.min_distance = float('inf')
        
        return self._get_observation()
    
    def _generate_scenario(self):
        """生成场景配置"""
        # 太阳约束
        if self.fixed_have_sun is not None:
            self.have_sun = self.fixed_have_sun
        else:
            self.have_sun = np.random.choice([True, False])
        
        # 燃料约束
        if self.fixed_have_fuel_constraint is not None:
            self.have_fuel_constraint = self.fixed_have_fuel_constraint
        else:
            self.have_fuel_constraint = np.random.choice([True, False])
        
        # 最大燃料
        if self.fixed_max_fuel is not None:
            self.max_fuel = self.fixed_max_fuel
        elif self.have_fuel_constraint:
            self.max_fuel = np.random.uniform(20.0, 100.0)
        else:
            self.max_fuel = float('inf')
        
        # 太阳相位
        if self.have_sun:
            self.Phi = np.random.uniform(0, 2 * np.pi)
        else:
            self.Phi = 0.0
    
    def _generate_initial_state(self):
        """生成初始状态"""
        # 生成航天器A的初始状态（在目标轨道附近）
        self.state_a = np.zeros(6)
        self.state_a[:3] = np.random.uniform(-1000, 1000, 3)  # 位置
        self.state_a[3:] = np.random.uniform(-10, 10, 3)     # 速度
        
        # 生成航天器B的初始状态
        self.state_b = np.zeros(6)
        
        # 确保初始距离
        if self.fixed_initial_distance is not None:
            target_distance = self.fixed_initial_distance
        else:
            target_distance = np.random.uniform(10000, 100000)
        
        # 在随机方向设置B
        direction = np.random.randn(3)
        direction = direction / np.linalg.norm(direction)
        self.state_b[:3] = self.state_a[:3] + direction * target_distance
        
        self.initial_distance = target_distance
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """执行一步动作"""
        # 解析动作
        mag = np.clip(action[0], 0, self.dvA_step_max)
        theta = np.clip(action[1], -np.pi/2, np.pi/2)
        phi = np.clip(action[2] % (2*np.pi), 0, 2*np.pi)
        
        # 燃料约束检查
        if self.have_fuel_constraint and self.total_fuel_used + mag > self.max_fuel:
            available_fuel = max(0.0, self.max_fuel - self.total_fuel_used)
            mag = min(mag, available_fuel)
        
        # 执行动力学更新
        reward, done = self._apply_dynamics(mag, theta, phi)
        
        # 更新步数
        self.current_step += 1
        if self.current_step >= self.max_steps:
            done = True
        
        # 获取观测
        obs = self._get_observation()
        
        # 构建info字典
        distance = np.linalg.norm(self.state_a[:3] - self.state_b[:3])
        info = {
            'distance': distance,
            'fuel_used': self.total_fuel_used,
            'step': self.current_step,
            'is_visible': True,  # 简化的可见性检查
            'initial_distance': self.initial_distance,
            'have_sun': self.have_sun,
            'have_fuel_constraint': self.have_fuel_constraint
        }
        
        return obs, reward, done, info
    
    def _apply_dynamics(self, mag: float, theta: float, phi: float) -> Tuple[float, bool]:
        """应用动力学更新"""
        # 计算A的脉冲
        dvA = self._spherical_to_cartesian(mag, theta, phi)
        
        # B的贪婪逃逸策略
        relative_pos = self.state_b[:3] - self.state_a[:3]
        distance = np.linalg.norm(relative_pos)
        if distance > 1e-9:
            direction = relative_pos / distance
            dvB = direction * self.dvB_step_max
        else:
            dvB = np.zeros(3)
        
        # 更新燃料使用
        self.total_fuel_used += mag
        
        # 应用脉冲
        self.state_a[3:] += dvA
        self.state_b[3:] += dvB
        
        # 轨道传播（使用CW方程）
        Phi = self._cw_transition_matrix(self.n, self.dt)
        self.state_a = Phi @ self.state_a
        self.state_b = Phi @ self.state_b
        
        # 更新时间
        self.time += self.dt
        
        # 更新太阳角度
        if self.have_sun:
            self.sun_angle = (self.sun_angle + self.n * self.dt) % (2 * np.pi)
        
        # 计算奖励和终止条件
        distance = np.linalg.norm(self.state_a[:3] - self.state_b[:3])
        reward, done = self._compute_reward(distance, mag)
        
        return reward, done
    
    def _cw_transition_matrix(self, n: float, t: float) -> np.ndarray:
        """Clohessy-Wiltshire状态转移矩阵"""
        s = np.sin(n * t)
        c = np.cos(n * t)
        
        phi_rr = np.array([
            [1, 0, 6 * n * t - 6 * s],
            [0, c, 0],
            [0, 0, 4 - 3 * c]
        ])
        
        phi_rv = np.array([
            [4 * s / n - 3 * t, 0, (2 - 2 * c) / n],
            [0, s / n, 0],
            [(2 * c - 2) / n, 0, s / n]
        ])
        
        phi_vr = np.array([
            [0, 0, 6 * n - 6 * n * c],
            [0, -n * s, 0],
            [0, 0, 3 * n * s]
        ])
        
        phi_vv = np.array([
            [4 * c - 3, 0, 2 * s],
            [0, c, 0],
            [-2 * s, 0, c]
        ])
        
        return np.block([[phi_rr, phi_rv], [phi_vr, phi_vv]])
    
    def _spherical_to_cartesian(self, mag: float, theta: float, phi: float) -> np.ndarray:
        """球坐标转直角坐标"""
        return np.array([
            mag * np.cos(theta) * np.cos(phi),
            mag * np.cos(theta) * np.sin(phi),
            mag * np.sin(theta)
        ])
    
    def _compute_reward(self, distance: float, fuel_used: float) -> Tuple[float, bool]:
        """计算奖励"""
        # 更新最小距离
        self.min_distance = min(self.min_distance, distance)
        
        # 1. 距离减少奖励
        if distance < self.min_distance:
            distance_reward = 1.0
        else:
            distance_reward = -0.1
        
        # 2. 捕获奖励
        if distance <= self.R_cap:
            capture_bonus = 50.0
            done = True
            reward = distance_reward + capture_bonus
            return reward, done
        
        # 3. 进度奖励
        progress = (self.initial_distance - distance) / self.initial_distance
        progress_reward = progress * 2.0
        
        # 4. 燃料惩罚
        fuel_penalty = -fuel_used * 0.0001
        
        reward = distance_reward + progress_reward + fuel_penalty
        reward = np.clip(reward, -5.0, 55.0)
        
        # 终止条件
        done = (
            self.current_step >= self.max_steps - 1 or
            distance > self.initial_distance * 2 or
            (self.have_fuel_constraint and self.total_fuel_used >= self.max_fuel)
        )
        
        # 违规终止惩罚
        if done and self.have_fuel_constraint and self.total_fuel_used >= self.max_fuel:
            reward = -5.0
        
        return reward, done
    
    def _get_observation(self) -> np.ndarray:
        """构建17维观测向量"""
        # 归一化观测
        obs_parts = []
        
        # A状态 (6维)
        obs_parts.append(self.state_a[:3] / 100000.0)  # 位置归一化
        obs_parts.append(self.state_a[3:] / 1000.0)    # 速度归一化
        
        # B状态 (6维)
        obs_parts.append(self.state_b[:3] / 100000.0)
        obs_parts.append(self.state_b[3:] / 1000.0)
        
        # 时间 (1维)
        obs_parts.append([self.time / (self.max_steps * self.dt)])
        
        # 场景标志 (2维)
        obs_parts.append([float(self.have_sun), float(self.have_fuel_constraint)])
        
        # 太阳角度 (1维)
        sun_angle_norm = self.sun_angle / (2 * np.pi) if self.have_sun else 0.0
        obs_parts.append([sun_angle_norm])
        
        # 燃料比例 (1维)
        if self.have_fuel_constraint:
            fuel_ratio = 1.0 - (self.total_fuel_used / self.max_fuel)
        else:
            fuel_ratio = 1.0
        obs_parts.append([fuel_ratio])
        
        # 合并所有部分
        obs = np.concatenate(obs_parts, dtype=np.float32)
        
        # 确保维度正确
        assert obs.shape == (17,), f"观测维度错误: {obs.shape}"
        
        return obs
    
    def render(self, mode='human'):
        """可选：环境渲染"""
        pass
    
    def close(self):
        """清理资源"""
        pass