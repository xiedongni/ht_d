import importlib
import math
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum
import multiprocessing as mp
import gymnasium as gym
import numpy as np
import ray
from gymnasium import spaces

from src.compute_graph import compute_node, input_node, output_node
from src.engine.auto_config import AnyModule


def cw_transition_matrix(n, t):
    """Clohessy-Wiltshire 状态转移矩阵"""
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
    Phi = np.block([
        [phi_rr, phi_rv],
        [phi_vr, phi_vv]
    ])
    return Phi


def get_sun_vector(n, t, Phi):
    """
    计算t时刻的太阳矢量
    初始时刻太阳矢量为 (cosΦ, 0, sinΦ)
    t时刻后的太阳矢量是 (cos(Φ - n*t), 0, sin(Φ - n*t))
    """
    angle = Phi - n * t
    return np.array([np.cos(angle), 0, np.sin(angle)])


def check_visibility(state_a, state_b, t, Phi, sun_visibility_angle, n):
    """
    检查A是否能观察到B
    如果从A到太阳的矢量(x)和从A到B的矢量(y)的夹角小于特定值，A无法观察到B
    """
    # 从A到B的矢量
    vector_AB = state_b[:3] - state_a[:3]

    # 太阳矢量
    sun_vector = get_sun_vector(n, t, Phi)

    # 计算夹角，太阳是平行光
    dot_product = np.dot(vector_AB, sun_vector)
    norm_AB = np.linalg.norm(vector_AB)
    norm_sun = np.linalg.norm(sun_vector)

    if norm_AB < 1e-9:  # 避免除以零
        return True

    cos_angle = dot_product / (norm_AB * norm_sun)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)  # 避免数值误差
    angle = np.arccos(cos_angle)

    # 如果夹角小于阈值，认为不可见
    return angle >= sun_visibility_angle


def greedy_B_impulse(state_a, state_b, step_max):
    """B的贪婪逃逸策略"""
    rx = state_b[0] - state_a[0]
    ry = state_b[1] - state_a[1]
    rz = state_b[2] - state_a[2]
    norm = math.hypot(rx, ry, rz)
    if norm < 1e-9:
        return np.zeros(3)
    dirx, diry, dirz = rx / norm, ry / norm, rz / norm
    return step_max * np.array([dirx, diry, dirz], dtype=float)

def random_B_impulse(state_a, state_b, step_max):
    """B的随机逃逸策略"""
    # 方法1：完全随机方向
    # 生成三维空间中的随机单位向量
    theta = np.random.uniform(0, 2 * np.pi)  # 方位角
    phi = np.arccos(np.random.uniform(-1, 1))  # 天顶角
    
    dirx = math.sin(phi) * math.cos(theta)
    diry = math.sin(phi) * math.sin(theta)
    dirz = math.cos(phi)
    
    # 返回随机方向的冲量
    return step_max * np.array([dirx, diry, dirz], dtype=float)


def vector_from_spherical(mag, theta, phi):
    """球坐标转直角坐标"""
    return np.array([
        mag * math.cos(theta) * math.cos(phi),
        mag * math.cos(theta) * math.sin(phi),
        mag * math.sin(theta)
    ])

class OrbitalRendezvousEnv:


    def __init__(self, **kwargs):
        # 基础物理参数
        self.initial_distance = None
        self.dt = kwargs.get('dt', 120.0)
        self.max_steps = kwargs.get('max_episode_steps', 50)
        self.dvA_step_max = kwargs.get('dvA_step_max', 3.0)
        self.dvB_step_max = kwargs.get('dvB_step_max', 1.0)
        self.R_cap = kwargs.get('R_cap', 3000.0)
        self.n = kwargs.get('n', 0.0000727)

        # 奖励权重
        self.w_cap = kwargs.get('w_cap', 1e-4)
        self.lambda_A = kwargs.get('lambda_A', 0.8)
        self.beta_tau = kwargs.get('beta_tau', 0.01)

        self.B_policy = kwargs.get('B_policy')

        # self.module_name, self.method_name = B_policy["module"], B_policy["method"]

        # 场景参数（每次reset随机生成）
        self.have_fuel_constraint = None
        self.max_fuel = None
        self.Phi = None
        self.sun_visibility_angle = None

        # 观测空间 - 17维
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(17,), dtype=np.float32
        )

        # 动作空间 - 球坐标 [mag, theta, phi]
        self.action_space = spaces.Box(
            low=np.array([0.0, -np.pi / 2, 0.0]),
            high=np.array([self.dvA_step_max, np.pi / 2, 2 * np.pi]),
            dtype=np.float32
        )

        self.have_sun = None
        self.reset()


    # ========== 计算图注解函数 ==========
    
    @input_node(outputs=["action_data"])
    def _start(self, action, env_state: Optional[Dict] = None) -> Dict:
        """输入节点：处理动作输入和传递环境状态"""
        if env_state is None:
            # 首次调用，创建初始环境状态
            env_state = {
                "current_step": 0,
                "total_fuel_used": 0.0,
                "sun_angle": self.Phi if self.have_sun else 0.0,
                "consecutive_violations": 0,
                "previous_L": None,
                "current_trajectory": self.current_trajectory.copy()
            }
        return {
            "action_data": action,
            "env_state": env_state
        }

    @compute_node(inputs=["action_data"], outputs=["action_parsed"])
    def _parse_action(self, action_data: np.ndarray, env_state: Dict) -> Dict:
        """解析动作"""
        mag = np.clip(action_data[0], 0.0, self.dvA_step_max)
        theta = np.clip(action_data[1], -np.pi / 2, np.pi / 2)
        phi = np.clip(action_data[2] % (2 * np.pi), 0, 2 * np.pi)
        return {
            "action_parsed": {
                "mag": mag, 
                "theta": theta, 
                "phi": phi
            },
            "env_state": env_state  # 传递环境状态
        }

    @compute_node(inputs=["action_parsed"], outputs=["fuel_check"])
    def _check_fuel(self, action_parsed: Dict, env_state: Dict) -> Dict:
        """检查燃料约束"""
        mag = action_parsed["mag"]
        total_fuel_used = env_state["total_fuel_used"]
        
        if self.have_fuel_constraint and total_fuel_used + mag > self.max_fuel:
            available_fuel = max(0.0, self.max_fuel - total_fuel_used)
            mag = min(mag, available_fuel)
            fuel_violation = False
        else:
            fuel_violation = self.have_fuel_constraint and total_fuel_used >= self.max_fuel
        
        return {
            "fuel_check": {
                "available_mag": mag,
                "fuel_violation": fuel_violation
            },
            "env_state": env_state  # 传递环境状态
        }

    @compute_node(inputs=["action_parsed", "fuel_check"], outputs=["impulse_vectors"])
    def _apply_impulse(self, action_parsed: Dict, fuel_check: Dict, env_state: Dict) -> Dict:
        """应用脉冲"""
        mag = fuel_check["available_mag"]
        current_trajectory = env_state["current_trajectory"]
        total_fuel_used = env_state["total_fuel_used"]
        
        current_a = current_trajectory['state_a'].copy()
        current_b = current_trajectory['state_b'].copy()
        
        # A的脉冲
        dvA = vector_from_spherical(mag, action_parsed["theta"], action_parsed["phi"])
        
        # B的贪婪逃逸脉冲

        dvB = AnyModule(self.B_policy)(current_a, current_b, self.dvB_step_max)
        
        # 更新燃料使用量
        new_total_fuel_used = total_fuel_used + mag
        
        # 更新环境状态中的燃料使用量
        env_state["total_fuel_used"] = new_total_fuel_used
        
        return {
            "impulse_vectors": {
                "dvA": dvA,
                "dvB": dvB,
                "current_a": current_a,
                "current_b": current_b
            },
            "env_state": env_state  # 传递更新后的环境状态
        }

    @compute_node(inputs=["impulse_vectors"], outputs=["propagated_states"])
    def _propagate_orbit(self, impulse_vectors: Dict, env_state: Dict) -> Dict:
        """轨道传播"""
        dvA = impulse_vectors["dvA"]
        dvB = impulse_vectors["dvB"]
        current_a = impulse_vectors["current_a"]
        current_b = impulse_vectors["current_b"]
        current_trajectory = env_state["current_trajectory"]
        current_time = current_trajectory['time']
        
        # 应用脉冲到速度
        current_a[3:] += dvA
        current_b[3:] += dvB
        
        # Clohessy-Wiltshire传播
        Phi = cw_transition_matrix(self.n, self.dt)
        next_a = Phi @ current_a
        next_b = Phi @ current_b
        
        # 更新太阳角度
        if self.have_sun:
            sun_angle = env_state["sun_angle"]
            env_state["sun_angle"] = (sun_angle + self.n * self.dt) % (2 * np.pi)
        
        return {
            "propagated_states": {
                "next_a": next_a,
                "next_b": next_b,
                "time": current_time + self.dt
            },
            "env_state": env_state  # 传递更新后的环境状态
        }

    @compute_node(inputs=["propagated_states"], outputs=["visibility_check"])
    def _check_visibility(self, propagated_states: Dict, env_state: Dict) -> Dict:
        """检查可见性"""
        next_a = propagated_states["next_a"]
        next_b = propagated_states["next_b"]
        next_time = propagated_states["time"]
        consecutive_violations = env_state["consecutive_violations"]
        
        is_visible_after = True
        if self.have_sun:
            sun_angle = env_state["sun_angle"]
            is_visible_after = check_visibility(
                next_a, next_b, next_time,
                sun_angle, self.sun_visibility_angle, n=self.n
            )
            if not is_visible_after:
                consecutive_violations += 1
            else:
                consecutive_violations = 0
            
            env_state["consecutive_violations"] = consecutive_violations
        
        distance = np.linalg.norm(next_a[:3] - next_b[:3])
        
        return {
            "visibility_check": {
                "is_visible": is_visible_after,
                "distance": distance,
                "sunlight_violation": self.have_sun and not is_visible_after
            },
            "env_state": env_state  # 传递更新后的环境状态
        }

    @compute_node(inputs=["visibility_check", "fuel_check", "action_parsed"], 
                  outputs=["reward_computation"])
    def _compute_reward(self, visibility_check: Dict, fuel_check: Dict, 
                       action_parsed: Dict, env_state: Dict) -> Dict:
        """计算奖励"""
        distance = visibility_check["distance"]
        sunlight_violation = visibility_check["sunlight_violation"]
        fuel_violation = fuel_check["fuel_violation"]
        mag = action_parsed["mag"]
        current_step = env_state["current_step"]
        previous_L = env_state["previous_L"]
        consecutive_violations = env_state["consecutive_violations"]
        
        # 检查捕获条件
        captured = distance <= self.R_cap and visibility_check["is_visible"]
        
        if captured:
            return {
                "reward_computation": {
                    "reward": 100.0, 
                    "done": True, 
                    "captured": True
                },
                "env_state": env_state  # 传递环境状态
            }
        
        if fuel_violation:
            return {
                "reward_computation": {
                    "reward": -5.0, 
                    "done": True, 
                    "captured": False
                },
                "env_state": env_state  # 传递环境状态
            }
        
        if sunlight_violation and consecutive_violations >= 2:
            return {
                "reward_computation": {
                    "reward": -50.0, 
                    "done": True, 
                    "captured": False
                },
                "env_state": env_state  # 传递环境状态
            }
        
        reward = 0.0
        
        if sunlight_violation:
            reward -= 5
        
        # 基于优化的奖励项
        capture_term = max(0.0, distance - self.R_cap)
        L = self.w_cap * capture_term + self.lambda_A * mag
        
        if previous_L is not None:
            improvement = previous_L - L
            reward += improvement / (1.0 + self.beta_tau * (current_step + 1))
        
        # 更新 previous_L
        env_state["previous_L"] = L
        
        done = current_step >= self.max_steps - 1
        
        if done:
            final_capture_term = max(0.0, distance - self.R_cap)
            reward -= np.log1p(final_capture_term)
        
        return {
            "reward_computation": {
                "reward": reward,
                "done": done,
                "captured": False,
                "distance": distance
            },
            "env_state": env_state  # 传递更新后的环境状态
        }

    @compute_node(inputs=["propagated_states", "reward_computation"], 
                  outputs=["state_update"])
    def _update_state(self, propagated_states: Dict, reward_computation: Dict, 
                     env_state: Dict) -> Dict:
        """更新环境状态"""
        next_a = propagated_states["next_a"]
        next_b = propagated_states["next_b"]
        next_time = propagated_states["time"]
        current_step = env_state["current_step"]
        
        # 更新轨迹
        env_state["current_trajectory"] = {
            'state_a': next_a,
            'state_b': next_b,
            'time': next_time
        }
        
        # 更新步数
        env_state["current_step"] = current_step + 1
        
        return {
            "state_update": {
                "done": reward_computation["done"],
                "captured": reward_computation["captured"],
                "distance": reward_computation.get("distance", 0.0),
                "env_state": env_state  # 传递最终的环境状态
            }
        }

    @output_node(inputs=["state_update", "reward_computation"])
    def _finalize_step(self, state_update: Dict, reward_computation: Dict) -> Dict:
        """输出节点：生成最终输出"""
        env_state = state_update["env_state"]
        obs = self._get_obs(env_state)
        
        info = {
            'initial_distance': self.initial_distance,
            'distance': state_update["distance"],
            'fuel_used': env_state["total_fuel_used"],
            'step': env_state["current_step"],
            'captured': state_update["captured"],
        }
        
        return {
            "observation": obs,
            "reward": reward_computation["reward"],
            "done": state_update["done"],
            "info": info,
            'env_state': env_state  # 将环境状态传递出去，供下一步使用
        }

    # ========== 原始环境方法 ==========
    
    def _generate_random_scenario(self, have_fuel_constraint=None, have_sun=None):
        """随机生成场景配置"""
        if have_fuel_constraint is not None:
            self.have_fuel_constraint = have_fuel_constraint
        else:
            self.have_fuel_constraint = np.random.choice([True, False])
        
        if have_sun is not None:
            self.have_sun = have_sun
        else:
            self.have_sun = np.random.choice([True, False])

        if self.have_fuel_constraint:
            self.max_fuel = 20
        else:
            self.max_fuel = float('inf')

        if self.have_sun:
            self.Phi = np.random.uniform(0, 2 * np.pi)
        else:
            self.Phi = 0.0
        self.sun_visibility_angle = np.pi / 6

    def _generate_random_state(self):
        """生成随机初始状态"""
        position = np.random.uniform(-100000, 100000, 3)
        velocity = np.array([0.0, 0.0, 0.0])
        return np.concatenate([position, velocity])

    def reset(self):
        """重置环境状态"""
        self._generate_random_scenario()

        # 生成随机初始状态
        state_a = self._generate_random_state()
        state_b = self._generate_random_state()

        # 确保合理距离
        while np.linalg.norm(state_a[:3] - state_b[:3]) < 10000:
            state_b = self._generate_random_state()
        self.initial_distance = np.linalg.norm(state_a[:3] - state_b[:3])

        # 创建初始轨迹
        self.current_trajectory = {
            'state_a': state_a.copy(),
            'state_b': state_b.copy(),
            'time': 0.0
        }

        return self._get_obs()

    def _get_obs(self, env_state: Optional[Dict] = None):
        """构建17维观测向量"""
        if env_state is None:
            # 用于reset时的观测
            trajectory = self.current_trajectory
            current_step = 0
            total_fuel_used = 0.0
            sun_angle = self.Phi if self.have_sun else 0.0
        else:
            # 用于step时的观测
            trajectory = env_state["current_trajectory"]
            current_step = env_state["current_step"]
            total_fuel_used = env_state["total_fuel_used"]
            sun_angle = env_state["sun_angle"] if self.have_sun else 0.0

        state_a = trajectory['state_a']
        state_b = trajectory['state_b']
        time = trajectory['time']

        # 基础观测：A状态(6) + B状态(6) + 时间(1) = 13维
        base_obs = np.concatenate([
            state_a,
            state_b,
            [time / (self.max_steps * self.dt)]
        ])

        # 场景标志：是否有日照(1) + 是否有燃料约束(1) = 2维
        scenario_flags = np.array([
            float(self.have_sun),
            float(self.have_fuel_constraint)
        ])

        # 太阳角度：归一化到[0,1]
        sun_angle_norm = sun_angle / (2 * np.pi) if self.have_sun else 0.0

        # 燃料比例：剩余燃料比例
        if self.have_fuel_constraint:
            fuel_ratio = 1.0 - (total_fuel_used / self.max_fuel)
        else:
            fuel_ratio = 1.0

        # 组合所有观测分量
        obs_components = [
            base_obs,  # 13维
            scenario_flags,  # 2维
            [sun_angle_norm],  # 1维
            [fuel_ratio]  # 1维
        ]

        state_vector = np.concatenate(obs_components).astype(np.float32)

        return state_vector

    def render(self, mode='human'):
        """可选：环境渲染"""
        pass

    def close(self):
        """清理资源"""
        pass

    def get_attr(self, attr_name):
        return getattr(self, attr_name)

    def set_attr(self, attr_name, value):
        setattr(self, attr_name, value)