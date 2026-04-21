import importlib
import math
from copy import deepcopy
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import multiprocessing as mp
import gymnasium as gym
import numpy as np
import ray
from gymnasium import spaces

from src.compute_graph import compute_node, input_node, output_node
from src.engine.auto_config import AnyModule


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


def greedy_B_impulse(observation):
    """B的贪婪逃逸策略（输入为蓝方观测）"""
    if observation is None or len(observation) < 13:
        return np.zeros(3)
    step_max = float(observation[-1])
    state_b = observation[:6]
    state_a = observation[6:12]
    rx = state_b[0] - state_a[0]
    ry = state_b[1] - state_a[1]
    rz = state_b[2] - state_a[2]
    norm = math.hypot(rx, ry, rz)
    if norm < 1e-9:
        return np.zeros(3)
    dirx, diry, dirz = rx / norm, ry / norm, rz / norm
    return step_max * np.array([dirx, diry, dirz], dtype=float)

def random_B_impulse(observation):
    """B的随机逃逸策略（输入为蓝方观测）"""
    if observation is None or len(observation) < 13:
        return np.zeros(3)
    step_max = float(observation[-1])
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

class MultiAgentOrbitalEnv:
    """多智能体轨道交会环境"""

    def __init__(self, **kwargs):
        # 基础物理参数
        self.initial_distance = None
        self.dt = kwargs.get('dt', 120.0)
        self.max_steps = kwargs.get('max_episode_steps', 50)
        self.dvA_step_max = kwargs.get('dvA_step_max', 3.0)
        self.dvB_step_max = kwargs.get('dvB_step_max', 1.0)
        self.R_cap = kwargs.get('R_cap', 3000.0)
        self.n = kwargs.get('n', 0.0000727)

        # 队伍与训练配置
        num_red = int(kwargs.get('num_red', 2))
        num_blue = int(kwargs.get('num_blue', 2))
        red_names = kwargs.get('red_names')
        blue_names = kwargs.get('blue_names')

        self.red_agents = red_names or [f"red_{i}" for i in range(num_red)]
        self.blue_agents = blue_names or [f"blue_{i}" for i in range(num_blue)]
        self.agent_names = self.red_agents + self.blue_agents

        self.training_agent_key = kwargs.get('training_agent_key', None)

        # 红方奖励权重
        self.red_team_weight = float(kwargs.get('red_team_weight', 0.5))
        self.red_personal_weight = float(kwargs.get('red_personal_weight', 0.5))
        self.reward_scale = float(kwargs.get('reward_scale', 1e-4))
        self.red_reward_threshold = float(kwargs.get('red_reward_threshold', self.R_cap))

        # OrbitalMechanics配置
        self.orbital_config = kwargs.get('orbital_config', self._default_orbital_config())

        # 参考轨道（假设追踪星在圆参考轨道上）
        self.reference_orbit_radius = kwargs.get('reference_orbit_radius', 6771.0)
        self.reference_velocity = math.sqrt(3.986004418e5 / self.reference_orbit_radius)

        # 场景参数（每次reset随机生成）
        self.have_fuel_constraint = None
        self.max_fuel = None
        self.Phi = None
        self.sun_visibility_angle = None
        self.have_sun = None

        # 观测空间 - 单体19维（包含dvA/dvB）
        self.observation_space_dict = spaces.Dict({
            name: spaces.Box(low=-np.inf, high=np.inf, shape=(19,), dtype=np.float32)
            for name in self.agent_names
        })

        # 动作空间 - 字典 {agent: [mag, theta, phi]}
        action_box = spaces.Box(
            low=np.array([0.0, -np.pi / 2, 0.0]),
            high=np.array([max(self.dvA_step_max, self.dvB_step_max), np.pi / 2, 2 * np.pi]),
            dtype=np.float32
        )
        self.action_space_dict = spaces.Dict({name: action_box for name in self.agent_names})

        self.reset()

    @property
    def observation_space(self):
        if self.training_agent_key is not None:
            return self.observation_space_dict.get(self.training_agent_key, None)
        return self.observation_space_dict

    @property
    def action_space(self):
        if self.training_agent_key is not None:
            return self.action_space_dict.get(self.training_agent_key, None)
        return self.action_space_dict

    def _default_orbital_config(self):
        return {
            'module': 'src.modules.sim.orbitalMechanics',
            'name': 'OrbitalMechanics',
            'orbit_type': 'rv',
            'propagate_type': 'one',
            'time': '2026-01-01 12:00:00',
            'time_unit': 's',
            'propagation_time': 120.0,
            'J2': {'enabled': False},
            'J3': {'enabled': False},
            'drag': {'enabled': False},
            'radiation': {'enabled': False},
            'third_body': []
        }

    def _relative_to_absolute(self, relative_state: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        reference_position = np.array([self.reference_orbit_radius, 0.0, 0.0])
        reference_velocity = np.array([0.0, self.reference_velocity, 0.0])
        relative_position_km = relative_state[:3] * 1e-3
        relative_velocity_kms = relative_state[3:] * 1e-3
        absolute_position = reference_position + relative_position_km
        absolute_velocity = reference_velocity + relative_velocity_kms
        return absolute_position, absolute_velocity

    def _absolute_to_relative(self, absolute_position: np.ndarray, absolute_velocity: np.ndarray) -> np.ndarray:
        reference_position = np.array([self.reference_orbit_radius, 0.0, 0.0])
        reference_velocity = np.array([0.0, self.reference_velocity, 0.0])
        relative_position_km = absolute_position - reference_position
        relative_velocity_kms = absolute_velocity - reference_velocity
        return np.concatenate([
            relative_position_km * 1e3,
            relative_velocity_kms * 1e3
        ])

    def _propagate_with_orbital_mechanics(self, relative_state: np.ndarray, dt: float) -> np.ndarray:
        try:
            abs_position, abs_velocity = self._relative_to_absolute(relative_state)
            config = self.orbital_config.copy()
            config.update({
                'r': abs_position.tolist(),
                'v': abs_velocity.tolist(),
                'propagate_type': 'one',
                'propagation_time': dt,
                'time_unit': 's'
            })
            orbital = AnyModule(config)
            result = orbital.propagate_with_perturbations()
            if isinstance(result, tuple) and len(result) == 6:
                rx, ry, rz, vx, vy, vz = result
            elif isinstance(result, np.ndarray):
                flat = result.flatten()
                if flat.size >= 6:
                    rx, ry, rz, vx, vy, vz = flat[:6]
                else:
                    raise ValueError(f"返回值元素不足: {flat.size}")
            else:
                arr = np.asarray(result, dtype=np.float64).flatten()
                if arr.size >= 6:
                    rx, ry, rz, vx, vy, vz = arr[:6]
                else:
                    raise ValueError(f"无法提取6个数值: {arr.size}")
            abs_position_new = np.array([rx, ry, rz])
            abs_velocity_new = np.array([vx, vy, vz])
            return self._absolute_to_relative(abs_position_new, abs_velocity_new)
        except Exception as e:
            print(f"OrbitalMechanics传播失败: {e}")
            return relative_state

    def _generate_random_scenario(self, have_fuel_constraint=None, have_sun=None):
        if have_fuel_constraint is not None:
            self.have_fuel_constraint = have_fuel_constraint
        else:
            self.have_fuel_constraint = np.random.choice([True, False])
        if have_sun is not None:
            self.have_sun = have_sun
        else:
            self.have_sun = np.random.choice([True, False])
        self.max_fuel = 20 if self.have_fuel_constraint else float('inf')
        self.Phi = np.random.uniform(0, 2 * np.pi) if self.have_sun else 0.0
        self.sun_visibility_angle = np.pi / 6

    def _generate_random_state(self) -> np.ndarray:
        distance = np.random.uniform(5000, 50000)
        direction = np.random.randn(3)
        direction = direction / np.linalg.norm(direction)
        position = direction * distance
        relative_speed = np.random.uniform(0.1, 10.0)
        velocity_direction = np.random.randn(3)
        velocity_direction = velocity_direction / np.linalg.norm(velocity_direction)
        velocity = velocity_direction * relative_speed
        return np.concatenate([position, velocity])

    def _select_training_agent(self, action: Optional[Dict[str, Any]] = None) -> str:
        if self.training_agent_key in self.agent_names:
            return self.training_agent_key
        if action:
            for key in action.keys():
                if key in self.agent_names:
                    return key
        return self.agent_names[0]

    def reset(self):
        self._generate_random_scenario()

        red_states = {name: self._generate_random_state() for name in self.red_agents}
        blue_states = {}
        for name in self.blue_agents:
            while True:
                state_b = self._generate_random_state()
                distances = [np.linalg.norm(state_b[:3] - red_states[r][:3]) for r in self.red_agents]
                if min(distances) >= 5000 and min(distances) <= 100000:
                    break
            blue_states[name] = state_b

        all_pairs = [np.linalg.norm(red_states[r][:3] - blue_states[b][:3])
                     for r in self.red_agents for b in self.blue_agents]
        self.initial_distance = float(np.min(all_pairs)) if all_pairs else 0.0

        self.current_trajectory = {
            'red_states': {k: v.copy() for k, v in red_states.items()},
            'blue_states': {k: v.copy() for k, v in blue_states.items()},
            'time': 0.0
        }

        return self._get_obs()

    def _get_obs(self, env_state: Optional[Dict] = None) -> Dict[str, np.ndarray]:
        if env_state is None:
            trajectory = self.current_trajectory
            current_step = 0
            sun_angle = self.Phi if self.have_sun else 0.0
        else:
            trajectory = env_state["current_trajectory"]
            current_step = env_state["current_step"]
            sun_angle = env_state["sun_angle"] if self.have_sun else 0.0

        time = trajectory['time']
        red_states = trajectory['red_states']
        blue_states = trajectory['blue_states']

        scenario_flags = np.array([
            float(self.have_sun),
            float(self.have_fuel_constraint)
        ])
        sun_angle_norm = sun_angle / (2 * np.pi) if self.have_sun else 0.0

        obs_dict = {}
        for agent in self.agent_names:
            if agent in red_states:
                self_state = red_states[agent]
                opponent_states = blue_states
            else:
                self_state = blue_states[agent]
                opponent_states = red_states

            if opponent_states:
                nearest_opponent = min(
                    opponent_states.values(),
                    key=lambda s: np.linalg.norm(self_state[:3] - s[:3])
                )
            else:
                nearest_opponent = np.zeros_like(self_state)

            base_obs = np.concatenate([
                self_state,
                nearest_opponent,
                [time / (self.max_steps * self.dt)]
            ])

            obs_components = [
                base_obs,
                scenario_flags,
                [sun_angle_norm],
                [1.0],
                [self.dvA_step_max],
                [self.dvB_step_max]
            ]
            obs_dict[agent] = np.concatenate(obs_components).astype(np.float32)

        return obs_dict.get(self.training_agent_key)

    # ========== 计算图注解函数 ==========

    @input_node(outputs=["action_data"])
    def _start(self, action, env_state: Optional[Dict] = None) -> Dict:
        if env_state is None:
            env_state = {
                "current_step": 0,
                "sun_angle": self.Phi if self.have_sun else 0.0,
                "current_trajectory": self.current_trajectory.copy(),
            }
        return {
            "action_data": action,
            "env_state": env_state
        }

    @compute_node(inputs=["action_data"], outputs=["action_parsed"])
    def _parse_action(self, action_data: Dict[str, Any], env_state: Dict) -> Dict:
        parsed = {}
        for name in self.agent_names:
            action = action_data.get(name)
            if action is None:
                parsed[name] = {"mag": 0.0, "theta": 0.0, "phi": 0.0}
                continue
            mag = np.clip(action[0], 0.0, max(self.dvA_step_max, self.dvB_step_max))
            theta = np.clip(action[1], -np.pi / 2, np.pi / 2)
            phi = np.clip(action[2] % (2 * np.pi), 0, 2 * np.pi)
            parsed[name] = {"mag": mag, "theta": theta, "phi": phi}
        return {
            "action_parsed": parsed,
            "env_state": env_state
        }

    @compute_node(inputs=["action_parsed"], outputs=["impulse_vectors"])
    def _apply_impulse(self, action_parsed: Dict, env_state: Dict) -> Dict:
        current_trajectory = env_state["current_trajectory"]
        red_states = {k: v.copy() for k, v in current_trajectory['red_states'].items()}
        blue_states = {k: v.copy() for k, v in current_trajectory['blue_states'].items()}

        dv_map = {}
        for name, act in action_parsed.items():
            dv_map[name] = vector_from_spherical(act["mag"], act["theta"], act["phi"])

        for name, dv in dv_map.items():
            if name in red_states:
                red_states[name][3:] += dv
            elif name in blue_states:
                blue_states[name][3:] += dv

        return {
            "impulse_vectors": {
                "red_states": red_states,
                "blue_states": blue_states
            },
            "env_state": env_state
        }

    @compute_node(inputs=["impulse_vectors"], outputs=["propagated_states"])
    def _propagate_orbit(self, impulse_vectors: Dict, env_state: Dict) -> Dict:
        red_states = impulse_vectors["red_states"]
        blue_states = impulse_vectors["blue_states"]

        next_red = {name: self._propagate_with_orbital_mechanics(state, self.dt)
                    for name, state in red_states.items()}
        next_blue = {name: self._propagate_with_orbital_mechanics(state, self.dt)
                     for name, state in blue_states.items()}

        if self.have_sun:
            sun_angle = env_state["sun_angle"]
            env_state["sun_angle"] = (sun_angle + self.n * self.dt) % (2 * np.pi)

        return {
            "propagated_states": {
                "next_red": next_red,
                "next_blue": next_blue,
                "time": env_state["current_trajectory"]["time"] + self.dt
            },
            "env_state": env_state
        }

    @compute_node(inputs=["propagated_states"], outputs=["reward_computation"])
    def _compute_reward(self, propagated_states: Dict, env_state: Dict) -> Dict:
        next_red = propagated_states["next_red"]
        next_blue = propagated_states["next_blue"]

        blue_scores = {}
        blue_nearest = {}
        for b_name, b_state in next_blue.items():
            distances = {r_name: np.linalg.norm(b_state[:3] - r_state[:3])
                         for r_name, r_state in next_red.items()}
            if distances:
                nearest_red, min_dist = min(distances.items(), key=lambda kv: kv[1])
                blue_scores[b_name] = float(min_dist)
                blue_nearest[b_name] = nearest_red
            else:
                blue_scores[b_name] = 0.0
                blue_nearest[b_name] = None

        blue_team_score = float(sum(blue_scores.values()))
        red_team_score = float(sum(self.red_reward_threshold - d for d in blue_scores.values()))

        red_scores = {}
        for r_name, r_state in next_red.items():
            distances = {b_name: np.linalg.norm(r_state[:3] - b_state[:3])
                         for b_name, b_state in next_blue.items()}
            if distances:
                _, min_dist = min(distances.items(), key=lambda kv: kv[1])
                red_scores[r_name] = float(self.red_reward_threshold - min_dist)
            else:
                red_scores[r_name] = 0.0

        captured_blues = {
            b_name: (blue_scores[b_name] <= self.R_cap)
            for b_name in next_blue.keys()
        }
        any_capture = any(captured_blues.values()) if captured_blues else False

        done_global = env_state["current_step"] >= self.max_steps - 1 or any_capture

        reward_payload = {
            "blue_scores": blue_scores,
            "red_scores": red_scores,
            "blue_team_score": blue_team_score,
            "red_team_score": red_team_score,
            "captured_blues": captured_blues,
            "done_global": done_global
        }
        return {
            "reward_computation": reward_payload,
            "env_state": env_state
        }

    @compute_node(inputs=["propagated_states", "reward_computation"], outputs=["state_update"])
    def _update_state(self, propagated_states: Dict, reward_computation: Dict, env_state: Dict) -> Dict:
        env_state["current_trajectory"] = {
            'red_states': propagated_states["next_red"],
            'blue_states': propagated_states["next_blue"],
            'time': propagated_states["time"]
        }
        env_state["current_step"] += 1
        return {
            "state_update": {
                "done_global": reward_computation["done_global"],
                "env_state": env_state
            }
        }

    @output_node(inputs=["state_update", "reward_computation"])
    def _finalize_step(self, state_update: Dict, reward_computation: Dict) -> Dict:
        env_state = state_update["env_state"]
        obs_all = self._get_obs(env_state)

        rewards = {}
        dones = {}
        for name in self.blue_agents:
            done = reward_computation["captured_blues"].get(name, False) or reward_computation["done_global"]
            reward = reward_computation["blue_scores"].get(name, 0.0) * self.reward_scale
            rewards[name] = reward
            dones[name] = done

        for name in self.red_agents:
            done = reward_computation["done_global"]
            team_term = self.red_team_weight * reward_computation["red_team_score"]
            personal_term = self.red_personal_weight * reward_computation["red_scores"].get(name, 0.0)
            reward = (team_term + personal_term) * self.reward_scale
            rewards[name] = reward
            dones[name] = done

        base_info = {
            "blue_team_score": reward_computation["blue_team_score"],
            "red_team_score": reward_computation["red_team_score"],
            "blue_scores": reward_computation["blue_scores"],
            "red_scores": reward_computation["red_scores"],
            "captured_blues": reward_computation["captured_blues"],
            "step": env_state["current_step"],
            "agent_observations": deepcopy(obs_all),
        }
        infos = {name: base_info for name in self.agent_names}
        return {
            "observation": obs_all.get(self.training_agent_key),
            "reward": rewards.get(self.training_agent_key),
            "done": dones.get(self.training_agent_key),
            "terminated": dones.get(self.training_agent_key),
            "truncated": False,
            "info": infos.get(self.training_agent_key),
            "env_state": env_state
        }

    def render(self, mode='human'):
        pass

    def close(self):
        pass

    def get_attr(self, attr_name):
        return getattr(self, attr_name)

    def set_attr(self, attr_name, value):
        setattr(self, attr_name, value)
