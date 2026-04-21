from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np


class TinyCounterEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, **kwargs):
        super().__init__()
        self.max_steps = int(kwargs.get("max_episode_steps", 4))
        self.reward_scale = float(kwargs.get("reward_scale", 1.0))
        self.observation_space = gym.spaces.Box(low=0.0, high=100.0, shape=(2,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self.steps = 0
        self.state = np.zeros(2, dtype=np.float32)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        del options
        self.steps = 0
        self.state = np.array([0.0, 0.0], dtype=np.float32)
        return self.state.copy(), {"steps": self.steps}

    def step(self, action: int):
        self.steps += 1
        self.state = np.array([float(self.steps), float(action)], dtype=np.float32)
        reward = float(action) * self.reward_scale
        terminated = self.steps >= self.max_steps
        truncated = False
        info = {"steps": self.steps}
        return self.state.copy(), reward, terminated, truncated, info
