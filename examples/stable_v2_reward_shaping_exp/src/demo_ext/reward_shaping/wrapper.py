from __future__ import annotations

from typing import Any, Dict

import gymnasium as gym

from demo_ext.reward_shaping.interfaces import RewardShapingResult, RewardShapingRuntime


class RewardShapingWrapper(gym.Wrapper):
    """Thin wrapper that delegates shaping to a runtime implementation."""

    def __init__(self, env: gym.Env, runtime: RewardShapingRuntime):
        super().__init__(env)
        self.runtime = runtime

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.runtime.reset(observation, info=info if isinstance(info, dict) else None)
        return observation, info

    def step(self, action):
        next_observation, reward, terminated, truncated, info = self.env.step(action)
        info_dict: Dict[str, Any] = dict(info) if isinstance(info, dict) else {}
        result: RewardShapingResult = self.runtime.step(
            action=action,
            next_observation=next_observation,
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            info=info_dict,
        )
        info_dict.setdefault("reward_raw", float(result.raw_reward))
        info_dict["reward_shaped"] = float(result.shaped_reward)
        info_dict["reward_shaping_value"] = float(result.shaping_reward)
        diagnostics = dict(result.diagnostics)
        for key, value in diagnostics.items():
            info_dict[f"reward_shaping.{key}"] = value
        return next_observation, float(result.shaped_reward), terminated, truncated, info_dict

    def close(self):
        try:
            self.runtime.close()
        finally:
            return self.env.close()
