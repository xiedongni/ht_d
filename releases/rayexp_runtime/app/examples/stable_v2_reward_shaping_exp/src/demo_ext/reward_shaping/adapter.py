from __future__ import annotations

import copy
from typing import Any, Dict, Mapping, Optional

import gymnasium as gym

from src.config_runtime import instantiate_component
from src.engine.rllib_env import SingleAgentRLlibAdapter

from demo_ext.reward_shaping.collector import TrajectoryCollectionWrapper
from demo_ext.reward_shaping.factory import (
    build_reward_shaping_runtime,
    build_state_adapter,
    build_trajectory_collector,
)
from demo_ext.reward_shaping.wrapper import RewardShapingWrapper


class ProjectSingleAgentAdapter(gym.Env):
    """
    Project-local single-agent adapter with optional post-adapter wrappers.

    This keeps reward shaping and dataset collection outside the base env and
    outside the algorithm implementation, which minimizes compatibility risk.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        env_config: Dict[str, Any],
        *,
        post_adapter_wrappers: Optional[list[Mapping[str, Any]]] = None,
    ):
        super().__init__()
        self.config = copy.deepcopy(dict(env_config))
        reward_shaping_cfg = self.config.get("reward_shaping")
        collection_cfg = self.config.get("trajectory_collection")
        clean_env_config = copy.deepcopy(dict(env_config))
        clean_env_config.pop("reward_shaping", None)
        clean_env_config.pop("trajectory_collection", None)
        self._inner_adapter = SingleAgentRLlibAdapter(clean_env_config)
        self.base_env = self._inner_adapter
        current_env: gym.Env = self._inner_adapter

        state_adapter_cfg = None
        for candidate in (reward_shaping_cfg, collection_cfg):
            if isinstance(candidate, Mapping) and isinstance(candidate.get("state_adapter"), Mapping):
                state_adapter_cfg = candidate.get("state_adapter")
                break
        state_adapter = build_state_adapter(state_adapter_cfg)

        if isinstance(collection_cfg, Mapping) and bool(collection_cfg.get("enabled", False)):
            collector = build_trajectory_collector(collection_cfg, state_adapter=state_adapter)
            current_env = TrajectoryCollectionWrapper(current_env, collector=collector)

        if isinstance(reward_shaping_cfg, Mapping) and bool(reward_shaping_cfg.get("enabled", False)):
            runtime = build_reward_shaping_runtime(reward_shaping_cfg, state_adapter=state_adapter)
            current_env = RewardShapingWrapper(current_env, runtime=runtime)

        for wrapper_config in list(post_adapter_wrappers or []):
            current_env = instantiate_component(dict(wrapper_config), env=current_env)

        self.env = current_env
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def step(self, action):
        return self.env.step(action)

    def render(self):
        if hasattr(self.env, "render"):
            return self.env.render()
        return None

    def close(self):
        if hasattr(self.env, "close"):
            return self.env.close()
        return None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)
