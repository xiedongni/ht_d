import copy
import numbers
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np

from src.config_runtime import instantiate_component, resolve_config_references
from src.engine.compute_graph import ProxyEnv, should_use_compute_graph_proxy
from src.runtime_extensions import ensure_remote_workspaces
from src.util.mult_env_proxy import MultiAgent

try:
    from ray.rllib.env.multi_agent_env import MultiAgentEnv as RLlibMultiAgentEnv
except Exception:  # pragma: no cover - handled at runtime when RLlib is actually used.
    class RLlibMultiAgentEnv:  # type: ignore[no-redef]
        pass


def _build_env_instance(env_config: Dict[str, Any], proxy_mode: str = "auto"):
    config = resolve_config_references(copy.deepcopy(env_config))
    config = ensure_remote_workspaces(config)
    wrappers = list(config.pop("wrappers", []) or [])
    config.pop("adapter", None)
    if should_use_compute_graph_proxy(config):
        config["_proxy_mode"] = proxy_mode
        env = ProxyEnv(**config)
    else:
        module_name = config.pop("module")
        class_name = config.pop("class")
        config["module"] = module_name
        config["name"] = class_name
        env = instantiate_component(config)

    for wrapper_config in wrappers:
        env = instantiate_component(wrapper_config, env=env)
    return env


def _normalize_reset_result(result: Any) -> Tuple[Any, Dict[str, Any]]:
    if isinstance(result, tuple) and len(result) == 2:
        obs, info = result
        return obs, info if isinstance(info, dict) else {}
    return result, {}


def _normalize_step_result(result: Any) -> Tuple[Any, Any, Any, Any, Any]:
    if not isinstance(result, tuple):
        raise TypeError(f"Unsupported env step result type: {type(result)!r}")
    if len(result) == 5:
        return result
    if len(result) == 4:
        obs, reward, done, info = result
        return obs, reward, done, False, info
    raise ValueError(f"Unsupported env step result length: {len(result)}")


def _zero_action_from_space(space: gym.Space) -> Any:
    if isinstance(space, gym.spaces.Box):
        return np.zeros(space.shape, dtype=space.dtype)
    if isinstance(space, gym.spaces.Discrete):
        return 0
    if isinstance(space, gym.spaces.MultiDiscrete):
        return np.zeros(space.nvec.shape, dtype=space.dtype)
    if isinstance(space, gym.spaces.MultiBinary):
        return np.zeros(space.n, dtype=space.dtype)
    return space.sample()


_DROP_INFO_VALUE = object()


def _sanitize_info_for_rllib(value: Any) -> Any:
    if value is None:
        return {}
    if isinstance(value, (str, bytes)):
        return _DROP_INFO_VALUE
    if isinstance(value, numbers.Number) or isinstance(value, (bool, np.bool_)):
        return value
    if isinstance(value, np.ndarray):
        if value.dtype.kind in {"O", "U", "S"}:
            return _DROP_INFO_VALUE
        return value
    if isinstance(value, dict):
        sanitized: Dict[str, Any] = {}
        for key, item in value.items():
            normalized = _sanitize_info_for_rllib(item)
            if normalized is _DROP_INFO_VALUE:
                continue
            sanitized[key] = normalized
        return sanitized
    if isinstance(value, (list, tuple)):
        sanitized_items = []
        for item in value:
            normalized = _sanitize_info_for_rllib(item)
            if normalized is _DROP_INFO_VALUE:
                return _DROP_INFO_VALUE
            sanitized_items.append(normalized)
        return sanitized_items
    return _DROP_INFO_VALUE


def _infer_single_agent_spaces(env: Any) -> Tuple[gym.Space, gym.Space]:
    observation_space = getattr(env, "observation_space", None)
    action_space = getattr(env, "action_space", None)

    if observation_space is None and hasattr(env, "observation_shape"):
        observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=tuple(getattr(env, "observation_shape")),
            dtype=np.float32,
        )

    if action_space is None and hasattr(env, "action_space_size"):
        action_space = gym.spaces.Discrete(int(getattr(env, "action_space_size")))

    if observation_space is None or action_space is None:
        raise AttributeError(
            "Environment must define observation_space/action_space or observation_shape/action_space_size"
        )

    return observation_space, action_space


def _sanitize_name(value: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in value)


def _unwrap_env_attribute(env: Any, name: str, default: Any = None) -> Any:
    current = env
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        try:
            return object.__getattribute__(current, name)
        except AttributeError:
            current = getattr(current, "env", None)
    return default


def make_rllib_env_name(env_config: Dict[str, Any], multi_agent: bool) -> str:
    module_name = env_config.get("module", "env")
    class_name = env_config.get("class", "Env")
    mode = "multi" if multi_agent else "single"
    return f"rayrl_{mode}_{_sanitize_name(module_name)}_{_sanitize_name(class_name)}"


class SingleAgentRLlibAdapter(gym.Env):
    """Expose a single training agent from the existing env stack as a Gymnasium env."""

    metadata = {"render_modes": []}

    def __init__(self, env_config: Dict[str, Any]):
        super().__init__()
        self.config = copy.deepcopy(dict(env_config))
        self.base_env = _build_env_instance(self.config, proxy_mode="single_agent")
        self.training_agent_key = self.config.get("training_agent_key")
        self.emit_rllib_info = bool(self.config.get("emit_rllib_info", False))
        self.proxy_single_agent = bool(_unwrap_env_attribute(self.base_env, "proxy_mode") == "single_agent")
        self.is_multi_agent_env = bool(self.config.get("multi_agent_env", False)) and not self.proxy_single_agent
        self.num_envs = 1
        self.current_obs = None

        agents_cfg = self.config.get("agents", {})
        self.scripted_agents = MultiAgent(env=self, agents=agents_cfg) if agents_cfg else None

        if self.is_multi_agent_env:
            if not self.training_agent_key:
                raise ValueError("environment.training_agent_key is required for single-agent RLlib wrapping")

            obs_space = getattr(self.base_env, "observation_space_dict", None) or self.base_env.observation_space
            act_space = getattr(self.base_env, "action_space_dict", None) or self.base_env.action_space

            if isinstance(obs_space, gym.spaces.Dict):
                self.observation_space = obs_space[self.training_agent_key]
            else:
                self.observation_space = obs_space

            if isinstance(act_space, gym.spaces.Dict):
                self.action_space = act_space[self.training_agent_key]
            else:
                self.action_space = act_space
        else:
            self.observation_space, self.action_space = _infer_single_agent_spaces(self.base_env)

    def _agent_predict(self, agent: Any, obs: Any, training: bool = False) -> Any:
        try:
            result = agent.predict(observations=obs, deterministic=not training)
            return result[0] if isinstance(result, tuple) else result
        except TypeError:
            pass

        try:
            result = agent.predict(obs, deterministic=not training)
            return result[0] if isinstance(result, tuple) else result
        except TypeError:
            pass

        result = agent.predict(obs)
        return result[0] if isinstance(result, tuple) else result

    def _construct_action_dict(self, trainer_action: Any) -> Dict[str, Any]:
        if not self.is_multi_agent_env:
            return trainer_action

        all_actions = {self.training_agent_key: trainer_action}
        current_obs = self.current_obs or {}

        action_space_dict = getattr(self.base_env, "action_space_dict", None)
        for agent_name, obs in current_obs.items():
            if agent_name == self.training_agent_key:
                continue

            if self.scripted_agents is not None and agent_name in self.scripted_agents.agents:
                predicted = self._agent_predict(self.scripted_agents.agents[agent_name], obs, training=False)
                if predicted is not None:
                    all_actions[agent_name] = predicted
                    continue

            if isinstance(action_space_dict, gym.spaces.Dict):
                all_actions[agent_name] = _zero_action_from_space(action_space_dict[agent_name])

        return all_actions

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None, **kwargs):
        legacy_obs_only = "auto_reset" in kwargs
        kwargs.pop("auto_reset", None)
        del kwargs
        obs, info = _normalize_reset_result(self.base_env.reset(seed=seed, options=options))
        self.current_obs = obs

        if not self.is_multi_agent_env:
            if not self.emit_rllib_info:
                info = {}
            else:
                info = _sanitize_info_for_rllib(info if isinstance(info, dict) else {})
                if info is _DROP_INFO_VALUE:
                    info = {}
            return obs if legacy_obs_only else (obs, info)

        info = info if isinstance(info, dict) else {}
        agent_obs = obs[self.training_agent_key]
        agent_info = _sanitize_info_for_rllib(info.get(self.training_agent_key, {}))
        if agent_info is _DROP_INFO_VALUE:
            agent_info = {}
        return agent_obs if legacy_obs_only else (agent_obs, agent_info)

    def step(self, action: Any):
        result = self.base_env.step(self._construct_action_dict(action))
        obs, reward, terminated, truncated, info = _normalize_step_result(result)
        self.current_obs = obs

        if not self.is_multi_agent_env:
            if not self.emit_rllib_info:
                info = {}
            else:
                info = _sanitize_info_for_rllib(info if isinstance(info, dict) else {})
                if info is _DROP_INFO_VALUE:
                    info = {}
            return obs, reward, terminated, truncated, info

        reward = reward.get(self.training_agent_key, 0.0)
        terminated = terminated.get(self.training_agent_key, False) if isinstance(terminated, dict) else bool(terminated)
        truncated = truncated.get(self.training_agent_key, False) if isinstance(truncated, dict) else bool(truncated)
        info = info.get(self.training_agent_key, {}) if isinstance(info, dict) else info
        info = _sanitize_info_for_rllib(info)
        if info is _DROP_INFO_VALUE:
            info = {}
        return obs[self.training_agent_key], reward, terminated, truncated, info

    def render(self):
        if hasattr(self.base_env, "render"):
            return self.base_env.render()
        return None

    def close(self):
        if hasattr(self.base_env, "close"):
            return self.base_env.close()
        return None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base_env, name)


class RLlibMultiAgentAdapter(RLlibMultiAgentEnv):
    """Adapt the existing per-agent dict env interface to RLlib MultiAgentEnv."""

    def __init__(self, env_config: Dict[str, Any]):
        super().__init__()
        self.config = copy.deepcopy(dict(env_config))
        self.base_env = _build_env_instance(self.config, proxy_mode="multi_agent")
        self.emit_rllib_info = bool(self.config.get("emit_rllib_info", False))
        self.agent_ids = tuple(getattr(self.base_env, "agent_names", ()))
        self._agent_ids = set(self.agent_ids)
        self.observation_space = getattr(self.base_env, "observation_space_dict", self.base_env.observation_space)
        self.action_space = getattr(self.base_env, "action_space_dict", self.base_env.action_space)

    def get_observation_space(self, agent_id: str):
        if isinstance(self.observation_space, gym.spaces.Dict):
            return self.observation_space[agent_id]
        return self.observation_space

    def get_action_space(self, agent_id: str):
        if isinstance(self.action_space, gym.spaces.Dict):
            return self.action_space[agent_id]
        return self.action_space

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        obs, info = _normalize_reset_result(self.base_env.reset(seed=seed, options=options))
        if not self.emit_rllib_info:
            info = {}
        else:
            info = _sanitize_info_for_rllib(info if isinstance(info, dict) else {})
            if info is _DROP_INFO_VALUE:
                info = {}
        return obs, info

    def step(self, action_dict: Dict[str, Any]):
        obs, rewards, terminateds, truncateds, infos = _normalize_step_result(self.base_env.step(action_dict))
        terminateds = dict(terminateds)
        truncateds = dict(truncateds)
        terminateds["__all__"] = bool(terminateds) and all(bool(v) for v in terminateds.values())
        truncateds["__all__"] = bool(truncateds) and all(bool(v) for v in truncateds.values())
        if not self.emit_rllib_info:
            infos = {}
        else:
            infos = _sanitize_info_for_rllib(infos if isinstance(infos, dict) else {})
            if infos is _DROP_INFO_VALUE:
                infos = {}
        return obs, rewards, terminateds, truncateds, infos

    def render(self):
        if hasattr(self.base_env, "render"):
            return self.base_env.render()
        return None

    def close(self):
        if hasattr(self.base_env, "close"):
            return self.base_env.close()
        return None
