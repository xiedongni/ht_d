from __future__ import annotations

from typing import Any, Dict, Iterable, Tuple

import gymnasium as gym
import numpy as np


def _transform_observation_value(value: Any, scale: float, bias: float):
    if isinstance(value, dict):
        return {key: _transform_observation_value(item, scale, bias) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return (value * scale + bias).astype(value.dtype, copy=False)
    if isinstance(value, (list, tuple)):
        arr = np.asarray(value, dtype=np.float32)
        transformed = arr * scale + bias
        return type(value)(transformed.tolist())
    if isinstance(value, (int, float, np.integer, np.floating)):
        return type(value)(value * scale + bias)
    return value


def _transform_reward_value(value: Any, scale: float):
    if isinstance(value, dict):
        return {key: _transform_reward_value(item, scale) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return value * scale
    if isinstance(value, (list, tuple)):
        arr = np.asarray(value, dtype=np.float32) * scale
        return type(value)(arr.tolist())
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value) * scale
    return value


def _is_numeric_scalar(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))


def _space_dtype(space: Any):
    dtype = getattr(space, "dtype", None)
    if dtype is None:
        return None
    try:
        return np.dtype(dtype)
    except TypeError:
        return None


def _box_bounds(space: gym.spaces.Box) -> Tuple[np.ndarray, np.ndarray]:
    low = np.asarray(space.low)
    high = np.asarray(space.high)
    return low, high


def _merge_noise_spec(base: Dict[str, Any], override: Dict[str, Any] | None) -> Dict[str, Any]:
    merged = dict(base)
    merged.pop("per_key", None)
    if isinstance(override, dict):
        for key, value in override.items():
            if key == "per_key" and isinstance(value, dict):
                merged["per_key"] = dict(value)
            else:
                merged[key] = value
    return merged


def _child_noise_spec(spec: Dict[str, Any], key: str) -> Dict[str, Any]:
    per_key = spec.get("per_key", {}) if isinstance(spec.get("per_key"), dict) else {}
    return _merge_noise_spec(spec, per_key.get(str(key)))


def _validate_noise_spec(spec: Dict[str, Any]) -> None:
    enabled = bool(spec.get("enabled", True))
    distribution = str(spec.get("distribution") or "gaussian").strip().lower()
    mode = str(spec.get("mode") or "additive").strip().lower()
    df = float(spec.get("df", 5.0))
    low = spec.get("low")
    high = spec.get("high")

    if enabled:
        if mode not in {"additive", "multiplicative"}:
            raise ValueError("ObservationNoiseWrapper.mode must be 'additive' or 'multiplicative'")
        if distribution not in {"gaussian", "student_t", "uniform", "laplace"}:
            raise ValueError(
                "ObservationNoiseWrapper.distribution must be one of: gaussian, student_t, uniform, laplace"
            )
        if distribution == "student_t" and df <= 0:
            raise ValueError("ObservationNoiseWrapper.df must be > 0 for student_t noise")
        if low is not None and high is not None and float(low) > float(high):
            raise ValueError("ObservationNoiseWrapper.low cannot be greater than high")

    per_key = spec.get("per_key", {})
    if per_key is None:
        return
    if not isinstance(per_key, dict):
        raise TypeError("ObservationNoiseWrapper.per_key must be a dict when provided")
    base = dict(spec)
    base.pop("per_key", None)
    for key, override in per_key.items():
        if not isinstance(override, dict):
            raise TypeError(f"ObservationNoiseWrapper.per_key[{key!r}] must be a dict")
        _validate_noise_spec(_merge_noise_spec(base, override))


def _adapt_noise_space(space: gym.Space, spec: Dict[str, Any]) -> gym.Space:
    if not bool(spec.get("enabled", True)):
        return space
    if isinstance(space, gym.spaces.Dict):
        return gym.spaces.Dict(
            {
                key: _adapt_noise_space(subspace, _child_noise_spec(spec, key))
                for key, subspace in space.spaces.items()
            }
        )
    if isinstance(space, gym.spaces.Box):
        clip_to_space = bool(spec.get("clip_to_space", True))
        if clip_to_space:
            return space
        dtype = _space_dtype(space) or np.float32
        if np.issubdtype(dtype, np.floating):
            low = np.full(space.shape, -np.inf, dtype=dtype)
            high = np.full(space.shape, np.inf, dtype=dtype)
            return gym.spaces.Box(low=low, high=high, shape=space.shape, dtype=dtype)
        return gym.spaces.Box(low=space.low, high=space.high, shape=space.shape, dtype=dtype)
    if isinstance(space, (gym.spaces.Discrete, gym.spaces.MultiDiscrete, gym.spaces.MultiBinary)):
        return space
    raise TypeError(f"unsupported observation space for ObservationNoiseWrapper: {type(space)!r}")


def _validate_supported_space(space: gym.Space, spec: Dict[str, Any]) -> None:
    if not bool(spec.get("enabled", True)):
        return
    if isinstance(space, gym.spaces.Dict):
        for key, subspace in space.spaces.items():
            _validate_supported_space(subspace, _child_noise_spec(spec, key))
        return
    if isinstance(space, gym.spaces.Box):
        dtype = _space_dtype(space)
        if dtype is None or not (np.issubdtype(dtype, np.floating) or np.issubdtype(dtype, np.integer)):
            raise TypeError("ObservationNoiseWrapper only supports Box spaces with integer or floating dtypes")
        return
    if isinstance(space, (gym.spaces.Discrete, gym.spaces.MultiDiscrete, gym.spaces.MultiBinary)):
        return
    raise TypeError(f"unsupported observation space for ObservationNoiseWrapper: {type(space)!r}")


def _runtime_validate_observation(value: Any, spec: Dict[str, Any]) -> None:
    if not bool(spec.get("enabled", True)):
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _runtime_validate_observation(item, _child_noise_spec(spec, str(key)))
        return
    if isinstance(value, np.ndarray):
        if not (np.issubdtype(value.dtype, np.floating) or np.issubdtype(value.dtype, np.integer)):
            raise TypeError(f"unsupported observation array dtype for ObservationNoiseWrapper: {value.dtype!r}")
        return
    if isinstance(value, (list, tuple)):
        arr = np.asarray(value)
        if not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
            raise TypeError(f"unsupported observation sequence dtype for ObservationNoiseWrapper: {arr.dtype!r}")
        return
    if _is_numeric_scalar(value):
        return
    raise TypeError(f"unsupported observation value for ObservationNoiseWrapper: {type(value)!r}")


class ObservationBiasWrapper(gym.ObservationWrapper):
    def __init__(self, env, *, scale: float = 1.0, bias: float = 0.0):
        super().__init__(env)
        self.scale = float(scale)
        self.bias = float(bias)

    def observation(self, observation):
        return _transform_observation_value(observation, self.scale, self.bias)


class RewardScaleWrapper(gym.RewardWrapper):
    def __init__(self, env, *, scale: float = 1.0):
        super().__init__(env)
        self.scale = float(scale)

    def reward(self, reward):
        return _transform_reward_value(reward, self.scale)


class InfoMergeWrapper(gym.Wrapper):
    def __init__(self, env, *, info: Dict[str, Any] | None = None):
        super().__init__(env)
        self.extra_info = dict(info or {})

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
            obs, info = result
            merged_info = dict(info)
            merged_info.update(self.extra_info)
            return obs, merged_info
        return result

    def step(self, action):
        result = self.env.step(action)
        if isinstance(result, tuple) and len(result) == 5:
            obs, reward, terminated, truncated, info = result
            if isinstance(info, dict):
                merged_info = dict(info)
                merged_info.update(self.extra_info)
                return obs, reward, terminated, truncated, merged_info
        return result


class ObservationNoiseWrapper(gym.ObservationWrapper):
    def __init__(
        self,
        env,
        *,
        distribution: str = "gaussian",
        mode: str = "additive",
        scale: float = 0.01,
        loc: float = 0.0,
        df: float = 5.0,
        low: float | None = None,
        high: float | None = None,
        clip_to_space: bool = True,
        seed: int | None = None,
        per_key: Dict[str, Dict[str, Any]] | None = None,
        enabled: bool = True,
    ):
        super().__init__(env)
        self.distribution = str(distribution or "gaussian").strip().lower()
        self.mode = str(mode or "additive").strip().lower()
        self.scale = float(scale)
        self.loc = float(loc)
        self.df = float(df)
        self.low = None if low is None else float(low)
        self.high = None if high is None else float(high)
        self.clip_to_space = bool(clip_to_space)
        self.enabled = bool(enabled)
        self.per_key = copy = dict(per_key or {})
        self.rng = np.random.default_rng(seed)
        self._runtime_checked = False
        self.noise_spec = {
            "enabled": self.enabled,
            "distribution": self.distribution,
            "mode": self.mode,
            "scale": self.scale,
            "loc": self.loc,
            "df": self.df,
            "low": self.low,
            "high": self.high,
            "clip_to_space": self.clip_to_space,
            "per_key": copy,
        }

        _validate_noise_spec(self.noise_spec)

        space = getattr(env, "observation_space", None)
        if isinstance(space, gym.Space):
            _validate_supported_space(space, self.noise_spec)
            self.observation_space = _adapt_noise_space(space, self.noise_spec)
        if hasattr(env, "observation_space_dict"):
            dict_space = getattr(env, "observation_space_dict")
            if isinstance(dict_space, gym.spaces.Dict):
                _validate_supported_space(dict_space, self.noise_spec)
                self.observation_space_dict = _adapt_noise_space(dict_space, self.noise_spec)

    def observation(self, observation):
        if not self._runtime_checked and getattr(self, "observation_space", None) is None:
            _runtime_validate_observation(observation, self.noise_spec)
            self._runtime_checked = True
        return self._apply_to_value(observation, getattr(self, "observation_space", None), self.noise_spec)

    def _sample_noise(self, spec: Dict[str, Any], shape: Tuple[int, ...] | tuple[()] = ()) -> np.ndarray:
        sample_shape = shape if shape else ()
        distribution = str(spec.get("distribution") or "gaussian").strip().lower()
        loc = float(spec.get("loc", 0.0))
        scale = float(spec.get("scale", 0.01))
        df = float(spec.get("df", 5.0))
        low = spec.get("low")
        high = spec.get("high")
        if distribution == "gaussian":
            return self.rng.normal(loc=loc, scale=scale, size=sample_shape)
        if distribution == "student_t":
            return loc + scale * self.rng.standard_t(df=df, size=sample_shape)
        if distribution == "laplace":
            return self.rng.laplace(loc=loc, scale=scale, size=sample_shape)
        if distribution == "uniform":
            low = float(low) if low is not None else (loc - scale)
            high = float(high) if high is not None else (loc + scale)
            return self.rng.uniform(low=low, high=high, size=sample_shape)
        raise RuntimeError(f"unsupported distribution: {distribution}")

    def _apply_mode(self, base: np.ndarray, noise: np.ndarray, spec: Dict[str, Any]) -> np.ndarray:
        if str(spec.get("mode") or "additive").strip().lower() == "additive":
            return base + noise
        return base * (1.0 + noise)

    def _apply_to_value(self, value: Any, space: Any = None, spec: Dict[str, Any] | None = None):
        spec = spec or self.noise_spec
        if not bool(spec.get("enabled", True)):
            return value
        if isinstance(value, dict):
            dict_space = space if isinstance(space, gym.spaces.Dict) else None
            result = {}
            for key, item in value.items():
                child_space = dict_space.spaces.get(key) if dict_space is not None and key in dict_space.spaces else None
                result[key] = self._apply_to_value(item, child_space, _child_noise_spec(spec, str(key)))
            return result

        if isinstance(space, gym.spaces.Dict):
            raise TypeError("ObservationNoiseWrapper received Dict space for non-dict observation")

        if isinstance(value, np.ndarray):
            return self._apply_to_array(value, space, spec)

        if isinstance(value, (list, tuple)):
            arr = np.asarray(value)
            transformed = self._apply_to_array(arr, space, spec)
            return type(value)(transformed.tolist())

        if _is_numeric_scalar(value):
            return self._apply_to_scalar(value, space, spec)

        raise TypeError(f"unsupported observation value for ObservationNoiseWrapper: {type(value)!r}")

    def _apply_to_scalar(self, value: Any, space: Any = None, spec: Dict[str, Any] | None = None):
        spec = spec or self.noise_spec
        scalar = np.asarray(value)
        transformed = self._apply_mode(
            scalar.astype(np.float64),
            np.asarray(self._sample_noise(spec, ()), dtype=np.float64),
            spec,
        )
        if isinstance(space, gym.spaces.Discrete):
            transformed = np.clip(np.rint(transformed), 0, int(space.n) - 1).astype(np.int64)
            return int(transformed.item())
        if isinstance(space, gym.spaces.MultiBinary):
            transformed = np.clip(np.rint(transformed), 0, 1).astype(np.int64)
            return int(transformed.item())
        if isinstance(space, gym.spaces.Box):
            dtype = _space_dtype(space) or scalar.dtype
            if bool(spec.get("clip_to_space", True)):
                low, high = _box_bounds(space)
                transformed = np.clip(transformed, low.reshape(-1)[0], high.reshape(-1)[0])
            if np.issubdtype(dtype, np.integer):
                return np.asarray(np.rint(transformed), dtype=dtype).item()
            return np.asarray(transformed, dtype=dtype).item()
        if np.issubdtype(scalar.dtype, np.integer):
            return np.asarray(np.rint(transformed), dtype=scalar.dtype).item()
        return np.asarray(transformed, dtype=scalar.dtype).item()

    def _apply_to_array(self, value: np.ndarray, space: Any = None, spec: Dict[str, Any] | None = None) -> np.ndarray:
        spec = spec or self.noise_spec
        arr = np.asarray(value)
        if not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
            raise TypeError(f"unsupported observation array dtype for ObservationNoiseWrapper: {arr.dtype!r}")

        transformed = self._apply_mode(
            arr.astype(np.float64),
            np.asarray(self._sample_noise(spec, arr.shape), dtype=np.float64),
            spec,
        )
        target_dtype = arr.dtype

        if isinstance(space, gym.spaces.Box):
            if bool(spec.get("clip_to_space", True)):
                low, high = _box_bounds(space)
                transformed = np.clip(transformed, low, high)
            target_dtype = _space_dtype(space) or arr.dtype
        elif isinstance(space, gym.spaces.MultiDiscrete):
            high = np.asarray(space.nvec, dtype=np.int64) - 1
            transformed = np.clip(np.rint(transformed), 0, high)
            return transformed.astype(np.int64, copy=False)
        elif isinstance(space, gym.spaces.MultiBinary):
            transformed = np.clip(np.rint(transformed), 0, 1)
            return transformed.astype(np.int8, copy=False)

        if np.issubdtype(target_dtype, np.integer):
            transformed = np.rint(transformed)
        return transformed.astype(target_dtype, copy=False)
