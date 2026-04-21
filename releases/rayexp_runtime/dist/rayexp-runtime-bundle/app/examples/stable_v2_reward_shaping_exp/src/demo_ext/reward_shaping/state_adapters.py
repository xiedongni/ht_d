from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from demo_ext.reward_shaping.interfaces import StateAdapter


def flatten_value(value: Any) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 0:
        return array.reshape(1).astype(np.float32)
    return array.reshape(-1).astype(np.float32)


def flatten_observation(observation: Any) -> np.ndarray:
    if isinstance(observation, dict):
        parts = [flatten_value(observation[key]) for key in sorted(observation.keys())]
        if not parts:
            return np.zeros((0,), dtype=np.float32)
        return np.concatenate(parts, axis=0).astype(np.float32)
    return flatten_value(observation)


class FlattenStateAdapter(StateAdapter):
    """Default adapter: flatten dict/array observations and actions to float32 vectors."""

    def transform_observation(self, observation: Any, info: Mapping[str, Any] | None = None) -> np.ndarray:
        del info
        return flatten_observation(observation)

    def transform_action(self, action: Any) -> np.ndarray:
        return flatten_value(action)


class SatelliteSensorObservationAdapter(StateAdapter):
    """
    Satellite sensor-only observation adapter.

    Expected layout:
    - self_state: 6 dims
    - time_norm: 1 dim
    - sun_angle_norm: 1 dim
    - self_dv: 1 dim
    - sensor_features: 4 dims
    """

    def __init__(
        self,
        *,
        include_self_state: bool = True,
        include_time: bool = True,
        include_sun_angle: bool = True,
        include_self_dv: bool = True,
        include_sensor_features: bool = True,
        clip_abs: float | None = None,
    ):
        self.include_self_state = bool(include_self_state)
        self.include_time = bool(include_time)
        self.include_sun_angle = bool(include_sun_angle)
        self.include_self_dv = bool(include_self_dv)
        self.include_sensor_features = bool(include_sensor_features)
        self.clip_abs = None if clip_abs is None else float(clip_abs)

    def transform_observation(self, observation: Any, info: Mapping[str, Any] | None = None) -> np.ndarray:
        del info
        values = flatten_observation(observation)
        if values.shape[0] < 13:
            return values
        parts = []
        if self.include_self_state:
            parts.append(values[0:6])
        if self.include_time:
            parts.append(values[6:7])
        if self.include_sun_angle:
            parts.append(values[7:8])
        if self.include_self_dv:
            parts.append(values[8:9])
        if self.include_sensor_features:
            parts.append(values[9:13])
        result = np.concatenate(parts, axis=0).astype(np.float32) if parts else np.zeros((0,), dtype=np.float32)
        if self.clip_abs is not None:
            result = np.clip(result, -self.clip_abs, self.clip_abs).astype(np.float32)
        return result

    def transform_action(self, action: Any) -> np.ndarray:
        return flatten_value(action)
