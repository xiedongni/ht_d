from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.envs.ob_gym_multi_satellite import greedy_B_impulse, random_B_impulse


_EPS = 1e-9


@dataclass
class _PolicyContext:
    observation: np.ndarray | None
    self_state: np.ndarray | None
    step_max: float
    rel: np.ndarray | None
    rel_vel: np.ndarray | None
    sensor_only: bool
    visible: bool
    time_norm: float | None


def _zero_action() -> np.ndarray:
    return np.zeros(3, dtype=np.float32)


def _normalize(vec: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vec))
    if norm <= _EPS:
        return None
    return np.asarray(vec, dtype=np.float64) / norm


def _cartesian_to_spherical(vec_xyz: np.ndarray) -> np.ndarray:
    x, y, z = float(vec_xyz[0]), float(vec_xyz[1]), float(vec_xyz[2])
    mag = float(np.linalg.norm([x, y, z]))
    if mag <= 1e-12:
        return _zero_action()
    theta = float(np.arcsin(np.clip(z / mag, -1.0, 1.0)))
    phi = float(np.mod(np.arctan2(y, x), 2.0 * np.pi))
    return np.array([mag, theta, phi], dtype=np.float32)


def _spherical_to_cartesian(action: np.ndarray) -> np.ndarray:
    magnitude = float(action[0]) if len(action) > 0 else 0.0
    theta = float(action[1]) if len(action) > 1 else 0.0
    phi = float(action[2]) if len(action) > 2 else 0.0
    return np.array(
        [
            magnitude * math.cos(theta) * math.cos(phi),
            magnitude * math.cos(theta) * math.sin(phi),
            magnitude * math.sin(theta),
        ],
        dtype=np.float64,
    )


def _scale_action_magnitude(action: np.ndarray, action_gain: float) -> np.ndarray:
    scaled = np.asarray(action, dtype=np.float32).copy()
    if scaled.shape == (3,):
        scaled[0] = np.clip(float(scaled[0]) * float(action_gain), 0.0, 1.0)
    return scaled


def _observation_step_max(observation: Any) -> float:
    if observation is None:
        return 0.0
    observation = np.asarray(observation, dtype=np.float64)
    if len(observation) >= 18:
        return max(0.0, float(observation[17]))
    if len(observation) >= 9:
        return max(0.0, float(observation[8]))
    return 0.0


def _observation_time_norm(observation: Any) -> float | None:
    if observation is None:
        return None
    observation = np.asarray(observation, dtype=np.float64)
    if len(observation) >= 13 and len(observation) < 18:
        return float(observation[6])
    if len(observation) >= 13:
        return float(observation[12])
    return None


def _observation_self_state(observation: Any) -> np.ndarray | None:
    if observation is None:
        return None
    observation = np.asarray(observation, dtype=np.float64)
    if len(observation) < 6:
        return None
    return np.asarray(observation[:6], dtype=np.float64)


def _is_sensor_only_observation(observation: Any) -> bool:
    if observation is None:
        return False
    observation = np.asarray(observation, dtype=np.float64)
    return 13 <= len(observation) < 18


def _sensor_only_observation_visible(observation: Any) -> bool:
    if not _is_sensor_only_observation(observation):
        return False
    observation = np.asarray(observation, dtype=np.float64)
    return float(observation[9]) > 0.5


def _observation_relative_target_vector(observation: Any) -> np.ndarray | None:
    if observation is None:
        return None
    observation = np.asarray(observation, dtype=np.float64)
    if len(observation) >= 18:
        visible = float(observation[16]) if len(observation) > 16 else 0.0
        if visible < 0.5:
            return None
        self_state = observation[:6]
        nearest_state = observation[6:12]
        return np.asarray(nearest_state[:3] - self_state[:3], dtype=np.float64)
    if len(observation) >= 13:
        valid = float(observation[9]) if len(observation) > 9 else 0.0
        if valid < 0.5:
            return None
        range_m = float(observation[10])
        azimuth = float(observation[11])
        elevation = float(observation[12])
        return np.array(
            [
                range_m * math.cos(elevation) * math.cos(azimuth),
                range_m * math.cos(elevation) * math.sin(azimuth),
                range_m * math.sin(elevation),
            ],
            dtype=np.float64,
        )
    return None


def _observation_relative_velocity_vector(observation: Any) -> np.ndarray | None:
    if observation is None:
        return None
    observation = np.asarray(observation, dtype=np.float64)
    if _is_sensor_only_observation(observation):
        return None
    if len(observation) < 12:
        return None
    self_state = observation[:6]
    nearest_state = observation[6:12]
    return np.asarray(nearest_state[3:6] - self_state[3:6], dtype=np.float64)


def _reference_axis(name: str) -> np.ndarray:
    axis_name = str(name or "z").strip().lower()
    if axis_name == "x":
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if axis_name == "y":
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _build_escape_action(direction_xyz: np.ndarray | None, step_max: float, action_gain: float) -> np.ndarray:
    if step_max <= _EPS or direction_xyz is None:
        return _zero_action()
    unit = _normalize(direction_xyz)
    if unit is None:
        return _zero_action()
    return _scale_action_magnitude(_cartesian_to_spherical(unit * step_max), action_gain)


def _first_defined_vector(*vectors: np.ndarray | None) -> np.ndarray | None:
    for vector in vectors:
        if vector is not None:
            return vector
    return None


def _sensor_only_search_direction(
    policy_name: str,
    self_state: np.ndarray | None,
    *,
    reference_axis: str = "z",
    radial_mix: float = 0.0,
    lateral_sign: float = 1.0,
    position_weight: float = 0.75,
    velocity_weight: float = 0.25,
) -> np.ndarray | None:
    if self_state is None:
        return None

    position_unit = _normalize(self_state[:3])
    velocity_unit = _normalize(self_state[3:6])
    axis = _reference_axis(reference_axis)

    tangent_unit = None
    if position_unit is not None:
        tangent_unit = _normalize(np.cross(axis, position_unit))
    if tangent_unit is None and velocity_unit is not None:
        tangent_unit = _normalize(np.cross(axis, velocity_unit))
    if tangent_unit is None:
        tangent_unit = velocity_unit

    anti_velocity_unit = -velocity_unit if velocity_unit is not None else None
    radial_search_unit = position_unit if position_unit is not None else None

    if policy_name in {"greedy", "greedy_escape"}:
        return _first_defined_vector(anti_velocity_unit, tangent_unit, radial_search_unit)

    if policy_name in {"tangential", "lateral"}:
        if tangent_unit is None and radial_search_unit is not None:
            tangent_unit = _normalize(np.cross(_reference_axis("x"), radial_search_unit))
        if tangent_unit is None:
            tangent_unit = _first_defined_vector(anti_velocity_unit, radial_search_unit)
        if tangent_unit is None:
            return None
        radial_component = -radial_search_unit if radial_search_unit is not None else np.zeros(3, dtype=np.float64)
        return ((1.0 - float(radial_mix)) * float(lateral_sign) * tangent_unit) + (float(radial_mix) * radial_component)

    if policy_name in {"velocity_aware", "anti_velocity"}:
        if radial_search_unit is None and anti_velocity_unit is None:
            return tangent_unit
        if radial_search_unit is None:
            return anti_velocity_unit
        if anti_velocity_unit is None:
            return radial_search_unit
        return (float(position_weight) * radial_search_unit) + (float(velocity_weight) * anti_velocity_unit)

    return None


class _SensorOnlySupportMixin:
    def __init__(self):
        self._last_rel: np.ndarray | None = None
        self._last_rel_vel: np.ndarray | None = None
        self._last_time_norm: float | None = None

    def _build_context(self, observation: Any) -> _PolicyContext:
        obs = None if observation is None else np.asarray(observation, dtype=np.float64)
        step_max = _observation_step_max(obs)
        self_state = _observation_self_state(obs)
        time_norm = _observation_time_norm(obs)
        sensor_only = _is_sensor_only_observation(obs)
        visible = False
        rel = _observation_relative_target_vector(obs)
        rel_vel = _observation_relative_velocity_vector(obs)

        if self._last_time_norm is not None and time_norm is not None and time_norm + _EPS < self._last_time_norm:
            self._last_rel = None
            self._last_rel_vel = None

        if sensor_only:
            visible = _sensor_only_observation_visible(obs)
            if visible and rel is not None:
                if self._last_rel is not None:
                    rel_delta = np.asarray(rel - self._last_rel, dtype=np.float64)
                    rel_vel = rel_delta if _normalize(rel_delta) is not None else rel_vel
                self._last_rel = np.asarray(rel, dtype=np.float64)
                if rel_vel is not None and _normalize(rel_vel) is not None:
                    self._last_rel_vel = np.asarray(rel_vel, dtype=np.float64)
            else:
                rel = None if self._last_rel is None else np.asarray(self._last_rel, dtype=np.float64)
                rel_vel = None if self._last_rel_vel is None else np.asarray(self._last_rel_vel, dtype=np.float64)

        if time_norm is not None:
            self._last_time_norm = time_norm

        return _PolicyContext(
            observation=obs,
            self_state=self_state,
            step_max=step_max,
            rel=rel,
            rel_vel=rel_vel,
            sensor_only=sensor_only,
            visible=visible,
            time_norm=time_norm,
        )


def _primitive_action(
    name: str,
    observation: Any,
    *,
    action_gain: float = 1.0,
    reference_axis: str = "z",
    radial_mix: float = 0.0,
    lateral_sign: float = 1.0,
    position_weight: float = 0.75,
    velocity_weight: float = 0.25,
    context: _PolicyContext | None = None,
) -> np.ndarray:
    policy_name = str(name or "greedy").strip().lower()
    step_max = context.step_max if context is not None else _observation_step_max(observation)
    rel = context.rel if context is not None else _observation_relative_target_vector(observation)
    self_state = context.self_state if context is not None else _observation_self_state(observation)

    if policy_name in {"hold", "noop", "coast"}:
        return _zero_action()
    if policy_name in {"greedy", "greedy_escape"}:
        if rel is not None:
            rel_unit = _normalize(rel)
            if rel_unit is not None:
                return _build_escape_action(-rel_unit, step_max, action_gain)
        fallback = _sensor_only_search_direction(
            policy_name,
            self_state,
            reference_axis=reference_axis,
            radial_mix=radial_mix,
            lateral_sign=lateral_sign,
            position_weight=position_weight,
            velocity_weight=velocity_weight,
        )
        return _build_escape_action(fallback, step_max, action_gain)
    if policy_name in {"random", "random_escape"}:
        return _scale_action_magnitude(random_B_impulse(observation), action_gain)
    if rel is None:
        fallback = _sensor_only_search_direction(
            policy_name,
            self_state,
            reference_axis=reference_axis,
            radial_mix=radial_mix,
            lateral_sign=lateral_sign,
            position_weight=position_weight,
            velocity_weight=velocity_weight,
        )
        return _build_escape_action(fallback, step_max, action_gain)

    rel_unit = _normalize(rel)
    if rel_unit is None:
        return _zero_action()

    if policy_name in {"tangential", "lateral"}:
        axis = _reference_axis(reference_axis)
        tangent = np.cross(axis, rel_unit)
        tangent_unit = _normalize(tangent)
        if tangent_unit is None:
            tangent_unit = _normalize(np.cross(_reference_axis("x"), rel_unit))
        if tangent_unit is None:
            tangent_unit = _normalize(-rel_unit)
        blend = ((1.0 - float(radial_mix)) * float(lateral_sign) * tangent_unit) + (
            float(radial_mix) * (-rel_unit)
        )
        return _build_escape_action(blend, step_max, action_gain)

    if policy_name in {"velocity_aware", "anti_velocity"}:
        rel_vel = context.rel_vel if context is not None else _observation_relative_velocity_vector(observation)
        vel_unit = _normalize(rel_vel) if rel_vel is not None else None
        if vel_unit is None:
            fallback = _sensor_only_search_direction(
                policy_name,
                self_state,
                reference_axis=reference_axis,
                radial_mix=radial_mix,
                lateral_sign=lateral_sign,
                position_weight=position_weight,
                velocity_weight=velocity_weight,
            )
            if fallback is None:
                return _scale_action_magnitude(greedy_B_impulse(observation), action_gain)
            return _build_escape_action(fallback, step_max, action_gain)
        blend = (float(position_weight) * (-rel_unit)) + (float(velocity_weight) * (-vel_unit))
        return _build_escape_action(blend, step_max, action_gain)

    raise ValueError(f"unsupported primitive blue policy '{name}'")


@dataclass
class _MixtureComponent:
    policy: str
    weight: float = 1.0
    reference_axis: str = "z"
    radial_mix: float = 0.0
    lateral_sign: float = 1.0
    position_weight: float = 0.75
    velocity_weight: float = 0.25


class SatelliteGreedyImpulsePolicy(_SensorOnlySupportMixin):
    """Project-level wrapper around the built-in greedy blue impulse heuristic."""

    def __init__(self, action_gain: float = 1.0):
        super().__init__()
        self.action_gain = float(action_gain)

    def __call__(self, observation):
        context = self._build_context(observation)
        return _primitive_action("greedy", observation, action_gain=self.action_gain, context=context)


class SatelliteRandomImpulsePolicy:
    """Random blue impulse baseline."""

    def __init__(self, action_gain: float = 1.0):
        self.action_gain = float(action_gain)

    def __call__(self, observation):
        return _primitive_action("random", observation, action_gain=self.action_gain)


class SatelliteHoldImpulsePolicy:
    """Always outputs zero action."""

    def __call__(self, observation):
        return _zero_action()


class SatelliteTangentialEscapePolicy(_SensorOnlySupportMixin):
    """Moves along a lateral direction instead of only anti-range retreat."""

    def __init__(
        self,
        action_gain: float = 1.0,
        reference_axis: str = "z",
        radial_mix: float = 0.15,
        direction: str = "positive",
    ):
        super().__init__()
        self.action_gain = float(action_gain)
        self.reference_axis = str(reference_axis or "z")
        self.radial_mix = float(np.clip(radial_mix, 0.0, 1.0))
        self.direction = str(direction or "positive").strip().lower()
        self._alternate_sign = 1.0

    def _lateral_sign(self) -> float:
        if self.direction == "negative":
            return -1.0
        if self.direction == "random":
            return -1.0 if float(np.random.uniform(0.0, 1.0)) < 0.5 else 1.0
        if self.direction == "alternate":
            sign = self._alternate_sign
            self._alternate_sign *= -1.0
            return sign
        return 1.0

    def __call__(self, observation):
        context = self._build_context(observation)
        return _primitive_action(
            "tangential",
            observation,
            action_gain=self.action_gain,
            reference_axis=self.reference_axis,
            radial_mix=self.radial_mix,
            lateral_sign=self._lateral_sign(),
            context=context,
        )


class SatelliteZigZagEscapePolicy(SatelliteTangentialEscapePolicy):
    """Alternates tangential direction on every call."""

    def __init__(self, action_gain: float = 1.0, reference_axis: str = "z", radial_mix: float = 0.25):
        super().__init__(
            action_gain=action_gain,
            reference_axis=reference_axis,
            radial_mix=radial_mix,
            direction="alternate",
        )


class SatelliteVelocityAwareEscapePolicy(_SensorOnlySupportMixin):
    """Blends anti-position and anti-velocity retreat when velocity is observable."""

    def __init__(self, action_gain: float = 1.0, position_weight: float = 0.75, velocity_weight: float = 0.25):
        super().__init__()
        self.action_gain = float(action_gain)
        self.position_weight = float(position_weight)
        self.velocity_weight = float(velocity_weight)

    def __call__(self, observation):
        context = self._build_context(observation)
        return _primitive_action(
            "velocity_aware",
            observation,
            action_gain=self.action_gain,
            position_weight=self.position_weight,
            velocity_weight=self.velocity_weight,
            context=context,
        )


class SatelliteDistanceSwitchPolicy(_SensorOnlySupportMixin):
    """Switches policy according to current relative distance."""

    def __init__(
        self,
        action_gain: float = 1.0,
        distance_threshold: float = 2000.0,
        near_policy: str = "greedy",
        far_policy: str = "tangential",
        reference_axis: str = "z",
        radial_mix: float = 0.2,
    ):
        super().__init__()
        self.action_gain = float(action_gain)
        self.distance_threshold = float(distance_threshold)
        self.near_policy = str(near_policy or "greedy")
        self.far_policy = str(far_policy or "tangential")
        self.reference_axis = str(reference_axis or "z")
        self.radial_mix = float(np.clip(radial_mix, 0.0, 1.0))

    def __call__(self, observation):
        context = self._build_context(observation)
        rel = context.rel
        if rel is None:
            return _primitive_action(
                self.far_policy,
                observation,
                action_gain=self.action_gain,
                reference_axis=self.reference_axis,
                radial_mix=self.radial_mix,
                context=context,
            )
        distance = float(np.linalg.norm(rel))
        policy_name = self.near_policy if distance <= self.distance_threshold else self.far_policy
        return _primitive_action(
            policy_name,
            observation,
            action_gain=self.action_gain,
            reference_axis=self.reference_axis,
            radial_mix=self.radial_mix,
            context=context,
        )


class SatelliteWeightedMixturePolicy(_SensorOnlySupportMixin):
    """Weighted mixture of primitive blue policies in cartesian action space."""

    def __init__(self, action_gain: float = 1.0, components: list[dict[str, Any]] | None = None):
        super().__init__()
        self.action_gain = float(action_gain)
        raw_components = components or [
            {"policy": "greedy", "weight": 0.7},
            {"policy": "tangential", "weight": 0.3, "reference_axis": "z", "radial_mix": 0.1},
        ]
        self.components: list[_MixtureComponent] = []
        for item in raw_components:
            if not isinstance(item, dict):
                continue
            policy_name = str(item.get("policy") or "").strip()
            if not policy_name:
                continue
            self.components.append(
                _MixtureComponent(
                    policy=policy_name,
                    weight=float(item.get("weight", 1.0)),
                    reference_axis=str(item.get("reference_axis", "z")),
                    radial_mix=float(item.get("radial_mix", 0.0)),
                    lateral_sign=float(item.get("lateral_sign", 1.0)),
                    position_weight=float(item.get("position_weight", 0.75)),
                    velocity_weight=float(item.get("velocity_weight", 0.25)),
                )
            )

    def __call__(self, observation):
        context = self._build_context(observation)
        if not self.components:
            return _zero_action()
        total_weight = 0.0
        accum = np.zeros(3, dtype=np.float64)
        for component in self.components:
            action = _primitive_action(
                component.policy,
                observation,
                action_gain=1.0,
                reference_axis=component.reference_axis,
                radial_mix=component.radial_mix,
                lateral_sign=component.lateral_sign,
                position_weight=component.position_weight,
                velocity_weight=component.velocity_weight,
                context=context,
            )
            accum += component.weight * _spherical_to_cartesian(action)
            total_weight += abs(component.weight)
        if total_weight <= _EPS:
            return _zero_action()
        return _scale_action_magnitude(_cartesian_to_spherical(accum / total_weight), self.action_gain)


def satellite_random_impulse_policy(observation, action_gain: float = 1.0):
    """Project-level wrapper around the built-in random blue impulse heuristic."""
    return _primitive_action("random", observation, action_gain=action_gain)
