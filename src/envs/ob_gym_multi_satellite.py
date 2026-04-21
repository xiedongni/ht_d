import math
import multiprocessing as mp
import warnings
from copy import deepcopy
from typing import Any, Dict, Optional

import numpy as np
from gymnasium import spaces

from src.compute_graph import compute_node, input_node, map_node, output_node, reduce_node
from src.envs.interfaces import OrbitalSimulationBackend, SatelliteHandle
from src.envs.satellite_backends import load_simulation_backend
from src.modules.simulator.orbitalMechanics import OrbitalMechanics


SIMPLIFIED_SOLAR_ANGULAR_RATE_RAD_S = 1.991e-7


def get_sun_vector(n: float, t: float, phi: float) -> np.ndarray:
    angle = phi - n * t
    return np.array([np.cos(angle), 0.0, np.sin(angle)], dtype=np.float64)


def check_visibility(
    state_a: np.ndarray,
    state_b: np.ndarray,
    t: float,
    phi: float,
    sun_visibility_angle: float,
    n: float,
) -> bool:
    vector_ab = state_b[:3] - state_a[:3]
    sun_vector = get_sun_vector(n, t, phi)

    norm_ab = float(np.linalg.norm(vector_ab))
    norm_sun = float(np.linalg.norm(sun_vector))
    if norm_ab < 1e-9 or norm_sun < 1e-9:
        return True

    cos_angle = float(np.dot(vector_ab, sun_vector) / (norm_ab * norm_sun))
    cos_angle = float(np.clip(cos_angle, -1.0, 1.0))
    angle = float(np.arccos(cos_angle))

    return angle >= sun_visibility_angle


def vector_from_spherical(mag: float, theta: float, phi: float) -> np.ndarray:
    return np.array(
        [
            mag * math.cos(theta) * math.cos(phi),
            mag * math.cos(theta) * math.sin(phi),
            mag * math.sin(theta),
        ],
        dtype=np.float64,
    )


def _spherical_from_cartesian(vec_xyz: np.ndarray) -> np.ndarray:
    x, y, z = float(vec_xyz[0]), float(vec_xyz[1]), float(vec_xyz[2])
    mag = float(np.linalg.norm([x, y, z]))
    if mag <= 1e-12:
        return np.zeros(3, dtype=np.float32)
    theta = float(np.arcsin(np.clip(z / mag, -1.0, 1.0)))
    phi = float(np.mod(np.arctan2(y, x), 2.0 * np.pi))
    return np.array([mag, theta, phi], dtype=np.float32)


def _observation_step_max(observation: np.ndarray) -> float:
    if observation is None:
        return 0.0
    if len(observation) >= 18:
        return max(0.0, float(observation[17]))
    if len(observation) >= 9:
        return max(0.0, float(observation[8]))
    return 0.0


def _observation_relative_target_vector(observation: np.ndarray) -> Optional[np.ndarray]:
    if observation is None:
        return None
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


def greedy_B_impulse(observation: np.ndarray) -> np.ndarray:
    """Blue-side greedy escape policy in spherical action format [mag, theta, phi]."""
    if observation is None:
        return np.zeros(3, dtype=np.float32)

    step_max = _observation_step_max(observation)
    rel = _observation_relative_target_vector(observation)
    if step_max <= 1e-12 or rel is None:
        return np.zeros(3, dtype=np.float32)

    norm = float(np.linalg.norm(rel))
    if norm <= 1e-9:
        return np.zeros(3, dtype=np.float32)

    dv_xyz = (-rel / norm) * step_max
    return _spherical_from_cartesian(dv_xyz)


def random_B_impulse(observation: np.ndarray) -> np.ndarray:
    """Blue-side random escape policy in spherical action format [mag, theta, phi]."""
    if observation is None:
        return np.zeros(3, dtype=np.float32)

    step_max = _observation_step_max(observation)
    if step_max <= 1e-12:
        return np.zeros(3, dtype=np.float32)

    theta = float(np.random.uniform(-np.pi / 2.0, np.pi / 2.0))
    phi = float(np.random.uniform(0.0, 2.0 * np.pi))
    return np.array([step_max, theta, phi], dtype=np.float32)


def _deep_merge_mapping(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_mapping(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


class MultiAgentOrbitalSatelliteEnv:
    """Multi-agent orbital environment backed by a pluggable simulation interface."""

    def __init__(self, **kwargs):
        self.debug_step = bool(kwargs.get("debug_step", False))
        self.warn_in_workers = bool(kwargs.get("warn_in_workers", False))
        self.initial_state_mode = str(kwargs.get("initial_state_mode", "random")).lower()
        self.random_seed = kwargs.get("random_seed", None)
        self._rng = np.random.default_rng(self.random_seed)
        self.initial_distance = None
        self.fixed_initial_states = self._normalize_fixed_initial_states(kwargs.get("fixed_initial_states", {}))
        self.dt = float(kwargs.get("dt", 120.0))
        self.max_steps = int(kwargs.get("max_episode_steps", 50))
        self.R_cap = float(kwargs.get("R_cap", 3000.0))
        self.n = float(kwargs.get("n", SIMPLIFIED_SOLAR_ANGULAR_RATE_RAD_S))

        num_red = int(kwargs.get("num_red", 2))
        num_blue = int(kwargs.get("num_blue", 2))
        self.red_agents = kwargs.get("red_names") or [f"red_{i}" for i in range(num_red)]
        self.blue_agents = kwargs.get("blue_names") or [f"blue_{i}" for i in range(num_blue)]
        self.agent_names = self.red_agents + self.blue_agents

        self.training_agent_key = kwargs.get("training_agent_key", None)
        self.action_mode = str(kwargs.get("action_mode", "direct_dv")).lower()
        self.observation_mode = self._normalize_observation_mode_value(
            kwargs.get("observation_mode", "state"),
            warn_on_alias=False,
            warn_on_invalid=False,
        )
        self.random_red_distance_range = self._normalize_range(kwargs.get("random_red_distance_range", [0.0, 500.0]))
        self.random_blue_distance_range = self._normalize_range(kwargs.get("random_blue_distance_range", [1500.0, 4000.0]))
        self.random_red_speed_range = self._normalize_range(kwargs.get("random_red_speed_range", [0.0, 0.05]))
        self.random_blue_speed_range = self._normalize_range(kwargs.get("random_blue_speed_range", [0.0, 0.08]))
        self.random_pair_distance_range = self._normalize_range(
            kwargs.get("random_pair_distance_range", [1500.0, 5000.0])
        )

        self.have_sun = bool(kwargs.get("have_sun", True))
        self.have_fuel_constraint = bool(kwargs.get("have_fuel_constraint", False))
        self.sun_visibility_angle = float(kwargs.get("sun_visibility_angle", np.pi / 6.0))
        self.Phi = float(kwargs.get("sun_phase", 0.0))
        self.sun_vector_source = str(kwargs.get("sun_vector_source", "simplified")).lower()
        self.red_team_weight = float(kwargs.get("red_team_weight", 0.5))
        self.red_personal_weight = float(kwargs.get("red_personal_weight", 0.5))
        self.reward_scale = float(kwargs.get("reward_scale", 1e-4))
        self.red_reward_threshold = float(kwargs.get("red_reward_threshold", self.R_cap))
        self.capture_bonus = float(kwargs.get("capture_bonus", 0.0))
        self.capture_requires_visibility = bool(kwargs.get("capture_requires_visibility", self.have_sun))
        self.capture_relative_speed_threshold = float(kwargs.get("capture_relative_speed_threshold", float("inf")))
        self.fuel_exhausted_penalty = float(kwargs.get("fuel_exhausted_penalty", 0.0))
        self.timeout_penalty = float(kwargs.get("timeout_penalty", 0.0))
        self.timeout_distance_penalty_weight = float(kwargs.get("timeout_distance_penalty_weight", 0.0))
        self.timeout_distance_penalty_normalizer = float(
            kwargs.get("timeout_distance_penalty_normalizer", self.R_cap)
        )
        self.timeout_speed_penalty_weight = float(kwargs.get("timeout_speed_penalty_weight", 0.0))
        self.timeout_speed_penalty_normalizer = float(
            kwargs.get("timeout_speed_penalty_normalizer", self.capture_relative_speed_threshold)
        )
        self.red_reward_mode = str(kwargs.get("red_reward_mode", "absolute")).lower()
        self.red_absolute_weight = float(kwargs.get("red_absolute_weight", 1.0))
        self.red_progress_weight = float(kwargs.get("red_progress_weight", 1.0))
        self.step_penalty = float(kwargs.get("step_penalty", 0.0))
        self.red_guidance_reward_weight = float(kwargs.get("red_guidance_reward_weight", 0.0))
        self.distance_milestone_rewards = self._normalize_distance_milestone_rewards(
            kwargs.get("distance_milestone_rewards", [])
        )
        ready_distance_threshold = kwargs.get("ready_distance_threshold", None)
        self.ready_distance_threshold = None if ready_distance_threshold is None else float(ready_distance_threshold)
        ready_relative_speed_threshold = kwargs.get("ready_relative_speed_threshold", None)
        self.ready_relative_speed_threshold = (
            None if ready_relative_speed_threshold is None else float(ready_relative_speed_threshold)
        )
        self.ready_milestone_reward = float(kwargs.get("ready_milestone_reward", 0.0))
        self.capture_aligned_progress_weight = float(kwargs.get("capture_aligned_progress_weight", 2.0))
        self.capture_aligned_proximity_weight = float(kwargs.get("capture_aligned_proximity_weight", 1.0))
        self.capture_aligned_ready_weight = float(kwargs.get("capture_aligned_ready_weight", 4.0))
        self.capture_aligned_overspeed_penalty_weight = float(
            kwargs.get("capture_aligned_overspeed_penalty_weight", 3.0)
        )
        self.capture_aligned_shaping_radius = float(kwargs.get("capture_aligned_shaping_radius", 2.0 * self.R_cap))
        self.capture_aligned_progress_normalizer = float(
            kwargs.get("capture_aligned_progress_normalizer", self.R_cap)
        )
        progress_clip = kwargs.get("progress_reward_clip", None)
        self.progress_reward_clip = None if progress_clip is None else float(progress_clip)

        self.orbital_config = kwargs.get("orbital_config", self._default_orbital_config())
        self._simulation_epoch_utc = None
        try:
            from astropy.time import Time

            self._simulation_epoch_utc = Time(self.orbital_config.get("time", "2026-01-01 12:00:00"), scale="utc")
        except Exception:
            self._simulation_epoch_utc = None
        (
            self.reference_position_km,
            self.reference_velocity_vector_km_s,
            self.reference_orbit_radius,
            self.reference_velocity,
        ) = self._resolve_reference_orbit(kwargs)
        self.simulation_backend: OrbitalSimulationBackend = load_simulation_backend(
            kwargs.get("simulation_backend")
        )

        self.red_satellite_defaults = dict(kwargs.get("red_satellite", {}))
        self.blue_satellite_defaults = dict(kwargs.get("blue_satellite", {}))
        self.satellite_configs = dict(kwargs.get("satellite_configs", {}))
        self.satellites = self._create_satellites()
        self._validate_runtime_config()

        self.dv_step_max_map = self._build_dv_map()
        self.fuel_capacity_dv_map = self._build_fuel_budget_map()
        self.default_dv_step_max = max(self.dv_step_max_map.values()) if self.dv_step_max_map else 0.0
        self.current_fuel_remaining_dv = self._initial_fuel_remaining_dv()
        self.current_distance_metrics = {"blue_distances": {}, "red_distances": {}}
        self.current_milestones = self._initial_milestone_state()

        self.sensor_feature_dim = 4 if self.observation_mode in {"hybrid", "sensor_only"} else 0
        if self.observation_mode == "sensor_only":
            self.obs_dim = 13
        else:
            self.obs_dim = 19 + self.sensor_feature_dim
        # State 19 dims: self(6), nearest(6), t_norm(1), flags(2), sun_norm(1), visibility(1), self_dv(1), opp_dv(1)
        # Hybrid extras: sensor_valid(1), sensor_range_m(1), sensor_azimuth_rad(1), sensor_elevation_rad(1)
        # Sensor-only 13 dims: self(6), t_norm(1), sun_norm(1), self_dv(1), sensor_valid(1), sensor_range_m(1), sensor_azimuth_rad(1), sensor_elevation_rad(1)
        self.observation_space_dict = spaces.Dict(
            {
                name: spaces.Box(low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32)
                for name in self.agent_names
            }
        )

        action_box = spaces.Box(
            low=np.array([0.0, -np.pi / 2, 0.0], dtype=np.float32),
            high=np.array([max(1e-6, self.default_dv_step_max), np.pi / 2, 2 * np.pi], dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space_dict = spaces.Dict({name: action_box for name in self.agent_names})

        self._local_step = 0
        self.reset()

    def _warn(self, msg: str) -> None:
        if not self.warn_in_workers and mp.current_process().name != "MainProcess":
            return
        warnings.warn(f"[MultiAgentOrbitalSatelliteEnv] {msg}", RuntimeWarning, stacklevel=2)

    def _normalize_observation_mode_value(
        self,
        mode: Any,
        *,
        warn_on_alias: bool,
        warn_on_invalid: bool,
    ) -> str:
        raw_mode = str(mode or "state").lower()
        if raw_mode == "sensor_augmented":
            if warn_on_alias:
                self._warn(
                    "observation_mode='sensor_augmented' is deprecated; using 'hybrid'."
                )
            return "hybrid"
        if raw_mode in {"state", "hybrid", "sensor_only"}:
            return raw_mode
        if warn_on_invalid:
            self._warn(
                f"observation_mode='{raw_mode}' is invalid; supported values are 'state', 'hybrid', 'sensor_only' and legacy alias 'sensor_augmented'. "
                "Falling back to state observations."
            )
        return "state"

    @staticmethod
    def _normalize_distance_milestone_rewards(raw_specs: Any) -> list[Dict[str, float]]:
        normalized: list[Dict[str, float]] = []
        if not isinstance(raw_specs, (list, tuple)):
            return normalized
        for spec in raw_specs:
            if not isinstance(spec, dict):
                continue
            if "distance" not in spec or "reward" not in spec:
                continue
            try:
                distance = float(spec["distance"])
                reward = float(spec["reward"])
            except (TypeError, ValueError):
                continue
            normalized.append({"distance": distance, "reward": reward})
        normalized.sort(key=lambda item: item["distance"], reverse=True)
        return normalized

    def _initial_milestone_state(self) -> Dict[str, Dict[str, Any]]:
        return {
            name: {
                "distance_rewards_triggered": [],
                "ready_reward_triggered": False,
            }
            for name in self.red_agents
        }

    def _compute_red_milestone_rewards(
        self,
        env_state: Dict[str, Any],
        reward_computation: Dict[str, Any],
    ) -> Dict[str, Dict[str, Any]]:
        milestone_state = env_state.setdefault("milestones", self._initial_milestone_state())
        red_distance_metrics = reward_computation.get("distance_metrics", {}).get("red_distances", {})
        previous_red_distances = dict(env_state.get("distance_metrics", {}).get("red_distances", {}))
        red_capture_alignment = reward_computation.get("red_capture_alignment", {})
        capture_relative_speed = reward_computation.get("capture_relative_speed", {})

        result: Dict[str, Dict[str, Any]] = {}
        for name in self.red_agents:
            agent_state = milestone_state.setdefault(
                name,
                {
                    "distance_rewards_triggered": [],
                    "ready_reward_triggered": False,
                },
            )
            previous_distance = float(previous_red_distances.get(name, red_distance_metrics.get(name, 0.0)))
            current_distance = float(red_distance_metrics.get(name, previous_distance))
            triggered_distance_values = {
                float(value) for value in agent_state.get("distance_rewards_triggered", [])
            }
            reward = 0.0
            triggered_distances = []

            for spec in self.distance_milestone_rewards:
                distance_threshold = float(spec["distance"])
                if distance_threshold in triggered_distance_values:
                    continue
                crossed = previous_distance > distance_threshold and current_distance <= distance_threshold
                if crossed:
                    reward += float(spec["reward"])
                    triggered_distances.append(distance_threshold)
                    triggered_distance_values.add(distance_threshold)

            if triggered_distances:
                agent_state["distance_rewards_triggered"] = sorted(triggered_distance_values, reverse=True)

            ready_triggered_now = False
            if (
                self.ready_milestone_reward != 0.0
                and self.ready_distance_threshold is not None
                and self.ready_relative_speed_threshold is not None
                and not bool(agent_state.get("ready_reward_triggered", False))
            ):
                nearest_blue = red_capture_alignment.get(name, {}).get("nearest_blue")
                relative_speed = float("inf")
                if nearest_blue is not None:
                    relative_speed = float(capture_relative_speed.get(nearest_blue, {}).get(name, float("inf")))
                if current_distance <= self.ready_distance_threshold and relative_speed <= self.ready_relative_speed_threshold:
                    reward += self.ready_milestone_reward
                    ready_triggered_now = True
                    agent_state["ready_reward_triggered"] = True

            result[name] = {
                "reward": float(reward),
                "triggered_distances": triggered_distances,
                "ready_triggered": ready_triggered_now,
                "distance_rewards_triggered": list(agent_state.get("distance_rewards_triggered", [])),
                "ready_reward_triggered": bool(agent_state.get("ready_reward_triggered", False)),
            }

        return result

    def _validate_runtime_config(self) -> None:
        """Validate key runtime parameters and emit warnings for risky values."""
        if self.initial_state_mode not in {"random", "fixed"}:
            self._warn(
                f"initial_state_mode='{self.initial_state_mode}' is invalid; supported values are 'random' and 'fixed'. "
                "Falling back to random initialization."
            )
            self.initial_state_mode = "random"

        if self.red_reward_mode not in {"absolute", "progress", "hybrid", "capture_aligned"}:
            self._warn(
                f"red_reward_mode='{self.red_reward_mode}' is invalid; supported values are 'absolute', 'progress', 'hybrid', 'capture_aligned'. "
                "Falling back to absolute reward."
            )
            self.red_reward_mode = "absolute"

        if self.action_mode not in {"direct_dv", "thruster_control"}:
            self._warn(
                f"action_mode='{self.action_mode}' is invalid; supported values are 'direct_dv' and 'thruster_control'. "
                "Falling back to direct_dv."
            )
            self.action_mode = "direct_dv"

        self.observation_mode = self._normalize_observation_mode_value(
            self.observation_mode,
            warn_on_alias=True,
            warn_on_invalid=True,
        )

        if self.action_mode == "thruster_control":
            unsupported = [name for name, sat in self.satellites.items() if not hasattr(sat, "apply_desired_delta_v")]
            if unsupported:
                self._warn(
                    f"action_mode='thruster_control' requested, but satellites {unsupported} do not expose component control; "
                    "falling back to direct_dv."
                )
                self.action_mode = "direct_dv"

        if self.observation_mode in {"hybrid", "sensor_only"}:
            unsupported = [name for name, sat in self.satellites.items() if not hasattr(sat, "observe_targets")]
            if unsupported:
                self._warn(
                    f"observation_mode='{self.observation_mode}' requested, but satellites {unsupported} do not expose sensor observation; "
                    "falling back to state observations."
                )
                self.observation_mode = "state"

        if self.dt <= 0:
            self._warn(f"dt={self.dt} is non-positive; propagation may fail.")
        if self.max_steps <= 0:
            self._warn(f"max_episode_steps={self.max_steps} is non-positive; episodes may terminate immediately.")
        if self.reference_orbit_radius <= 0:
            self._warn(f"reference_orbit_radius={self.reference_orbit_radius} is non-positive; absolute-state conversion may fail.")
        if self.sun_vector_source not in {"simplified", "ephemeris"}:
            self._warn(
                f"sun_vector_source='{self.sun_vector_source}' is invalid; supported values are 'simplified' and 'ephemeris'. "
                "Falling back to simplified."
            )
            self.sun_vector_source = "simplified"

        drag_cfg = self.orbital_config.get("drag", {}) if isinstance(self.orbital_config, dict) else {}
        if drag_cfg.get("enabled", False):
            rho0 = float(drag_cfg.get("rho0", 0.0))
            if rho0 > 1e-6:
                self._warn(
                    f"drag.rho0={rho0} looks too large for orbital propagation; "
                    "use orbital-scale density (e.g. 1e-12~1e-9) to avoid very slow integration."
                )

            a_over_m = float(drag_cfg.get("A_over_m", 0.0))
            if a_over_m <= 0:
                self._warn("drag is enabled but drag.A_over_m <= 0, drag term may be ineffective.")

        radiation_cfg = self.orbital_config.get("radiation", {}) if isinstance(self.orbital_config, dict) else {}
        if radiation_cfg.get("enabled", False):
            a_over_m = float(radiation_cfg.get("A_over_m", 0.0))
            if a_over_m <= 0:
                self._warn("radiation is enabled but radiation.A_over_m <= 0, SRP term may be ineffective.")

        for name, sat in self.satellites.items():
            if sat.dry_mass_kg <= 0:
                self._warn(f"satellite '{name}' has dry_mass_kg={sat.dry_mass_kg}; thrust-derived dv limit will be zero.")

            has_thruster = any(
                bool(act.get("contributes_translational_thrust"))
                or str(act.get("type", "")) in {"thruster", "main_thruster", "chemical_thruster", "electric_thruster"}
                for act in sat.actuators
            )
            if has_thruster and sat.get_total_max_thrust_n() <= 0.0:
                self._warn(
                    f"satellite '{name}' has thruster actuator but total max_thrust_n is zero; "
                    "actions may have no translational effect."
                )

    def _debug(self, *parts):
        if self.debug_step:
            print("[SatelliteEnv]", *parts, flush=True)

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

    def _default_orbital_config(self) -> Dict[str, Any]:
        return {
            "orbit_type": "rv",
            "time": "2026-01-01 12:00:00",
            "time_unit": "s",
            "J2": {"enabled": False},
            "J3": {"enabled": False},
            "drag": {"enabled": False, "C_D": 2.2, "A_over_m": 0.01, "rho0": 1.225},
            "radiation": {
                "enabled": False,
                "C_R": 1.5,
                "A_over_m": 0.01,
                "Wdivc_s": 4.56e-6,
                "star_position_function": "sun_position",
            },
            "thrust": {"enabled": False, "ax": 0.0, "ay": 0.0, "az": 0.0},
            "third_body": [],
        }

    def _resolve_reference_orbit(self, kwargs: Dict[str, Any]):
        explicit_position = kwargs.get("reference_orbit_position_km")
        explicit_velocity_vector = kwargs.get("reference_orbit_velocity_km_s")
        if explicit_position is not None and explicit_velocity_vector is not None:
            position = np.asarray(explicit_position, dtype=np.float64)
            velocity = np.asarray(explicit_velocity_vector, dtype=np.float64)
            return position, velocity, float(np.linalg.norm(position)), float(np.linalg.norm(velocity))

        explicit_radius = kwargs.get("reference_orbit_radius")
        explicit_velocity = kwargs.get("reference_velocity")
        if explicit_radius is not None:
            radius = float(explicit_radius)
            velocity_mag = float(explicit_velocity) if explicit_velocity is not None else math.sqrt(3.986004418e5 / radius)
            position = np.array([radius, 0.0, 0.0], dtype=np.float64)
            velocity = np.array([0.0, velocity_mag, 0.0], dtype=np.float64)
            return position, velocity, radius, velocity_mag

        orbital_type = str(self.orbital_config.get("orbit_type", "rv")).lower()
        can_derive_from_config = (
            orbital_type == "six_elements"
            and all(key in self.orbital_config for key in ("a", "ecc", "inc", "raan", "argp", "nu"))
        ) or (
            orbital_type == "rv"
            and all(key in self.orbital_config for key in ("r", "v"))
        )
        if can_derive_from_config:
            try:
                reference_orbit = OrbitalMechanics(dict(self.orbital_config))
                position, velocity = reference_orbit.state_vectors()
                return (
                    np.asarray(position, dtype=np.float64),
                    np.asarray(velocity, dtype=np.float64),
                    float(np.linalg.norm(position)),
                    float(np.linalg.norm(velocity)),
                )
            except Exception as exc:
                self._warn(
                    f"failed to derive reference orbit from orbital_config (orbit_type={orbital_type}): {exc!r}; "
                    "falling back to scalar reference orbit defaults."
                )

        radius = 6771.0
        velocity_mag = math.sqrt(3.986004418e5 / radius)
        position = np.array([radius, 0.0, 0.0], dtype=np.float64)
        velocity = np.array([0.0, velocity_mag, 0.0], dtype=np.float64)
        return position, velocity, radius, velocity_mag

    def _runtime_orbital_config(self) -> Dict[str, Any]:
        config = dict(self.orbital_config)
        config["_reference_position_km"] = self.reference_position_km.tolist()
        config["_reference_velocity_vector_km_s"] = self.reference_velocity_vector_km_s.tolist()
        return config

    def _satellite_config_for(self, agent_name: str) -> Dict[str, Any]:
        is_red = agent_name in self.red_agents
        defaults = self.red_satellite_defaults if is_red else self.blue_satellite_defaults
        return _deep_merge_mapping(defaults, dict(self.satellite_configs.get(agent_name, {})))

    def _create_satellites(self) -> Dict[str, SatelliteHandle]:
        satellites = {}
        for name in self.agent_names:
            satellites[name] = self.simulation_backend.build_satellite(self._satellite_config_for(name))
        return satellites

    def _build_dv_map(self) -> Dict[str, float]:
        dv_map: Dict[str, float] = {}
        for name, sat in self.satellites.items():
            dv_map[name] = sat.get_max_delta_v_per_step(self.dt, fallback=0.0)
        return dv_map

    def _build_fuel_budget_map(self) -> Dict[str, float]:
        budgets: Dict[str, float] = {}
        for name, sat in self.satellites.items():
            if hasattr(sat, "get_total_delta_v_budget_m_s"):
                budget = sat.get_total_delta_v_budget_m_s(fallback=float("inf"))
            else:
                budget = float("inf")
            if not np.isfinite(budget):
                budget = float("inf")
            budgets[name] = float(budget)
        return budgets

    def _initial_fuel_remaining_dv(self) -> Dict[str, float]:
        return {name: float(value) for name, value in self.fuel_capacity_dv_map.items()}

    def _effective_dv_step_max(self, agent_name: str, env_state: Optional[Dict[str, Any]] = None) -> float:
        step_cap = float(self.dv_step_max_map.get(agent_name, 0.0))
        if not self.have_fuel_constraint:
            return step_cap

        if env_state is not None and isinstance(env_state.get("fuel_remaining_dv"), dict):
            remaining = float(env_state["fuel_remaining_dv"].get(agent_name, 0.0))
        else:
            remaining = float(self.current_fuel_remaining_dv.get(agent_name, 0.0))

        if not np.isfinite(remaining):
            return step_cap
        return max(0.0, min(step_cap, remaining))

    def _propagate_with_simulation_backend(self, relative_state: np.ndarray, sat: SatelliteHandle, dt: float) -> np.ndarray:
        try:
            self._debug("propagate start", f"mass={sat.dry_mass_kg}", f"dt={dt}")
            result = self.simulation_backend.propagate_relative_state(
                relative_state=relative_state,
                satellite=sat,
                dt=dt,
                orbital_config=self._runtime_orbital_config(),
                reference_orbit_radius=self.reference_orbit_radius,
                reference_velocity=self.reference_velocity,
            )
            self._debug("propagate done")
            return np.asarray(result, dtype=np.float64)
        except Exception as exc:
            print(
                "Simulation propagation failed for satellite: "
                f"type={type(exc).__name__}, err={exc!r}, backend={type(self.simulation_backend).__name__}"
            )
            return relative_state

    def _propagate_with_orbital_mechanics(self, relative_state: np.ndarray, sat: SatelliteHandle, dt: float) -> np.ndarray:
        return self._propagate_with_simulation_backend(relative_state, sat, dt)

    def _generate_random_state(self) -> np.ndarray:
        return self._generate_random_state_for_team("blue")

    @staticmethod
    def _normalize_range(raw_value: Any) -> tuple[float, float]:
        if raw_value is None:
            raise ValueError("range value must not be None")
        arr = np.asarray(raw_value, dtype=np.float64).reshape(-1)
        if arr.size != 2:
            raise ValueError("range value must contain exactly two numbers [min, max]")
        low = float(arr[0])
        high = float(arr[1])
        if high < low:
            low, high = high, low
        return low, high

    def _sample_unit_vector(self) -> np.ndarray:
        direction = self._rng.normal(size=3)
        norm = float(np.linalg.norm(direction))
        while norm <= 1e-12:
            direction = self._rng.normal(size=3)
            norm = float(np.linalg.norm(direction))
        return direction / norm

    def _generate_random_state_for_team(self, team: str) -> np.ndarray:
        if team == "red":
            distance_low, distance_high = self.random_red_distance_range
            speed_low, speed_high = self.random_red_speed_range
        else:
            distance_low, distance_high = self.random_blue_distance_range
            speed_low, speed_high = self.random_blue_speed_range

        distance = float(self._rng.uniform(distance_low, distance_high))
        position = self._sample_unit_vector() * distance

        relative_speed = float(self._rng.uniform(speed_low, speed_high))
        velocity_direction = self._sample_unit_vector()
        velocity = velocity_direction * relative_speed
        return np.concatenate([position, velocity]).astype(np.float64)

    def _generate_fixed_state(self, index: int, is_red: bool) -> np.ndarray:
        # Deterministic, well-separated relative states for reproducible benchmarking.
        if is_red:
            radius = 10_000.0 + 2_000.0 * index
            angle = 0.5 * index
            speed = 0.6 + 0.1 * index
            z = 500.0 * ((index % 2) * 2 - 1)
        else:
            radius = 30_000.0 + 3_000.0 * index
            angle = 0.7 * index + 0.8
            speed = 0.4 + 0.08 * index
            z = 700.0 * (((index + 1) % 2) * 2 - 1)

        position = np.array([radius * math.cos(angle), radius * math.sin(angle), z], dtype=np.float64)
        tangent = np.array([-math.sin(angle), math.cos(angle), 0.0], dtype=np.float64)
        velocity = tangent * speed
        return np.concatenate([position, velocity]).astype(np.float64)

    def _normalize_fixed_initial_states(self, raw_states: Any) -> Dict[str, np.ndarray]:
        if raw_states is None:
            return {}
        if not isinstance(raw_states, dict):
            raise TypeError("fixed_initial_states must be a mapping of agent_name -> 6D relative state")

        normalized: Dict[str, np.ndarray] = {}
        for agent_name, state in raw_states.items():
            arr = np.asarray(state, dtype=np.float64).reshape(-1)
            if arr.size != 6:
                raise ValueError(
                    f"fixed_initial_states[{agent_name!r}] must contain exactly 6 values [x, y, z, vx, vy, vz]"
                )
            normalized[str(agent_name)] = arr.astype(np.float64)
        return normalized

    def _absolute_time_from_offset_seconds(self, t: float):
        try:
            from astropy import units as u
        except Exception:
            return None

        if self._simulation_epoch_utc is None:
            return None
        return self._simulation_epoch_utc + float(t) * u.s

    def _get_sun_direction(self, t: float) -> Optional[np.ndarray]:
        if not self.have_sun:
            return None
        if self.sun_vector_source == "ephemeris":
            try:
                from astropy import units as u
                from astropy.coordinates import get_body
            except Exception as exc:
                self._warn(
                    f"sun_vector_source='ephemeris' requested, but astropy ephemeris lookup is unavailable: {exc!r}; "
                    "falling back to simplified sun vector."
                )
                return get_sun_vector(self.n, t, self.Phi)

            abs_time = self._absolute_time_from_offset_seconds(t)
            if abs_time is None:
                self._warn(
                    "failed to construct absolute time for ephemeris sun vector; falling back to simplified sun vector."
                )
                return get_sun_vector(self.n, t, self.Phi)
            try:
                sun_gcrs = get_body("sun", abs_time)
                return np.asarray(sun_gcrs.cartesian.xyz.to_value(u.km), dtype=np.float64)
            except Exception as exc:
                self._warn(
                    f"failed to query ephemeris sun vector at t={t}: {exc!r}; falling back to simplified sun vector."
                )
                return get_sun_vector(self.n, t, self.Phi)
        return get_sun_vector(self.n, t, self.Phi)

    def _is_target_visible(self, observer_name: str, observer_state: np.ndarray, target_state: np.ndarray, t: float) -> bool:
        sat = self.satellites[observer_name]
        if not self.have_sun:
            return True
        if not sat.can_use_sun_sensor():
            return False
        vector_ab = target_state[:3] - observer_state[:3]
        sun_vector = self._get_sun_direction(t)
        if sun_vector is None:
            return True

        norm_ab = float(np.linalg.norm(vector_ab))
        norm_sun = float(np.linalg.norm(sun_vector))
        if norm_ab < 1e-9 or norm_sun < 1e-9:
            return True

        cos_angle = float(np.dot(vector_ab, sun_vector) / (norm_ab * norm_sun))
        cos_angle = float(np.clip(cos_angle, -1.0, 1.0))
        angle = float(np.arccos(cos_angle))
        return angle >= self.sun_visibility_angle

    def _sensor_default_quaternion(self, observer_name: str) -> np.ndarray:
        satellite_config = self._satellite_config_for(observer_name)
        quat = satellite_config.get("sensor_quaternion") or satellite_config.get("body_quaternion")
        if quat is None:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        arr = np.asarray(quat, dtype=np.float64).reshape(-1)
        if arr.size != 4:
            self._warn(f"satellite '{observer_name}' sensor_quaternion must contain 4 values; using identity quaternion.")
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        norm = float(np.linalg.norm(arr))
        if norm <= 1e-12:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        return arr / norm

    def _sensor_observation(
        self,
        observer_name: str,
        observer_state: np.ndarray,
        opponents: Dict[str, np.ndarray],
        t: float,
    ) -> Dict[str, Any]:
        sat = self.satellites[observer_name]
        if not hasattr(sat, "observe_targets"):
            return self._empty_sensor_payload()

        if not opponents:
            return self._empty_sensor_payload()

        target_positions = {name: state[:3] for name, state in opponents.items()}
        sun_direction = self._get_sun_direction(t)
        try:
            result = sat.observe_targets(
                "tracking_sensor",
                own_position=observer_state[:3],
                own_quaternion=self._sensor_default_quaternion(observer_name),
                target_positions=target_positions,
                sun_direction_inertial=sun_direction,
            )
        except Exception:
            return self._empty_sensor_payload()

        closest = result.get("closest_visible_target")
        if not isinstance(closest, dict):
            return {
                "available": True,
                "valid": False,
                "target_name": None,
                "target_state": np.zeros(6, dtype=np.float64),
                "features": np.zeros(4, dtype=np.float32),
                "raw": result,
            }

        target_name = closest.get("target")
        target_state = np.zeros(6, dtype=np.float64)
        if target_name in opponents:
            target_state = opponents[target_name]
        features = np.array(
            [
                float(bool(closest.get("valid", False))),
                float(closest.get("range_m", 0.0)),
                float(closest.get("azimuth_rad", 0.0)),
                float(closest.get("elevation_rad", 0.0)),
            ],
            dtype=np.float32,
        )
        return {
            "available": True,
            "valid": bool(closest.get("valid", False)),
            "target_name": target_name,
            "target_state": target_state,
            "features": features,
            "raw": result,
        }

    @staticmethod
    def _empty_sensor_payload() -> Dict[str, Any]:
        return {
            "available": False,
            "valid": False,
            "target_name": None,
            "target_state": np.zeros(6, dtype=np.float64),
            "features": np.zeros(4, dtype=np.float32),
            "raw": None,
        }

    def _distance_metrics(
        self,
        red_states: Dict[str, np.ndarray],
        blue_states: Dict[str, np.ndarray],
    ) -> Dict[str, Dict[str, float]]:
        blue_distances: Dict[str, float] = {}
        for b_name, b_state in blue_states.items():
            distances = [float(np.linalg.norm(b_state[:3] - r_state[:3])) for r_state in red_states.values()]
            blue_distances[b_name] = float(min(distances)) if distances else 0.0

        red_distances: Dict[str, float] = {}
        for r_name, r_state in red_states.items():
            distances = [float(np.linalg.norm(r_state[:3] - b_state[:3])) for b_state in blue_states.values()]
            red_distances[r_name] = float(min(distances)) if distances else 0.0

        return {
            "blue_distances": blue_distances,
            "red_distances": red_distances,
        }

    def _clip_progress(self, value: float) -> float:
        if self.progress_reward_clip is None or self.progress_reward_clip <= 0.0:
            return float(value)
        clip_value = float(self.progress_reward_clip)
        return float(np.clip(value, -clip_value, clip_value))

    def _compute_red_guidance_rewards(self, env_state: Dict[str, Any]) -> Dict[str, float]:
        if self.red_guidance_reward_weight == 0.0:
            return {name: 0.0 for name in self.red_agents}

        trajectory = env_state.get("current_trajectory", {})
        red_states = trajectory.get("red_states", {})
        blue_states = trajectory.get("blue_states", {})
        applied_dv_map = env_state.get("applied_dv_map", {})
        rewards: Dict[str, float] = {}
        for red_name in self.red_agents:
            red_state = red_states.get(red_name)
            if red_state is None or not blue_states:
                rewards[red_name] = 0.0
                continue

            _, nearest_blue = min(
                blue_states.items(),
                key=lambda kv: np.linalg.norm(red_state[:3] - kv[1][:3]),
            )
            desired = np.asarray(nearest_blue[:3] - red_state[:3], dtype=np.float64)
            desired_norm = float(np.linalg.norm(desired))
            applied_dv = np.asarray(applied_dv_map.get(red_name, np.zeros(3)), dtype=np.float64)
            applied_norm = float(np.linalg.norm(applied_dv))
            max_step = max(1e-12, float(self.dv_step_max_map.get(red_name, 0.0)))
            if desired_norm <= 1e-12 or applied_norm <= 1e-12 or max_step <= 1e-12:
                rewards[red_name] = 0.0
                continue

            alignment = float(np.dot(applied_dv, desired) / (applied_norm * desired_norm))
            scaled_impulse = min(1.0, applied_norm / max_step)
            rewards[red_name] = float(self.red_guidance_reward_weight * alignment * scaled_impulse)
        return rewards

    def _capture_alignment_components(
        self,
        *,
        previous_distance: float,
        distance: float,
        relative_speed: float,
    ) -> Dict[str, float]:
        normalizer = max(1e-6, float(self.capture_aligned_progress_normalizer))
        progress = float(np.clip((previous_distance - distance) / normalizer, -1.0, 1.0))

        shaping_radius = max(float(self.R_cap), float(self.capture_aligned_shaping_radius))
        proximity = 0.0
        if shaping_radius > self.R_cap:
            proximity = max(0.0, (shaping_radius - distance) / max(1e-6, shaping_radius - self.R_cap))
        elif distance <= shaping_radius:
            proximity = 1.0

        threshold = float(self.capture_relative_speed_threshold)
        if np.isfinite(threshold) and threshold > 1e-6:
            speed_margin = float(np.clip((threshold - relative_speed) / threshold, -1.0, 1.0))
        else:
            speed_margin = 0.0

        ready = proximity * max(0.0, speed_margin)
        overspeed = proximity * max(0.0, -speed_margin)
        combined = (
            self.capture_aligned_progress_weight * progress
            + self.capture_aligned_proximity_weight * proximity
            + self.capture_aligned_ready_weight * ready
            - self.capture_aligned_overspeed_penalty_weight * overspeed
        )
        return {
            "progress": progress,
            "proximity": proximity,
            "speed_margin": speed_margin,
            "ready": ready,
            "overspeed": overspeed,
            "combined": combined,
        }

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        # Rebuild satellites so runtime component state (fuel, gimbal, sensors) resets per episode.
        self.satellites = self._create_satellites()
        self.dv_step_max_map = self._build_dv_map()
        self.fuel_capacity_dv_map = self._build_fuel_budget_map()

        if self.initial_state_mode == "fixed":
            red_states = {
                name: self.fixed_initial_states.get(name, self._generate_fixed_state(i, is_red=True)).copy()
                for i, name in enumerate(self.red_agents)
            }
            blue_states = {
                name: self.fixed_initial_states.get(name, self._generate_fixed_state(i, is_red=False)).copy()
                for i, name in enumerate(self.blue_agents)
            }
        else:
            pair_distance_low, pair_distance_high = self.random_pair_distance_range
            red_states = {name: self._generate_random_state_for_team("red") for name in self.red_agents}
            blue_states = {}

            for name in self.blue_agents:
                state_b = self._generate_random_state_for_team("blue")
                for _ in range(1000):
                    distances = [np.linalg.norm(state_b[:3] - red_states[r][:3]) for r in self.red_agents]
                    if pair_distance_low <= min(distances) <= pair_distance_high:
                        break
                    state_b = self._generate_random_state_for_team("blue")
                blue_states[name] = state_b

        all_pairs = [
            np.linalg.norm(red_states[r][:3] - blue_states[b][:3])
            for r in self.red_agents
            for b in self.blue_agents
        ]
        self.initial_distance = float(np.min(all_pairs)) if all_pairs else 0.0

        self.current_trajectory = {
            "red_states": {k: v.copy() for k, v in red_states.items()},
            "blue_states": {k: v.copy() for k, v in blue_states.items()},
            "time": 0.0,
        }
        self.current_fuel_remaining_dv = self._initial_fuel_remaining_dv()
        self.current_distance_metrics = self._distance_metrics(
            self.current_trajectory["red_states"],
            self.current_trajectory["blue_states"],
        )
        self.current_milestones = self._initial_milestone_state()
        self._local_step = 0

        return self._get_obs()

    def _get_obs(self, env_state: Optional[Dict[str, Any]] = None) -> Dict[str, np.ndarray]:
        if env_state is None:
            trajectory = self.current_trajectory
        else:
            trajectory = env_state["current_trajectory"]

        time = float(trajectory["time"])
        red_states = trajectory["red_states"]
        blue_states = trajectory["blue_states"]

        scenario_flags = np.array([float(self.have_sun), float(self.have_fuel_constraint)], dtype=np.float64)
        sun_angle_norm = (self.Phi + self.n * time) % (2 * np.pi)
        sun_angle_norm = sun_angle_norm / (2 * np.pi) if self.have_sun else 0.0

        obs_dict: Dict[str, np.ndarray] = {}
        for agent in self.agent_names:
            is_red = agent in red_states
            self_state = red_states[agent] if is_red else blue_states[agent]
            opponents = blue_states if is_red else red_states

            if opponents:
                nearest_name, nearest_state = min(
                    opponents.items(), key=lambda kv: np.linalg.norm(self_state[:3] - kv[1][:3])
                )
            else:
                nearest_name, nearest_state = "none", np.zeros_like(self_state)

            sensor_payload = None
            if self.observation_mode in {"hybrid", "sensor_only"}:
                sensor_payload = self._sensor_observation(agent, self_state, opponents, time)

            if sensor_payload is not None and sensor_payload["available"]:
                visible = 1.0 if sensor_payload["valid"] else 0.0
                nearest_name = sensor_payload["target_name"] or nearest_name
                nearest_state = sensor_payload["target_state"] if sensor_payload["target_name"] else np.zeros_like(nearest_state)
            else:
                visible = 1.0 if self._is_target_visible(agent, self_state, nearest_state, time) else 0.0
            nearest_obs = nearest_state if visible > 0.5 else np.zeros_like(nearest_state)

            self_dv = self._effective_dv_step_max(agent, env_state)
            opp_dv = self._effective_dv_step_max(nearest_name, env_state) if nearest_name in self.dv_step_max_map else 0.0

            time_norm = time / max(1.0, self.max_steps * self.dt)
            if self.observation_mode == "sensor_only":
                if sensor_payload is None:
                    sensor_payload = self._empty_sensor_payload()
                obs_components = [self_state, [time_norm], [sun_angle_norm], [self_dv], sensor_payload["features"]]
            else:
                base_obs = np.concatenate([self_state, nearest_obs, [time_norm]])
                obs_components = [base_obs, scenario_flags, [sun_angle_norm], [visible], [self_dv], [opp_dv]]
                if self.observation_mode == "hybrid":
                    if sensor_payload is None:
                        sensor_payload = self._empty_sensor_payload()
                    obs_components.append(sensor_payload["features"])
            obs_dict[agent] = np.concatenate(obs_components).astype(np.float32)

        return obs_dict

    def _start(self, action, env_state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._debug("node _start")
        if env_state is None:
            env_state = {
                "current_step": 0,
                "current_trajectory": {
                    "red_states": {k: v.copy() for k, v in self.current_trajectory["red_states"].items()},
                    "blue_states": {k: v.copy() for k, v in self.current_trajectory["blue_states"].items()},
                    "time": float(self.current_trajectory["time"]),
                },
                "fuel_remaining_dv": {k: float(v) for k, v in self.current_fuel_remaining_dv.items()},
                "distance_metrics": deepcopy(self.current_distance_metrics),
                "milestones": deepcopy(getattr(self, "current_milestones", self._initial_milestone_state())),
            }
        return {"action_data": action, "env_state": env_state}

    def _parse_action(self, action_data: Dict[str, Any], env_state: Dict[str, Any]) -> Dict[str, Any]:
        self._debug("node _parse_action", f"agents={list(action_data.keys())}")
        parsed = {}
        for name in self.agent_names:
            action = action_data.get(name)
            if action is None:
                parsed[name] = {"mag": 0.0, "theta": 0.0, "phi": 0.0}
                continue

            mag_cap = self._effective_dv_step_max(name, env_state)
            mag = float(np.clip(action[0], 0.0, max(0.0, mag_cap)))
            theta = float(np.clip(action[1], -np.pi / 2, np.pi / 2))
            phi = float(np.clip(action[2] % (2 * np.pi), 0.0, 2 * np.pi))
            parsed[name] = {"mag": mag, "theta": theta, "phi": phi}

        return {"action_parsed": parsed, "env_state": env_state}

    def _apply_impulse(self, action_parsed: Dict[str, Dict[str, float]], env_state: Dict[str, Any]) -> Dict[str, Any]:
        self._debug("node _apply_impulse")
        current_trajectory = env_state["current_trajectory"]
        red_states = {k: v.copy() for k, v in current_trajectory["red_states"].items()}
        blue_states = {k: v.copy() for k, v in current_trajectory["blue_states"].items()}
        fuel_remaining_dv = env_state.setdefault(
            "fuel_remaining_dv",
            {k: float(v) for k, v in self.current_fuel_remaining_dv.items()},
        )
        applied_dv_map = env_state.setdefault(
            "applied_dv_map",
            {k: np.zeros(3, dtype=np.float64) for k in self.agent_names},
        )
        thruster_execution_map = env_state.setdefault("thruster_execution_map", {})

        for name, act in action_parsed.items():
            requested_mag = float(act["mag"])
            desired_dv = vector_from_spherical(requested_mag, act["theta"], act["phi"])
            actual_dv = desired_dv.copy()
            if self.action_mode == "thruster_control" and hasattr(self.satellites[name], "apply_desired_delta_v"):
                execution = self.satellites[name].apply_desired_delta_v(desired_dv, self.dt)
                thruster_execution_map[name] = execution
                actual_dv = np.asarray(execution.get("actual_delta_v_m_s", desired_dv), dtype=np.float64)
                applied_mag = float(np.linalg.norm(actual_dv))
                if self.have_fuel_constraint and name in fuel_remaining_dv and np.isfinite(fuel_remaining_dv[name]):
                    # Track remaining translational delta-v at the environment layer.
                    # This keeps explicit fuel_budget_dv and propellant-derived budgets
                    # consistent with the actual delta-v realized this step.
                    remaining_from_execution = max(0.0, float(fuel_remaining_dv[name]) - applied_mag)
                    satellite_remaining = float(
                        self.satellites[name].get_total_delta_v_budget_m_s(
                            fallback=remaining_from_execution,
                        )
                    )
                    if np.isfinite(satellite_remaining):
                        remaining_from_execution = min(remaining_from_execution, max(0.0, satellite_remaining))
                    fuel_remaining_dv[name] = remaining_from_execution
            else:
                applied_mag = requested_mag
                if self.have_fuel_constraint and name in fuel_remaining_dv and np.isfinite(fuel_remaining_dv[name]):
                    fuel_remaining_dv[name] = max(0.0, float(fuel_remaining_dv[name]) - applied_mag)

            if name in red_states:
                red_states[name][3:] += actual_dv
            elif name in blue_states:
                blue_states[name][3:] += actual_dv
            applied_dv_map[name] = np.asarray(actual_dv, dtype=np.float64)

        return {"impulse_vectors": {"red_states": red_states, "blue_states": blue_states}, "env_state": env_state}

    def _propagate_orbit(self, impulse_vectors: Dict[str, Any], env_state: Dict[str, Any]) -> Dict[str, Any]:
        self._debug("node _propagate_orbit")
        red_states = impulse_vectors["red_states"]
        blue_states = impulse_vectors["blue_states"]

        next_red = {
            name: self._propagate_with_orbital_mechanics(state, self.satellites[name], self.dt)
            for name, state in red_states.items()
        }
        next_blue = {
            name: self._propagate_with_orbital_mechanics(state, self.satellites[name], self.dt)
            for name, state in blue_states.items()
        }

        return {
            "propagated_states": {
                "next_red": next_red,
                "next_blue": next_blue,
                "time": float(env_state["current_trajectory"]["time"] + self.dt),
            },
            "env_state": env_state,
        }

    def _compute_reward(self, propagated_states: Dict[str, Any], env_state: Dict[str, Any]) -> Dict[str, Any]:
        self._debug("node _compute_reward")
        next_red = propagated_states["next_red"]
        next_blue = propagated_states["next_blue"]
        distance_metrics = self._distance_metrics(next_red, next_blue)
        previous_distance_metrics = env_state.get("distance_metrics", {})
        previous_blue_distances = dict(previous_distance_metrics.get("blue_distances", {}))
        previous_red_distances = dict(previous_distance_metrics.get("red_distances", {}))
        blue_scores = distance_metrics["blue_distances"]
        capture_visibility: Dict[str, Dict[str, bool]] = {}
        capture_relative_speed: Dict[str, Dict[str, float]] = {}
        for b_name, b_state in next_blue.items():
            capture_visibility[b_name] = {}
            capture_relative_speed[b_name] = {}
            for r_name, r_state in next_red.items():
                capture_visibility[b_name][r_name] = bool(
                    self._is_target_visible(r_name, r_state, b_state, propagated_states["time"])
                )
                capture_relative_speed[b_name][r_name] = float(np.linalg.norm(r_state[3:] - b_state[3:]))

        blue_team_score = float(sum(blue_scores.values()))
        absolute_red_team_score = float(sum(self.red_reward_threshold - d for d in blue_scores.values()))
        absolute_red_scores = {
            r_name: float(self.red_reward_threshold - d)
            for r_name, d in distance_metrics["red_distances"].items()
        }

        progress_red_team_score = float(
            sum(
                self._clip_progress(previous_blue_distances.get(b_name, distance) - distance)
                for b_name, distance in blue_scores.items()
            )
        )
        progress_red_scores = {
            r_name: self._clip_progress(previous_red_distances.get(r_name, distance) - distance)
            for r_name, distance in distance_metrics["red_distances"].items()
        }
        team_capture_alignment: Dict[str, Dict[str, float]] = {}
        for b_name, distance in blue_scores.items():
            relative_speed_values = capture_relative_speed.get(b_name, {})
            relative_speed = min(relative_speed_values.values()) if relative_speed_values else 0.0
            team_capture_alignment[b_name] = self._capture_alignment_components(
                previous_distance=previous_blue_distances.get(b_name, distance),
                distance=distance,
                relative_speed=relative_speed,
            )

        red_capture_alignment: Dict[str, Dict[str, float]] = {}
        for r_name, distance in distance_metrics["red_distances"].items():
            relative_speed = 0.0
            if next_blue:
                nearest_blue_name, nearest_blue_state = min(
                    next_blue.items(),
                    key=lambda kv: np.linalg.norm(next_red[r_name][:3] - kv[1][:3]),
                )
                relative_speed = float(np.linalg.norm(next_red[r_name][3:] - nearest_blue_state[3:]))
                previous_distance = previous_red_distances.get(r_name, distance)
                red_capture_alignment[r_name] = self._capture_alignment_components(
                    previous_distance=previous_distance,
                    distance=distance,
                    relative_speed=relative_speed,
                )
                red_capture_alignment[r_name]["nearest_blue"] = nearest_blue_name
            else:
                red_capture_alignment[r_name] = self._capture_alignment_components(
                    previous_distance=previous_red_distances.get(r_name, distance),
                    distance=distance,
                    relative_speed=relative_speed,
                )
                red_capture_alignment[r_name]["nearest_blue"] = None

        if self.red_reward_mode == "progress":
            red_team_score = progress_red_team_score
            red_scores = progress_red_scores
        elif self.red_reward_mode == "capture_aligned":
            red_team_score = float(
                sum(component["combined"] for component in team_capture_alignment.values())
            )
            red_scores = {
                r_name: float(component["combined"])
                for r_name, component in red_capture_alignment.items()
            }
        elif self.red_reward_mode == "hybrid":
            red_team_score = (
                self.red_absolute_weight * absolute_red_team_score
                + self.red_progress_weight * progress_red_team_score
            )
            red_scores = {
                r_name: (
                    self.red_absolute_weight * absolute_red_scores.get(r_name, 0.0)
                    + self.red_progress_weight * progress_red_scores.get(r_name, 0.0)
                )
                for r_name in self.red_agents
            }
        else:
            red_team_score = absolute_red_team_score
            red_scores = absolute_red_scores

        captured_blues = {}
        for b_name, b_state in next_blue.items():
            captured = False
            for r_name, r_state in next_red.items():
                distance = float(np.linalg.norm(r_state[:3] - b_state[:3]))
                visible = bool(capture_visibility[b_name].get(r_name, True))
                relative_speed = float(capture_relative_speed[b_name].get(r_name, 0.0))
                speed_ok = relative_speed <= self.capture_relative_speed_threshold
                if distance <= self.R_cap and (not self.capture_requires_visibility or visible) and speed_ok:
                    captured = True
                    break
            captured_blues[b_name] = captured
        done_global = env_state["current_step"] >= self.max_steps - 1 or any(captured_blues.values())

        payload = {
            "blue_scores": blue_scores,
            "red_scores": red_scores,
            "blue_team_score": blue_team_score,
            "red_team_score": red_team_score,
            "captured_blues": captured_blues,
            "capture_visibility": capture_visibility,
            "capture_relative_speed": capture_relative_speed,
            "distance_metrics": distance_metrics,
            "absolute_red_team_score": absolute_red_team_score,
            "absolute_red_scores": absolute_red_scores,
            "progress_red_team_score": progress_red_team_score,
            "progress_red_scores": progress_red_scores,
            "team_capture_alignment": team_capture_alignment,
            "red_capture_alignment": red_capture_alignment,
            "done_global": done_global,
        }
        return {"reward_computation": payload, "env_state": env_state}

    def _update_state(
        self,
        propagated_states: Dict[str, Any],
        reward_computation: Dict[str, Any],
        env_state: Dict[str, Any],
    ) -> Dict[str, Any]:
        self._debug("node _update_state")
        env_state["current_trajectory"] = {
            "red_states": propagated_states["next_red"],
            "blue_states": propagated_states["next_blue"],
            "time": propagated_states["time"],
        }
        env_state["distance_metrics"] = deepcopy(reward_computation.get("distance_metrics", {}))
        env_state["current_step"] += 1
        return {"state_update": {"done_global": reward_computation["done_global"], "env_state": env_state}}

    def _finalize_step(self, state_update: Dict[str, Any], reward_computation: Dict[str, Any]) -> Dict[str, Any]:
        self._debug("node _finalize_step")
        env_state = state_update["env_state"]
        obs_all = self._get_obs(env_state)
        guidance_rewards = self._compute_red_guidance_rewards(env_state)
        milestone_rewards = self._compute_red_milestone_rewards(env_state, reward_computation)

        rewards: Dict[str, float] = {}
        dones: Dict[str, bool] = {}
        captured_any = any(bool(v) for v in reward_computation["captured_blues"].values())
        terminal_timeout_failure = bool(env_state["current_step"] >= self.max_steps and not captured_any)
        timeout_distance_penalties: Dict[str, float] = {}
        timeout_speed_penalties: Dict[str, float] = {}

        red_distance_metrics = reward_computation.get("distance_metrics", {}).get("red_distances", {})
        red_capture_alignment = reward_computation.get("red_capture_alignment", {})
        capture_relative_speed = reward_computation.get("capture_relative_speed", {})
        distance_normalizer = max(1e-6, float(self.timeout_distance_penalty_normalizer))
        speed_normalizer = max(1e-6, float(self.timeout_speed_penalty_normalizer))

        for name in self.red_agents:
            timeout_distance_penalties[name] = 0.0
            timeout_speed_penalties[name] = 0.0
            if not terminal_timeout_failure:
                continue

            distance = float(red_distance_metrics.get(name, 0.0))
            distance_excess = max(0.0, distance - self.R_cap)
            if self.timeout_distance_penalty_weight != 0.0:
                timeout_distance_penalties[name] = float(
                    self.timeout_distance_penalty_weight * min(4.0, distance_excess / distance_normalizer)
                )

            threshold = float(self.capture_relative_speed_threshold)
            if (
                self.timeout_speed_penalty_weight != 0.0
                and np.isfinite(threshold)
                and threshold > 1e-6
            ):
                nearest_blue = red_capture_alignment.get(name, {}).get("nearest_blue")
                relative_speed = 0.0
                if nearest_blue is not None:
                    relative_speed = float(capture_relative_speed.get(nearest_blue, {}).get(name, 0.0))
                speed_excess = max(0.0, relative_speed - threshold)
                timeout_speed_penalties[name] = float(
                    self.timeout_speed_penalty_weight * min(4.0, speed_excess / speed_normalizer)
                )

        for name in self.blue_agents:
            done = bool(reward_computation["captured_blues"].get(name, False) or reward_computation["done_global"])
            reward = float(reward_computation["blue_scores"].get(name, 0.0) * self.reward_scale)
            rewards[name] = reward
            dones[name] = done

        for name in self.red_agents:
            done = bool(reward_computation["done_global"])
            team_term = self.red_team_weight * reward_computation["red_team_score"]
            personal_term = self.red_personal_weight * reward_computation["red_scores"].get(name, 0.0)
            reward = float((team_term + personal_term) * self.reward_scale)
            reward += float(guidance_rewards.get(name, 0.0))
            reward += float(milestone_rewards.get(name, {}).get("reward", 0.0))
            reward -= self.step_penalty
            if captured_any:
                reward += self.capture_bonus
            if (
                self.have_fuel_constraint
                and self.fuel_exhausted_penalty != 0.0
                and env_state.get("fuel_remaining_dv", {}).get(name, float("inf")) <= 1e-9
                and not captured_any
            ):
                reward -= self.fuel_exhausted_penalty
            if (
                self.timeout_penalty != 0.0
                and terminal_timeout_failure
            ):
                reward -= self.timeout_penalty
            reward -= timeout_distance_penalties.get(name, 0.0)
            reward -= timeout_speed_penalties.get(name, 0.0)
            rewards[name] = reward
            dones[name] = done

        base_info = {
            "blue_team_score": reward_computation["blue_team_score"],
            "red_team_score": reward_computation["red_team_score"],
            "blue_scores": reward_computation["blue_scores"],
            "red_scores": reward_computation["red_scores"],
            "captured_blues": reward_computation["captured_blues"],
            "capture_visibility": reward_computation["capture_visibility"],
            "capture_relative_speed": reward_computation["capture_relative_speed"],
            "dv_step_max_map": self.dv_step_max_map,
            "fuel_remaining_dv_map": {k: float(v) for k, v in env_state.get("fuel_remaining_dv", {}).items()},
            "fuel_capacity_dv_map": self.fuel_capacity_dv_map,
            "capture_bonus": self.capture_bonus,
            "capture_requires_visibility": self.capture_requires_visibility,
            "capture_relative_speed_threshold": self.capture_relative_speed_threshold,
            "timeout_penalty": self.timeout_penalty,
            "timeout_distance_penalty_weight": self.timeout_distance_penalty_weight,
            "timeout_distance_penalty_normalizer": self.timeout_distance_penalty_normalizer,
            "timeout_distance_penalties": timeout_distance_penalties,
            "timeout_speed_penalty_weight": self.timeout_speed_penalty_weight,
            "timeout_speed_penalty_normalizer": self.timeout_speed_penalty_normalizer,
            "timeout_speed_penalties": timeout_speed_penalties,
            "red_reward_mode": self.red_reward_mode,
            "step_penalty": self.step_penalty,
            "red_guidance_reward_weight": self.red_guidance_reward_weight,
            "guidance_rewards": guidance_rewards,
            "distance_milestone_rewards": deepcopy(self.distance_milestone_rewards),
            "ready_distance_threshold": self.ready_distance_threshold,
            "ready_relative_speed_threshold": self.ready_relative_speed_threshold,
            "ready_milestone_reward": self.ready_milestone_reward,
            "milestone_rewards": milestone_rewards,
            "action_mode": self.action_mode,
            "observation_mode": self.observation_mode,
            "thruster_execution_map": deepcopy(env_state.get("thruster_execution_map", {})),
            "absolute_red_team_score": reward_computation["absolute_red_team_score"],
            "absolute_red_scores": reward_computation["absolute_red_scores"],
            "progress_red_team_score": reward_computation["progress_red_team_score"],
            "progress_red_scores": reward_computation["progress_red_scores"],
            "team_capture_alignment": reward_computation["team_capture_alignment"],
            "red_capture_alignment": reward_computation["red_capture_alignment"],
            "step": env_state["current_step"],
            "agent_observations": deepcopy(obs_all),
        }
        infos = {name: base_info for name in self.agent_names}

        # Keep output structure aligned with existing multi-agent environment.
        self.current_trajectory = env_state["current_trajectory"]
        self.current_fuel_remaining_dv = {k: float(v) for k, v in env_state.get("fuel_remaining_dv", {}).items()}
        self.current_distance_metrics = deepcopy(env_state.get("distance_metrics", {}))
        self.current_milestones = deepcopy(env_state.get("milestones", self._initial_milestone_state()))

        return {
            "observation": obs_all,
            "reward": rewards,
            "done": dones,
            "terminated": dones,
            "truncated": {name: False for name in self.agent_names},
            "info": infos,
            "env_state": env_state,
        }

    def step(self, action: Dict[str, Any]):
        env_state = {
            "current_step": int(self._local_step),
            "current_trajectory": self.current_trajectory,
            "fuel_remaining_dv": {k: float(v) for k, v in self.current_fuel_remaining_dv.items()},
            "distance_metrics": deepcopy(self.current_distance_metrics),
            "milestones": deepcopy(getattr(self, "current_milestones", self._initial_milestone_state())),
        }
        start_result = self._start(action, env_state)
        parse_result = self._parse_action(start_result["action_data"], start_result["env_state"])
        impulse_result = self._apply_impulse(parse_result["action_parsed"], parse_result["env_state"])
        prop_result = self._propagate_orbit(impulse_result["impulse_vectors"], impulse_result["env_state"])
        reward_result = self._compute_reward(prop_result["propagated_states"], prop_result["env_state"])
        update_result = self._update_state(
            prop_result["propagated_states"], reward_result["reward_computation"], reward_result["env_state"]
        )
        final_result = self._finalize_step(update_result["state_update"], reward_result["reward_computation"])
        self._local_step = int(final_result["env_state"]["current_step"])
        return (
            final_result["observation"],
            final_result["reward"],
            final_result["terminated"],
            final_result["truncated"],
            final_result["info"],
        )

    def render(self, mode="human"):
        return None

    def close(self):
        return None

    def get_attr(self, attr_name):
        return getattr(self, attr_name)

    def set_attr(self, attr_name, value):
        setattr(self, attr_name, value)


class MultiAgentOrbitalSatelliteGraphEnv(MultiAgentOrbitalSatelliteEnv):
    """Declarative compute-graph variant intended to run through ProxyEnv."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.propagation_workers = int(kwargs.get("propagation_workers", max(1, min(len(self.agent_names), 8))))
        self.propagation_backend = str(kwargs.get("propagation_backend", "ray_tasks")).lower()
        self.propagation_ray_remote_args = self._normalize_propagation_remote_args(
            backend=self.propagation_backend,
            remote_args=kwargs.get("propagation_ray_remote_args", {}),
        )
        self.use_compute_graph_proxy = True

    @staticmethod
    def _normalize_propagation_remote_args(backend: str, remote_args: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        normalized = dict(remote_args or {})
        backend_name = str(backend or "ray_tasks").lower()

        if backend_name in {"thread", "threads", "local", "sequential", "sync"}:
            normalized["_enabled"] = False
            normalized.pop("_mode", None)
            return normalized

        normalized["_enabled"] = True
        if backend_name in {"ray_actor", "ray_actors", "actor", "actors", "persistent_actor", "persistent_actors"}:
            normalized["_mode"] = "actors"
        else:
            normalized.pop("_mode", None)
        return normalized

    @input_node(outputs=["action_data", "env_state"])
    def _start(self, action, env_state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return super()._start(action, env_state)

    @compute_node(inputs=["action_data", "env_state"], outputs=["action_parsed"])
    def _parse_action(self, action_data: Dict[str, Any], env_state: Dict[str, Any]) -> Dict[str, Any]:
        return super()._parse_action(action_data, env_state)

    @compute_node(inputs=["action_parsed", "env_state"], outputs=["impulse_vectors"])
    def _apply_impulse(self, action_parsed: Dict[str, Dict[str, float]], env_state: Dict[str, Any]) -> Dict[str, Any]:
        return super()._apply_impulse(action_parsed, env_state)

    @compute_node(inputs=["impulse_vectors", "env_state"], outputs=["propagation_tasks"])
    def _prepare_propagation_tasks(self, impulse_vectors: Dict[str, Any], env_state: Dict[str, Any]) -> Dict[str, Any]:
        tasks = {}
        for team_name, states in (("red", impulse_vectors["red_states"]), ("blue", impulse_vectors["blue_states"])):
            for agent_name, state in states.items():
                tasks[agent_name] = {"team": team_name, "state": state}
        return {"propagation_tasks": tasks, "env_state": env_state}

    @map_node(
        collection="propagation_tasks",
        outputs=["propagated_state_map"],
        parallel_degree=1,
        parallel_degree_attr="propagation_workers",
        ray_remote_args_attr="propagation_ray_remote_args",
        merge_mode="dict",
    )
    def _propagate_one(self, propagation_tasks: Dict[str, Any], propagation_tasks_key: str) -> Dict[str, Any]:
        item = propagation_tasks
        agent_name = propagation_tasks_key
        propagated_state = self._propagate_with_orbital_mechanics(item["state"], self.satellites[agent_name], self.dt)
        return {"propagated_state_map": propagated_state}

    @reduce_node(inputs=["propagated_state_map", "propagation_tasks", "env_state"], outputs=["propagated_states"])
    def _merge_propagation_results(
        self,
        propagated_state_map: Dict[str, np.ndarray],
        propagation_tasks: Dict[str, Dict[str, Any]],
        env_state: Dict[str, Any],
    ) -> Dict[str, Any]:
        next_red: Dict[str, np.ndarray] = {}
        next_blue: Dict[str, np.ndarray] = {}
        for agent_name, propagated_state in propagated_state_map.items():
            if propagation_tasks[agent_name]["team"] == "red":
                next_red[agent_name] = propagated_state
            else:
                next_blue[agent_name] = propagated_state

        return {
            "propagated_states": {
                "next_red": next_red,
                "next_blue": next_blue,
                "time": float(env_state["current_trajectory"]["time"] + self.dt),
            },
            "env_state": env_state,
        }

    @compute_node(inputs=["propagated_states", "env_state"], outputs=["reward_computation"])
    def _compute_reward(self, propagated_states: Dict[str, Any], env_state: Dict[str, Any]) -> Dict[str, Any]:
        return super()._compute_reward(propagated_states, env_state)

    @compute_node(inputs=["propagated_states", "reward_computation", "env_state"], outputs=["state_update"])
    def _update_state(
        self,
        propagated_states: Dict[str, Any],
        reward_computation: Dict[str, Any],
        env_state: Dict[str, Any],
    ) -> Dict[str, Any]:
        return super()._update_state(propagated_states, reward_computation, env_state)

    @output_node(
        inputs=["state_update", "reward_computation"],
        outputs=["observation", "reward", "terminated", "truncated", "info", "env_state"],
    )
    def _finalize_step(self, state_update: Dict[str, Any], reward_computation: Dict[str, Any]) -> Dict[str, Any]:
        return super()._finalize_step(state_update, reward_computation)
