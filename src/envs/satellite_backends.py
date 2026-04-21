from __future__ import annotations

import importlib
from typing import Any, Dict, Mapping, Optional

import numpy as np

from src.envs.interfaces import OrbitalSimulationBackend, SatelliteHandle
from src.modules.simulator.orbitalMechanics import OrbitalMechanics
from src.modules.simulator.satellite import Satellite


class SatelliteModelAdapter:
    """Adapter that exposes the existing simulator Satellite through the env interface."""

    def __init__(self, satellite: Satellite):
        self._satellite = satellite

    @property
    def dry_mass_kg(self) -> float:
        return self._satellite.dry_mass_kg

    @property
    def actuators(self):
        return self._satellite.actuators

    def get_total_max_thrust_n(self) -> float:
        return self._satellite.get_total_max_thrust_n()

    def get_max_delta_v_per_step(self, dt_s: float, fallback: Optional[float] = None) -> float:
        return self._satellite.get_max_delta_v_per_step(dt_s, fallback=fallback)

    def get_total_delta_v_budget_m_s(self, fallback: Optional[float] = None) -> float:
        return self._satellite.get_total_delta_v_budget_m_s(fallback=fallback)

    def can_use_sun_sensor(self) -> bool:
        return self._satellite.can_use_sun_sensor()

    def get_total_current_mass_kg(self) -> float:
        return self._satellite.get_total_current_mass_kg()

    def observe_targets(
        self,
        sensor: int | str,
        *,
        own_position,
        own_quaternion,
        target_positions,
        sun_direction_inertial=None,
    ):
        return self._satellite.observe_targets(
            sensor,
            own_position=own_position,
            own_quaternion=own_quaternion,
            target_positions=target_positions,
            sun_direction_inertial=sun_direction_inertial,
        )

    def execute_thruster_commands(self, *, main_commands=None, attitude_commands=None):
        return self._satellite.execute_thruster_commands(
            main_commands=main_commands,
            attitude_commands=attitude_commands,
        )

    def apply_desired_delta_v(self, desired_dv_m_s, duration_s: float):
        return self._satellite.apply_desired_delta_v(desired_dv_m_s, duration_s)

    def get_drag_config(self, enabled: bool, defaults: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self._satellite.get_drag_config(enabled=enabled, defaults=defaults)

    def get_radiation_config(self, enabled: bool, defaults: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self._satellite.get_radiation_config(enabled=enabled, defaults=defaults)


class OrbitalMechanicsSimulationBackend:
    """Default simulation backend backed by the existing OrbitalMechanics + Satellite modules."""

    def build_satellite(self, satellite_config: Mapping[str, Any]) -> SatelliteHandle:
        return SatelliteModelAdapter(Satellite(dict(satellite_config)))

    def propagate_relative_state(
        self,
        relative_state: np.ndarray,
        satellite: SatelliteHandle,
        dt: float,
        *,
        orbital_config: Mapping[str, Any],
        reference_orbit_radius: float,
        reference_velocity: float,
    ) -> np.ndarray:
        reference_position, reference_velocity_vector = self._resolve_reference_state(
            orbital_config=orbital_config,
            reference_orbit_radius=reference_orbit_radius,
            reference_velocity=reference_velocity,
        )
        abs_position, abs_velocity = self._relative_to_absolute(
            relative_state=relative_state,
            reference_position=reference_position,
            reference_velocity_vector=reference_velocity_vector,
        )
        config = self._build_runtime_orbital_config(orbital_config, abs_position=abs_position, abs_velocity=abs_velocity)
        config.update(
            {
                "propagate_type": "one",
                "propagation_time": float(dt),
                "time_unit": "s",
                "drag": satellite.get_drag_config(
                    enabled=bool(config.get("drag", {}).get("enabled", False)),
                    defaults=config.get("drag", {}),
                ),
                "radiation": satellite.get_radiation_config(
                    enabled=bool(config.get("radiation", {}).get("enabled", False)),
                    defaults=config.get("radiation", {}),
                ),
            }
        )
        config.setdefault("thrust", {"enabled": False, "ax": 0.0, "ay": 0.0, "az": 0.0})
        config.setdefault("third_body", [])
        config.setdefault("J2", {"enabled": False})
        config.setdefault("J3", {"enabled": False})

        orbital = OrbitalMechanics(config)
        result = orbital.propagate_with_perturbations()
        arr = np.asarray(result, dtype=np.float64).flatten()
        if arr.size < 6:
            raise ValueError(f"OrbitalMechanics result size {arr.size} < 6")
        abs_position_new = np.array(arr[:3], dtype=np.float64)
        abs_velocity_new = np.array(arr[3:6], dtype=np.float64)
        return self._absolute_to_relative(
            absolute_position=abs_position_new,
            absolute_velocity=abs_velocity_new,
            reference_position=reference_position,
            reference_velocity_vector=reference_velocity_vector,
        )

    @staticmethod
    def _resolve_reference_state(
        *,
        orbital_config: Mapping[str, Any],
        reference_orbit_radius: float,
        reference_velocity: float,
    ):
        ref_position = orbital_config.get("_reference_position_km")
        ref_velocity = orbital_config.get("_reference_velocity_vector_km_s")
        if ref_position is not None and ref_velocity is not None:
            return (
                np.asarray(ref_position, dtype=np.float64),
                np.asarray(ref_velocity, dtype=np.float64),
            )

        return (
            np.array([reference_orbit_radius, 0.0, 0.0], dtype=np.float64),
            np.array([0.0, reference_velocity, 0.0], dtype=np.float64),
        )

    @staticmethod
    def _build_runtime_orbital_config(
        orbital_config: Mapping[str, Any],
        *,
        abs_position: np.ndarray,
        abs_velocity: np.ndarray,
    ) -> Dict[str, Any]:
        config = {
            key: value
            for key, value in dict(orbital_config).items()
            if not str(key).startswith("_")
        }
        config.update(
            {
                "orbit_type": "rv",
                "r": abs_position.tolist(),
                "v": abs_velocity.tolist(),
            }
        )
        return config

    @staticmethod
    def _relative_to_absolute(
        relative_state: np.ndarray,
        *,
        reference_position: np.ndarray,
        reference_velocity_vector: np.ndarray,
    ):
        relative_position_km = relative_state[:3] * 1e-3
        relative_velocity_kms = relative_state[3:] * 1e-3
        absolute_position = reference_position + relative_position_km
        absolute_velocity = reference_velocity_vector + relative_velocity_kms
        return absolute_position, absolute_velocity

    @staticmethod
    def _absolute_to_relative(
        absolute_position: np.ndarray,
        absolute_velocity: np.ndarray,
        *,
        reference_position: np.ndarray,
        reference_velocity_vector: np.ndarray,
    ) -> np.ndarray:
        relative_position_km = absolute_position - reference_position
        relative_velocity_kms = absolute_velocity - reference_velocity_vector
        return np.concatenate([relative_position_km * 1e3, relative_velocity_kms * 1e3]).astype(np.float64)


def load_simulation_backend(config_or_backend: Any = None) -> OrbitalSimulationBackend:
    if config_or_backend is None:
        return OrbitalMechanicsSimulationBackend()

    if hasattr(config_or_backend, "build_satellite") and hasattr(config_or_backend, "propagate_relative_state"):
        return config_or_backend

    if not isinstance(config_or_backend, Mapping):
        raise TypeError("simulation_backend must be None, a config mapping, or an OrbitalSimulationBackend instance")

    config = dict(config_or_backend)
    module_name = config.pop("module", "src.envs.satellite_backends")
    target_name = config.pop("class", None) or config.pop("name", None) or "OrbitalMechanicsSimulationBackend"
    module = importlib.import_module(module_name)
    target = getattr(module, target_name)
    return target(**config)
