from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Protocol, Sequence

import numpy as np


class SatelliteHandle(Protocol):
    dry_mass_kg: float
    actuators: Sequence[Dict[str, Any]]

    def get_total_max_thrust_n(self) -> float:
        ...

    def get_max_delta_v_per_step(self, dt_s: float, fallback: Optional[float] = None) -> float:
        ...

    def get_total_delta_v_budget_m_s(self, fallback: Optional[float] = None) -> float:
        ...

    def can_use_sun_sensor(self) -> bool:
        ...

    def get_drag_config(self, enabled: bool, defaults: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        ...

    def get_radiation_config(self, enabled: bool, defaults: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        ...


class ComponentAwareSatelliteHandle(SatelliteHandle, Protocol):
    def get_total_current_mass_kg(self) -> float:
        ...

    def observe_targets(
        self,
        sensor: int | str,
        *,
        own_position: Sequence[float],
        own_quaternion: Sequence[float],
        target_positions: Any,
        sun_direction_inertial: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        ...

    def execute_thruster_commands(
        self,
        *,
        main_commands: Optional[Sequence[Dict[str, Any]]] = None,
        attitude_commands: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        ...

    def apply_desired_delta_v(self, desired_dv_m_s: Sequence[float], duration_s: float) -> Dict[str, Any]:
        ...


class OrbitalSimulationBackend(Protocol):
    def build_satellite(self, satellite_config: Mapping[str, Any]) -> SatelliteHandle:
        ...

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
        ...
