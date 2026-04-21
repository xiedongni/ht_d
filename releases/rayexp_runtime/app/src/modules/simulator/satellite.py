from __future__ import annotations

import json
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from src.modules.simulator.satellite_components import (
    ThrusterSystemModel,
    create_attitude_thruster_model,
    create_main_thruster_model,
    create_sensor_model,
)


class Satellite:
    def __init__(self, config: Any):
        """Satellite entity used by the simulator environment.

        `config` may be a dict or a JSON string.
        """
        if isinstance(config, str):
            config = json.loads(config)
        if not isinstance(config, dict):
            raise TypeError("config must be a dict or JSON string")

        normalized_config = self._normalize_config(dict(config))
        self.config: Dict[str, Any] = normalized_config

        self.com_body: Sequence[float] = normalized_config.get("com_body", [0.0, 0.0, 0.0])
        if len(self.com_body) != 3:
            raise ValueError("com_body must contain exactly 3 numbers")

        self.dry_mass_kg: float = float(normalized_config.get("dry_mass_kg", 0.0))
        self.A_over_m: float = float(normalized_config.get("A_over_m", 0.0))
        self.C_R: float = float(normalized_config.get("C_R", 0.0))
        self.C_D: float = float(normalized_config.get("C_D", 0.0))

        self.frontal_area_m2: float = float(normalized_config.get("frontal_area_m2", 0.0))
        self.sunlit_area_m2: float = float(normalized_config.get("sunlit_area_m2", 0.0))

        self.actuator_catalog: Dict[str, Dict[str, Any]] = dict(normalized_config.get("actuator_catalog", {}))
        self.sensor_catalog: Dict[str, Dict[str, Any]] = dict(normalized_config.get("sensor_catalog", {}))

        self.actuators: List[Dict[str, Any]] = []
        self.sensors: List[Dict[str, Any]] = []

        self.main_engines: List[Dict[str, Any]] = list(normalized_config.get("main_engines", []))
        self.attitude_engines: List[Dict[str, Any]] = list(normalized_config.get("attitude_engines", []))

        for actuator in normalized_config.get("actuators", []):
            self.add_actuator(actuator)
        for sensor in normalized_config.get("sensors", []):
            self.add_sensor(sensor)

        self.main_thruster_models = [create_main_thruster_model(engine) for engine in self.main_engines]
        self.attitude_thruster_models = [create_attitude_thruster_model(engine) for engine in self.attitude_engines]
        self.sensor_models = [create_sensor_model(sensor) for sensor in self.sensors]
        self.thruster_system = ThrusterSystemModel(
            spacecraft_name=str(normalized_config.get("name", "satellite")),
            center_of_mass=self.com_body,
            main_thrusters=self.main_thruster_models,
            attitude_thrusters=self.attitude_thruster_models,
        )

    @staticmethod
    def _ensure_component_list(value: Any) -> List[Any]:
        if value is None:
            return []
        if isinstance(value, list):
            return list(value)
        if isinstance(value, tuple):
            return list(value)
        return [value]

    @classmethod
    def _main_engine_actuator_type(cls, thruster_type: Any) -> str:
        thruster_kind = str(thruster_type or "").strip().upper()
        if thruster_kind == "CHEMICAL":
            return "chemical_thruster"
        if thruster_kind == "ELECTRIC":
            return "electric_thruster"
        return "main_thruster"

    @classmethod
    def _engine_to_actuator(cls, engine: Any, *, index: int, source: str) -> Dict[str, Any]:
        if not isinstance(engine, dict):
            engine = {"id": str(engine)}

        actuator = dict(engine)
        name = str(actuator.get("name") or actuator.get("id") or f"{source}_engine_{index}")
        if source == "main":
            actuator_type = cls._main_engine_actuator_type(actuator.get("thruster_type"))
            max_thrust = actuator.get("max_thrust", actuator.get("max_thrust_n", 0.0))
            contributes_translational_thrust = True
        else:
            actuator_type = "attitude_thruster"
            max_thrust = actuator.get("rated_thrust", actuator.get("max_thrust_n", 0.0))
            contributes_translational_thrust = False

        actuator.setdefault("id", name)
        actuator["type"] = actuator_type
        actuator["max_thrust_n"] = float(max_thrust or 0.0)
        actuator["contributes_translational_thrust"] = contributes_translational_thrust
        if "isp" not in actuator and "ips" in actuator:
            actuator["isp"] = actuator["ips"]
        actuator.setdefault("source_engine_group", source)
        return actuator

    @classmethod
    def _normalize_config(cls, config: Dict[str, Any]) -> Dict[str, Any]:
        normalized = dict(config)

        spacecraft = normalized.get("spacecraft")
        if isinstance(spacecraft, dict):
            if "dry_mass_kg" not in normalized and "dry_mass" in spacecraft:
                normalized["dry_mass_kg"] = spacecraft["dry_mass"]
            if "com_body" not in normalized and "center_of_mass" in spacecraft:
                normalized["com_body"] = spacecraft["center_of_mass"]
            if "name" not in normalized and "name" in spacecraft:
                normalized["name"] = spacecraft["name"]

        actuators = cls._ensure_component_list(normalized.get("actuators"))
        main_engines = cls._ensure_component_list(normalized.get("main_engines"))
        attitude_engines = cls._ensure_component_list(normalized.get("attitude_engines"))
        sensors = cls._ensure_component_list(normalized.get("sensors"))

        for index, engine in enumerate(main_engines):
            actuators.append(cls._engine_to_actuator(engine, index=index, source="main"))
        for index, engine in enumerate(attitude_engines):
            actuators.append(cls._engine_to_actuator(engine, index=index, source="attitude"))

        normalized["actuators"] = actuators
        normalized["sensors"] = sensors
        normalized["main_engines"] = main_engines
        normalized["attitude_engines"] = attitude_engines
        return normalized

    def _normalize_component(
        self,
        component: Any,
        catalog: Dict[str, Dict[str, Any]],
        default_type: str,
    ) -> Dict[str, Any]:
        if isinstance(component, str):
            merged = {"id": component, "type": component}
            if component in catalog:
                merged.update(catalog[component])
                merged.setdefault("id", component)
            return merged

        if isinstance(component, dict):
            merged = dict(component)
            component_id = merged.get("id")
            if component_id and component_id in catalog:
                base = dict(catalog[component_id])
                base.update(merged)
                merged = base
            merged.setdefault("id", component_id or merged.get("type", default_type))
            merged.setdefault("type", default_type)
            return merged

        raise TypeError("component must be a string id or dict")

    def add_actuator(self, actuator: Any) -> None:
        """Append an actuator definition into this satellite."""
        normalized = self._normalize_component(actuator, self.actuator_catalog, default_type="generic_actuator")
        self.actuators.append(normalized)

    def add_sensor(self, sensor: Any) -> None:
        """Append a sensor definition into this satellite."""
        normalized = self._normalize_component(sensor, self.sensor_catalog, default_type="generic_sensor")
        self.sensors.append(normalized)

    def has_sensor(self, sensor_names: Iterable[str]) -> bool:
        names = set(sensor_names)
        for sensor in self.sensors:
            sid = str(sensor.get("id", ""))
            stype = str(sensor.get("type", ""))
            if sid in names or stype in names:
                return True
        return False

    def has_actuator(self, actuator_names: Iterable[str]) -> bool:
        names = set(actuator_names)
        for actuator in self.actuators:
            aid = str(actuator.get("id", ""))
            atype = str(actuator.get("type", ""))
            if aid in names or atype in names:
                return True
        return False

    def get_total_max_thrust_n(self) -> float:
        if self.main_thruster_models:
            return float(sum(model.max_thrust_n for model in self.main_thruster_models))
        thrust_types = {
            "thruster",
            "main_thruster",
            "chemical_thruster",
            "electric_thruster",
        }
        total = 0.0
        for actuator in self.actuators:
            contributes = actuator.get("contributes_translational_thrust")
            if contributes is None:
                contributes = (
                    str(actuator.get("type", "")) in thrust_types or str(actuator.get("id", "")) in thrust_types
                )
            if contributes:
                total += float(actuator.get("max_thrust_n", 0.0))
        return total

    def get_max_delta_v_per_step(self, dt_s: float, fallback: Optional[float] = None) -> float:
        """Compute max translational delta-v from actuator capability and mass."""
        if dt_s <= 0 or self.dry_mass_kg <= 0:
            return float(fallback or 0.0)
        thrust_n = self.get_total_max_thrust_n()
        if thrust_n <= 0:
            return float(fallback or 0.0)
        return float((thrust_n / self.dry_mass_kg) * dt_s)

    def get_total_delta_v_budget_m_s(self, fallback: Optional[float] = None) -> float:
        """Estimate total available translational delta-v budget.

        If `fuel_budget_dv` is explicitly configured, it takes precedence.
        Otherwise, estimate using a single-stage rocket equation over the
        translational engines' current propellant mass and representative Isp.
        """
        explicit_budget = self.config.get("fuel_budget_dv")
        if explicit_budget is not None:
            try:
                return max(0.0, float(explicit_budget))
            except Exception:
                return float(fallback or 0.0)

        if self.dry_mass_kg <= 0:
            return float(fallback or 0.0)

        if self.main_thruster_models:
            propellant_mass = float(sum(max(0.0, model.current_fuel_kg) for model in self.main_thruster_models))
            weighted_isp = 0.0
            total_weight = 0.0
            for model in self.main_thruster_models:
                if model.isp_s <= 0.0:
                    continue
                weight = model.max_thrust_n if model.max_thrust_n > 0.0 else model.current_fuel_kg
                total_weight += weight
                weighted_isp += model.isp_s * weight
            if propellant_mass > 0.0 and total_weight > 0.0:
                effective_isp = weighted_isp / total_weight
                if effective_isp > 0.0:
                    initial_mass = self.dry_mass_kg + propellant_mass
                    final_mass = self.dry_mass_kg
                    if initial_mass > final_mass:
                        return float(effective_isp * 9.80665 * math.log(initial_mass / final_mass))

        propellant_mass = 0.0
        weighted_isp = 0.0
        total_weight = 0.0
        for engine in self.main_engines:
            try:
                current_fuel = max(0.0, float(engine.get("current_fuel", 0.0) or 0.0))
            except Exception:
                current_fuel = 0.0

            try:
                isp = float(engine.get("isp", engine.get("ips", 0.0)) or 0.0)
            except Exception:
                isp = 0.0

            try:
                weight = max(0.0, float(engine.get("max_thrust", engine.get("max_thrust_n", 0.0)) or 0.0))
            except Exception:
                weight = 0.0

            propellant_mass += current_fuel
            if isp > 0.0:
                total_weight += weight if weight > 0.0 else current_fuel
                weighted_isp += isp * (weight if weight > 0.0 else current_fuel)

        if propellant_mass <= 0.0 or total_weight <= 0.0:
            return float(fallback or 0.0)

        effective_isp = weighted_isp / total_weight
        if effective_isp <= 0.0:
            return float(fallback or 0.0)

        initial_mass = self.dry_mass_kg + propellant_mass
        final_mass = self.dry_mass_kg
        if initial_mass <= final_mass:
            return float(fallback or 0.0)

        return float(effective_isp * 9.80665 * math.log(initial_mass / final_mass))

    def can_use_sun_sensor(self) -> bool:
        if self.sunlit_area_m2 <= 0.0:
            return False
        return self.has_sensor({"sun_sensor", "sun", "coarse_sun_sensor"})

    def get_total_current_mass_kg(self) -> float:
        propellant_mass = float(sum(max(0.0, model.current_fuel_kg) for model in self.main_thruster_models))
        propellant_mass += float(sum(max(0.0, model.current_fuel_kg) for model in self.attitude_thruster_models))
        return float(self.dry_mass_kg + propellant_mass)

    def get_sensor_model(self, sensor: int | str):
        if isinstance(sensor, int):
            return self.sensor_models[sensor]
        for model in self.sensor_models:
            if getattr(model, "sensor_id", None) == sensor or getattr(model, "sensor_type", None) == sensor:
                return model
        raise KeyError(f"sensor not found: {sensor}")

    def observe_targets(
        self,
        sensor: int | str,
        *,
        own_position: Sequence[float],
        own_quaternion: Sequence[float],
        target_positions: Any,
        sun_direction_inertial: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        model = self.get_sensor_model(sensor)
        if not hasattr(model, "observe"):
            raise TypeError(f"sensor '{sensor}' does not support observe()")
        return model.observe(
            own_position=own_position,
            own_quaternion=own_quaternion,
            target_positions=target_positions,
            sun_direction_inertial=sun_direction_inertial,
        )

    def _sync_runtime_components_to_config(self) -> None:
        for engine_cfg, model in zip(self.main_engines, self.main_thruster_models):
            engine_cfg["current_fuel"] = float(model.current_fuel_kg)
            engine_cfg["current_thrust"] = float(model.current_thrust_n)
            engine_cfg["current_gimbal_angle"] = list(model.current_gimbal_angle_deg)
        for engine_cfg, model in zip(self.attitude_engines, self.attitude_thruster_models):
            engine_cfg["current_fuel"] = float(model.current_fuel_kg)
        self.config["main_engines"] = self.main_engines
        self.config["attitude_engines"] = self.attitude_engines

    def execute_thruster_commands(
        self,
        *,
        main_commands: Optional[List[Dict[str, Any]]] = None,
        attitude_commands: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        result = self.thruster_system.execute_commands(
            main_commands=main_commands,
            attitude_commands=attitude_commands,
            mass_kg=self.get_total_current_mass_kg(),
        )
        self._sync_runtime_components_to_config()
        return result

    def apply_desired_delta_v(self, desired_dv_m_s: Sequence[float], duration_s: float) -> Dict[str, Any]:
        duration = max(0.0, float(duration_s))
        desired_dv = np.asarray(desired_dv_m_s, dtype=np.float64).reshape(-1)
        if desired_dv.size != 3:
            raise ValueError("desired_dv_m_s must contain exactly 3 numbers")

        if duration <= 0.0 or not self.main_thruster_models:
            zero = np.zeros(3, dtype=np.float64)
            return {
                "requested_delta_v_m_s": desired_dv.tolist(),
                "actual_delta_v_m_s": zero.tolist(),
                "requested_force_n": zero.tolist(),
                "total_force_n": zero.tolist(),
                "total_acceleration_m_s2": zero.tolist(),
                "total_torque_n_m": zero.tolist(),
                "details": [],
                "warnings": ["no_main_thrusters"] if not self.main_thruster_models else [],
            }

        current_mass = max(1e-9, self.get_total_current_mass_kg())
        required_acceleration = desired_dv / duration
        required_force = required_acceleration * current_mass
        required_force_mag = float(np.linalg.norm(required_force))
        if required_force_mag <= 1e-12:
            zero = np.zeros(3, dtype=np.float64)
            return {
                "requested_delta_v_m_s": desired_dv.tolist(),
                "actual_delta_v_m_s": zero.tolist(),
                "requested_force_n": zero.tolist(),
                "total_force_n": zero.tolist(),
                "total_acceleration_m_s2": zero.tolist(),
                "total_torque_n_m": zero.tolist(),
                "details": [],
                "warnings": [],
            }

        direction = required_force / required_force_mag
        total_max_thrust = float(sum(max(0.0, model.max_thrust_n) for model in self.main_thruster_models))
        if total_max_thrust <= 1e-12:
            zero = np.zeros(3, dtype=np.float64)
            return {
                "requested_delta_v_m_s": desired_dv.tolist(),
                "actual_delta_v_m_s": zero.tolist(),
                "requested_force_n": required_force.tolist(),
                "total_force_n": zero.tolist(),
                "total_acceleration_m_s2": zero.tolist(),
                "total_torque_n_m": zero.tolist(),
                "details": [],
                "warnings": ["zero_total_main_thrust"],
            }

        commanded_total_thrust = min(required_force_mag, total_max_thrust)
        main_commands: List[Dict[str, Any]] = []
        for engine_id, model in enumerate(self.main_thruster_models):
            if model.max_thrust_n <= 0.0:
                continue
            thrust_share = commanded_total_thrust * (model.max_thrust_n / total_max_thrust)
            main_commands.append(
                {
                    "engine_id": engine_id,
                    "duration": duration,
                    "thrust": thrust_share,
                    "thrust_direction": direction.tolist(),
                    "is_active": True,
                }
            )

        result = self.execute_thruster_commands(main_commands=main_commands, attitude_commands=None)
        actual_acceleration = np.asarray(result.get("total_acceleration_m_s2", [0.0, 0.0, 0.0]), dtype=np.float64)
        actual_dv = actual_acceleration * duration
        result["requested_delta_v_m_s"] = desired_dv.tolist()
        result["actual_delta_v_m_s"] = actual_dv.tolist()
        result["requested_force_n"] = required_force.tolist()
        result["commanded_total_thrust_n"] = commanded_total_thrust
        return result

    def _get_numeric_config_value(
        self,
        key: str,
        defaults: Optional[Dict[str, Any]] = None,
        fallback: float = 0.0,
    ) -> float:
        if key in self.config:
            return float(self.config[key])
        if defaults and key in defaults:
            return float(defaults[key])
        return float(fallback)

    def _get_string_config_value(
        self,
        key: str,
        defaults: Optional[Dict[str, Any]] = None,
        fallback: str = "",
    ) -> str:
        if key in self.config:
            return str(self.config[key])
        if defaults and key in defaults:
            return str(defaults[key])
        return str(fallback)

    def get_drag_config(self, enabled: bool, defaults: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        c_d = self._get_numeric_config_value("C_D", defaults=defaults, fallback=0.0)
        a_over_m = self._get_numeric_config_value("A_over_m", defaults=defaults, fallback=0.0)
        return {
            "enabled": bool(enabled and a_over_m > 0.0 and c_d > 0.0 and self.frontal_area_m2 > 0.0),
            "C_D": c_d,
            "A_over_m": a_over_m,
            "rho0": self._get_numeric_config_value("rho0", defaults=defaults, fallback=1.225),
        }

    def get_radiation_config(self, enabled: bool, defaults: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        c_r = self._get_numeric_config_value("C_R", defaults=defaults, fallback=0.0)
        a_over_m = self._get_numeric_config_value("A_over_m", defaults=defaults, fallback=0.0)
        return {
            "enabled": bool(enabled and a_over_m > 0.0 and c_r > 0.0 and self.sunlit_area_m2 > 0.0),
            "C_R": c_r,
            "A_over_m": a_over_m,
            "Wdivc_s": self._get_numeric_config_value("Wdivc_s", defaults=defaults, fallback=4.56e-6),
            "star_position_function": self._get_string_config_value(
                "star_position_function",
                defaults=defaults,
                fallback="sun_position",
            ),
        }

    def compute_attitude_from_quaternion(self, attitude_config: Dict[str, Any]):
        """Proxy to simulator attitude propagation using quaternion init."""
        from src.modules.simulator.attitude import compute_attitude_from_q

        return compute_attitude_from_q(attitude_config)

    def compute_attitude_from_dcm(self, attitude_config: Dict[str, Any]):
        """Proxy to simulator attitude propagation using DCM init."""
        from src.modules.simulator.attitude import compute_attitude_from_dcm

        return compute_attitude_from_dcm(attitude_config)

def test_satellite_init():
    # 1) 直接传 dict
    config = {
        "com_body": [0.1, -0.2, 0.3],
        "dry_mass_kg": 12.5,
        "A_over_m": 0.02,
        "C_R": 1.3,
        "C_D": 2.2,
        "frontal_area_m2": 0.5,
        "sunlit_area_m2": 0.8,
        "actuators": [
            {"id": "rw1", "type": "reaction_wheel", "max_torque_nm": 0.02},
            {"id": "thruster", "type": "thruster", "max_thrust_n": 0.08},
        ],
        "sensors": ["gyro", "sun_sensor"],
    }

    sat = Satellite(config)

    assert list(sat.com_body) == [0.1, -0.2, 0.3]
    assert sat.dry_mass_kg == 12.5
    assert sat.A_over_m == 0.02
    assert sat.C_R == 1.3
    assert sat.C_D == 2.2
    assert sat.frontal_area_m2 == 0.5
    assert sat.sunlit_area_m2 == 0.8
    assert len(sat.actuators) == 2
    assert len(sat.sensors) == 2
    assert sat.can_use_sun_sensor() is True
    assert sat.get_total_max_thrust_n() == 0.08
    assert sat.get_max_delta_v_per_step(10.0) > 0.0

    # 2) 传 JSON 字符串
    sat2 = Satellite(json.dumps(config, ensure_ascii=False))
    assert list(sat2.com_body) == [0.1, -0.2, 0.3]
    assert len(sat2.actuators) == 2
    assert len(sat2.sensors) == 2

    # 3) 缺省字段走默认值
    sat3 = Satellite({"com_body": [0.0, 0.0, 0.0]})
    assert list(sat3.com_body) == [0.0, 0.0, 0.0]
    assert sat3.dry_mass_kg == 0.0
    assert sat3.actuators == []
    assert sat3.sensors == []

    print("test_satellite_init passed.")


if __name__ == "__main__":
    test_satellite_init()
