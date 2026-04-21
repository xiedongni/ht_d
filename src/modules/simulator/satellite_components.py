from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np


def normalize_vector(vector: Sequence[float]) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float64).reshape(-1)
    if arr.size != 3:
        raise ValueError("vector must contain exactly 3 numbers")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return np.zeros(3, dtype=np.float64)
    return arr / norm


def apply_gimbal_rotation(direction: Sequence[float], pitch_deg: float, yaw_deg: float) -> np.ndarray:
    base = normalize_vector(direction)
    pitch = math.radians(float(pitch_deg))
    yaw = math.radians(float(yaw_deg))

    pitch_matrix = np.array(
        [
            [math.cos(pitch), 0.0, math.sin(pitch)],
            [0.0, 1.0, 0.0],
            [-math.sin(pitch), 0.0, math.cos(pitch)],
        ],
        dtype=np.float64,
    )
    yaw_matrix = np.array(
        [
            [math.cos(yaw), -math.sin(yaw), 0.0],
            [math.sin(yaw), math.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    rotated = yaw_matrix @ (pitch_matrix @ base)
    return normalize_vector(rotated)


def quat_to_matrix(quaternion: Sequence[float]) -> np.ndarray:
    q = np.asarray(quaternion, dtype=np.float64).reshape(-1)
    if q.size != 4:
        raise ValueError("quaternion must contain exactly 4 numbers")
    norm = float(np.linalg.norm(q))
    if norm <= 1e-12:
        raise ValueError("quaternion cannot be zero")
    w, x, y, z = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


@dataclass
class SensorModel:
    sensor_id: str
    sensor_type: str
    config: Dict[str, Any]

    def status(self) -> Dict[str, Any]:
        payload = dict(self.config)
        payload.setdefault("id", self.sensor_id)
        payload.setdefault("type", self.sensor_type)
        return payload


class TrackingSensorModel(SensorModel):
    def __init__(self, config: Mapping[str, Any]):
        cfg = dict(config)
        sensor_id = str(cfg.get("id") or cfg.get("name") or cfg.get("type") or "tracking_sensor")
        sensor_type = str(cfg.get("type") or "tracking_sensor")
        super().__init__(sensor_id=sensor_id, sensor_type=sensor_type, config=cfg)

        self.fov_deg = float(cfg.get("fov_deg", 5.0))
        self.fov_rad = math.radians(self.fov_deg)
        self.enable_sun = bool(cfg.get("enable_sun", False))
        self.sun_avoid_rad = (
            math.radians(float(cfg["sun_avoid_deg"])) if cfg.get("sun_avoid_deg") is not None else None
        )
        self.sun_radius_rad = (
            math.radians(float(cfg["sun_radius_deg"])) if cfg.get("sun_radius_deg") is not None else None
        )
        self.enable_noise = bool(cfg.get("enable_noise", False))
        self.angle_noise_std_rad = math.radians(float(cfg.get("angle_noise_std_deg", 0.1)))
        self.range_noise_fixed = float(cfg.get("range_noise_fixed", 1.0))
        self.range_noise_relative = float(cfg.get("range_noise_relative", 0.0))
        seed = cfg.get("noise_seed")
        self.rng = np.random.RandomState(seed) if self.enable_noise else None
        self.cam_axis_body = normalize_vector(cfg.get("cam_axis_body", [0.0, 0.0, 1.0]))
        self.cam_position_body = np.asarray(cfg.get("cam_position_body", [0.0, 0.0, 0.0]), dtype=np.float64)
        if self.cam_position_body.size != 3:
            raise ValueError("cam_position_body must contain exactly 3 numbers")

    def _rotate_inertial_to_body(self, vector_inertial: Sequence[float], quaternion: Sequence[float]) -> np.ndarray:
        return quat_to_matrix(quaternion) @ np.asarray(vector_inertial, dtype=np.float64)

    def _rotate_body_to_inertial(self, vector_body: Sequence[float], quaternion: Sequence[float]) -> np.ndarray:
        return quat_to_matrix(quaternion).T @ np.asarray(vector_body, dtype=np.float64)

    def observe(
        self,
        own_position: Sequence[float],
        own_quaternion: Sequence[float],
        target_positions: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
        sun_direction_inertial: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        own_position_arr = np.asarray(own_position, dtype=np.float64).reshape(-1)
        if own_position_arr.size != 3:
            raise ValueError("own_position must contain exactly 3 numbers")

        if isinstance(target_positions, Mapping):
            items = [(str(key), np.asarray(value, dtype=np.float64).reshape(-1)) for key, value in target_positions.items()]
        else:
            items = [
                (f"target_{index}", np.asarray(value, dtype=np.float64).reshape(-1))
                for index, value in enumerate(target_positions)
            ]

        cam_pos_inertial = own_position_arr + self._rotate_body_to_inertial(self.cam_position_body, own_quaternion)
        sun_dir_body = None
        if self.enable_sun:
            if sun_direction_inertial is None:
                raise ValueError("sun_direction_inertial is required when enable_sun=true")
            sun_dir_body = normalize_vector(self._rotate_inertial_to_body(sun_direction_inertial, own_quaternion))

        targets: Dict[str, Dict[str, Any]] = {}
        visible_targets: List[Tuple[str, float, Dict[str, Any]]] = []

        for name, target_position in items:
            if target_position.size != 3:
                raise ValueError("each target position must contain exactly 3 numbers")

            rel_inertial = target_position - cam_pos_inertial
            range_true = float(np.linalg.norm(rel_inertial))
            if range_true <= 1e-12:
                payload = {
                    "in_fov": False,
                    "valid": False,
                    "range_m": 0.0,
                    "azimuth_rad": 0.0,
                    "elevation_rad": 0.0,
                    "azimuth_deg": 0.0,
                    "elevation_deg": 0.0,
                    "sun_interfere": False,
                    "sun_cover": False,
                }
                targets[name] = payload
                continue

            rel_body = self._rotate_inertial_to_body(rel_inertial, own_quaternion)
            target_dir_body = rel_body / range_true
            cos_theta = float(np.clip(np.dot(target_dir_body, self.cam_axis_body), -1.0, 1.0))
            theta = math.acos(cos_theta)
            in_fov = bool(theta <= self.fov_rad)

            x, y, z = target_dir_body
            az_true = math.atan2(y, x)
            el_true = math.atan2(z, math.sqrt(x * x + y * y))

            sun_interfere = False
            sun_cover = False
            if self.enable_sun and sun_dir_body is not None:
                if self.sun_avoid_rad is not None:
                    cos_sun = float(np.clip(np.dot(sun_dir_body, self.cam_axis_body), -1.0, 1.0))
                    sun_interfere = bool(math.acos(cos_sun) <= self.sun_avoid_rad)
                if self.sun_radius_rad is not None:
                    cos_beta = float(np.clip(np.dot(target_dir_body, sun_dir_body), -1.0, 1.0))
                    sun_cover = bool(math.acos(cos_beta) <= self.sun_radius_rad)

            valid = bool(in_fov and not sun_interfere and not sun_cover)

            az_out = az_true
            el_out = el_true
            range_out = range_true
            if self.enable_noise and self.rng is not None:
                az_out += float(self.rng.normal(0.0, self.angle_noise_std_rad))
                el_out += float(self.rng.normal(0.0, self.angle_noise_std_rad))
                range_std = math.sqrt(
                    self.range_noise_fixed * self.range_noise_fixed
                    + (self.range_noise_relative * range_true) * (self.range_noise_relative * range_true)
                )
                range_out = max(0.0, range_true + float(self.rng.normal(0.0, range_std)))

            payload = {
                "in_fov": in_fov,
                "valid": valid,
                "range_m": range_out,
                "azimuth_rad": az_out,
                "elevation_rad": el_out,
                "azimuth_deg": math.degrees(az_out),
                "elevation_deg": math.degrees(el_out),
                "sun_interfere": sun_interfere,
                "sun_cover": sun_cover,
            }
            targets[name] = payload
            if valid:
                visible_targets.append((name, range_out, payload))

        closest_visible_target = None
        if visible_targets:
            visible_targets.sort(key=lambda item: item[1])
            best_name, _, best_payload = visible_targets[0]
            closest_visible_target = {"target": best_name, **best_payload}

        return {
            "sensor_id": self.sensor_id,
            "sensor_type": self.sensor_type,
            "targets": targets,
            "closest_visible_target": closest_visible_target,
        }


class MainThrusterModel:
    def __init__(self, config: Mapping[str, Any]):
        cfg = dict(config)
        self.config = cfg
        self.name = str(cfg.get("name") or cfg.get("id") or "main_thruster")
        self.thruster_type = str(cfg.get("thruster_type") or "CHEMICAL").upper()
        self.max_thrust_n = float(cfg.get("max_thrust", cfg.get("max_thrust_n", 0.0)) or 0.0)
        self.current_thrust_n = float(cfg.get("current_thrust", 0.0) or 0.0)
        self.isp_s = float(cfg.get("isp", cfg.get("ips", 0.0)) or 0.0)
        self.fuel_efficiency = float(cfg.get("fuel_efficiency", 1.0) or 1.0)
        self.current_fuel_kg = float(cfg.get("current_fuel", 0.0) or 0.0)
        self.max_fuel_kg = float(cfg.get("max_fuel", self.current_fuel_kg) or 0.0)
        self.max_gimbal_angle_deg = float(cfg.get("max_gimbal_angle", 0.0) or 0.0)
        self.current_gimbal_angle_deg = list(cfg.get("current_gimbal_angle", [0.0, 0.0]))
        if len(self.current_gimbal_angle_deg) != 2:
            self.current_gimbal_angle_deg = [0.0, 0.0]
        self.position_m = np.asarray(cfg.get("position", [0.0, 0.0, 0.0]), dtype=np.float64)
        self.direction = normalize_vector(cfg.get("direction", [1.0, 0.0, 0.0]))
        self.can_gimbal = bool(cfg.get("can_gimbal", True))
        self.can_throttle = bool(cfg.get("can_throttle", True))

    def get_fuel_flow_rate_kg_s(self, thrust_n: Optional[float] = None) -> float:
        thrust = self.current_thrust_n if thrust_n is None else float(thrust_n)
        thrust = min(max(0.0, thrust), self.max_thrust_n)
        if thrust <= 0.0 or self.isp_s <= 0.0 or self.fuel_efficiency <= 0.0:
            return 0.0
        return float(thrust / (self.isp_s * 9.80665 * self.fuel_efficiency))

    def consume_fuel(self, duration_s: float, thrust_n: Optional[float] = None) -> Tuple[float, float]:
        duration = max(0.0, float(duration_s))
        if duration <= 0.0:
            return 0.0, 0.0
        flow_rate = self.get_fuel_flow_rate_kg_s(thrust_n=thrust_n)
        if flow_rate <= 0.0 or self.current_fuel_kg <= 0.0:
            return 0.0, 0.0
        max_duration = self.current_fuel_kg / flow_rate
        actual_duration = min(duration, max_duration)
        consumed = flow_rate * actual_duration
        self.current_fuel_kg = max(0.0, self.current_fuel_kg - consumed)
        return consumed, actual_duration

    def get_direction(self, gimbal_angles_deg: Optional[Sequence[float]] = None) -> np.ndarray:
        if not self.can_gimbal:
            return self.direction.copy()
        if gimbal_angles_deg is None:
            pitch, yaw = self.current_gimbal_angle_deg
        else:
            pitch, yaw = float(gimbal_angles_deg[0]), float(gimbal_angles_deg[1])
            pitch = max(-self.max_gimbal_angle_deg, min(self.max_gimbal_angle_deg, pitch))
            yaw = max(-self.max_gimbal_angle_deg, min(self.max_gimbal_angle_deg, yaw))
            self.current_gimbal_angle_deg = [pitch, yaw]
        return apply_gimbal_rotation(self.direction, pitch, yaw)

    def get_thrust_vector_n(
        self,
        thrust_n: Optional[float] = None,
        gimbal_angles_deg: Optional[Sequence[float]] = None,
        direction_override: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        thrust = self.current_thrust_n if thrust_n is None else float(thrust_n)
        if not self.can_throttle and thrust_n is not None:
            thrust = self.max_thrust_n
        thrust = min(max(0.0, thrust), self.max_thrust_n)
        if direction_override is not None:
            direction = normalize_vector(direction_override)
        else:
            direction = self.get_direction(gimbal_angles_deg=gimbal_angles_deg)
        return direction * thrust

    def get_torque_vector_n_m(self, thrust_vector_n: Optional[Sequence[float]] = None) -> np.ndarray:
        thrust = self.get_thrust_vector_n() if thrust_vector_n is None else np.asarray(thrust_vector_n, dtype=np.float64)
        return np.cross(self.position_m, thrust)

    def status(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "thruster_type": self.thruster_type,
            "max_thrust_n": self.max_thrust_n,
            "current_thrust_n": self.current_thrust_n,
            "isp_s": self.isp_s,
            "fuel_efficiency": self.fuel_efficiency,
            "current_fuel_kg": self.current_fuel_kg,
            "max_fuel_kg": self.max_fuel_kg,
            "max_gimbal_angle_deg": self.max_gimbal_angle_deg,
            "current_gimbal_angle_deg": list(self.current_gimbal_angle_deg),
            "position_m": self.position_m.tolist(),
            "direction": self.direction.tolist(),
            "can_gimbal": self.can_gimbal,
            "can_throttle": self.can_throttle,
        }


class AttitudeThrusterModel:
    def __init__(self, config: Mapping[str, Any]):
        cfg = dict(config)
        self.config = cfg
        self.name = str(cfg.get("name") or cfg.get("id") or "attitude_thruster")
        self.thruster_type = str(cfg.get("thruster_type") or "MONOPROPELLANT").upper()
        self.rated_thrust_n = float(cfg.get("rated_thrust", cfg.get("max_thrust_n", 0.0)) or 0.0)
        self.ips_s = float(cfg.get("ips", cfg.get("isp", 0.0)) or 0.0)
        self.fuel_efficiency = float(cfg.get("fuel_efficiency", 1.0) or 1.0)
        self.current_fuel_kg = float(cfg.get("current_fuel", 0.0) or 0.0)
        self.max_fuel_kg = float(cfg.get("max_fuel", self.current_fuel_kg) or 0.0)
        self.min_impulse_bit_n_s = float(cfg.get("min_impulse_bit", 0.0) or 0.0)
        self.max_impulse_duration_s = float(cfg.get("max_impulse_duration", 1.0) or 1.0)
        self.min_impulse_duration_s = float(cfg.get("min_impulse_duration", 0.0) or 0.0)
        self.position_m = np.asarray(cfg.get("position", [0.0, 0.0, 0.0]), dtype=np.float64)
        self.direction = normalize_vector(cfg.get("direction", [1.0, 0.0, 0.0]))

    def get_fuel_flow_rate_kg_s(self) -> float:
        if self.rated_thrust_n <= 0.0 or self.ips_s <= 0.0 or self.fuel_efficiency <= 0.0:
            return 0.0
        return float(self.rated_thrust_n / (self.ips_s * 9.80665 * self.fuel_efficiency))

    def consume_fuel(self, duration_s: float) -> Tuple[float, float]:
        duration = max(0.0, float(duration_s))
        if duration <= 0.0:
            return 0.0, 0.0
        flow_rate = self.get_fuel_flow_rate_kg_s()
        if flow_rate <= 0.0 or self.current_fuel_kg <= 0.0:
            return 0.0, 0.0
        max_duration = self.current_fuel_kg / flow_rate
        actual_duration = min(duration, max_duration)
        consumed = flow_rate * actual_duration
        self.current_fuel_kg = max(0.0, self.current_fuel_kg - consumed)
        return consumed, actual_duration

    def run(self, duration_s: float) -> Dict[str, Any]:
        consumed, actual_duration = self.consume_fuel(duration_s)
        thrust = self.direction * self.rated_thrust_n if actual_duration > 0.0 else np.zeros(3, dtype=np.float64)
        torque = np.cross(self.position_m, thrust)
        return {
            "duration_s": actual_duration,
            "fuel_consumed_kg": consumed,
            "force_n": thrust,
            "torque_n_m": torque,
            "impulse_n_s": float(np.linalg.norm(thrust) * actual_duration),
        }

    def fire_pulse(self, pulse_width_s: float) -> Dict[str, Any]:
        width = max(self.min_impulse_duration_s, float(pulse_width_s))
        width = min(width, self.max_impulse_duration_s)
        if self.rated_thrust_n > 0.0 and self.min_impulse_bit_n_s > 0.0:
            min_width = self.min_impulse_bit_n_s / self.rated_thrust_n
            width = max(width, min_width)
        result = self.run(width)
        result["pulse_width_s"] = width
        return result

    def status(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "thruster_type": self.thruster_type,
            "rated_thrust_n": self.rated_thrust_n,
            "ips_s": self.ips_s,
            "fuel_efficiency": self.fuel_efficiency,
            "current_fuel_kg": self.current_fuel_kg,
            "max_fuel_kg": self.max_fuel_kg,
            "min_impulse_bit_n_s": self.min_impulse_bit_n_s,
            "max_impulse_duration_s": self.max_impulse_duration_s,
            "min_impulse_duration_s": self.min_impulse_duration_s,
            "position_m": self.position_m.tolist(),
            "direction": self.direction.tolist(),
        }


class ThrusterSystemModel:
    def __init__(
        self,
        *,
        spacecraft_name: str,
        center_of_mass: Sequence[float],
        main_thrusters: Sequence[MainThrusterModel],
        attitude_thrusters: Sequence[AttitudeThrusterModel],
    ):
        self.spacecraft_name = str(spacecraft_name)
        self.center_of_mass = np.asarray(center_of_mass, dtype=np.float64)
        self.main_thrusters = list(main_thrusters)
        self.attitude_thrusters = list(attitude_thrusters)

    def execute_commands(
        self,
        *,
        main_commands: Optional[Sequence[Mapping[str, Any]]] = None,
        attitude_commands: Optional[Sequence[Mapping[str, Any]]] = None,
        mass_kg: Optional[float] = None,
    ) -> Dict[str, Any]:
        total_force = np.zeros(3, dtype=np.float64)
        total_torque = np.zeros(3, dtype=np.float64)
        main_force = np.zeros(3, dtype=np.float64)
        main_torque = np.zeros(3, dtype=np.float64)
        attitude_force = np.zeros(3, dtype=np.float64)
        attitude_torque = np.zeros(3, dtype=np.float64)
        details: List[Dict[str, Any]] = []
        warnings: List[str] = []

        for command in list(main_commands or []):
            if not bool(command.get("is_active", True)):
                continue
            engine_id = int(command.get("engine_id", -1))
            if not (0 <= engine_id < len(self.main_thrusters)):
                warnings.append(f"invalid main engine_id={engine_id}")
                continue
            thruster = self.main_thrusters[engine_id]
            duration_s = float(command.get("duration", 0.0))
            thrust_n = float(command.get("thrust", thruster.max_thrust_n))
            gimbal_angles = command.get("swing_angles") or command.get("gimbal_angles_deg")
            direction_override = command.get("thrust_direction")
            fuel_consumed_kg, actual_duration_s = thruster.consume_fuel(duration_s, thrust_n=thrust_n)
            if actual_duration_s <= 0.0:
                force = np.zeros(3, dtype=np.float64)
                torque = np.zeros(3, dtype=np.float64)
            else:
                force = thruster.get_thrust_vector_n(
                    thrust_n=thrust_n,
                    gimbal_angles_deg=gimbal_angles,
                    direction_override=direction_override,
                )
                torque = thruster.get_torque_vector_n_m(force)
            total_force += force
            total_torque += torque
            main_force += force
            main_torque += torque
            details.append(
                {
                    "engine_group": "main",
                    "engine_id": engine_id,
                    "engine_name": thruster.name,
                    "duration_s": actual_duration_s,
                    "fuel_consumed_kg": fuel_consumed_kg,
                    "force_n": force.tolist(),
                    "torque_n_m": torque.tolist(),
                }
            )

        for command in list(attitude_commands or []):
            if not bool(command.get("is_active", True)):
                continue
            engine_id = int(command.get("engine_id", -1))
            if not (0 <= engine_id < len(self.attitude_thrusters)):
                warnings.append(f"invalid attitude engine_id={engine_id}")
                continue
            thruster = self.attitude_thrusters[engine_id]
            if bool(command.get("is_pulse_mode", False)):
                pulse_width_s = float(command.get("pulse_width", command.get("duration", 0.0)))
                result = thruster.fire_pulse(pulse_width_s)
            else:
                result = thruster.run(float(command.get("duration", 0.0)))
            force = np.asarray(result["force_n"], dtype=np.float64)
            torque = np.asarray(result["torque_n_m"], dtype=np.float64)
            total_force += force
            total_torque += torque
            attitude_force += force
            attitude_torque += torque
            details.append(
                {
                    "engine_group": "attitude",
                    "engine_id": engine_id,
                    "engine_name": thruster.name,
                    "duration_s": float(result["duration_s"]),
                    "fuel_consumed_kg": float(result["fuel_consumed_kg"]),
                    "force_n": force.tolist(),
                    "torque_n_m": torque.tolist(),
                    "impulse_n_s": float(result["impulse_n_s"]),
                    "pulse_width_s": result.get("pulse_width_s"),
                }
            )

        acceleration = np.zeros(3, dtype=np.float64)
        if mass_kg is not None and float(mass_kg) > 0.0:
            acceleration = total_force / float(mass_kg)

        return {
            "spacecraft_name": self.spacecraft_name,
            "details": details,
            "warnings": warnings,
            "total_force_n": total_force.tolist(),
            "total_torque_n_m": total_torque.tolist(),
            "main_total_force_n": main_force.tolist(),
            "main_total_torque_n_m": main_torque.tolist(),
            "attitude_total_force_n": attitude_force.tolist(),
            "attitude_total_torque_n_m": attitude_torque.tolist(),
            "total_acceleration_m_s2": acceleration.tolist(),
        }


def create_sensor_model(config: Mapping[str, Any]) -> SensorModel:
    cfg = dict(config)
    sensor_type = str(cfg.get("type") or cfg.get("id") or "generic_sensor").lower()
    tracking_keys = {
        "fov_deg",
        "enable_sun",
        "sun_avoid_deg",
        "sun_radius_deg",
        "enable_noise",
        "cam_axis_body",
        "cam_position_body",
    }
    if sensor_type in {"tracking_sensor", "optical_sensor", "camera"} or any(key in cfg for key in tracking_keys):
        return TrackingSensorModel(cfg)
    return SensorModel(
        sensor_id=str(cfg.get("id") or cfg.get("name") or sensor_type),
        sensor_type=str(cfg.get("type") or sensor_type),
        config=cfg,
    )


def create_main_thruster_model(config: Mapping[str, Any]) -> MainThrusterModel:
    return MainThrusterModel(config)


def create_attitude_thruster_model(config: Mapping[str, Any]) -> AttitudeThrusterModel:
    return AttitudeThrusterModel(config)
