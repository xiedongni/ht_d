from __future__ import annotations

import copy
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np


def _normalize_quaternion(quaternion: Sequence[float]) -> list[float]:
    arr = np.asarray(quaternion, dtype=np.float64).reshape(-1)
    if arr.size != 4:
        raise ValueError("quaternion must contain exactly 4 values")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("quaternion cannot be zero")
    return (arr / norm).astype(np.float64).tolist()


def quaternion_rotate(q: Sequence[float], v: Sequence[float]) -> list[float]:
    w, x, y, z = _normalize_quaternion(q)
    vx, vy, vz = [float(item) for item in v]
    return [
        (w * w + x * x - y * y - z * z) * vx + 2 * (x * y - w * z) * vy + 2 * (x * z + w * y) * vz,
        2 * (x * y + w * z) * vx + (w * w - x * x + y * y - z * z) * vy + 2 * (y * z - w * x) * vz,
        2 * (x * z - w * y) * vx + 2 * (y * z + w * x) * vy + (w * w - x * x - y * y + z * z) * vz,
    ]


def quaternion_to_body_axes(quaternion: Sequence[float], *, from_body_to_ref: bool = True) -> Dict[str, list[float]]:
    normalized = _normalize_quaternion(quaternion)
    rot_q = normalized if from_body_to_ref else [normalized[0], -normalized[1], -normalized[2], -normalized[3]]
    return {
        "x": quaternion_rotate(rot_q, [1.0, 0.0, 0.0]),
        "y": quaternion_rotate(rot_q, [0.0, 1.0, 0.0]),
        "z": quaternion_rotate(rot_q, [0.0, 0.0, 1.0]),
    }


def _deep_merge_mapping(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(dict(base))
    for key, value in dict(override).items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge_mapping(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _satellite_config_for(environment_config: Mapping[str, Any], agent_id: str) -> Dict[str, Any]:
    is_red = str(agent_id).startswith("red")
    defaults = environment_config.get("red_satellite", {}) if is_red else environment_config.get("blue_satellite", {})
    overrides = environment_config.get("satellite_configs", {}).get(agent_id, {})
    if not isinstance(defaults, Mapping):
        defaults = {}
    if not isinstance(overrides, Mapping):
        overrides = {}
    return _deep_merge_mapping(defaults, overrides)


def _resolve_quaternion(event: Mapping[str, Any], hook: Optional[Mapping[str, Any]] = None) -> Optional[list[float]]:
    payload = event.get("payload", {}) if isinstance(event.get("payload"), Mapping) else {}
    info = payload.get("info", {}) if isinstance(payload.get("info"), Mapping) else {}
    environment_config = event.get("context", {}).get("environment", {})
    if not isinstance(environment_config, Mapping):
        environment_config = {}

    candidates = [
        info.get("body_quaternion"),
        info.get("sensor_quaternion"),
        (info.get("attitude", {}) or {}).get("body_quaternion") if isinstance(info.get("attitude"), Mapping) else None,
        (info.get("attitude", {}) or {}).get("sensor_quaternion") if isinstance(info.get("attitude"), Mapping) else None,
    ]
    for candidate in candidates:
        if candidate is not None:
            return _normalize_quaternion(candidate)

    agent_id = None
    if isinstance(hook, Mapping):
        configured_agent = hook.get("agent_id")
        if configured_agent not in {None, ""}:
            agent_id = str(configured_agent)
    if not agent_id:
        agent_id = str(environment_config.get("training_agent_key") or "")
    if not agent_id:
        return None

    satellite_config = _satellite_config_for(environment_config, agent_id)
    quaternion = satellite_config.get("body_quaternion") or satellite_config.get("sensor_quaternion")
    if quaternion is None:
        return None
    return _normalize_quaternion(quaternion)


def quaternion_body_axes_hook(event: Dict[str, Any], hook: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    quaternion = _resolve_quaternion(event, hook)
    if quaternion is None:
        return {}

    from_body_to_ref = True
    if isinstance(hook, Mapping):
        from_body_to_ref = bool(hook.get("from_body_to_ref", True))

    axes = quaternion_to_body_axes(quaternion, from_body_to_ref=from_body_to_ref)
    return {
        "merge": {
            "payload": {
                "info": {
                    "hook_data": {
                        "attitude": {
                            "body_quaternion": quaternion,
                            "body_axes_ref": axes,
                        }
                    }
                }
            }
        }
    }
