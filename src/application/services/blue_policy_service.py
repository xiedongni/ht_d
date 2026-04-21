from __future__ import annotations

import copy
from typing import Any, Dict, List, Mapping


def _require_mapping(value: Any, field_name: str) -> Dict[str, Any]:
    if value is None:
        raise ValueError(f"{field_name} is required")
    if not isinstance(value, Mapping):
        raise TypeError(f"{field_name} must be a mapping")
    return dict(value)


def _merge_parameter_blocks(blue_policy: Mapping[str, Any]) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    for field_name in ("parameters", "params"):
        value = blue_policy.get(field_name)
        if value is None:
            continue
        if not isinstance(value, Mapping):
            raise TypeError(f"blue_policy.{field_name} must be a mapping when provided")
        merged.update(copy.deepcopy(dict(value)))
    return merged


def validate_blue_policy_spec(spec: Mapping[str, Any]) -> Dict[str, Any]:
    document = dict(spec)
    blue_policy = _require_mapping(document.get("blue_policy"), "blue_policy")
    selector = blue_policy.get("selector")
    if selector is None:
        selector = {}
    if not isinstance(selector, Mapping):
        raise TypeError("blue_policy.selector must be a mapping when provided")

    side = str(selector.get("side", "blue")).strip().lower()
    if side and side != "blue":
        raise ValueError("blue_policy.selector.side currently only supports 'blue'")

    mode = str(selector.get("mode", "all")).strip().lower()
    if mode not in {"all", "names"}:
        raise ValueError("blue_policy.selector.mode must be one of: all, names")
    if mode == "names":
        names = selector.get("names")
        if not isinstance(names, list) or not names:
            raise ValueError("blue_policy.selector.names must be a non-empty list when mode=names")

    module_name = str(blue_policy.get("module") or "").strip()
    if not module_name:
        raise ValueError("blue_policy.module is required")

    class_name = str(blue_policy.get("class") or "").strip()
    policy_name = str(blue_policy.get("name") or "").strip()
    if not class_name and not policy_name:
        raise ValueError("blue_policy must define either 'class' or 'name'")

    _merge_parameter_blocks(blue_policy)
    return blue_policy


def _read_blue_names(environment_config: Mapping[str, Any]) -> List[str]:
    candidates = [
        environment_config,
        environment_config.get("environment", {}),
        environment_config.get("simulation", {}),
        environment_config.get("task", {}),
    ]
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            continue
        raw_names = candidate.get("blue_names")
        if not isinstance(raw_names, list):
            continue
        names = [str(item).strip() for item in raw_names if str(item).strip()]
        if names:
            return names
    return []


def _read_num_blue(environment_config: Mapping[str, Any]) -> int | None:
    candidates = [
        environment_config,
        environment_config.get("environment", {}),
        environment_config.get("simulation", {}),
        environment_config.get("task", {}),
    ]
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            continue
        raw_value = candidate.get("num_blue")
        if raw_value is None:
            continue
        try:
            value = int(raw_value)
        except (TypeError, ValueError):
            raise ValueError(f"environment.num_blue must be an integer-compatible value, got {raw_value!r}")
        if value < 0:
            raise ValueError("environment.num_blue must be non-negative")
        return value
    return None


def resolve_blue_agent_names(environment_config: Mapping[str, Any]) -> List[str]:
    names = _read_blue_names(environment_config)
    if names:
        return names
    num_blue = _read_num_blue(environment_config)
    if num_blue is None:
        return []
    return [f"blue_{index}" for index in range(num_blue)]


def _select_blue_agent_names(
    environment_config: Mapping[str, Any],
    selector: Mapping[str, Any],
) -> List[str]:
    mode = str(selector.get("mode", "all")).strip().lower()
    known_names = resolve_blue_agent_names(environment_config)

    if mode == "all":
        if not known_names:
            raise ValueError(
                "blue_policy selector mode=all requires environment.blue_names or environment.num_blue to be defined"
            )
        return known_names

    if mode == "names":
        raw_names = selector.get("names")
        if not isinstance(raw_names, list) or not raw_names:
            raise ValueError("blue_policy.selector.names must be a non-empty list when mode=names")
        selected = [str(item).strip() for item in raw_names if str(item).strip()]
        if known_names:
            unknown = [name for name in selected if name not in known_names]
            if unknown:
                raise ValueError(
                    "blue_policy.selector.names references unknown blue agents: "
                    + ", ".join(sorted(unknown))
                )
        return selected

    raise ValueError(f"unsupported blue_policy.selector.mode: {mode}")


def materialize_blue_policy_config(config: Mapping[str, Any], *, keep_blue_policy: bool) -> Dict[str, Any]:
    materialized = copy.deepcopy(dict(config))
    blue_policy_value = materialized.get("blue_policy")
    if blue_policy_value is None:
        return materialized

    if not isinstance(materialized.get("environment"), Mapping):
        raise TypeError("config.environment must be a mapping when blue_policy is configured")

    environment_config = copy.deepcopy(dict(materialized.get("environment", {})))
    blue_policy = validate_blue_policy_spec({"blue_policy": blue_policy_value})
    selector = dict(blue_policy.get("selector") or {})
    target_agents = _select_blue_agent_names(environment_config, selector)
    if not target_agents:
        raise ValueError("blue_policy selector resolved to zero blue agents")

    parameters = _merge_parameter_blocks(blue_policy)
    agents = copy.deepcopy(dict(environment_config.get("agents") or {}))

    policy_module = str(blue_policy.get("module") or "").strip()
    class_name = str(blue_policy.get("class") or "").strip()
    policy_name = str(blue_policy.get("name") or "").strip()
    inference_only = bool(blue_policy.get("inference_only", True))

    for agent_name in target_agents:
        agent_config: Dict[str, Any] = {
            "module": "src.impl.basic_policy",
            "class": "BasicPolicy",
            "policy_module": policy_module,
            "inference_only": inference_only,
            "agent_name": agent_name,
        }
        if class_name:
            agent_config["policy_class"] = class_name
        elif policy_name:
            agent_config["policy"] = policy_name
        if parameters:
            agent_config["parameters"] = copy.deepcopy(parameters)
        agents[agent_name] = agent_config

    environment_config["agents"] = agents
    materialized["environment"] = environment_config
    if not keep_blue_policy:
        materialized.pop("blue_policy", None)
    return materialized
