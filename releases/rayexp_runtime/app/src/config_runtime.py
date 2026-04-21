from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Mapping

from src.engine.auto_config import AnyModule


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def copy_config_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: copy_config_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [copy_config_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(copy_config_value(item) for item in value)
    if isinstance(value, (str, int, float, bool, type(None))):
        return copy.deepcopy(value)
    return value


def resolve_config_path(path: str) -> str:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate.as_posix()

    cwd_candidate = Path.cwd() / candidate
    if cwd_candidate.exists():
        return cwd_candidate.resolve().as_posix()

    root_candidate = PROJECT_ROOT / candidate
    if root_candidate.exists():
        return root_candidate.resolve().as_posix()

    return root_candidate.as_posix()


def deep_merge_dicts(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy_config_value(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_dicts(merged[key], value)
        else:
            merged[key] = copy_config_value(value)
    return merged


def normalize_module_config(config: Mapping[str, Any]) -> Dict[str, Any]:
    normalized = {key: copy_config_value(value) for key, value in dict(config).items()}
    if "name" not in normalized and "class" in normalized:
        normalized["name"] = normalized.pop("class")
    return normalized


def resolve_config_references(value: Any) -> Any:
    if isinstance(value, list):
        return [resolve_config_references(item) for item in value]

    if not isinstance(value, dict):
        return copy_config_value(value)

    if "config_path" in value and isinstance(value["config_path"], str):
        from src.util.yaml_util import load_config_to_dict

        config_path = resolve_config_path(value["config_path"])
        loaded = load_config_to_dict(config_path) or {}
        overrides = {k: copy_config_value(v) for k, v in value.items() if k != "config_path"}
        merged = deep_merge_dicts(loaded, overrides)
        return resolve_config_references(merged)

    return {key: resolve_config_references(item) for key, item in value.items()}


def instantiate_component(component_config: Mapping[str, Any], *args, **kwargs):
    config = normalize_module_config(resolve_config_references(dict(component_config)))
    return AnyModule(config)(*args, **kwargs)


def call_component(component_config: Mapping[str, Any], *args, **kwargs):
    return instantiate_component(component_config, *args, **kwargs)


def apply_config_processors(config: Dict[str, Any]) -> Dict[str, Any]:
    current = resolve_config_references(config)
    index = 0
    while index < len(current.get("config_processors", [])):
        processor_config = current["config_processors"][index]
        processed = call_component(processor_config, config=copy.deepcopy(current))
        if not isinstance(processed, dict):
            raise TypeError(f"config processor must return dict, got {type(processed)!r}")
        current = resolve_config_references(processed)
        index += 1
    return current
