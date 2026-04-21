from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from src.config_runtime import deep_merge_dicts, resolve_config_path
from src.util.yaml_util import load_config_to_dict


def merge_template_processor(
    config: Dict[str, Any],
    *,
    template_path: Optional[str] = None,
    template: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if template_path:
        template_dict = load_config_to_dict(resolve_config_path(template_path)) or {}
    else:
        template_dict = copy.deepcopy(template or {})
    return deep_merge_dicts(template_dict, config)


def set_value_processor(config: Dict[str, Any], *, path: str, value: Any) -> Dict[str, Any]:
    if not path:
        raise ValueError("path is required")

    result = copy.deepcopy(config)
    cursor = result
    parts = [part for part in path.split(".") if part]
    for part in parts[:-1]:
        cursor = cursor.setdefault(part, {})
        if not isinstance(cursor, dict):
            raise TypeError(f"path prefix '{part}' is not a dict")
    cursor[parts[-1]] = copy.deepcopy(value)
    return result
