from __future__ import annotations

import copy
from typing import Any, Dict, Mapping


def build_legacy_environment_config(
    environment_spec: Mapping[str, Any],
    task_spec: Mapping[str, Any],
) -> Dict[str, Any]:
    simulation = copy.deepcopy(dict(environment_spec.get("simulation", {})))
    environment = copy.deepcopy(dict(environment_spec.get("environment", {})))
    task = copy.deepcopy(dict(task_spec.get("task", {})))
    legacy = {
        "module": environment.get("module"),
        "class": environment.get("class"),
        "environment": environment,
        "simulation": simulation,
        "task": task,
    }
    if environment_spec.get("simulation_ref") is not None:
        legacy["simulation_ref"] = copy.deepcopy(environment_spec.get("simulation_ref"))
    for key, value in simulation.items():
        if key in {"module", "class"}:
            continue
        legacy.setdefault(key, copy.deepcopy(value))
    for key, value in environment.items():
        if key in {"module", "class"}:
            continue
        legacy[key] = copy.deepcopy(value)
    return legacy
