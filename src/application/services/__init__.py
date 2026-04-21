from __future__ import annotations

import importlib

__all__ = [
    "ArtifactService",
    "ConfigService",
    "ConfigRefService",
    "ExecutionService",
    "HookService",
    "PlanConfigService",
    "PlanExecutionService",
    "ProjectService",
    "RawConfigExecutionService",
    "RuntimeService",
]

_LAZY_EXPORTS = {
    "ArtifactService": ("src.application.services.artifact_service", "ArtifactService"),
    "ConfigService": ("src.application.services.config_service", "ConfigService"),
    "ConfigRefService": ("src.application.services.config_ref_service", "ConfigRefService"),
    "ExecutionService": ("src.application.services.execution_service", "ExecutionService"),
    "HookService": ("src.application.services.hook_service", "HookService"),
    "PlanConfigService": ("src.application.services.plan_config_service", "PlanConfigService"),
    "PlanExecutionService": ("src.application.services.plan_execution_service", "PlanExecutionService"),
    "ProjectService": ("src.application.services.project_service", "ProjectService"),
    "RawConfigExecutionService": ("src.application.services.raw_config_service", "RawConfigExecutionService"),
    "RuntimeService": ("src.application.services.runtime_service", "RuntimeService"),
}


def __getattr__(name: str):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module 'src.application.services' has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)
