from __future__ import annotations

import importlib

__all__ = [
    "ArtifactService",
    "ConfigService",
    "DirectExecutionGateway",
    "ExecutionService",
    "HookService",
    "ProjectService",
    "RuntimeService",
    "ServiceExecutionGateway",
    "build_legacy_environment_config",
]

_LAZY_EXPORTS = {
    "ArtifactService": ("src.application.services.artifact_service", "ArtifactService"),
    "ConfigService": ("src.application.services.config_service", "ConfigService"),
    "DirectExecutionGateway": ("src.application.gateways.direct", "DirectExecutionGateway"),
    "ExecutionService": ("src.application.services.execution_service", "ExecutionService"),
    "HookService": ("src.application.services.hook_service", "HookService"),
    "ProjectService": ("src.application.services.project_service", "ProjectService"),
    "RuntimeService": ("src.application.services.runtime_service", "RuntimeService"),
    "ServiceExecutionGateway": ("src.application.gateways.service", "ServiceExecutionGateway"),
    "build_legacy_environment_config": ("src.application.environment_bridge", "build_legacy_environment_config"),
}


def __getattr__(name: str):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module 'src.application' has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)
