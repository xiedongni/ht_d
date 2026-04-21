from __future__ import annotations

import importlib

__all__ = [
    "JobServiceClient",
    "JobSnapshot",
    "JobStatus",
    "TaskType",
    "get_job_service_client",
]


_LAZY_EXPORTS = {
    "JobServiceClient": ("src.service.ray_job_manager", "JobServiceClient"),
    "JobSnapshot": ("src.service.interfaces", "JobSnapshot"),
    "JobStatus": ("src.service.interfaces", "JobStatus"),
    "TaskType": ("src.service.interfaces", "TaskType"),
    "get_job_service_client": ("src.service.ray_job_manager", "get_job_service_client"),
}


def __getattr__(name: str):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module 'src.service' has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    module = importlib.import_module(module_name)
    return getattr(module, attr_name)
