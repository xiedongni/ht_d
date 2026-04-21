from __future__ import annotations

from typing import Any, Dict


def run_remote_service_task(prepared_config: Dict[str, Any]) -> Dict[str, Any]:
    from src.application.services.runtime_task_service import dispatch_task, setup_service_logger

    logger = setup_service_logger(prepared_config)
    return dispatch_task(prepared_config, logger)
