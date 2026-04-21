from __future__ import annotations

from typing import Any, Dict


def echo_service_task_handler(config_dict: Dict[str, Any], logger, evaluate_episode_callback=None) -> Dict[str, Any]:
    del evaluate_episode_callback
    logger.info("[test] echo service handler invoked")
    return {
        "echo": True,
        "task": config_dict.get("task"),
        "payload": config_dict.get("payload", {}),
    }


def echo_managed_job_handler(job) -> Dict[str, Any]:
    return {
        "echo": True,
        "task": job.task,
        "job_id": job.job_id,
        "payload": job.config.get("payload", {}),
    }
