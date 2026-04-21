from __future__ import annotations

import copy
from typing import Any, Dict, Optional


def train_service_task_handler(
    config_dict: Dict[str, Any],
    logger,
    evaluate_episode_callback=None,
) -> Dict[str, Any]:
    del evaluate_episode_callback
    from src.application.services.runtime_task_service import run_training_service

    return run_training_service(config_dict, logger)


def train_and_evaluate_service_task_handler(
    config_dict: Dict[str, Any],
    logger,
    evaluate_episode_callback=None,
) -> Dict[str, Any]:
    del evaluate_episode_callback
    from src.application.services.runtime_task_service import run_training_service

    config_copy = copy.deepcopy(config_dict)
    config_copy["evaluate_after_training"] = True
    return run_training_service(config_copy, logger)


def evaluate_service_task_handler(
    config_dict: Dict[str, Any],
    logger,
    evaluate_episode_callback=None,
) -> Dict[str, Any]:
    from src.application.services.runtime_task_service import run_evaluate_service

    return run_evaluate_service(config_dict, logger, episode_callback=evaluate_episode_callback)


def run_service_task_handler(
    config_dict: Dict[str, Any],
    logger,
    evaluate_episode_callback=None,
) -> Dict[str, Any]:
    del evaluate_episode_callback
    from src.application.services.runtime_task_service import run_inference_service

    return run_inference_service(config_dict, logger)


def train_managed_job_handler(job) -> Dict[str, Any]:
    return job._run_training_task(run_evaluation=False)


def train_and_evaluate_managed_job_handler(job) -> Dict[str, Any]:
    return job._run_training_task(run_evaluation=True)


def evaluate_managed_job_handler(job) -> Dict[str, Any]:
    return job._run_evaluate_task()


def run_managed_job_handler(job) -> Dict[str, Any]:
    return job._run_inference_task()
