from __future__ import annotations

import copy
from typing import Any, Dict


JOB_RESULT_VIEWS = {"full", "compact", "summary", "metrics", "artifacts", "configs"}


def normalize_job_result_view(view: Any) -> str:
    text = str(view or "full").strip().lower()
    return text if text in JOB_RESULT_VIEWS else "full"


def _result_dict(payload: Dict[str, Any]) -> Dict[str, Any]:
    value = payload.get("result")
    return copy.deepcopy(value) if isinstance(value, dict) else {}


def _artifact_index(payload: Dict[str, Any]) -> Dict[str, Any]:
    result = _result_dict(payload)
    value = result.get("artifact_index")
    return copy.deepcopy(value) if isinstance(value, dict) else {}


def _evaluation_dict(payload: Dict[str, Any]) -> Dict[str, Any]:
    result = _result_dict(payload)
    nested = result.get("evaluation_results")
    if isinstance(nested, dict):
        return copy.deepcopy(nested)
    if any(
        key in result
        for key in (
            "mean_reward",
            "mean_episode_length",
            "mean_length",
            "success_rate",
            "win_rate",
            "num_episodes",
            "metrics",
            "episode_rewards",
            "episode_lengths",
        )
    ):
        return copy.deepcopy(result)
    return {}


def _summary(payload: Dict[str, Any]) -> Dict[str, Any]:
    result = _result_dict(payload)
    evaluation = _evaluation_dict(payload)
    summary = {
        "train_success": result.get("train_success"),
        "duration_seconds": result.get("duration_seconds"),
        "completed_iterations": result.get("completed_iterations", payload.get("completed_iterations")),
        "total_iterations": result.get("total_iterations", payload.get("total_iterations")),
        "progress_percent": payload.get("progress_percent", result.get("progress_percent")),
        "paused": result.get("paused"),
        "success_rate": evaluation.get("success_rate"),
        "win_rate": evaluation.get("win_rate"),
        "num_episodes": evaluation.get("num_episodes"),
    }
    return {key: value for key, value in summary.items() if value is not None}


def _metrics(payload: Dict[str, Any]) -> Dict[str, Any]:
    evaluation = _evaluation_dict(payload)
    metrics = {
        "mean_reward": evaluation.get("mean_reward"),
        "mean_episode_length": evaluation.get("mean_episode_length", evaluation.get("mean_length")),
        "success_rate": evaluation.get("success_rate"),
        "win_rate": evaluation.get("win_rate"),
        "num_episodes": evaluation.get("num_episodes"),
    }
    nested_metrics = evaluation.get("metrics")
    if isinstance(nested_metrics, dict) and nested_metrics:
        metrics["raw_metrics"] = copy.deepcopy(nested_metrics)
    return {key: value for key, value in metrics.items() if value is not None}


def _paths(payload: Dict[str, Any]) -> Dict[str, Any]:
    result = _result_dict(payload)
    artifact_index = _artifact_index(payload)
    artifact_paths = artifact_index.get("artifacts") if isinstance(artifact_index.get("artifacts"), dict) else {}
    paths = {
        "checkpoint_path": result.get("checkpoint_path"),
        "model_path": result.get("model_path"),
        "output_path": result.get("output_path"),
        "tensorboard_path": result.get("tensorboard_path") or artifact_paths.get("tensorboardPath"),
        "step_trace_path": result.get("step_trace_path") or artifact_paths.get("stepTracePath"),
        "artifact_index_path": result.get("artifact_index_path") or artifact_paths.get("artifactIndexPath"),
        "training_history_path": result.get("training_history_path") or artifact_paths.get("trainingHistoryPath"),
        "service_log_path": artifact_paths.get("serviceLogPath"),
        "coordinator_log_path": artifact_paths.get("coordinatorLogPath"),
        "evaluation_results_path": artifact_paths.get("evaluationResultsPath"),
    }
    return {key: value for key, value in paths.items() if value not in {None, ""}}


def _step_trace(payload: Dict[str, Any]) -> Dict[str, Any]:
    result = _result_dict(payload)
    step_trace = result.get("step_trace")
    if not isinstance(step_trace, dict):
        return {}
    return copy.deepcopy(step_trace)


def _configs(payload: Dict[str, Any], *, include_config: bool) -> Dict[str, Any]:
    if not include_config:
        return {}
    configs = {
        "submitted_config": copy.deepcopy(payload.get("submitted_config") or {}),
        "effective_config": copy.deepcopy(payload.get("effective_config") or {}),
        "resolved_runtime": copy.deepcopy(payload.get("resolved_runtime") or {}),
    }
    return {key: value for key, value in configs.items() if value}


def filter_job_result_payload(payload: Dict[str, Any], *, view: Any = "full", include_config: bool = False) -> Dict[str, Any]:
    normalized_view = normalize_job_result_view(view)
    base = {
        "job_id": payload.get("job_id"),
        "task": payload.get("task"),
        "status": payload.get("status"),
        "message": payload.get("message"),
        "error": copy.deepcopy(payload.get("error")),
        "view": normalized_view,
    }

    if normalized_view == "full":
        filtered = copy.deepcopy(payload)
        if not include_config:
            filtered.pop("submitted_config", None)
            filtered.pop("effective_config", None)
            filtered.pop("resolved_runtime", None)
        filtered["view"] = normalized_view
        if include_config:
            filtered.update(_configs(payload, include_config=True))
        return filtered

    summary = _summary(payload)
    metrics = _metrics(payload)
    paths = _paths(payload)
    step_trace = _step_trace(payload)
    artifact_index = _artifact_index(payload)
    artifacts = copy.deepcopy(payload.get("artifacts") or [])
    configs = _configs(payload, include_config=include_config)

    if normalized_view == "summary":
        if summary:
            base["summary"] = summary
        if paths:
            base["paths"] = paths
        if metrics:
            base["metrics"] = metrics
        if step_trace:
            base["step_trace"] = step_trace
        return base

    if normalized_view == "metrics":
        if summary:
            base["summary"] = summary
        if metrics:
            base["metrics"] = metrics
        if paths:
            base["paths"] = paths
        return base

    if normalized_view == "artifacts":
        if paths:
            base["paths"] = paths
        if step_trace:
            base["step_trace"] = step_trace
        if artifact_index:
            base["artifact_index"] = artifact_index
        if artifacts:
            base["artifacts"] = artifacts
        return base

    if normalized_view == "configs":
        return {**base, **configs}

    if summary:
        base["summary"] = summary
    if metrics:
        base["metrics"] = metrics
    if paths:
        base["paths"] = paths
    if step_trace:
        base["step_trace"] = step_trace
    if artifact_index:
        base["artifact_index"] = artifact_index
    if configs:
        base.update(configs)
    return base
