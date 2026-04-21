from __future__ import annotations

import copy
import hashlib
import json
import threading
import time
import traceback
import uuid
from collections import deque
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import ray
from ray.exceptions import RayTaskError

import src.ray_manager as rm
from src.service.job_state_store import build_job_state_store
from src.service.interfaces import FINAL_JOB_STATUSES, JobSnapshot, JobStatus, TaskType, job_snapshot_from_dict


MANAGER_NAMESPACE = "rayrl_service"
MANAGER_NAME = "rayrl_job_manager"
JOB_LOG_MAX_LINES = 1000
DEFAULT_SNAPSHOT_SYNC_TIMEOUT_SECONDS = 0.2
ACTOR_START_POLL_INTERVAL_SECONDS = 0.2
ACTOR_MONITOR_POLL_INTERVAL_SECONDS = 1.0
_RAY_CLIENT_OP_LOCK = threading.RLock()
_LOCAL_MANAGER_LOCK = threading.RLock()
_LOCAL_MANAGER_INSTANCE = None


def _normalized_job_submission_backend(config: Optional[Dict[str, Any]]) -> str:
    ray_cfg = config.get("ray", {}) if isinstance(config, dict) and isinstance(config.get("ray"), dict) else {}
    if bool(ray_cfg.get("use_jobs_api", False)):
        return "jobs_api"
    raw_value = ray_cfg.get("job_submission_backend", ray_cfg.get("submission_backend"))
    normalized = str(raw_value or "").strip().lower().replace("-", "_")
    aliases = {
        "": "auto",
        "default": "auto",
        "auto": "auto",
        "jobs_api": "jobs_api",
        "jobsapi": "jobs_api",
        "ray_jobs_api": "jobs_api",
        "jobs": "jobs_api",
        "manager": "legacy",
        "legacy": "legacy",
        "legacy_manager": "legacy",
        "actor": "legacy",
        "local_manager": "legacy",
    }
    return aliases.get(normalized, "auto")


def _jobs_api_backend_hint_present(config: Optional[Dict[str, Any]]) -> bool:
    ray_cfg = config.get("ray", {}) if isinstance(config, dict) and isinstance(config.get("ray"), dict) else {}
    local_cfg = ray_cfg.get("local", {}) if isinstance(ray_cfg.get("local"), dict) else {}
    for value in (
        ray_cfg.get("jobs_api_url"),
        ray_cfg.get("dashboard_url"),
        ray_cfg.get("dashboard_host"),
        local_cfg.get("jobs_api_url"),
        local_cfg.get("dashboard_url"),
        local_cfg.get("dashboard_host"),
    ):
        if str(value or "").strip():
            return True
    return False


def uses_ray_jobs_api_backend(
    ray_address: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> bool:
    backend = _normalized_job_submission_backend(config)
    if backend == "legacy":
        return False

    effective_address = str(
        ray_address
        or (
            config.get("ray", {}).get("address")
            if isinstance(config, dict) and isinstance(config.get("ray"), dict)
            else ""
        )
        or ""
    ).strip()
    if effective_address.startswith("ray://"):
        return True
    if backend == "jobs_api":
        return True
    return _jobs_api_backend_hint_present(config)


def _ensure_jobs_api_backend_supported(
    ray_address: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> None:
    if not uses_ray_jobs_api_backend(ray_address=ray_address, config=config):
        return
    from src.service.ray_jobs_api import _derive_dashboard_url

    _derive_dashboard_url(ray_address, config)


def _fingerprint_code_version(fingerprints: List[tuple[str, Path]]) -> str:
    digest = hashlib.sha256()
    for label, path in fingerprints:
        try:
            digest.update(str(label).encode("utf-8"))
            digest.update(path.read_bytes())
        except OSError:
            digest.update(f"missing:{label}".encode("utf-8"))
    return digest.hexdigest()[:16]


def _manager_code_version() -> str:
    base_dir = Path(__file__).resolve().parent.parent
    fingerprints = [
        ("src/service/ray_job_manager.py", Path(__file__).resolve()),
        ("src/entry_service.py", base_dir / "entry_service.py"),
        ("src/runtime_extensions.py", base_dir / "runtime_extensions.py"),
        ("src/ray_manager.py", base_dir / "ray_manager.py"),
        ("src/engine/rllib_env.py", base_dir / "engine" / "rllib_env.py"),
        ("src/engine/training_coordinator.py", base_dir / "engine" / "training_coordinator.py"),
        ("src/impl/rllib_rl.py", base_dir / "impl" / "rllib_rl.py"),
    ]
    return _fingerprint_code_version(fingerprints)


MANAGER_CODE_VERSION = _manager_code_version()


def _manager_connection_config(config: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(config, dict):
        return None
    payload: Dict[str, Any] = {}
    for key in ("ray", "artifact_storage", "job_store", "redis", "service"):
        value = config.get(key)
        if isinstance(value, dict):
            payload[key] = copy.deepcopy(value)
    return payload or None


def _prepared_config_needs_rematerialization(prepared_config: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(prepared_config, dict):
        return False
    runtime_extensions = (
        prepared_config.get("runtime_extensions", {})
        if isinstance(prepared_config.get("runtime_extensions"), dict)
        else {}
    )
    resolved_workspaces = runtime_extensions.get("resolved_workspaces", []) or []
    if not isinstance(resolved_workspaces, list):
        return False
    for workspace in resolved_workspaces:
        if not isinstance(workspace, dict):
            continue
        local_path = str(workspace.get("local_path") or "").strip()
        if local_path and not Path(local_path).expanduser().exists():
            return True
        python_paths = workspace.get("python_paths", [])
        if not isinstance(python_paths, list):
            continue
        for entry in python_paths:
            text = str(entry or "").strip()
            if text.startswith("/") and not Path(text).expanduser().exists():
                return True
    return False


def _entry_service_api():
    from src.application.services.runtime_task_service import (
        EvaluateRedisReporter,
        StepTraceRecorder,
        attach_experiment_config_record,
        build_experiment_config_record,
        compose_episode_callbacks,
        normalize_evaluation_result,
        prepare_runtime_config,
        resolve_runtime_model_path,
        run_inference_service,
        setup_service_logger,
        to_jsonable,
    )

    return {
        "EvaluateRedisReporter": EvaluateRedisReporter,
        "StepTraceRecorder": StepTraceRecorder,
        "_compose_episode_callbacks": compose_episode_callbacks,
        "attach_experiment_config_record": attach_experiment_config_record,
        "build_experiment_config_record": build_experiment_config_record,
        "normalize_evaluation_result": normalize_evaluation_result,
        "prepare_runtime_config": prepare_runtime_config,
        "resolve_runtime_model_path": resolve_runtime_model_path,
        "run_inference_service": run_inference_service,
        "setup_service_logger": setup_service_logger,
        "to_jsonable": to_jsonable,
    }


def _call_component(component_config: Dict[str, Any], *args, **kwargs):
    from src.config_runtime import call_component

    return call_component(component_config, *args, **kwargs)


def _redis_api():
    from src.redis_publisher import RedisStreamPublisher, build_job_status_event, create_redis_publisher_from_config

    return {
        "RedisStreamPublisher": RedisStreamPublisher,
        "build_job_status_event": build_job_status_event,
        "create_redis_publisher_from_config": create_redis_publisher_from_config,
    }


def _create_job_status_publisher_from_config(config_dict: Dict[str, Any]):
    redis_cfg = config_dict.get("redis", {}) if isinstance(config_dict, dict) else {}
    if not bool(redis_cfg.get("enabled", False)):
        return None
    stream_key = str(redis_cfg.get("job_stream_key") or redis_cfg.get("stream_key") or "rayrl:job:events")
    return _redis_api()["RedisStreamPublisher"](
        redis_url=str(redis_cfg.get("url", "redis://127.0.0.1:6379/0")),
        stream_key=stream_key,
        maxlen=int(redis_cfg.get("maxlen", 100000)),
    )


def _training_coordinator_cls():
    from src.engine.training_coordinator import TrainingCoordinator

    return TrainingCoordinator


def _persist_artifact_index(config: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    from src.storage_utils import persist_artifact_index

    return persist_artifact_index(config, result)


def _maybe_export_tensorboard(config: Dict[str, Any], result: Dict[str, Any], logger: Any = None) -> Dict[str, Any]:
    from src.tensorboard_export import maybe_export_job_data_to_tensorboard

    return maybe_export_job_data_to_tensorboard(config, result, logger=logger)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _task_type_from_config(config: Dict[str, Any]) -> str:
    return str(config.get("task", TaskType.TRAIN.value)).strip().lower()


def _build_job_snapshot(
    job_id: str,
    task: str,
    metadata: Optional[Dict[str, Any]] = None,
    *,
    supports_resume: bool = False,
) -> JobSnapshot:
    now = _utc_now_iso()
    return JobSnapshot(
        job_id=job_id,
        task=task,
        status=JobStatus.SUBMITTED.value,
        message="job accepted",
        created_at=now,
        updated_at=now,
        supports_resume=bool(supports_resume),
        metadata=metadata or {},
    )


def _actor_start_timeout_seconds(config: Optional[Dict[str, Any]]) -> float:
    if not isinstance(config, dict):
        return 0.0
    service_cfg = config.get("service", {})
    if not isinstance(service_cfg, dict):
        return 0.0
    try:
        return max(0.0, float(service_cfg.get("actor_start_timeout_seconds", 0.0) or 0.0))
    except (TypeError, ValueError):
        return 0.0


def _snapshot_sync_timeout_seconds(config: Optional[Dict[str, Any]]) -> float:
    if not isinstance(config, dict):
        return DEFAULT_SNAPSHOT_SYNC_TIMEOUT_SECONDS
    service_cfg = config.get("service", {})
    if not isinstance(service_cfg, dict):
        return DEFAULT_SNAPSHOT_SYNC_TIMEOUT_SECONDS
    raw_value = service_cfg.get("snapshot_sync_timeout_seconds", DEFAULT_SNAPSHOT_SYNC_TIMEOUT_SECONDS)
    try:
        return max(0.05, float(raw_value or DEFAULT_SNAPSHOT_SYNC_TIMEOUT_SECONDS))
    except (TypeError, ValueError):
        return DEFAULT_SNAPSHOT_SYNC_TIMEOUT_SECONDS


def _manager_ready_timeout_seconds(config: Optional[Dict[str, Any]]) -> float:
    if not isinstance(config, dict):
        return 5.0
    service_cfg = config.get("service", {})
    if not isinstance(service_cfg, dict):
        return 5.0
    raw_value = service_cfg.get("manager_ready_timeout_seconds", 5.0)
    try:
        return max(0.5, float(raw_value or 5.0))
    except (TypeError, ValueError):
        return 5.0


def _progress_watchdog_timeout_seconds(
    config: Optional[Dict[str, Any]],
    *,
    task: Optional[str] = None,
) -> float:
    if not isinstance(config, dict):
        return 0.0
    service_cfg = config.get("service", {})
    if not isinstance(service_cfg, dict):
        return 0.0
    watchdog_cfg = service_cfg.get("progress_watchdog", {})
    enabled = False
    raw_value: Any = service_cfg.get("no_progress_timeout_seconds", 0.0)
    if isinstance(watchdog_cfg, dict):
        enabled = bool(watchdog_cfg.get("enabled", False))
        raw_value = watchdog_cfg.get("timeout_seconds", raw_value)
        task_text = str(task or "").strip().lower()
        apply_to_all_tasks = bool(watchdog_cfg.get("apply_to_all_tasks", False))
        if task_text not in {TaskType.TRAIN.value, TaskType.TRAIN_AND_EVALUATE.value} and not apply_to_all_tasks:
            return 0.0
    elif raw_value:
        enabled = str(task or "").strip().lower() in {TaskType.TRAIN.value, TaskType.TRAIN_AND_EVALUATE.value}
    if not enabled:
        return 0.0
    try:
        return max(0.0, float(raw_value or 0.0))
    except (TypeError, ValueError):
        return 0.0


def _pending_wait_metadata(config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    policy = rm.describe_actor_resource_policy(config if isinstance(config, dict) else {})
    placement_resources = copy.deepcopy(policy.get("placement_resources", {}))
    requested_num_gpus = float(policy.get("requested_num_gpus", 0.0) or 0.0)
    effective_num_gpus = float(policy.get("effective_num_gpus", 0.0) or 0.0)
    waiting_for_gpu = bool(
        requested_num_gpus > 0
        or effective_num_gpus > 0
        or policy.get("inner_uses_gpu")
        or placement_resources
    )
    if waiting_for_gpu:
        pending_reason = "waiting_for_gpu_resources"
        status_hint = "job is queued; waiting for Ray to schedule GPU resources or a GPU-capable node before the managed job actor can start"
    else:
        pending_reason = "waiting_for_cluster_resources_or_actor_start"
        status_hint = "job is queued; waiting for Ray cluster resources to start the managed job actor"
    return {
        "pending_reason": pending_reason,
        "status_hint": status_hint,
        "requested_actor_resources": {
            "num_cpus": policy.get("effective_num_cpus"),
            "num_gpus": policy.get("effective_num_gpus"),
            "placement_resources": placement_resources,
        },
        "resource_policy": copy.deepcopy(policy),
        "actor_start_timeout_seconds": _actor_start_timeout_seconds(config),
    }


def _prepare_job_config(
    config: Dict[str, Any],
    job_id: str,
    *,
    prepared_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    api = _entry_service_api()
    submitted_config = copy.deepcopy(config)
    if isinstance(prepared_config, dict):
        candidate = copy.deepcopy(prepared_config)
        candidate["job_id"] = job_id
        if _prepared_config_needs_rematerialization(candidate):
            config_with_job = copy.deepcopy(config)
            config_with_job["job_id"] = job_id
            normalized = api["prepare_runtime_config"](config_with_job)
        else:
            normalized = candidate
    else:
        config_with_job = copy.deepcopy(config)
        config_with_job["job_id"] = job_id
        normalized = api["prepare_runtime_config"](config_with_job)
    if not bool(normalized.get("storage", {}).get("enabled", False)):
        training_cfg = normalized.setdefault("training", {})
        checkpoint_dir = Path(str(training_cfg.get("checkpoint_dir", "./checkpoints")))
        training_cfg["checkpoint_dir"] = str(checkpoint_dir / job_id)

        evaluation_cfg = normalized.setdefault("evaluation", {})
        output_dir = Path(str(evaluation_cfg.get("output_dir", "./evaluation")))
        evaluation_cfg["output_dir"] = str(output_dir / job_id)

    run_cfg = normalized.setdefault("run", {})
    run_cfg.setdefault("frame_buffer_size", 200)
    normalized["__experiment_config_record__"] = api["build_experiment_config_record"](
        submitted_config,
        prepared_config=normalized,
    )
    return normalized


def _safe_jsonable(data: Any) -> Any:
    api = _entry_service_api()
    try:
        return api["to_jsonable"](data)
    except Exception:
        if isinstance(data, dict):
            sanitized = {}
            for key, value in data.items():
                try:
                    sanitized[str(key)] = api["to_jsonable"](value)
                except Exception:
                    sanitized[str(key)] = str(value)
            return sanitized
        return str(data)


def _record_frame_cache(
    record: Dict[str, Any],
    *,
    latest_frame_view: Optional[Dict[str, Any]] = None,
    frames_view: Optional[Dict[str, Any]] = None,
) -> None:
    latest_payload = latest_frame_view if isinstance(latest_frame_view, dict) else {}
    frames_payload = frames_view if isinstance(frames_view, dict) else {}
    record["latest_frame"] = copy.deepcopy(latest_payload.get("frame"))
    record["frame_count"] = int(
        latest_payload.get(
            "frameCount",
            frames_payload.get("frameCount", record.get("frame_count", 0) or 0),
        )
        or 0
    )
    items = frames_payload.get("items", [])
    record["frames"] = copy.deepcopy(items if isinstance(items, list) else [])


def _normalize_filter_values(primary: Optional[str] = None, extras: Optional[List[str]] = None) -> List[str]:
    values: List[str] = []
    for candidate in [primary, *(extras or [])]:
        if candidate is None:
            continue
        if isinstance(candidate, str):
            parts = candidate.split(",")
        else:
            parts = [str(candidate)]
        for part in parts:
            normalized = str(part).strip().lower()
            if normalized and normalized not in values:
                values.append(normalized)
    return values


class ManagedJobActor:
    def __init__(self, job_id: str, config: Dict[str, Any]):
        self.job_id = job_id
        submitted_config = copy.deepcopy(config)
        prepared_override = submitted_config.pop("__prepared_job_config__", None)
        self.config = _prepare_job_config(submitted_config, job_id, prepared_config=prepared_override)
        self.job_store = build_job_state_store(self.config)
        self.task = _task_type_from_config(self.config)
        self.snapshot_state = _build_job_snapshot(
            job_id=job_id,
            task=self.task,
            metadata={
                "ray_address": self.config.get("ray", {}).get("address"),
                "resources": copy.deepcopy(self.config.get("ray", {}).get("remote", {})),
            },
            supports_resume=bool(
                self.config.get("service", {}).get("task_options", {}).get(self.task, {}).get("supports_resume", False)
            ),
        )
        experiment_record = self.config.get("__experiment_config_record__", {})
        self.snapshot_state.metadata.update(
            {
                "submitted_config": copy.deepcopy(experiment_record.get("submitted_config") or {}),
                "effective_config": copy.deepcopy(experiment_record.get("effective_config") or {}),
                "resolved_runtime": copy.deepcopy(experiment_record.get("resolved_runtime") or {}),
            }
        )
        self.logs: List[Dict[str, Any]] = []
        self.frames = deque(maxlen=max(1, int(self.config.get("run", {}).get("frame_buffer_size", 200))))
        self.frame_count = 0
        self.latest_frame = None
        self.lock = threading.RLock()
        self.logger = _entry_service_api()["setup_service_logger"](self.config)
        self.worker_thread: Optional[threading.Thread] = None

        self.pause_requested = False
        self.cancel_requested = False
        self.training_started = False
        self.training_completed = False
        self.current_iteration = 0
        self.total_iterations: Optional[int] = None
        self.training_start_time: Optional[float] = None
        self.coordinator: Optional[Any] = None
        self.model_path: Optional[str] = None
        self.job_status_seq = 0
        self.redis_publisher = _create_job_status_publisher_from_config(self.config)

    def _update_progress_state(self, *, completed_iterations: Optional[int] = None, total_iterations: Optional[int] = None) -> None:
        with self.lock:
            if completed_iterations is not None:
                self.snapshot_state.completed_iterations = int(completed_iterations)
            if total_iterations is not None:
                self.snapshot_state.total_iterations = int(total_iterations)
            self.snapshot_state.updated_at = _utc_now_iso()
        self._persist_snapshot()

    def _persist_snapshot(self) -> None:
        if self.job_store is None:
            return
        try:
            self.job_store.persist_snapshot(self.snapshot_state.to_dict())
        except Exception:
            pass

    def start(self) -> Dict[str, Any]:
        with self.lock:
            if self.snapshot_state.status == JobStatus.RUNNING.value:
                return self.snapshot_state.to_dict()
            if self.worker_thread is not None and self.worker_thread.is_alive():
                return self.snapshot_state.to_dict()
            if self.snapshot_state.status in {
                JobStatus.CANCELED.value,
                JobStatus.SUCCEEDED.value,
                JobStatus.FAILED.value,
            }:
                return self.snapshot_state.to_dict()

            self.snapshot_state.status = JobStatus.RUNNING.value
            self.snapshot_state.message = "job running"
            if self.snapshot_state.started_at is None:
                self.snapshot_state.started_at = _utc_now_iso()
            self.snapshot_state.updated_at = _utc_now_iso()
            self.pause_requested = False
            self.cancel_requested = False

            self.worker_thread = threading.Thread(target=self._run_job, daemon=True)
            self.worker_thread.start()
            self._append_log("running", "job execution started")
            self._publish_status("running")
            return self.snapshot_state.to_dict()

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return self.snapshot_state.to_dict()

    def get_logs(self, tail: int = 200) -> Dict[str, Any]:
        with self.lock:
            safe_tail = max(1, min(tail, JOB_LOG_MAX_LINES))
            items = self.logs[-safe_tail:]
            return {
                "job_id": self.job_id,
                "status": self.snapshot_state.status,
                "total": len(self.logs),
                "tail": safe_tail,
                "items": copy.deepcopy(items),
            }

    def latest_frame_view(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "jobId": self.job_id,
                "status": self.snapshot_state.status,
                "frameCount": self.frame_count,
                "frame": copy.deepcopy(self.latest_frame),
            }

    def frames_view(self, limit: int = 100) -> Dict[str, Any]:
        with self.lock:
            safe_limit = max(1, min(limit, 1000))
            items = list(self.frames)[-safe_limit:]
            return {
                "jobId": self.job_id,
                "status": self.snapshot_state.status,
                "frameCount": self.frame_count,
                "items": copy.deepcopy(items),
            }

    def interrupt(self) -> Dict[str, Any]:
        with self.lock:
            if not self.snapshot_state.supports_resume:
                self.cancel_requested = True
                self.snapshot_state.status = JobStatus.CANCELING.value
                self.snapshot_state.message = "interrupt maps to cancel for non-train tasks"
            elif self.snapshot_state.status == JobStatus.RUNNING.value:
                self.pause_requested = True
                self.snapshot_state.status = JobStatus.PAUSING.value
                self.snapshot_state.message = "pause requested"
            self.snapshot_state.updated_at = _utc_now_iso()
            self._append_log("interrupt", self.snapshot_state.message)
            self._publish_status("interrupt")
            return self.snapshot_state.to_dict()

    def resume(self) -> Dict[str, Any]:
        with self.lock:
            if self.snapshot_state.status != JobStatus.PAUSED.value:
                return self.snapshot_state.to_dict()
        return self.start()

    def cancel(self) -> Dict[str, Any]:
        with self.lock:
            status = self.snapshot_state.status
            if status in FINAL_JOB_STATUSES:
                return self.snapshot_state.to_dict()
            self.cancel_requested = True
            if status == JobStatus.PAUSED.value:
                self._save_checkpoint("paused")
                self.snapshot_state.status = JobStatus.CANCELED.value
                self.snapshot_state.message = "job canceled while paused"
                self.snapshot_state.finished_at = _utc_now_iso()
            else:
                self.snapshot_state.status = JobStatus.CANCELING.value
                self.snapshot_state.message = "cancel requested"
            self.snapshot_state.cancel_requested = True
            self.snapshot_state.updated_at = _utc_now_iso()
            self._append_log("cancel", self.snapshot_state.message)
            self._publish_status("cancel")
            return self.snapshot_state.to_dict()

    def _run_job(self) -> None:
        try:
            handler_config = self.config.get("service", {}).get("managed_job_handlers", {}).get(self.task)
            if not isinstance(handler_config, dict):
                raise ValueError(f"Unsupported task: {self.task}")
            result = _call_component(handler_config, job=self)

            with self.lock:
                if isinstance(result, dict):
                    completed_iterations = result.get("completed_iterations")
                    total_iterations = result.get("total_iterations")
                    if completed_iterations is not None:
                        self.snapshot_state.completed_iterations = int(completed_iterations)
                    if total_iterations is not None:
                        self.snapshot_state.total_iterations = int(total_iterations)
                if self.cancel_requested and self.snapshot_state.status != JobStatus.PAUSED.value:
                    self.snapshot_state.status = JobStatus.CANCELED.value
                    self.snapshot_state.message = "job canceled"
                    self.snapshot_state.result = result
                elif self.snapshot_state.status == JobStatus.PAUSED.value:
                    return
                else:
                    self.snapshot_state.status = JobStatus.SUCCEEDED.value
                    self.snapshot_state.message = "job completed"
                    self.snapshot_state.result = result
                if isinstance(result, dict) and result.get("checkpoint_path"):
                    self.snapshot_state.checkpoint_path = str(result.get("checkpoint_path"))
                self.snapshot_state.finished_at = _utc_now_iso()
                self.snapshot_state.updated_at = _utc_now_iso()
                self._publish_status("completed")
        except Exception as exc:
            traceback_text = traceback.format_exc()
            with self.lock:
                self.snapshot_state.status = JobStatus.FAILED.value
                self.snapshot_state.message = "job failed"
                self.snapshot_state.error = {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback_text,
                }
                self.snapshot_state.finished_at = _utc_now_iso()
                self.snapshot_state.updated_at = _utc_now_iso()
                self._append_log("error", "job execution failed", self.snapshot_state.error)
                self._publish_status("failed")
        finally:
            if self.snapshot_state.status in FINAL_JOB_STATUSES and self.coordinator is not None:
                try:
                    self.coordinator.close()
                except Exception:
                    pass

    def _run_training_task(self, run_evaluation: bool) -> Dict[str, Any]:
        self._ensure_training_session()
        assert self.coordinator is not None
        assert self.coordinator.algorithm is not None

        algorithm = self.coordinator.algorithm
        best_cfg = None
        if hasattr(self.coordinator, "_best_checkpoint_settings"):
            best_cfg = self.coordinator._best_checkpoint_settings()
        if self.total_iterations is None:
            self.total_iterations = algorithm.get_training_iterations(self.config.get("training", {}))
        self._update_progress_state(
            completed_iterations=self.current_iteration,
            total_iterations=self.total_iterations,
        )
        if self.training_start_time is None:
            self.training_start_time = time.time()
        best_metric = None
        best_iteration = None
        best_path = Path(best_cfg["path"]) if best_cfg else None
        if best_path is not None:
            best_path.parent.mkdir(parents=True, exist_ok=True)

        self._append_log(
            "train",
            "training loop started",
            {"current_iteration": self.current_iteration, "total_iterations": self.total_iterations},
        )

        while self.current_iteration < self.total_iterations:
            if self.cancel_requested:
                self._save_checkpoint("canceled")
                return {
                    "train_success": False,
                    "canceled": True,
                    "checkpoint_path": self.snapshot_state.checkpoint_path,
                    "completed_iterations": self.current_iteration,
                    "total_iterations": self.total_iterations,
                }

            metrics = algorithm.train_iteration()
            self.current_iteration += 1
            metrics_row = self.coordinator.record_training_iteration(metrics, self.current_iteration)

            with self.lock:
                latest_metrics = _safe_jsonable(metrics)
                existing_progress = None
                if isinstance(self.snapshot_state.latest_metrics, dict):
                    existing_progress = copy.deepcopy(self.snapshot_state.latest_metrics.get("algorithm_progress"))
                if isinstance(latest_metrics, dict) and existing_progress is not None:
                    latest_metrics["algorithm_progress"] = existing_progress
                self.snapshot_state.latest_metrics = latest_metrics
            self._update_progress_state(
                completed_iterations=self.current_iteration,
                total_iterations=self.total_iterations,
            )

            self._append_log(
                "train_iteration",
                "training iteration completed",
                {
                    "iteration": self.current_iteration,
                    "total_iterations": self.total_iterations,
                },
            )

            should_evaluate = bool(best_cfg) and (
                self.current_iteration % int(best_cfg["eval_interval"]) == 0
                or self.current_iteration == self.total_iterations
            )
            if should_evaluate:
                evaluation = self.coordinator.evaluate(n_episodes=int(best_cfg["num_episodes"]))
                self.coordinator.log_evaluation_metrics(evaluation, step=self.current_iteration)
                metrics_row["evaluation"] = {
                    "metric": best_cfg["metric"],
                    "metric_value": evaluation.get(best_cfg["metric"]),
                    "win_rate": evaluation.get("win_rate"),
                    "mean_length": evaluation.get("mean_length"),
                    "mean_reward": evaluation.get("mean_reward"),
                }
                if hasattr(self.coordinator, "_write_training_history") and hasattr(self.coordinator, "_training_history"):
                    self.coordinator._write_training_history(self.coordinator._training_history)

                metric_value = evaluation.get(best_cfg["metric"])
                self._append_log(
                    "best_checkpoint_eval",
                    "best-checkpoint evaluation completed",
                    {
                        "iteration": self.current_iteration,
                        "metric": best_cfg["metric"],
                        "metric_value": metric_value,
                        "win_rate": evaluation.get("win_rate"),
                        "mean_reward": evaluation.get("mean_reward"),
                    },
                )
                if metric_value is not None:
                    candidate_value = float(metric_value)
                    is_better = False
                    if hasattr(self.coordinator, "_metric_is_better"):
                        is_better = bool(
                            self.coordinator._metric_is_better(
                                candidate_value,
                                best_metric,
                                str(best_cfg["mode"]),
                            )
                        )
                    else:
                        is_better = best_metric is None or (
                            candidate_value < best_metric if str(best_cfg["mode"]) == "min" else candidate_value > best_metric
                        )
                    if is_better:
                        assert best_path is not None
                        self.coordinator.save_model(best_path.as_posix())
                        best_metric = candidate_value
                        best_iteration = self.current_iteration
                        self._append_log(
                            "best_checkpoint",
                            "updated best checkpoint",
                            {
                                "iteration": self.current_iteration,
                                "metric": best_cfg["metric"],
                                "metric_value": candidate_value,
                                "path": best_path.as_posix(),
                            },
                        )

            sleep_seconds = float(self.config.get("service", {}).get("iteration_sleep_seconds", 0.0))
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

            if self.pause_requested:
                self._save_checkpoint("paused")
                with self.lock:
                    self.snapshot_state.status = JobStatus.PAUSED.value
                    self.snapshot_state.pause_requested = True
                    self.snapshot_state.message = "job paused"
                    self._publish_status("paused")
                self._append_log("pause", "job paused after iteration boundary")
                return {
                    "train_success": False,
                    "paused": True,
                    "checkpoint_path": self.snapshot_state.checkpoint_path,
                    "completed_iterations": self.current_iteration,
                    "total_iterations": self.total_iterations,
                }

        self.training_completed = True
        if best_cfg and best_metric is not None and bool(best_cfg["restore_best"]):
            assert best_path is not None
            self.coordinator.load_model(best_path.as_posix())
            self._append_log(
                "best_checkpoint",
                "restored best checkpoint",
                {
                    "iteration": best_iteration,
                    "metric": best_cfg["metric"],
                    "metric_value": best_metric,
                    "path": best_path.as_posix(),
                },
            )
        self._save_checkpoint("final")

        evaluation_results = None
        if run_evaluation or bool(self.config.get("evaluate_after_training", False)):
            evaluation_results = self._evaluate_with_current_session()
        evaluation_output_path = (
            evaluation_results.get("output_path")
            if isinstance(evaluation_results, dict) and evaluation_results.get("output_path")
            else None
        )

        result = {
            "train_success": True,
            "evaluation_results": evaluation_results,
            "checkpoint_path": self.snapshot_state.checkpoint_path,
            "model_path": self.snapshot_state.checkpoint_path,
            "output_path": evaluation_output_path,
            "tensorboard_path": self.coordinator.tensorboard_path(),
            "training_history_path": self.coordinator.training_history_path(),
            "step_trace_path": evaluation_results.get("step_trace_path") if isinstance(evaluation_results, dict) else None,
            "step_trace": copy.deepcopy(evaluation_results.get("step_trace")) if isinstance(evaluation_results, dict) else None,
            "completed_iterations": self.current_iteration,
            "total_iterations": self.total_iterations,
            "duration_seconds": round(time.time() - (self.training_start_time or time.time()), 3),
        }
        tensorboard_path = result.get("tensorboard_path")
        if tensorboard_path and not Path(str(tensorboard_path)).exists():
            result["tensorboard_path"] = None
        result = _entry_service_api()["attach_experiment_config_record"](result, self.config)
        result = _maybe_export_tensorboard(self.config, result, logger=self.logger)
        result = _persist_artifact_index(self.config, result)
        return result

    def _run_evaluate_task(self) -> Dict[str, Any]:
        self._update_progress_state(completed_iterations=0, total_iterations=1)
        self._ensure_training_session(for_evaluation_only=True)
        result = self._evaluate_with_current_session()
        self._update_progress_state(completed_iterations=1, total_iterations=1)
        with self.lock:
            self.snapshot_state.result = result
        return result

    def _run_inference_task(self) -> Dict[str, Any]:
        api = _entry_service_api()
        logger = self.logger
        self._append_log("run", "inference task started")
        self._update_progress_state(completed_iterations=0, total_iterations=1)
        result = api["run_inference_service"](
            config_dict=self.config,
            logger=logger,
            job_id=self.job_id,
            frame_callback=self._push_frame,
        )
        self._update_progress_state(completed_iterations=1, total_iterations=1)
        return api["attach_experiment_config_record"](result, self.config)

    def _ensure_training_session(self, for_evaluation_only: bool = False) -> None:
        if self.coordinator is not None:
            return

        training_coordinator_cls = _training_coordinator_cls()
        self.coordinator = training_coordinator_cls(self.config)
        if bool(self.config.get("service", {}).get("disable_train_runtime_env", True)):
            training_coordinator_cls.runtime_env = {}

        env_config = self.config.get("environment", {})
        self.coordinator.build_env(env_config)
        self.coordinator.build_algorithm()
        self._bind_algorithm_progress_callback()
        self.model_path = str(Path(self.config.get("training", {}).get("checkpoint_dir", "./checkpoints")) / "model.zip")

        if for_evaluation_only:
            api = _entry_service_api()
            model_path = self.config.get("model_path") or self.config.get("training", {}).get("model_path") or self.model_path
            if model_path:
                resolved_model_path = api["resolve_runtime_model_path"](self.config, model_path)
                self.coordinator.load_model(resolved_model_path)
                with self.lock:
                    self.snapshot_state.checkpoint_path = model_path

    def _bind_algorithm_progress_callback(self) -> None:
        if self.coordinator is None:
            return
        algorithm = getattr(self.coordinator, "algorithm", None)
        if algorithm is None:
            return
        callback = self._make_algorithm_progress_callback()
        setter = getattr(algorithm, "set_progress_callback", None)
        if callable(setter):
            setter(callback)
            return
        try:
            setattr(algorithm, "progress_callback", callback)
        except Exception:
            pass

    def _make_algorithm_progress_callback(self):
        def _callback(payload: Dict[str, Any]) -> None:
            if not isinstance(payload, dict):
                return
            stage = str(payload.get("stage") or "algorithm_progress").strip() or "algorithm_progress"
            message = str(payload.get("message") or "algorithm progress heartbeat").strip() or "algorithm progress heartbeat"
            extra = payload.get("extra")
            if not isinstance(extra, dict):
                extra = {
                    key: copy.deepcopy(value)
                    for key, value in payload.items()
                    if key not in {"stage", "message"}
                }
            normalized_extra = _safe_jsonable(extra) if extra else None
            with self.lock:
                latest_metrics = (
                    copy.deepcopy(self.snapshot_state.latest_metrics)
                    if isinstance(self.snapshot_state.latest_metrics, dict)
                    else {}
                )
                if normalized_extra is not None:
                    latest_metrics["algorithm_progress"] = normalized_extra
                self.snapshot_state.latest_metrics = latest_metrics or None
                self.snapshot_state.updated_at = _utc_now_iso()
            self._persist_snapshot()
            self._append_log(stage, message, normalized_extra)

        return _callback

    def _evaluate_with_current_session(self) -> Dict[str, Any]:
        api = _entry_service_api()
        assert self.coordinator is not None

        n_episodes = int(
            self.config.get("evaluation", {}).get(
                "num_episodes",
                self.config.get("training", {}).get("n_eval_episodes", 10),
            )
        )
        model_path = self.config.get("model_path") or self.model_path
        redis_reporter = api["EvaluateRedisReporter"](self.config, self.logger, job_id=self.job_id, task=self.task)
        step_trace_recorder = api["StepTraceRecorder"](self.config, task=self.task, job_id=self.job_id)
        redis_reporter.publish_started(model_path=model_path, n_episodes=n_episodes)
        combined_callback = api["_compose_episode_callbacks"](
            self._on_evaluate_episode,
            step_trace_recorder.publish_step if step_trace_recorder.enabled else None,
            redis_reporter.publish_step if redis_reporter.enabled else None,
        )
        try:
            raw_result = self.coordinator.evaluate(n_episodes=n_episodes, episode_callback=combined_callback)
            normalized = api["normalize_evaluation_result"](raw_result, self.config)
            self.coordinator.log_evaluation_metrics(normalized, step=self.current_iteration, prefix="eval")
        except Exception as exc:
            redis_reporter.publish_failed(exc)
            raise
        finally:
            step_trace_recorder.close()
        normalized["model_path"] = model_path
        normalized["step_trace_path"] = step_trace_recorder.output_path
        if normalized.get("step_trace_path") and not Path(str(normalized["step_trace_path"])).exists():
            normalized["step_trace_path"] = None
        step_trace_summary = step_trace_recorder.summary()
        step_trace_summary["path"] = normalized.get("step_trace_path")
        normalized["step_trace"] = step_trace_summary
        output_dir = Path(str(self.config.get("evaluation", {}).get("output_dir", "./evaluation")))
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "evaluation_results.json"
        output_path.write_text(json.dumps(api["to_jsonable"](normalized), indent=2), encoding="utf-8")
        normalized["output_path"] = output_path.as_posix()
        tensorboard_path = self.coordinator.tensorboard_path() if hasattr(self.coordinator, "tensorboard_path") else None
        if tensorboard_path and not Path(str(tensorboard_path)).exists():
            tensorboard_path = None
        normalized["tensorboard_path"] = tensorboard_path
        normalized = api["attach_experiment_config_record"](normalized, self.config)
        normalized = _maybe_export_tensorboard(self.config, normalized, logger=self.logger)
        normalized = _persist_artifact_index(self.config, normalized)
        redis_reporter.publish_completed(normalized)
        return normalized

    def _on_evaluate_episode(self, info: Dict[str, Any]) -> None:
        self._append_log(
            "evaluate_episode",
            "evaluation step completed",
            {
                "episode": int(info.get("episode", 0)),
                "step": int(info.get("step", 0)),
                "reward": float(info.get("reward", 0.0)),
                "done": bool(info.get("done", False)),
            },
        )

    def _save_checkpoint(self, stage: str) -> None:
        if self.coordinator is None:
            return
        checkpoint_path = self.model_path or str(
            Path(self.config.get("training", {}).get("checkpoint_dir", "./checkpoints")) / "model.zip"
        )
        self.coordinator.save_model(checkpoint_path)
        with self.lock:
            self.snapshot_state.checkpoint_path = checkpoint_path
            self.snapshot_state.updated_at = _utc_now_iso()
        self._persist_snapshot()
        self._append_log("checkpoint", f"checkpoint saved ({stage})", {"path": checkpoint_path})

    def _push_frame(self, frame: Dict[str, Any]) -> None:
        with self.lock:
            self.latest_frame = copy.deepcopy(frame)
            self.frames.append(copy.deepcopy(frame))
            self.frame_count += 1
            self.snapshot_state.updated_at = _utc_now_iso()

    def _append_log(self, stage: str, message: str, extra: Optional[Dict[str, Any]] = None) -> None:
        with self.lock:
            item: Dict[str, Any] = {
                "time": _utc_now_iso(),
                "stage": stage,
                "message": message,
            }
            if extra is not None:
                item["extra"] = copy.deepcopy(extra)
            self.logs.append(item)
            if len(self.logs) > JOB_LOG_MAX_LINES:
                del self.logs[: len(self.logs) - JOB_LOG_MAX_LINES]
        if self.job_store is not None:
            try:
                self.job_store.append_log(self.job_id, item)
            except Exception:
                pass

    def _publish_status(self, reason: str) -> None:
        self._persist_snapshot()
        if self.redis_publisher is None:
            return
        snapshot = self.snapshot_state.to_dict()
        event = _redis_api()["build_job_status_event"](
            job_id=self.job_id,
            task=self.task,
            status=str(snapshot.get("status", "")),
            message=str(snapshot.get("message", "")),
            seq=self.job_status_seq,
            reason=reason,
            snapshot=snapshot,
        )
        self.job_status_seq += 1
        self.redis_publisher.publish(event)


class RayJobManagerActor:
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self.lock = threading.RLock()
        self._warmup_state = {"entry_service": False, "redis": False}
        self.default_job_store = build_job_state_store(config)

    def _safe_limit(self, limit: int) -> int:
        return max(1, min(int(limit), 10000))

    def _safe_offset(self, offset: int) -> int:
        return max(0, min(int(offset), 1000000))

    def _resolve_job_id(self, job_id: str) -> str:
        requested = str(job_id or "").strip()
        if not requested:
            raise KeyError("job_id is empty")
        if requested in self.jobs:
            return requested
        matches = sorted(candidate for candidate in self.jobs.keys() if str(candidate).startswith(requested))
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise KeyError(
                f"job_id not found: {requested}. "
                "Use the full 32-character job id, or a unique prefix."
            )
        preview = ", ".join(matches[:5])
        extra = "" if len(matches) <= 5 else f", ... ({len(matches)} matches)"
        raise KeyError(
            f"job_id prefix is ambiguous: {requested}. "
            f"Matches: {preview}{extra}"
        )

    def _supports_resume(self, config: Dict[str, Any], task: str) -> bool:
        return bool(config.get("service", {}).get("task_options", {}).get(task, {}).get("supports_resume", False))

    def configure(self, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if isinstance(config, dict):
            store = build_job_state_store(config)
            if store is not None:
                self.default_job_store = store
        return {
            "job_store_enabled": self.default_job_store is not None,
            "job_store": self.default_job_store.signature() if self.default_job_store is not None else None,
        }

    def _record_store(self, record: Optional[Dict[str, Any]] = None):
        if isinstance(record, dict) and record.get("job_store") is not None:
            return record.get("job_store")
        return self.default_job_store

    def _persist_record_snapshot(self, record: Dict[str, Any]) -> None:
        store = self._record_store(record)
        if store is None:
            return
        try:
            store.persist_snapshot(copy.deepcopy(record.get("snapshot") or {}))
        except Exception:
            pass

    def _persist_record_log(self, record: Dict[str, Any], item: Dict[str, Any]) -> None:
        store = self._record_store(record)
        if store is None:
            return
        try:
            store.append_log(str(record.get("job_id") or ""), copy.deepcopy(item))
        except Exception:
            pass

    def _set_snapshot_pending_wait_state(self, snapshot: Dict[str, Any], config: Dict[str, Any]) -> None:
        metadata = snapshot.setdefault("metadata", {})
        metadata.update(_pending_wait_metadata(config))
        snapshot["message"] = "waiting for cluster resources to start managed job actor"
        snapshot["updated_at"] = _utc_now_iso()

    def _mark_record_actor_start_failed(
        self,
        record: Dict[str, Any],
        *,
        message: str,
        error: Dict[str, Any],
        publish_reason: str,
    ) -> None:
        snapshot = record["snapshot"]
        snapshot["status"] = JobStatus.FAILED.value
        snapshot["message"] = message
        snapshot["error"] = copy.deepcopy(error)
        snapshot["finished_at"] = _utc_now_iso()
        snapshot["updated_at"] = _utc_now_iso()
        snapshot.setdefault("metadata", {})
        snapshot["metadata"]["status_hint"] = str(error.get("message") or message)
        record["actor"] = None
        record["actor_start_ref"] = None
        self._append_record_log(record, "error", message, error)
        self._publish_record_status(record, publish_reason)

    def _build_pending_snapshot(self, job_id: str, task: str, config: Dict[str, Any]) -> Dict[str, Any]:
        experiment_record = config.get("__experiment_config_record__", {}) if isinstance(config, dict) else {}
        pending_wait = _pending_wait_metadata(config)
        snapshot = _build_job_snapshot(
            job_id=job_id,
            task=task,
            metadata={
                "ray_address": config.get("ray", {}).get("address"),
                "resources": copy.deepcopy(config.get("ray", {}).get("remote", {})),
                "pending_reason": "waiting_for_actor_start",
                "status_hint": "job submitted; waiting for Ray to start the managed job actor",
                "requested_actor_resources": copy.deepcopy(pending_wait.get("requested_actor_resources", {})),
                "resource_policy": copy.deepcopy(pending_wait.get("resource_policy", {})),
                "actor_start_timeout_seconds": pending_wait.get("actor_start_timeout_seconds", 0.0),
                "submitted_config": copy.deepcopy(experiment_record.get("submitted_config") or {}),
                "effective_config": copy.deepcopy(experiment_record.get("effective_config") or {}),
                "resolved_runtime": copy.deepcopy(experiment_record.get("resolved_runtime") or {}),
            },
            supports_resume=self._supports_resume(config, task),
        )
        snapshot.message = "job accepted and queued; waiting for cluster resources to start managed job actor"
        snapshot.updated_at = _utc_now_iso()
        return snapshot.to_dict()

    def _append_record_log(
        self,
        record: Dict[str, Any],
        stage: str,
        message: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        item: Dict[str, Any] = {
            "time": _utc_now_iso(),
            "stage": stage,
            "message": message,
        }
        if extra is not None:
            item["extra"] = copy.deepcopy(extra)
        record["logs"].append(item)
        if len(record["logs"]) > JOB_LOG_MAX_LINES:
            del record["logs"][: len(record["logs"]) - JOB_LOG_MAX_LINES]
        self._persist_record_log(record, item)

    def _refresh_progress_watchdog_state(self, record: Dict[str, Any], snapshot: Dict[str, Any]) -> None:
        state = record.setdefault("progress_watchdog", {})
        marker = (
            str(snapshot.get("status", "")).strip().lower(),
            snapshot.get("completed_iterations"),
            snapshot.get("total_iterations"),
            snapshot.get("progress_percent"),
        )
        if state.get("last_progress_marker") == marker:
            return
        state["last_progress_marker"] = copy.deepcopy(marker)
        state["last_progress_at_monotonic"] = time.monotonic()
        state["last_snapshot_updated_at"] = snapshot.get("updated_at")

    def _mark_record_progress_watchdog_timeout(
        self,
        record: Dict[str, Any],
        snapshot: Dict[str, Any],
        *,
        timeout_seconds: float,
        stalled_for_seconds: float,
    ):
        actor = record.get("actor")
        error = {
            "type": "progress_timeout",
            "message": (
                "managed job actor produced no observable progress before the progress watchdog timeout "
                f"({stalled_for_seconds:.1f}s >= {timeout_seconds:.1f}s)"
            ),
            "timeout_seconds": timeout_seconds,
            "stalled_for_seconds": round(stalled_for_seconds, 3),
            "completed_iterations": snapshot.get("completed_iterations"),
            "total_iterations": snapshot.get("total_iterations"),
        }
        snapshot["status"] = JobStatus.FAILED.value
        snapshot["message"] = "job failed: no progress observed before watchdog timeout"
        snapshot["error"] = error
        snapshot["finished_at"] = _utc_now_iso()
        snapshot["updated_at"] = _utc_now_iso()
        snapshot.setdefault("metadata", {})
        snapshot["metadata"]["status_hint"] = str(error["message"])
        record["snapshot"] = copy.deepcopy(snapshot)
        record["actor"] = None
        record["actor_start_ref"] = None
        self._append_record_log(
            record,
            "error",
            "progress watchdog timed out while waiting for job progress",
            error,
        )
        self._publish_record_status(record, "progress_watchdog_timeout")
        return actor

    def _maybe_mark_record_no_progress(self, record: Dict[str, Any], snapshot: Dict[str, Any]):
        timeout_seconds = _progress_watchdog_timeout_seconds(record.get("config"), task=record.get("task"))
        if timeout_seconds <= 0:
            return None
        status = str(snapshot.get("status", "")).strip().lower()
        if status != JobStatus.RUNNING.value:
            return None
        state = record.setdefault("progress_watchdog", {})
        last_progress_at = state.get("last_progress_at_monotonic")
        if not isinstance(last_progress_at, (int, float)):
            state["last_progress_at_monotonic"] = time.monotonic()
            return None
        stalled_for_seconds = max(0.0, time.monotonic() - float(last_progress_at))
        if stalled_for_seconds < timeout_seconds:
            return None
        return self._mark_record_progress_watchdog_timeout(
            record,
            snapshot,
            timeout_seconds=timeout_seconds,
            stalled_for_seconds=stalled_for_seconds,
        )

    def _sync_snapshot_from_actor(self, record: Dict[str, Any]) -> Dict[str, Any]:
        actor = record.get("actor")
        start_ref = record.get("actor_start_ref")
        if actor is None:
            return copy.deepcopy(record["snapshot"])
        timeout_seconds = _snapshot_sync_timeout_seconds(record.get("config"))
        try:
            snapshot_ref = start_ref if start_ref is not None else actor.snapshot.remote()
            ready, _ = ray.wait([snapshot_ref], timeout=timeout_seconds)
            if not ready:
                cached = copy.deepcopy(record["snapshot"])
                metadata = cached.setdefault("metadata", {})
                metadata["snapshot_source"] = "cache"
                metadata["snapshot_stale"] = True
                metadata.setdefault(
                    "status_hint",
                    (
                        "latest actor snapshot is not ready yet; "
                        f"returning cached status after waiting {timeout_seconds:.2f}s"
                    ),
                )
                return cached
            snapshot = ray.get(ready[0])
        except Exception as exc:
            snapshot = record["snapshot"]
            if start_ref is not None:
                cached = copy.deepcopy(snapshot)
                metadata = cached.setdefault("metadata", {})
                metadata["snapshot_source"] = "cache"
                metadata["snapshot_stale"] = True
                metadata.setdefault(
                    "status_hint",
                    "managed job actor is still starting; returning cached status until startup resolves",
                )
                return cached
            if str(snapshot.get("status", "")).lower() not in FINAL_JOB_STATUSES:
                self._mark_record_actor_start_failed(
                    record,
                    message="managed job actor became unavailable",
                    error={"type": type(exc).__name__, "message": str(exc)},
                    publish_reason="actor_unavailable",
                )
                snapshot = record["snapshot"]
            else:
                record["actor"] = None
                record["actor_start_ref"] = None
                self._persist_record_snapshot(record)
            return copy.deepcopy(snapshot)
        snapshot.setdefault("metadata", {})
        snapshot["metadata"]["snapshot_source"] = "actor"
        snapshot["metadata"]["snapshot_stale"] = False
        record["snapshot"] = copy.deepcopy(snapshot)
        record["actor_start_ref"] = None
        if str(snapshot.get("status", "")).lower() in FINAL_JOB_STATUSES:
            frame_limit = max(
                1,
                min(
                    int(
                        (
                            record.get("prepared_config", {})
                            .get("run", {})
                            .get("frame_buffer_size", 200)
                        )
                        or 200
                    ),
                    1000,
                ),
            )
            latest_frame_view = None
            frames_view = None
            try:
                latest_frame_view = ray.get(actor.latest_frame_view.remote())
            except Exception:
                latest_frame_view = None
            try:
                frames_view = ray.get(actor.frames_view.remote(frame_limit))
            except Exception:
                frames_view = None
            _record_frame_cache(
                record,
                latest_frame_view=latest_frame_view,
                frames_view=frames_view,
            )
            try:
                ray.kill(actor, no_restart=True)
            except Exception:
                pass
            record["actor"] = None
        self._persist_record_snapshot(record)
        return copy.deepcopy(snapshot)

    def _ensure_job_start_thread(self, job_id: str) -> None:
        with self.lock:
            record = self.jobs[job_id]
            start_thread = record.get("start_thread")
            if start_thread is not None and start_thread.is_alive():
                return
            if record.get("actor") is not None:
                return
            status = str(record["snapshot"].get("status", "")).lower()
            if status in {JobStatus.PAUSED.value, JobStatus.CANCELED.value, JobStatus.FAILED.value}:
                return
            start_thread = threading.Thread(target=self._start_job_actor_async, args=(job_id,), daemon=True)
            record["start_thread"] = start_thread
            start_thread.start()

    def _ensure_job_watch_thread(self, job_id: str) -> None:
        with self.lock:
            record = self.jobs.get(job_id)
            if record is None:
                return
            if record.get("actor") is None or record.get("actor_start_ref") is not None:
                return
            status = str(record.get("snapshot", {}).get("status", "")).lower()
            if status in FINAL_JOB_STATUSES:
                return
            watch_thread = record.get("watch_thread")
            if watch_thread is not None and watch_thread.is_alive():
                return
            watch_thread = threading.Thread(target=self._watch_job_actor_async, args=(job_id,), daemon=True)
            record["watch_thread"] = watch_thread
            watch_thread.start()

    def _watch_job_actor_async(self, job_id: str) -> None:
        while True:
            with self.lock:
                record = self.jobs.get(job_id)
                if record is None:
                    return
                if record.get("actor") is None or record.get("actor_start_ref") is not None:
                    return
                snapshot = self._sync_snapshot_from_actor(record)
                self._refresh_progress_watchdog_state(record, snapshot)
                status = str(snapshot.get("status", "")).lower()
                if status in FINAL_JOB_STATUSES:
                    return
                actor_to_kill = self._maybe_mark_record_no_progress(record, snapshot)
                if actor_to_kill is not None:
                    break
            time.sleep(ACTOR_MONITOR_POLL_INTERVAL_SECONDS)
        try:
            ray.kill(actor_to_kill, no_restart=True)
        except Exception:
            pass

    def _start_job_actor_async(self, job_id: str) -> None:
        actor = None
        try:
            with self.lock:
                record = self.jobs.get(job_id)
                if record is None:
                    return
                snapshot = record["snapshot"]
                if str(snapshot.get("status", "")).lower() in {
                    JobStatus.PAUSED.value,
                    JobStatus.CANCELED.value,
                    JobStatus.FAILED.value,
                }:
                    return
                config = copy.deepcopy(record["config"])
                prepared_config = (
                    copy.deepcopy(record.get("prepared_config"))
                    if isinstance(record.get("prepared_config"), dict)
                    else None
                )
                if prepared_config is not None:
                    config["__prepared_job_config__"] = prepared_config
                self._append_record_log(record, "queue", "job startup queued")

            ray_address = str(config.get("ray", {}).get("address") or "").strip() or None
            if not ray.is_initialized():
                rm.init_ray_connect(ray_address=ray_address, config=config if ray_address else None)

            delay_seconds = float(config.get("service", {}).get("test_actor_start_delay_seconds", 0.0) or 0.0)
            if delay_seconds > 0:
                time.sleep(delay_seconds)

            with self.lock:
                record = self.jobs.get(job_id)
                if record is None:
                    return
                snapshot = record["snapshot"]
                if str(snapshot.get("status", "")).lower() in {
                    JobStatus.PAUSED.value,
                    JobStatus.CANCELED.value,
                    JobStatus.FAILED.value,
                }:
                    return
                self._set_snapshot_pending_wait_state(snapshot, config)
                self._append_record_log(record, "queue", "creating managed job actor")

            task = _task_type_from_config(config)
            remote_cfg = config.get("ray", {}).get("remote", {})
            resource_policy = rm.describe_actor_resource_policy(config)
            actor_cls = ray.remote(ManagedJobActor)
            actor_options = dict(
                num_cpus=float(resource_policy.get("effective_num_cpus", remote_cfg.get("num_cpus_per_task", 1))),
                num_gpus=float(resource_policy.get("effective_num_gpus", remote_cfg.get("num_gpus_per_task", 0))),
                max_concurrency=16,
            )
            placement_resources = resource_policy.get("placement_resources", {})
            if isinstance(placement_resources, dict) and placement_resources:
                actor_options["resources"] = copy.deepcopy(placement_resources)
            actor_runtime_env = rm.build_packaged_actor_runtime_env(
                config,
                include_pip=rm._actor_runtime_env_should_include_pip(config),
            )
            if actor_runtime_env:
                actor_options["runtime_env"] = actor_runtime_env
            # In remote mode, omit runtime_env when no actor-specific override
            # exists so the managed job actor can inherit the detached
            # manager's runtime_env, including project workspaces packaged by
            # the submitting service/CLI process.

            actor = actor_cls.options(**actor_options).remote(job_id, config)
            start_ref = actor.start.remote()

            with self.lock:
                record = self.jobs.get(job_id)
                if record is None:
                    ray.kill(actor, no_restart=True)
                    return
                snapshot = record["snapshot"]
                if str(snapshot.get("status", "")).lower() in {
                    JobStatus.PAUSED.value,
                    JobStatus.CANCELED.value,
                    JobStatus.FAILED.value,
                }:
                    ray.kill(actor, no_restart=True)
                    return
                record["actor"] = actor
                record["actor_start_ref"] = start_ref
                self._set_snapshot_pending_wait_state(record["snapshot"], config)
                self._append_record_log(record, "queue", "managed job actor submitted to Ray scheduler")

            start_timeout_seconds = _actor_start_timeout_seconds(config)
            try:
                if start_timeout_seconds > 0:
                    started_snapshot = ray.get(start_ref, timeout=start_timeout_seconds)
                else:
                    started_snapshot = ray.get(start_ref)
            except ray.exceptions.GetTimeoutError:
                try:
                    ray.kill(actor, no_restart=True)
                except Exception:
                    pass
                with self.lock:
                    record = self.jobs.get(job_id)
                    if record is None:
                        return
                    snapshot = record["snapshot"]
                    if str(snapshot.get("status", "")).lower() in {
                        JobStatus.CANCELED.value,
                        JobStatus.PAUSED.value,
                        JobStatus.FAILED.value,
                    }:
                        return
                    pending_reason = snapshot.setdefault("metadata", {}).get("pending_reason") or "waiting_for_cluster_resources_or_actor_start"
                    self._mark_record_actor_start_failed(
                        record,
                        message="timed out waiting for resources to start managed job actor",
                        error={
                            "type": "resource_timeout",
                            "message": (
                                "managed job actor did not start before "
                                f"service.actor_start_timeout_seconds={start_timeout_seconds:.3f}"
                            ),
                            "pending_reason": pending_reason,
                            "timeout_seconds": start_timeout_seconds,
                        },
                        publish_reason="actor_start_timeout",
                    )
                return
            except Exception:
                raise

            with self.lock:
                record = self.jobs.get(job_id)
                if record is None:
                    ray.kill(actor, no_restart=True)
                    return
                record["snapshot"] = copy.deepcopy(started_snapshot)
                record["actor_start_ref"] = None
                record["snapshot"].setdefault("metadata", {})
                record["snapshot"]["metadata"].pop("pending_reason", None)
                self._refresh_progress_watchdog_state(record, record["snapshot"])
                self._append_record_log(
                    record,
                    "running",
                    "managed job actor started",
                    {"task": task},
                )
            self._ensure_job_watch_thread(job_id)
        except Exception as exc:
            with self.lock:
                record = self.jobs.get(job_id)
                if record is None:
                    return
                snapshot = record["snapshot"]
                if str(snapshot.get("status", "")).lower() in {
                    JobStatus.CANCELED.value,
                    JobStatus.PAUSED.value,
                }:
                    return
                self._mark_record_actor_start_failed(
                    record,
                    message="failed to start managed job actor",
                    error={"type": type(exc).__name__, "message": str(exc)},
                    publish_reason="actor_start_failed",
                )
            if actor is not None:
                try:
                    ray.kill(actor, no_restart=True)
                except Exception:
                    pass

    def submit_job(self, config: Dict[str, Any]) -> Dict[str, Any]:
        job_id = str(config.get("job_id") or uuid.uuid4().hex)
        task = _task_type_from_config(config)
        pending_config = copy.deepcopy(config)
        prepared_override = pending_config.pop("__prepared_job_config__", None)
        prepared_config = _prepare_job_config(pending_config, job_id, prepared_config=prepared_override)
        pending_snapshot = self._build_pending_snapshot(job_id, task, prepared_config)
        job_store = build_job_state_store(prepared_config) or self.default_job_store
        with self.lock:
            if job_id in self.jobs:
                raise ValueError(f"job_id already exists: {job_id}")
            self.jobs[job_id] = {
                "job_id": job_id,
                "task": task,
                "config": pending_config,
                "prepared_config": prepared_config,
                "snapshot": pending_snapshot,
                "actor": None,
                "actor_start_ref": None,
                "logs": [],
                "latest_frame": None,
                "frame_count": 0,
                "frames": [],
                "job_store": job_store,
                "start_thread": None,
                "watch_thread": None,
                "progress_watchdog": {},
                "job_status_seq": 0,
            }
            self._append_record_log(self.jobs[job_id], "submit", "job accepted")
            self._publish_record_status(self.jobs[job_id], "submitted")
            self._ensure_job_start_thread(job_id)
        return {
            "job_id": job_id,
            "task": task,
            "status": pending_snapshot["status"],
            "snapshot": pending_snapshot,
        }

    def _publish_record_status(self, record: Dict[str, Any], reason: str) -> None:
        self._persist_record_snapshot(record)
        publisher = _create_job_status_publisher_from_config(record.get("config") or {})
        if publisher is None:
            return
        snapshot = copy.deepcopy(record.get("snapshot") or {})
        seq = int(record.get("job_status_seq", 0))
        event = _redis_api()["build_job_status_event"](
            job_id=str(record.get("job_id") or snapshot.get("job_id") or ""),
            task=str(record.get("task") or snapshot.get("task") or ""),
            status=str(snapshot.get("status", "")),
            message=str(snapshot.get("message", "")),
            seq=seq,
            reason=reason,
            snapshot=snapshot,
        )
        record["job_status_seq"] = seq + 1
        publisher.publish(event)

    def get_job(self, job_id: str) -> Dict[str, Any]:
        try:
            resolved_job_id = self._resolve_job_id(job_id)
        except KeyError:
            store = self.default_job_store
            if store is None:
                raise
            return copy.deepcopy(store.get_snapshot(job_id))
        with self.lock:
            record = self.jobs[resolved_job_id]
            actor = record.get("actor")
            if actor is None:
                return copy.deepcopy(record["snapshot"])
        with self.lock:
            record = self.jobs[resolved_job_id]
            return self._sync_snapshot_from_actor(record)

    def _filtered_job_snapshots(
        self,
        *,
        status: Optional[str] = None,
        statuses: Optional[List[str]] = None,
        task: Optional[str] = None,
        tasks: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        normalized_statuses = set(_normalize_filter_values(status, statuses))
        normalized_tasks = set(_normalize_filter_values(task, tasks))
        items_by_job_id: Dict[str, Dict[str, Any]] = {}
        with self.lock:
            job_ids = list(self.jobs.keys())
        for job_id in job_ids:
            snapshot = self.get_job(job_id)
            if normalized_statuses and str(snapshot.get("status", "")).lower() not in normalized_statuses:
                continue
            if normalized_tasks and str(snapshot.get("task", "")).lower() not in normalized_tasks:
                continue
            items_by_job_id[str(snapshot.get("job_id"))] = snapshot
        if self.default_job_store is not None:
            try:
                persisted = self.default_job_store.list_jobs(
                    status=status,
                    statuses=statuses,
                    task=task,
                    tasks=tasks,
                    limit=10000,
                    offset=0,
                )
            except Exception:
                persisted = []
            for item in persisted:
                job_id = str(item.get("job_id") or "")
                if not job_id or job_id in items_by_job_id:
                    continue
                items_by_job_id[job_id] = item
        items = list(items_by_job_id.values())
        items.sort(key=lambda item: item.get("created_at", ""), reverse=True)
        return items

    def list_jobs(
        self,
        status: Optional[str] = None,
        *,
        statuses: Optional[List[str]] = None,
        task: Optional[str] = None,
        tasks: Optional[List[str]] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        items = self._filtered_job_snapshots(status=status, statuses=statuses, task=task, tasks=tasks)
        safe_limit = self._safe_limit(limit)
        safe_offset = self._safe_offset(offset)
        return items[safe_offset : safe_offset + safe_limit]

    def list_job_ids(
        self,
        status: Optional[str] = None,
        *,
        statuses: Optional[List[str]] = None,
        task: Optional[str] = None,
        tasks: Optional[List[str]] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Dict[str, Any]:
        items = self.list_jobs(
            status=status,
            statuses=statuses,
            task=task,
            tasks=tasks,
            limit=limit,
            offset=offset,
        )
        records = [
            {
                "job_id": item["job_id"],
                "jobId": item["jobId"],
                "task": item["task"],
                "status": item["status"],
                "created_at": item["created_at"],
                "updated_at": item["updated_at"],
                "createdAt": item["createdAt"],
                "updatedAt": item["updatedAt"],
            }
            for item in items
        ]
        return {
            "count": len(records),
            "ids": [item["job_id"] for item in records],
            "items": records,
        }

    def summarize_jobs(
        self,
        status: Optional[str] = None,
        *,
        statuses: Optional[List[str]] = None,
        task: Optional[str] = None,
        tasks: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        items = self._filtered_job_snapshots(status=status, statuses=statuses, task=task, tasks=tasks)
        by_status: Dict[str, int] = {}
        by_task: Dict[str, int] = {}
        active = 0
        final = 0
        for item in items:
            item_status = str(item.get("status", "")).lower()
            item_task = str(item.get("task", "")).lower()
            by_status[item_status] = by_status.get(item_status, 0) + 1
            by_task[item_task] = by_task.get(item_task, 0) + 1
            if item_status in {value.value for value in FINAL_JOB_STATUSES}:
                final += 1
            else:
                active += 1
        return {
            "count": len(items),
            "active": active,
            "final": final,
            "by_status": by_status,
            "by_task": by_task,
        }

    def get_jobs(self, job_ids: List[str]) -> Dict[str, Any]:
        items: List[Dict[str, Any]] = []
        missing_ids: List[str] = []
        for job_id in job_ids:
            try:
                items.append(self.get_job(job_id))
            except KeyError:
                missing_ids.append(job_id)
        return {
            "count": len(items),
            "items": items,
            "missing_ids": missing_ids,
        }

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        resolved_job_id = self._resolve_job_id(job_id)
        actor_to_kill = None
        result = None
        with self.lock:
            record = self.jobs[resolved_job_id]
            actor = record.get("actor")
            actor_start_ref = record.get("actor_start_ref")
            if actor is None or actor_start_ref is not None:
                snapshot = record["snapshot"]
                status = str(snapshot.get("status", "")).lower()
                if status not in {JobStatus.CANCELED.value, JobStatus.SUCCEEDED.value, JobStatus.FAILED.value}:
                    snapshot["status"] = JobStatus.CANCELED.value
                    snapshot["message"] = "job canceled before execution started"
                    snapshot["cancel_requested"] = True
                    snapshot["finished_at"] = _utc_now_iso()
                    snapshot["updated_at"] = _utc_now_iso()
                    record["actor_start_ref"] = None
                    record["actor"] = None
                    self._append_record_log(record, "cancel", snapshot["message"])
                    self._publish_record_status(record, "cancel_before_start")
                actor_to_kill = actor if actor_start_ref is not None else None
                result = copy.deepcopy(snapshot)
        if result is not None:
            if actor_to_kill is not None:
                try:
                    ray.kill(actor_to_kill, no_restart=True)
                except Exception:
                    pass
            return result
        if actor_to_kill is not None:
            try:
                ray.kill(actor_to_kill, no_restart=True)
            except Exception:
                pass
        return ray.get(actor.cancel.remote())

    def interrupt_job(self, job_id: str) -> Dict[str, Any]:
        resolved_job_id = self._resolve_job_id(job_id)
        actor_to_kill = None
        result = None
        with self.lock:
            record = self.jobs[resolved_job_id]
            actor = record.get("actor")
            actor_start_ref = record.get("actor_start_ref")
            if actor is None or actor_start_ref is not None:
                snapshot = record["snapshot"]
                status = str(snapshot.get("status", "")).lower()
                if status in {
                    JobStatus.SUBMITTED.value,
                    JobStatus.RUNNING.value,
                    JobStatus.PAUSING.value,
                } and bool(snapshot.get("supports_resume", False)):
                    snapshot["status"] = JobStatus.PAUSED.value
                    snapshot["message"] = "job paused before execution started"
                    snapshot["pause_requested"] = True
                    snapshot["updated_at"] = _utc_now_iso()
                    record["actor_start_ref"] = None
                    record["actor"] = None
                    self._append_record_log(record, "interrupt", snapshot["message"])
                    self._publish_record_status(record, "pause_before_start")
                elif status not in {
                    JobStatus.CANCELED.value,
                    JobStatus.SUCCEEDED.value,
                    JobStatus.FAILED.value,
                }:
                    snapshot["status"] = JobStatus.CANCELED.value
                    snapshot["message"] = "interrupt maps to cancel before execution started"
                    snapshot["cancel_requested"] = True
                    snapshot["finished_at"] = _utc_now_iso()
                    snapshot["updated_at"] = _utc_now_iso()
                    record["actor_start_ref"] = None
                    record["actor"] = None
                    self._append_record_log(record, "interrupt", snapshot["message"])
                    self._publish_record_status(record, "interrupt_cancel_before_start")
                actor_to_kill = actor if actor_start_ref is not None else None
                result = copy.deepcopy(snapshot)
        if result is not None:
            if actor_to_kill is not None:
                try:
                    ray.kill(actor_to_kill, no_restart=True)
                except Exception:
                    pass
            return result
        if actor_to_kill is not None:
            try:
                ray.kill(actor_to_kill, no_restart=True)
            except Exception:
                pass
        return ray.get(actor.interrupt.remote())

    def resume_job(self, job_id: str) -> Dict[str, Any]:
        resolved_job_id = self._resolve_job_id(job_id)
        with self.lock:
            record = self.jobs[resolved_job_id]
            actor = record.get("actor")
            if actor is None or record.get("actor_start_ref") is not None:
                snapshot = record["snapshot"]
                if str(snapshot.get("status", "")).lower() == JobStatus.PAUSED.value:
                    snapshot["status"] = JobStatus.SUBMITTED.value
                    snapshot["message"] = "job re-queued for execution"
                    snapshot["pause_requested"] = False
                    snapshot["updated_at"] = _utc_now_iso()
                    self._append_record_log(record, "resume", snapshot["message"])
                    self._publish_record_status(record, "resume_before_start")
                    self._ensure_job_start_thread(job_id)
                return copy.deepcopy(snapshot)
        return ray.get(actor.resume.remote())

    def get_logs(self, job_id: str, tail: int = 200) -> Dict[str, Any]:
        try:
            resolved_job_id = self._resolve_job_id(job_id)
        except KeyError:
            store = self.default_job_store
            if store is None:
                raise
            return copy.deepcopy(store.get_logs(job_id, tail))
        with self.lock:
            record = self.jobs[resolved_job_id]
            actor = record.get("actor")
            if actor is None or record.get("actor_start_ref") is not None:
                safe_tail = max(1, min(tail, JOB_LOG_MAX_LINES))
                items = record["logs"][-safe_tail:]
                return {
                    "job_id": resolved_job_id,
                    "status": record["snapshot"]["status"],
                    "total": len(record["logs"]),
                    "tail": safe_tail,
                    "items": copy.deepcopy(items),
                }
        return ray.get(actor.get_logs.remote(tail))

    def get_latest_frame(self, job_id: str) -> Dict[str, Any]:
        resolved_job_id = self._resolve_job_id(job_id)
        with self.lock:
            record = self.jobs[resolved_job_id]
            actor = record.get("actor")
            if actor is None or record.get("actor_start_ref") is not None:
                return {
                    "jobId": resolved_job_id,
                    "status": record["snapshot"]["status"],
                    "frameCount": int(record.get("frame_count", 0) or 0),
                    "frame": copy.deepcopy(record.get("latest_frame")),
                }
        return ray.get(actor.latest_frame_view.remote())

    def get_frames(self, job_id: str, limit: int = 100) -> Dict[str, Any]:
        resolved_job_id = self._resolve_job_id(job_id)
        with self.lock:
            record = self.jobs[resolved_job_id]
            actor = record.get("actor")
            if actor is None or record.get("actor_start_ref") is not None:
                safe_limit = max(1, min(limit, 1000))
                return {
                    "jobId": resolved_job_id,
                    "status": record["snapshot"]["status"],
                    "frameCount": int(record.get("frame_count", 0) or 0),
                    "items": copy.deepcopy(record.get("frames", []))[-safe_limit:],
                }
        return ray.get(actor.frames_view.remote(limit))

    def delete_job(self, job_id: str) -> Dict[str, Any]:
        try:
            resolved_job_id = self._resolve_job_id(job_id)
        except KeyError:
            if self.default_job_store is not None:
                return self.default_job_store.delete_job(job_id)
            raise
        with self.lock:
            record = self.jobs.pop(resolved_job_id)
            actor = record.get("actor")
            actor_start_ref = record.get("actor_start_ref")
            snapshot = copy.deepcopy(record["snapshot"])
        if actor is not None and actor_start_ref is None:
            try:
                snapshot = ray.get(actor.snapshot.remote())
            except Exception:
                snapshot = copy.deepcopy(record["snapshot"])
        if actor is not None:
            try:
                ray.kill(actor, no_restart=True)
            except Exception:
                pass
        return {"job_id": resolved_job_id, "deleted": True, "snapshot": snapshot}

    def reset(self) -> bool:
        with self.lock:
            records = list(self.jobs.values())
            self.jobs = {}
        for record in records:
            actor = record.get("actor")
            if actor is None:
                continue
            try:
                ray.kill(actor, no_restart=True)
            except Exception:
                pass
        return True

    def warmup(self) -> Dict[str, Any]:
        _entry_service_api()
        self._warmup_state["entry_service"] = True
        _redis_api()
        self._warmup_state["redis"] = True
        payload = copy.deepcopy(self._warmup_state)
        payload["code_version"] = MANAGER_CODE_VERSION
        payload["job_store"] = self.default_job_store.signature() if self.default_job_store is not None else None
        return payload


class JobServiceClient:
    uses_detached_manager = True

    def __init__(
        self,
        manager,
        *,
        ray_address: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        manager_config: Optional[Dict[str, Any]] = None,
        ray_context: Optional[Any] = None,
    ):
        self.manager = manager
        self.ray_address = ray_address
        self.config = copy.deepcopy(config) if isinstance(config, dict) else config
        self.manager_config = copy.deepcopy(manager_config) if isinstance(manager_config, dict) else manager_config
        self.ray_context = ray_context

    def _should_refresh_manager(self, exc: Exception) -> bool:
        text = str(exc)
        return (
            "Can't find actor" in text
            or "actor is dead" in text
            or "different cluster" in text
            or "Expected str or bytes" in text
            or "deserialize_and_register_actor_handle" in text
            or "too many positional arguments" in text
            or "missing a required argument" in text
            or "python path '" in text
            or "not found in remote workspace" in text
            or "No module named 'src" in text
            or "manager code version mismatch" in text
        )

    def _validate_manager(self, manager) -> None:
        with self._ray_context_scope():
            resolved_manager = manager
            if self.ray_address:
                resolved_manager = ray.get_actor(MANAGER_NAME, namespace=MANAGER_NAMESPACE)
            warmup = getattr(manager, "warmup", None)
            if warmup is None:
                return
            payload = ray.get(resolved_manager.warmup.remote())
            if self.ray_address:
                remote_version = payload.get("code_version") if isinstance(payload, dict) else None
                if remote_version != MANAGER_CODE_VERSION:
                    raise RuntimeError(
                        f"manager code version mismatch: local={MANAGER_CODE_VERSION} remote={remote_version}"
                    )
            if isinstance(self.manager_config, dict):
                configure = getattr(resolved_manager, "configure", None)
                if configure is not None:
                    ray.get(configure.remote(self.manager_config))

    def _wait_for_manager_ready(self, manager):
        deadline = time.time() + _manager_ready_timeout_seconds(self.config)
        last_exc: Optional[Exception] = None
        current_manager = manager
        while True:
            try:
                self._validate_manager(current_manager)
                return current_manager
            except Exception as exc:
                last_exc = exc
                if not self._should_refresh_manager(exc):
                    raise
                if time.time() >= deadline:
                    raise
                with self._ray_context_scope():
                    try:
                        current_manager = ray.get_actor(MANAGER_NAME, namespace=MANAGER_NAMESPACE)
                    except ValueError:
                        pass
                time.sleep(ACTOR_START_POLL_INTERVAL_SECONDS)
                continue
        if last_exc is not None:
            raise last_exc

    def _ray_context_scope(self):
        if self.ray_context is None:
            return nullcontext()
        return self.ray_context

    def _delete_manager_with_current_context(self) -> None:
        if not self.ray_address:
            return
        with self._ray_context_scope():
            try:
                manager = ray.get_actor(MANAGER_NAME, namespace=MANAGER_NAMESPACE)
            except ValueError:
                return
            try:
                ray.kill(manager, no_restart=True)
            except AttributeError as exc:
                if "core_worker" not in str(exc):
                    raise
                try:
                    ray.get(manager.__ray_terminate__.remote())
                except ray.exceptions.ActorDiedError:
                    pass

    def _refresh_manager(self) -> None:
        with _RAY_CLIENT_OP_LOCK:
            if self.ray_context is None:
                rm.init_ray_connect(ray_address=self.ray_address, config=self.manager_config)
            else:
                with self._ray_context_scope():
                    manager = _get_or_create_manager_actor(config=self.manager_config, ray_address=self.ray_address)
            if self.ray_context is None:
                manager = _get_or_create_manager_actor(config=self.manager_config, ray_address=self.ray_address)
            try:
                manager = self._wait_for_manager_ready(manager)
            except Exception as exc:
                if not self.ray_address or not self._should_refresh_manager(exc):
                    raise
                if self.ray_context is None:
                    delete_manager_actor(ray_address=self.ray_address, config=self.manager_config)
                    manager = _get_or_create_manager_actor(config=self.manager_config, ray_address=self.ray_address)
                else:
                    self._delete_manager_with_current_context()
                    with self._ray_context_scope():
                        manager = _get_or_create_manager_actor(config=self.manager_config, ray_address=self.ray_address)
                manager = self._wait_for_manager_ready(manager)
            self.manager = manager

    def _worker_ready(self) -> bool:
        with self._ray_context_scope():
            if not ray.is_initialized():
                return False
            try:
                return getattr(ray._private.worker.global_worker, "core_worker", None) is not None
            except Exception:
                return False

    def _call(self, method_name: str, *args, **kwargs):
        with _RAY_CLIENT_OP_LOCK:
            if self.manager is None:
                self._refresh_manager()
            else:
                try:
                    self._validate_manager(self.manager)
                except Exception as exc:
                    if not self._should_refresh_manager(exc):
                        raise
                    self._refresh_manager()
            with self._ray_context_scope():
                method = getattr(self.manager, method_name)
                try:
                    return ray.get(method.remote(*args, **kwargs))
                except Exception as exc:
                    if isinstance(exc, RayTaskError) and "KeyError" in str(exc):
                        cause = getattr(exc, "cause", None)
                        if isinstance(cause, KeyError):
                            raise KeyError(str(cause).strip("'")) from None
                    if not self._should_refresh_manager(exc):
                        raise
            self._refresh_manager()
            with self._ray_context_scope():
                method = getattr(self.manager, method_name)
                try:
                    return ray.get(method.remote(*args, **kwargs))
                except Exception as exc:
                    if isinstance(exc, RayTaskError) and "KeyError" in str(exc):
                        cause = getattr(exc, "cause", None)
                        if isinstance(cause, KeyError):
                            raise KeyError(str(cause).strip("'")) from None
                    raise

    def submit_job(self, config: Dict[str, Any]) -> Dict[str, Any]:
        return self._call("submit_job", config)

    def get_job(self, job_id: str) -> JobSnapshot:
        return job_snapshot_from_dict(self._call("get_job", job_id))

    def list_jobs(
        self,
        status: Optional[str] = None,
        *,
        statuses: Optional[List[str]] = None,
        task: Optional[str] = None,
        tasks: Optional[List[str]] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[JobSnapshot]:
        items = self._call(
            "list_jobs",
            status=status,
            statuses=statuses,
            task=task,
            tasks=tasks,
            limit=limit,
            offset=offset,
        )
        return [job_snapshot_from_dict(item) for item in items]

    def list_job_ids(
        self,
        status: Optional[str] = None,
        *,
        statuses: Optional[List[str]] = None,
        task: Optional[str] = None,
        tasks: Optional[List[str]] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Dict[str, Any]:
        return self._call(
            "list_job_ids",
            status=status,
            statuses=statuses,
            task=task,
            tasks=tasks,
            limit=limit,
            offset=offset,
        )

    def summarize_jobs(
        self,
        status: Optional[str] = None,
        *,
        statuses: Optional[List[str]] = None,
        task: Optional[str] = None,
        tasks: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        return self._call(
            "summarize_jobs",
            status=status,
            statuses=statuses,
            task=task,
            tasks=tasks,
        )

    def get_jobs(self, job_ids: List[str]) -> Dict[str, Any]:
        return self._call("get_jobs", job_ids)

    def cancel_job(self, job_id: str) -> JobSnapshot:
        return job_snapshot_from_dict(self._call("cancel_job", job_id))

    def interrupt_job(self, job_id: str) -> JobSnapshot:
        return job_snapshot_from_dict(self._call("interrupt_job", job_id))

    def resume_job(self, job_id: str) -> JobSnapshot:
        return job_snapshot_from_dict(self._call("resume_job", job_id))

    def delete_job(self, job_id: str) -> Dict[str, Any]:
        return self._call("delete_job", job_id)

    def get_logs(self, job_id: str, tail: int = 200) -> Dict[str, Any]:
        return self._call("get_logs", job_id, tail)

    def get_latest_frame(self, job_id: str) -> Dict[str, Any]:
        return self._call("get_latest_frame", job_id)

    def get_frames(self, job_id: str, limit: int = 100) -> Dict[str, Any]:
        return self._call("get_frames", job_id, limit)

    def reset(self) -> bool:
        if not ray.is_initialized():
            return True
        try:
            self.manager = ray.get_actor(MANAGER_NAME, namespace=MANAGER_NAMESPACE)
        except ValueError:
            return True
        return self._call("reset")

    def warmup(self) -> Dict[str, Any]:
        return self._call("warmup")

    def close(self) -> None:
        disconnect = getattr(self.ray_context, "disconnect", None)
        if callable(disconnect):
            disconnect()


class LocalJobServiceClient:
    uses_detached_manager = False

    def __init__(
        self,
        manager,
        *,
        ray_address: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.manager = manager
        self.ray_address = ray_address
        self.config = copy.deepcopy(config) if isinstance(config, dict) else config

    def submit_job(self, config: Dict[str, Any]) -> Dict[str, Any]:
        return self.manager.submit_job(config)

    def get_job(self, job_id: str) -> JobSnapshot:
        return job_snapshot_from_dict(self.manager.get_job(job_id))

    def list_jobs(
        self,
        status: Optional[str] = None,
        *,
        statuses: Optional[List[str]] = None,
        task: Optional[str] = None,
        tasks: Optional[List[str]] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[JobSnapshot]:
        items = self.manager.list_jobs(
            status=status,
            statuses=statuses,
            task=task,
            tasks=tasks,
            limit=limit,
            offset=offset,
        )
        return [job_snapshot_from_dict(item) for item in items]

    def list_job_ids(
        self,
        status: Optional[str] = None,
        *,
        statuses: Optional[List[str]] = None,
        task: Optional[str] = None,
        tasks: Optional[List[str]] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Dict[str, Any]:
        return self.manager.list_job_ids(
            status=status,
            statuses=statuses,
            task=task,
            tasks=tasks,
            limit=limit,
            offset=offset,
        )

    def summarize_jobs(
        self,
        status: Optional[str] = None,
        *,
        statuses: Optional[List[str]] = None,
        task: Optional[str] = None,
        tasks: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        return self.manager.summarize_jobs(
            status=status,
            statuses=statuses,
            task=task,
            tasks=tasks,
        )

    def get_jobs(self, job_ids: List[str]) -> Dict[str, Any]:
        return self.manager.get_jobs(job_ids)

    def cancel_job(self, job_id: str) -> JobSnapshot:
        return job_snapshot_from_dict(self.manager.cancel_job(job_id))

    def interrupt_job(self, job_id: str) -> JobSnapshot:
        return job_snapshot_from_dict(self.manager.interrupt_job(job_id))

    def resume_job(self, job_id: str) -> JobSnapshot:
        return job_snapshot_from_dict(self.manager.resume_job(job_id))

    def delete_job(self, job_id: str) -> Dict[str, Any]:
        return self.manager.delete_job(job_id)

    def get_logs(self, job_id: str, tail: int = 200) -> Dict[str, Any]:
        return self.manager.get_logs(job_id, tail)

    def get_latest_frame(self, job_id: str) -> Dict[str, Any]:
        return self.manager.get_latest_frame(job_id)

    def get_frames(self, job_id: str, limit: int = 100) -> Dict[str, Any]:
        return self.manager.get_frames(job_id, limit)

    def reset(self) -> bool:
        return self.manager.reset()

    def warmup(self) -> Dict[str, Any]:
        return self.manager.warmup()

    def close(self) -> None:
        return None


def _get_or_create_local_manager(config: Optional[Dict[str, Any]] = None) -> RayJobManagerActor:
    global _LOCAL_MANAGER_INSTANCE
    with _LOCAL_MANAGER_LOCK:
        if _LOCAL_MANAGER_INSTANCE is None:
            _LOCAL_MANAGER_INSTANCE = RayJobManagerActor(config=config)
        elif isinstance(config, dict):
            _LOCAL_MANAGER_INSTANCE.configure(config)
        return _LOCAL_MANAGER_INSTANCE


def _get_or_create_manager_actor(
    config: Optional[Dict[str, Any]] = None,
    *,
    ray_address: Optional[str] = None,
):
    try:
        return ray.get_actor(MANAGER_NAME, namespace=MANAGER_NAMESPACE)
    except ValueError:
        actor_options: Dict[str, Any] = dict(
            name=MANAGER_NAME,
            namespace=MANAGER_NAMESPACE,
            lifetime="detached",
            max_concurrency=16,
        )
        actor_runtime_env = rm.build_manager_actor_runtime_env(config, ray_address=ray_address)
        if actor_runtime_env:
            actor_options["runtime_env"] = actor_runtime_env
        return ray.remote(RayJobManagerActor).options(**actor_options).remote(config)


def get_job_service_client(
    ray_address: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Any:
    manager_config = _manager_connection_config(config)
    if uses_ray_jobs_api_backend(ray_address=ray_address, config=config):
        from src.service.ray_jobs_api import RayJobsAPIClient

        _ensure_jobs_api_backend_supported(ray_address=ray_address, config=config)
        return RayJobsAPIClient(ray_address=str(ray_address or "").strip(), config=config)
    if not ray_address:
        with _RAY_CLIENT_OP_LOCK:
            rm.init_ray_connect(ray_address=None, config=None)
        return LocalJobServiceClient(_get_or_create_local_manager(config), ray_address=None, config=config)
    allow_multiple_connections = threading.current_thread() is not threading.main_thread()
    with _RAY_CLIENT_OP_LOCK:
        ray_context = rm.init_ray_connect(
            ray_address=ray_address,
            config=manager_config,
            allow_multiple=allow_multiple_connections,
        )
        manager = _get_or_create_manager_actor(config=manager_config, ray_address=ray_address)
    return JobServiceClient(
        manager,
        ray_address=ray_address,
        config=config,
        manager_config=manager_config,
        ray_context=ray_context if allow_multiple_connections else None,
    )


def delete_manager_actor(ray_address: Optional[str] = None, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    global _LOCAL_MANAGER_INSTANCE
    if not ray_address:
        with _LOCAL_MANAGER_LOCK:
            manager = _LOCAL_MANAGER_INSTANCE
            _LOCAL_MANAGER_INSTANCE = None
        if manager is None:
            return {
                "name": MANAGER_NAME,
                "namespace": MANAGER_NAMESPACE,
                "found": False,
                "deleted": False,
            }
        try:
            manager.reset()
        except Exception:
            pass
        return {
            "name": MANAGER_NAME,
            "namespace": MANAGER_NAMESPACE,
            "found": True,
            "deleted": True,
        }
    allow_multiple_connections = threading.current_thread() is not threading.main_thread()
    with _RAY_CLIENT_OP_LOCK:
        ray_context = rm.init_ray_connect(
            ray_address=ray_address,
            config=config,
            allow_multiple=allow_multiple_connections,
        )
        context_scope = ray_context if allow_multiple_connections and ray_context is not None else nullcontext()
        with context_scope:
            try:
                manager = ray.get_actor(MANAGER_NAME, namespace=MANAGER_NAMESPACE)
            except ValueError:
                return {
                    "name": MANAGER_NAME,
                    "namespace": MANAGER_NAMESPACE,
                    "found": False,
                    "deleted": False,
                }

            try:
                ray.kill(manager, no_restart=True)
            except AttributeError as exc:
                # Some Ray client-mode combinations can surface a local worker compatibility
                # error here. Fall back to terminating the actor via its remote method.
                if "core_worker" not in str(exc):
                    raise
                try:
                    ray.get(manager.__ray_terminate__.remote())
                except ray.exceptions.ActorDiedError:
                    pass
            return {
                "name": MANAGER_NAME,
                "namespace": MANAGER_NAMESPACE,
                "found": True,
                "deleted": True,
            }
