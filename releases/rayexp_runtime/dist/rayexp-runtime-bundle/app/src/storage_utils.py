from __future__ import annotations

import copy
import json
import tempfile
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from src.http_file_storage import (
    HTTPFileStorageClient,
    create_directory_bundle,
    join_remote_path,
    normalize_remote_path,
)
from src.object_storage import (
    OBJECT_STORAGE_BACKENDS,
    ObjectStorageClient,
    build_object_storage_uri,
    join_object_key,
    normalize_object_key,
)


HTTP_FILE_SERVER_BACKENDS = {"http", "http_file_server", "file_server_http"}
EXPERIMENT_RECORD_KEY = "__experiment_config_record__"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _project_root_from_config(config: Dict[str, Any]) -> Optional[Path]:
    runtime_extensions = config.get("runtime_extensions", {}) if isinstance(config, dict) else {}
    workspaces = runtime_extensions.get("workspaces", []) if isinstance(runtime_extensions, dict) else []
    for workspace in workspaces:
        if not isinstance(workspace, dict):
            continue
        uri = workspace.get("uri") or workspace.get("path")
        if not isinstance(uri, str) or not uri.strip():
            continue
        parsed = urllib.parse.urlparse(uri)
        if parsed.scheme == "file":
            try:
                return Path(urllib.request.url2pathname(parsed.path)).resolve()
            except Exception:
                continue
        if not parsed.scheme:
            candidate = Path(uri).expanduser()
            if candidate.is_absolute():
                return candidate.resolve()
    return None


def _project_relative_path_text(value: Any, project_root: Optional[Path]) -> Any:
    if project_root is None or not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return value
    if "://" in text:
        return value
    try:
        candidate = Path(text).expanduser()
    except Exception:
        return value
    if not candidate.is_absolute():
        return value
    try:
        relative = candidate.resolve().relative_to(project_root)
    except Exception:
        return value
    relative_text = relative.as_posix()
    return "." if relative_text in {"", "."} else f"./{relative_text}"


def _relativize_project_paths(data: Any, project_root: Optional[Path]) -> Any:
    if project_root is None:
        return copy.deepcopy(data)
    if isinstance(data, dict):
        return {str(key): _relativize_project_paths(value, project_root) for key, value in data.items()}
    if isinstance(data, list):
        return [_relativize_project_paths(item, project_root) for item in data]
    return _project_relative_path_text(data, project_root)


def ensure_job_id(config: Dict[str, Any], *, prefix: Optional[str] = None) -> str:
    job_id = config.get("job_id")
    if job_id:
        return str(job_id)

    task = str(config.get("task", "task")).strip().lower()
    prefix_value = str(prefix or "sync")
    generated = f"{prefix_value}-{task}-{uuid.uuid4().hex[:12]}"
    config["job_id"] = generated
    return generated


def _storage_backend(config: Dict[str, Any]) -> str:
    storage_cfg = config.setdefault("storage", {})
    return str(storage_cfg.get("backend", "filesystem")).strip().lower()


def _build_http_storage_layout(config: Dict[str, Any], storage_cfg: Dict[str, Any]) -> Dict[str, Any]:
    root_dir_raw = storage_cfg.get("root_dir") or storage_cfg.get("remote_root_dir") or storage_cfg.get("base_dir")
    if not root_dir_raw:
        raise ValueError("http_file_server storage requires storage.root_dir as the remote root path")

    file_server_cfg = storage_cfg.get("file_server", {}) if isinstance(storage_cfg.get("file_server"), dict) else {}
    base_url = file_server_cfg.get("base_url") or storage_cfg.get("base_url")
    if not base_url:
        raise ValueError("http_file_server storage requires storage.file_server.base_url")

    task = str(config.get("task", "train")).strip().lower()
    job_id = ensure_job_id(config)

    remote_root_dir = normalize_remote_path(root_dir_raw)
    remote_job_root = join_remote_path(remote_root_dir, "jobs", job_id)
    remote_task_root = join_remote_path(remote_job_root, task)
    remote_service_log_dir = join_remote_path(remote_task_root, "logs", "service")
    remote_coordinator_log_dir = join_remote_path(remote_task_root, "logs", "coordinator")
    remote_tensorboard_path = join_remote_path(remote_task_root, "logs", "tensorboard.bundle.zip")
    remote_training_history_path = join_remote_path(remote_task_root, "logs", "coordinator", "training_history.json")
    remote_checkpoint_dir = join_remote_path(remote_task_root, "checkpoints")
    remote_evaluation_output_dir = join_remote_path(remote_task_root, "evaluation")
    remote_evaluation_step_trace_path = join_remote_path(remote_evaluation_output_dir, "evaluation_steps.jsonl")
    remote_artifact_index_path = join_remote_path(remote_task_root, "artifact_index.json")

    local_root_raw = (
        storage_cfg.get("local_cache_dir")
        or storage_cfg.get("staging_dir")
        or (Path(tempfile.gettempdir()) / "rayrl_http_storage")
    )
    local_root = Path(str(local_root_raw)).expanduser().resolve()
    local_job_root = local_root / "jobs" / job_id
    local_task_root = local_job_root / task
    local_service_log_dir = local_task_root / "logs" / "service"
    local_coordinator_log_dir = local_task_root / "logs" / "coordinator"
    local_tensorboard_dir = local_task_root / "logs" / "tensorboard"
    local_training_history_path = local_coordinator_log_dir / "training_history.json"
    local_checkpoint_dir = local_task_root / "checkpoints"
    local_evaluation_output_dir = local_task_root / "evaluation"
    local_evaluation_step_trace_path = local_evaluation_output_dir / "evaluation_steps.jsonl"
    local_artifact_index_path = local_task_root / "artifact_index.json"
    download_cache_dir = local_task_root / ".downloads"

    for directory in {
        local_root,
        local_job_root,
        local_task_root,
        local_service_log_dir,
        local_coordinator_log_dir,
        download_cache_dir,
    }:
        directory.mkdir(parents=True, exist_ok=True)

    logging_cfg = config.setdefault("logging", {})
    logging_cfg["dir"] = local_service_log_dir.as_posix()
    logging_cfg.setdefault("level", "INFO")
    logging_cfg["file"] = f"{task}.log"
    logging_cfg.setdefault("name", f"HydraRayRL.{job_id}.{task}")

    training_cfg = config.setdefault("training", {})
    training_cfg["log_dir"] = local_coordinator_log_dir.as_posix()
    if training_cfg.get("tensorboard_log") is True:
        local_tensorboard_dir.mkdir(parents=True, exist_ok=True)
        training_cfg["tensorboard_log"] = local_tensorboard_dir.as_posix()

    if task in {"train", "train_and_evaluate"}:
        local_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        training_cfg["checkpoint_dir"] = local_checkpoint_dir.as_posix()

    if task in {"evaluate", "train_and_evaluate"}:
        local_evaluation_output_dir.mkdir(parents=True, exist_ok=True)
        config.setdefault("evaluation", {})["output_dir"] = local_evaluation_output_dir.as_posix()

    client = HTTPFileStorageClient(base_url)
    storage_cfg["resolved"] = {
        "backend": "http_file_server",
        "root_dir": remote_root_dir,
        "job_root": remote_job_root,
        "task_root": remote_task_root,
        "local_root_dir": local_root.as_posix(),
        "local_job_root": local_job_root.as_posix(),
        "local_task_root": local_task_root.as_posix(),
        "service_log_dir": local_service_log_dir.as_posix(),
        "service_log_path": (local_service_log_dir / f"{task}.log").as_posix(),
        "coordinator_log_dir": local_coordinator_log_dir.as_posix(),
        "coordinator_log_path": (local_coordinator_log_dir / "training.log").as_posix(),
        "tensorboard_dir": local_tensorboard_dir.as_posix(),
        "training_history_path": local_training_history_path.as_posix(),
        "checkpoint_dir": local_checkpoint_dir.as_posix(),
        "model_path": (local_checkpoint_dir / "model.zip").as_posix(),
        "evaluation_output_dir": local_evaluation_output_dir.as_posix(),
        "evaluation_results_path": (local_evaluation_output_dir / "evaluation_results.json").as_posix(),
        "evaluation_step_trace_path": local_evaluation_step_trace_path.as_posix(),
        "artifact_index_path": local_artifact_index_path.as_posix(),
        "download_cache_dir": download_cache_dir.as_posix(),
        "remote_service_log_dir": remote_service_log_dir,
        "remote_service_log_path": join_remote_path(remote_service_log_dir, f"{task}.log"),
        "remote_coordinator_log_dir": remote_coordinator_log_dir,
        "remote_coordinator_log_path": join_remote_path(remote_coordinator_log_dir, "training.log"),
        "remote_tensorboard_path": remote_tensorboard_path,
        "remote_training_history_path": remote_training_history_path,
        "remote_checkpoint_dir": remote_checkpoint_dir,
        "remote_model_path": join_remote_path(remote_checkpoint_dir, "model.zip"),
        "remote_evaluation_output_dir": remote_evaluation_output_dir,
        "remote_evaluation_results_path": join_remote_path(remote_evaluation_output_dir, "evaluation_results.json"),
        "remote_evaluation_step_trace_path": remote_evaluation_step_trace_path,
        "remote_artifact_index_path": remote_artifact_index_path,
        "file_server_base_url": client.base_url,
        "service_log_url": client.build_download_url(join_remote_path(remote_service_log_dir, f"{task}.log")),
        "coordinator_log_url": client.build_download_url(join_remote_path(remote_coordinator_log_dir, "training.log")),
        "tensorboard_url": client.build_download_url(remote_tensorboard_path),
        "training_history_url": client.build_download_url(remote_training_history_path),
        "model_url": client.build_download_url(join_remote_path(remote_checkpoint_dir, "model.zip")),
        "evaluation_results_url": client.build_download_url(
            join_remote_path(remote_evaluation_output_dir, "evaluation_results.json")
        ),
        "evaluation_step_trace_url": client.build_download_url(remote_evaluation_step_trace_path),
        "artifact_index_url": client.build_download_url(remote_artifact_index_path),
        "nfs": copy.deepcopy(storage_cfg.get("nfs", {})) if isinstance(storage_cfg.get("nfs"), dict) else {},
    }
    return config


def _build_object_storage_layout(config: Dict[str, Any], storage_cfg: Dict[str, Any]) -> Dict[str, Any]:
    bucket = str(storage_cfg.get("bucket") or "").strip()
    if not bucket:
        raise ValueError("object storage requires storage.bucket")

    root_dir_raw = storage_cfg.get("root_dir") or storage_cfg.get("remote_root_dir") or storage_cfg.get("base_dir") or ""
    root_prefix = normalize_object_key(root_dir_raw)
    task = str(config.get("task", "train")).strip().lower()
    job_id = ensure_job_id(config)

    remote_job_root_key = join_object_key(root_prefix, "jobs", job_id)
    remote_task_root_key = join_object_key(remote_job_root_key, task)
    remote_service_log_key = join_object_key(remote_task_root_key, "logs", "service", f"{task}.log")
    remote_coordinator_log_key = join_object_key(remote_task_root_key, "logs", "coordinator", "training.log")
    remote_tensorboard_key = join_object_key(remote_task_root_key, "logs", "tensorboard.bundle.zip")
    remote_training_history_key = join_object_key(remote_task_root_key, "logs", "coordinator", "training_history.json")
    remote_model_key = join_object_key(remote_task_root_key, "checkpoints", "model.zip")
    remote_evaluation_results_key = join_object_key(remote_task_root_key, "evaluation", "evaluation_results.json")
    remote_evaluation_step_trace_key = join_object_key(remote_task_root_key, "evaluation", "evaluation_steps.jsonl")
    remote_artifact_index_key = join_object_key(remote_task_root_key, "artifact_index.json")

    local_root_raw = (
        storage_cfg.get("local_cache_dir")
        or storage_cfg.get("staging_dir")
        or (Path(tempfile.gettempdir()) / "rayrl_object_storage")
    )
    local_root = Path(str(local_root_raw)).expanduser().resolve()
    local_job_root = local_root / "jobs" / job_id
    local_task_root = local_job_root / task
    local_service_log_dir = local_task_root / "logs" / "service"
    local_coordinator_log_dir = local_task_root / "logs" / "coordinator"
    local_tensorboard_dir = local_task_root / "logs" / "tensorboard"
    local_training_history_path = local_coordinator_log_dir / "training_history.json"
    local_checkpoint_dir = local_task_root / "checkpoints"
    local_evaluation_output_dir = local_task_root / "evaluation"
    local_evaluation_step_trace_path = local_evaluation_output_dir / "evaluation_steps.jsonl"
    local_artifact_index_path = local_task_root / "artifact_index.json"
    download_cache_dir = local_task_root / ".downloads"

    for directory in {
        local_root,
        local_job_root,
        local_task_root,
        local_service_log_dir,
        local_coordinator_log_dir,
        download_cache_dir,
    }:
        directory.mkdir(parents=True, exist_ok=True)

    logging_cfg = config.setdefault("logging", {})
    logging_cfg["dir"] = local_service_log_dir.as_posix()
    logging_cfg.setdefault("level", "INFO")
    logging_cfg["file"] = f"{task}.log"
    logging_cfg.setdefault("name", f"HydraRayRL.{job_id}.{task}")

    training_cfg = config.setdefault("training", {})
    training_cfg["log_dir"] = local_coordinator_log_dir.as_posix()
    if training_cfg.get("tensorboard_log") is True:
        local_tensorboard_dir.mkdir(parents=True, exist_ok=True)
        training_cfg["tensorboard_log"] = local_tensorboard_dir.as_posix()

    if task in {"train", "train_and_evaluate"}:
        local_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        training_cfg["checkpoint_dir"] = local_checkpoint_dir.as_posix()

    if task in {"evaluate", "train_and_evaluate"}:
        local_evaluation_output_dir.mkdir(parents=True, exist_ok=True)
        config.setdefault("evaluation", {})["output_dir"] = local_evaluation_output_dir.as_posix()

    client = ObjectStorageClient.from_storage_config(storage_cfg)
    storage_cfg["resolved"] = {
        "backend": str(storage_cfg.get("backend") or "s3").strip().lower(),
        "bucket": bucket,
        "root_prefix": root_prefix,
        "root_dir": build_object_storage_uri(bucket, root_prefix),
        "job_root": build_object_storage_uri(bucket, remote_job_root_key),
        "task_root": build_object_storage_uri(bucket, remote_task_root_key),
        "local_root_dir": local_root.as_posix(),
        "local_job_root": local_job_root.as_posix(),
        "local_task_root": local_task_root.as_posix(),
        "service_log_dir": local_service_log_dir.as_posix(),
        "service_log_path": (local_service_log_dir / f"{task}.log").as_posix(),
        "coordinator_log_dir": local_coordinator_log_dir.as_posix(),
        "coordinator_log_path": (local_coordinator_log_dir / "training.log").as_posix(),
        "tensorboard_dir": local_tensorboard_dir.as_posix(),
        "training_history_path": local_training_history_path.as_posix(),
        "checkpoint_dir": local_checkpoint_dir.as_posix(),
        "model_path": (local_checkpoint_dir / "model.zip").as_posix(),
        "evaluation_output_dir": local_evaluation_output_dir.as_posix(),
        "evaluation_results_path": (local_evaluation_output_dir / "evaluation_results.json").as_posix(),
        "evaluation_step_trace_path": local_evaluation_step_trace_path.as_posix(),
        "artifact_index_path": local_artifact_index_path.as_posix(),
        "download_cache_dir": download_cache_dir.as_posix(),
        "remote_service_log_key": remote_service_log_key,
        "remote_coordinator_log_key": remote_coordinator_log_key,
        "remote_tensorboard_key": remote_tensorboard_key,
        "remote_training_history_key": remote_training_history_key,
        "remote_model_key": remote_model_key,
        "remote_evaluation_results_key": remote_evaluation_results_key,
        "remote_evaluation_step_trace_key": remote_evaluation_step_trace_key,
        "remote_artifact_index_key": remote_artifact_index_key,
        "service_log_uri": build_object_storage_uri(bucket, remote_service_log_key),
        "coordinator_log_uri": build_object_storage_uri(bucket, remote_coordinator_log_key),
        "tensorboard_uri": build_object_storage_uri(bucket, remote_tensorboard_key),
        "training_history_uri": build_object_storage_uri(bucket, remote_training_history_key),
        "model_uri": build_object_storage_uri(bucket, remote_model_key),
        "evaluation_results_uri": build_object_storage_uri(bucket, remote_evaluation_results_key),
        "evaluation_step_trace_uri": build_object_storage_uri(bucket, remote_evaluation_step_trace_key),
        "artifact_index_uri": build_object_storage_uri(bucket, remote_artifact_index_key),
        "endpoint_url": client.endpoint_url,
        "presign_expiration_s": client.presign_expiration_s,
        "nfs": copy.deepcopy(storage_cfg.get("nfs", {})) if isinstance(storage_cfg.get("nfs"), dict) else {},
    }
    return config


def apply_storage_layout(config: Dict[str, Any]) -> Dict[str, Any]:
    storage_cfg = config.setdefault("storage", {})
    storage_cfg.setdefault("enabled", False)
    if not bool(storage_cfg.get("enabled", False)):
        return config

    backend = _storage_backend(config)
    if backend in HTTP_FILE_SERVER_BACKENDS:
        return _build_http_storage_layout(config, storage_cfg)
    if backend in OBJECT_STORAGE_BACKENDS:
        return _build_object_storage_layout(config, storage_cfg)

    root_dir_raw = storage_cfg.get("root_dir") or storage_cfg.get("base_dir")
    if not root_dir_raw:
        raise ValueError("storage.enabled=true requires storage.root_dir")

    task = str(config.get("task", "train")).strip().lower()
    job_id = ensure_job_id(config)
    root_dir = Path(str(root_dir_raw)).expanduser().resolve()
    job_root = root_dir / "jobs" / job_id
    task_root = job_root / task
    service_log_dir = task_root / "logs" / "service"
    coordinator_log_dir = task_root / "logs" / "coordinator"
    tensorboard_dir = task_root / "logs" / "tensorboard"
    training_history_path = coordinator_log_dir / "training_history.json"
    checkpoint_dir = task_root / "checkpoints"
    evaluation_output_dir = task_root / "evaluation"
    evaluation_step_trace_path = evaluation_output_dir / "evaluation_steps.jsonl"
    artifact_index_path = task_root / "artifact_index.json"

    for directory in {root_dir, job_root, task_root, service_log_dir, coordinator_log_dir}:
        directory.mkdir(parents=True, exist_ok=True)

    logging_cfg = config.setdefault("logging", {})
    logging_cfg["dir"] = service_log_dir.as_posix()
    logging_cfg.setdefault("level", "INFO")
    logging_cfg["file"] = f"{task}.log"
    logging_cfg.setdefault("name", f"HydraRayRL.{job_id}.{task}")

    training_cfg = config.setdefault("training", {})
    training_cfg["log_dir"] = coordinator_log_dir.as_posix()
    if training_cfg.get("tensorboard_log") is True:
        tensorboard_dir.mkdir(parents=True, exist_ok=True)
        training_cfg["tensorboard_log"] = tensorboard_dir.as_posix()

    if task in {"train", "train_and_evaluate"}:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        training_cfg["checkpoint_dir"] = checkpoint_dir.as_posix()

    if task in {"evaluate", "train_and_evaluate"}:
        evaluation_output_dir.mkdir(parents=True, exist_ok=True)
        config.setdefault("evaluation", {})["output_dir"] = evaluation_output_dir.as_posix()

    storage_cfg["resolved"] = {
        "root_dir": root_dir.as_posix(),
        "job_root": job_root.as_posix(),
        "task_root": task_root.as_posix(),
        "service_log_dir": service_log_dir.as_posix(),
        "service_log_path": (service_log_dir / f"{task}.log").as_posix(),
        "coordinator_log_dir": coordinator_log_dir.as_posix(),
        "coordinator_log_path": (coordinator_log_dir / "training.log").as_posix(),
        "tensorboard_dir": tensorboard_dir.as_posix(),
        "training_history_path": training_history_path.as_posix(),
        "checkpoint_dir": checkpoint_dir.as_posix(),
        "model_path": (checkpoint_dir / "model.zip").as_posix(),
        "evaluation_output_dir": evaluation_output_dir.as_posix(),
        "evaluation_results_path": (evaluation_output_dir / "evaluation_results.json").as_posix(),
        "evaluation_step_trace_path": evaluation_step_trace_path.as_posix(),
        "artifact_index_path": artifact_index_path.as_posix(),
        "backend": backend,
        "nfs": copy.deepcopy(storage_cfg.get("nfs", {})) if isinstance(storage_cfg.get("nfs"), dict) else {},
    }
    return config


def _existing_local_path(value: Any) -> Optional[Path]:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.startswith("http://") or text.startswith("https://"):
        return None
    path = Path(text).expanduser()
    return path if path.exists() else None


def _prepare_upload_source(local_path: Path) -> Path:
    source = local_path.expanduser().resolve()
    if source.is_file():
        return source
    if source.is_dir():
        archive_dir = source.parent / ".http_uploads"
        archive_dir.mkdir(parents=True, exist_ok=True)
        archive_path = archive_dir / f"{source.name}.bundle.zip"
        create_directory_bundle(source, archive_path)
        return archive_path
    raise FileNotFoundError(f"artifact source not found: {source}")


def _build_http_artifact_index(config: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    storage_cfg = config.get("storage", {})
    resolved = storage_cfg.get("resolved", {})
    task = str(config.get("task", "train")).strip().lower()
    experiment_record = result.get("submitted_config") and {
        "submitted": result.get("submitted_config"),
        "effective": result.get("effective_config"),
        "resolvedRuntime": result.get("resolved_runtime"),
    }
    if not experiment_record:
        hidden_record = config.get(EXPERIMENT_RECORD_KEY) if isinstance(config.get(EXPERIMENT_RECORD_KEY), dict) else {}
        experiment_record = {
            "submitted": hidden_record.get("submitted_config"),
            "effective": hidden_record.get("effective_config"),
            "resolvedRuntime": hidden_record.get("resolved_runtime"),
        }
    evaluation_output_path = result.get("output_path")
    if not evaluation_output_path and isinstance(result.get("evaluation_results"), dict):
        evaluation_output_path = result.get("evaluation_results", {}).get("output_path")
    tensorboard_path = result.get("tensorboard_path")
    training_history_path = result.get("training_history_path")
    step_trace_path = result.get("step_trace_path")
    has_checkpoint = bool(result.get("checkpoint_path") or result.get("model_path"))
    has_evaluation_output = bool(evaluation_output_path)
    has_tensorboard = bool(tensorboard_path)
    has_training_history = bool(training_history_path)
    has_step_trace = bool(step_trace_path)
    return {
        "schemaVersion": 1,
        "jobId": str(config.get("job_id", "")),
        "task": task,
        "createdAt": _utc_now_iso(),
        "storage": {
            "enabled": bool(storage_cfg.get("enabled", False)),
            "backend": resolved.get("backend", "http_file_server"),
            "rootDir": resolved.get("root_dir"),
            "jobRoot": resolved.get("job_root"),
            "taskRoot": resolved.get("task_root"),
            "fileServerBaseUrl": resolved.get("file_server_base_url"),
            "nfs": copy.deepcopy(resolved.get("nfs", {})),
        },
        "artifacts": {
            "serviceLogDir": resolved.get("remote_service_log_dir"),
            "serviceLogPath": resolved.get("service_log_url"),
            "coordinatorLogDir": resolved.get("remote_coordinator_log_dir"),
            "coordinatorLogPath": resolved.get("coordinator_log_url"),
            "checkpointDir": resolved.get("remote_checkpoint_dir") if has_checkpoint else None,
            "checkpointPath": result.get("checkpoint_path") if has_checkpoint else None,
            "modelPath": (result.get("model_path") or config.get("model_path") or resolved.get("model_url")) if has_checkpoint else None,
            "evaluationOutputDir": resolved.get("remote_evaluation_output_dir") if has_evaluation_output else None,
            "evaluationResultsPath": evaluation_output_path if has_evaluation_output else None,
            "tensorboardPath": tensorboard_path if has_tensorboard else None,
            "trainingHistoryPath": training_history_path if has_training_history else None,
            "stepTracePath": step_trace_path if has_step_trace else None,
            "artifactIndexPath": result.get("artifact_index_path") or resolved.get("artifact_index_url"),
        },
        "source": {
            "modelPath": config.get("model_path"),
        },
        "config": copy.deepcopy(experiment_record),
    }


def _build_object_storage_artifact_index(config: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    storage_cfg = config.get("storage", {})
    resolved = storage_cfg.get("resolved", {})
    task = str(config.get("task", "train")).strip().lower()
    experiment_record = result.get("submitted_config") and {
        "submitted": result.get("submitted_config"),
        "effective": result.get("effective_config"),
        "resolvedRuntime": result.get("resolved_runtime"),
    }
    if not experiment_record:
        hidden_record = config.get(EXPERIMENT_RECORD_KEY) if isinstance(config.get(EXPERIMENT_RECORD_KEY), dict) else {}
        experiment_record = {
            "submitted": hidden_record.get("submitted_config"),
            "effective": hidden_record.get("effective_config"),
            "resolvedRuntime": hidden_record.get("resolved_runtime"),
        }
    evaluation_output_path = result.get("output_path")
    if not evaluation_output_path and isinstance(result.get("evaluation_results"), dict):
        evaluation_output_path = result.get("evaluation_results", {}).get("output_path")
    tensorboard_path = result.get("tensorboard_path")
    training_history_path = result.get("training_history_path")
    step_trace_path = result.get("step_trace_path")
    has_checkpoint = bool(result.get("checkpoint_path") or result.get("model_path"))
    has_evaluation_output = bool(evaluation_output_path)
    has_tensorboard = bool(tensorboard_path)
    has_training_history = bool(training_history_path)
    has_step_trace = bool(step_trace_path)
    return {
        "schemaVersion": 1,
        "jobId": str(config.get("job_id", "")),
        "task": task,
        "createdAt": _utc_now_iso(),
        "storage": {
            "enabled": bool(storage_cfg.get("enabled", False)),
            "backend": resolved.get("backend", "s3"),
            "bucket": resolved.get("bucket"),
            "rootDir": resolved.get("root_dir"),
            "jobRoot": resolved.get("job_root"),
            "taskRoot": resolved.get("task_root"),
            "endpointUrl": resolved.get("endpoint_url"),
            "nfs": copy.deepcopy(resolved.get("nfs", {})),
        },
        "artifacts": {
            "serviceLogPath": resolved.get("service_log_url") or resolved.get("service_log_uri"),
            "coordinatorLogPath": resolved.get("coordinator_log_url") or resolved.get("coordinator_log_uri"),
            "checkpointPath": result.get("checkpoint_path") if has_checkpoint else None,
            "modelPath": (
                result.get("model_path")
                or config.get("model_path")
                or resolved.get("model_url")
                or resolved.get("model_uri")
            )
            if has_checkpoint
            else None,
            "evaluationResultsPath": (
                evaluation_output_path
                if has_evaluation_output
                else None
            ),
            "tensorboardPath": tensorboard_path if has_tensorboard else None,
            "trainingHistoryPath": training_history_path if has_training_history else None,
            "stepTracePath": step_trace_path if has_step_trace else None,
            "artifactIndexPath": result.get("artifact_index_path") or resolved.get("artifact_index_url") or resolved.get("artifact_index_uri"),
        },
        "source": {
            "modelPath": config.get("model_path"),
        },
        "config": copy.deepcopy(experiment_record),
    }


def build_artifact_index(config: Dict[str, Any], result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    storage_cfg = config.get("storage", {})
    resolved = storage_cfg.get("resolved", {}) if isinstance(storage_cfg, dict) else {}
    if not resolved:
        return None

    if str(resolved.get("backend", "")).lower() in HTTP_FILE_SERVER_BACKENDS:
        return _build_http_artifact_index(config, result)
    if str(resolved.get("backend", "")).lower() in OBJECT_STORAGE_BACKENDS:
        return _build_object_storage_artifact_index(config, result)

    task = str(config.get("task", "train")).strip().lower()
    experiment_record = result.get("submitted_config") and {
        "submitted": result.get("submitted_config"),
        "effective": result.get("effective_config"),
        "resolvedRuntime": result.get("resolved_runtime"),
    }
    if not experiment_record:
        hidden_record = config.get(EXPERIMENT_RECORD_KEY) if isinstance(config.get(EXPERIMENT_RECORD_KEY), dict) else {}
        experiment_record = {
            "submitted": hidden_record.get("submitted_config"),
            "effective": hidden_record.get("effective_config"),
            "resolvedRuntime": hidden_record.get("resolved_runtime"),
        }
    evaluation_output_path = result.get("output_path")
    if not evaluation_output_path and isinstance(result.get("evaluation_results"), dict):
        evaluation_output_path = result.get("evaluation_results", {}).get("output_path")
    tensorboard_path = result.get("tensorboard_path")
    training_history_path = result.get("training_history_path")
    step_trace_path = result.get("step_trace_path")
    has_checkpoint = bool(result.get("checkpoint_path") or result.get("model_path"))
    has_evaluation_output = bool(evaluation_output_path)
    has_tensorboard = bool(tensorboard_path)
    has_training_history = bool(training_history_path)
    has_step_trace = bool(step_trace_path)
    artifact_index = {
        "schemaVersion": 1,
        "jobId": str(config.get("job_id", "")),
        "task": task,
        "createdAt": _utc_now_iso(),
        "storage": {
            "enabled": bool(storage_cfg.get("enabled", False)),
            "backend": resolved.get("backend", "filesystem"),
            "rootDir": resolved.get("root_dir"),
            "jobRoot": resolved.get("job_root"),
            "taskRoot": resolved.get("task_root"),
            "nfs": copy.deepcopy(resolved.get("nfs", {})),
        },
        "artifacts": {
            "serviceLogDir": resolved.get("service_log_dir"),
            "serviceLogPath": resolved.get("service_log_path"),
            "coordinatorLogDir": resolved.get("coordinator_log_dir"),
            "coordinatorLogPath": resolved.get("coordinator_log_path"),
            "checkpointDir": resolved.get("checkpoint_dir") if has_checkpoint else None,
            "checkpointPath": result.get("checkpoint_path") if has_checkpoint else None,
            "modelPath": (result.get("model_path") or config.get("model_path") or resolved.get("model_path")) if has_checkpoint else None,
            "evaluationOutputDir": resolved.get("evaluation_output_dir") if has_evaluation_output else None,
            "evaluationResultsPath": evaluation_output_path if has_evaluation_output else None,
            "tensorboardPath": tensorboard_path if has_tensorboard else None,
            "trainingHistoryPath": training_history_path if has_training_history else None,
            "stepTracePath": step_trace_path if has_step_trace else None,
        },
        "source": {
            "modelPath": config.get("model_path"),
        },
        "config": copy.deepcopy(experiment_record),
    }
    return _relativize_project_paths(artifact_index, _project_root_from_config(config))


def _persist_http_artifact_index(config: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    storage_cfg = config.get("storage", {})
    resolved = storage_cfg.get("resolved", {})
    client = HTTPFileStorageClient(resolved["file_server_base_url"])
    task = str(config.get("task", "train")).strip().lower()

    service_log_path = _existing_local_path(resolved.get("service_log_path"))
    if service_log_path is not None:
        client.upload_file(_prepare_upload_source(service_log_path), resolved["remote_service_log_path"])

    coordinator_log_path = _existing_local_path(resolved.get("coordinator_log_path"))
    if coordinator_log_path is not None:
        client.upload_file(_prepare_upload_source(coordinator_log_path), resolved["remote_coordinator_log_path"])

    tensorboard_source = _existing_local_path(result.get("tensorboard_path"))
    if tensorboard_source is not None:
        client.upload_file(_prepare_upload_source(tensorboard_source), resolved["remote_tensorboard_path"])
        result["tensorboard_path"] = resolved["tensorboard_url"]

    training_history_source = _existing_local_path(result.get("training_history_path"))
    if training_history_source is not None:
        client.upload_file(_prepare_upload_source(training_history_source), resolved["remote_training_history_path"])
        result["training_history_path"] = resolved["training_history_url"]

    if task in {"train", "train_and_evaluate"}:
        model_source = _existing_local_path(result.get("checkpoint_path")) or _existing_local_path(result.get("model_path"))
        if model_source is not None:
            client.upload_file(_prepare_upload_source(model_source), resolved["remote_model_path"])
            model_url = resolved["model_url"]
            result["checkpoint_path"] = model_url
            result["model_path"] = model_url

    if task in {"evaluate", "train_and_evaluate"}:
        output_source = _existing_local_path(result.get("output_path"))
        if output_source is not None:
            client.upload_file(_prepare_upload_source(output_source), resolved["remote_evaluation_results_path"])
            result["output_path"] = resolved["evaluation_results_url"]
        step_trace_source = _existing_local_path(result.get("step_trace_path"))
        if step_trace_source is not None:
            client.upload_file(_prepare_upload_source(step_trace_source), resolved["remote_evaluation_step_trace_path"])
            result["step_trace_path"] = resolved["evaluation_step_trace_url"]

    artifact_index = build_artifact_index(config, result)
    assert artifact_index is not None

    local_index_path = Path(str(resolved["artifact_index_path"]))
    local_index_path.parent.mkdir(parents=True, exist_ok=True)
    local_index_path.write_text(json.dumps(artifact_index, indent=2, ensure_ascii=False), encoding="utf-8")
    client.upload_file(_prepare_upload_source(local_index_path), resolved["remote_artifact_index_path"])

    result["artifact_index"] = artifact_index
    result["artifact_index_path"] = resolved["artifact_index_url"]
    return _relativize_project_paths(result, _project_root_from_config(config))


def _persist_object_storage_artifact_index(config: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    storage_cfg = config.get("storage", {})
    resolved = storage_cfg.get("resolved", {})
    bucket = str(resolved.get("bucket") or "").strip()
    client = ObjectStorageClient.from_storage_config(storage_cfg)
    task = str(config.get("task", "train")).strip().lower()

    def _upload_and_resolve(local_source: Any, *, remote_key_field: str, remote_uri_field: str) -> Optional[str]:
        source = _existing_local_path(local_source)
        if source is None:
            return None
        upload = client.upload_file(_prepare_upload_source(source), bucket, resolved[remote_key_field])
        uri = str(upload.get("uri") or resolved.get(remote_uri_field) or "").strip()
        try:
            return client.presign_get_url(bucket, resolved[remote_key_field])
        except Exception:
            return uri

    service_log_url = _upload_and_resolve(resolved.get("service_log_path"), remote_key_field="remote_service_log_key", remote_uri_field="service_log_uri")
    if service_log_url:
        resolved["service_log_url"] = service_log_url
    coordinator_log_url = _upload_and_resolve(
        resolved.get("coordinator_log_path"),
        remote_key_field="remote_coordinator_log_key",
        remote_uri_field="coordinator_log_uri",
    )
    if coordinator_log_url:
        resolved["coordinator_log_url"] = coordinator_log_url
    tensorboard_url = _upload_and_resolve(
        result.get("tensorboard_path"),
        remote_key_field="remote_tensorboard_key",
        remote_uri_field="tensorboard_uri",
    )
    if tensorboard_url:
        resolved["tensorboard_url"] = tensorboard_url
        result["tensorboard_path"] = tensorboard_url
    training_history_url = _upload_and_resolve(
        result.get("training_history_path"),
        remote_key_field="remote_training_history_key",
        remote_uri_field="training_history_uri",
    )
    if training_history_url:
        resolved["training_history_url"] = training_history_url
        result["training_history_path"] = training_history_url

    if task in {"train", "train_and_evaluate"}:
        model_url = _upload_and_resolve(
            result.get("checkpoint_path") or result.get("model_path"),
            remote_key_field="remote_model_key",
            remote_uri_field="model_uri",
        )
        if model_url:
            resolved["model_url"] = model_url
            result["checkpoint_path"] = model_url
            result["model_path"] = model_url

    if task in {"evaluate", "train_and_evaluate"}:
        output_url = _upload_and_resolve(
            result.get("output_path"),
            remote_key_field="remote_evaluation_results_key",
            remote_uri_field="evaluation_results_uri",
        )
        if output_url:
            resolved["evaluation_results_url"] = output_url
            result["output_path"] = output_url
        step_trace_url = _upload_and_resolve(
            result.get("step_trace_path"),
            remote_key_field="remote_evaluation_step_trace_key",
            remote_uri_field="evaluation_step_trace_uri",
        )
        if step_trace_url:
            resolved["evaluation_step_trace_url"] = step_trace_url
            result["step_trace_path"] = step_trace_url

    artifact_index = build_artifact_index(config, result)
    assert artifact_index is not None

    local_index_path = Path(str(resolved["artifact_index_path"]))
    local_index_path.parent.mkdir(parents=True, exist_ok=True)
    local_index_path.write_text(json.dumps(artifact_index, indent=2, ensure_ascii=False), encoding="utf-8")
    client.upload_file(_prepare_upload_source(local_index_path), bucket, resolved["remote_artifact_index_key"])
    try:
        artifact_index_path = client.presign_get_url(bucket, resolved["remote_artifact_index_key"])
    except Exception:
        artifact_index_path = str(resolved.get("artifact_index_uri"))

    result["artifact_index"] = artifact_index
    result["artifact_index_path"] = artifact_index_path
    return _relativize_project_paths(result, _project_root_from_config(config))


def persist_artifact_index(config: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    artifact_index = build_artifact_index(config, result)
    if artifact_index is None:
        return result

    resolved = config.get("storage", {}).get("resolved", {})
    backend = str(resolved.get("backend", "filesystem")).strip().lower()
    if backend in HTTP_FILE_SERVER_BACKENDS:
        return _persist_http_artifact_index(config, result)
    if backend in OBJECT_STORAGE_BACKENDS:
        return _persist_object_storage_artifact_index(config, result)

    artifact_index_path = Path(str(resolved["artifact_index_path"]))
    artifact_index_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_index_path.write_text(json.dumps(artifact_index, indent=2, ensure_ascii=False), encoding="utf-8")

    result["artifact_index"] = artifact_index
    result["artifact_index_path"] = artifact_index_path.as_posix()
    return _relativize_project_paths(result, _project_root_from_config(config))
