from __future__ import annotations

import copy
import json
import math
from urllib.parse import urlparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.service import get_job_service_client
from src.service.interfaces import JobStatus, job_snapshot_from_dict
from src.service.job_state_store import build_job_state_store, resolve_job_store_config
from src.application.services.artifact_service import ArtifactService
from src.application.services.config_service import ConfigService
from src.application.services.plan_execution_service import PlanExecutionService
from src.application.services.project_service import ProjectService
from src.application.services.raw_config_service import RawConfigExecutionService
from src.application.services.result_view_service import filter_job_result_payload
from src.application.services.runtime_service import RuntimeService
from src.application.services.step_trace_service import (
    materialize_step_trace_source,
    read_step_trace_records,
    resolve_project_path,
    result_step_trace_path,
)
from src.util.yaml_util import load_config_to_dict
from src.service.ray_job_manager import uses_ray_jobs_api_backend


class JobBackendAdapter:
    @staticmethod
    def _is_ray_jobs_api_backend(ray_address: Optional[str], config: Optional[Dict[str, Any]]) -> bool:
        return uses_ray_jobs_api_backend(ray_address=ray_address, config=config)

    @staticmethod
    def _snapshot_from_store(config: Optional[Dict[str, Any]], job_id: str):
        if not isinstance(config, dict):
            return None
        try:
            store = build_job_state_store(config)
        except Exception:
            return None
        if store is None:
            return None
        try:
            payload = store.get_snapshot(job_id)
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        try:
            return job_snapshot_from_dict(payload)
        except Exception:
            return None

    @staticmethod
    def _logs_from_store(config: Optional[Dict[str, Any]], job_id: str, tail: int = 200) -> Optional[Dict[str, Any]]:
        if not isinstance(config, dict):
            return None
        try:
            store = build_job_state_store(config)
        except Exception:
            return None
        if store is None:
            return None
        try:
            return copy.deepcopy(store.get_logs(job_id, tail=tail))
        except Exception:
            return None

    @staticmethod
    def _coerce_int(value: Any) -> Optional[int]:
        if value is None or value == "":
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _coerce_float(value: Any) -> Optional[float]:
        if value is None or value == "":
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @classmethod
    def _infer_total_iterations(cls, metadata: Dict[str, Any], result: Dict[str, Any]) -> Optional[int]:
        candidate = cls._coerce_int(result.get("total_iterations"))
        if candidate is not None and candidate > 0:
            return candidate
        effective_config = metadata.get("effective_config") if isinstance(metadata.get("effective_config"), dict) else {}
        training_cfg = effective_config.get("training") if isinstance(effective_config.get("training"), dict) else {}
        explicit_iterations = cls._coerce_int(training_cfg.get("training_iterations"))
        if explicit_iterations is not None and explicit_iterations > 0:
            return explicit_iterations
        rllib_cfg = training_cfg.get("rllib") if isinstance(training_cfg.get("rllib"), dict) else {}
        train_batch_size = cls._coerce_int(rllib_cfg.get("train_batch_size") or training_cfg.get("train_batch_size"))
        if train_batch_size is None or train_batch_size <= 0:
            n_steps = cls._coerce_int(training_cfg.get("n_steps")) or 200
            n_envs = cls._coerce_int(rllib_cfg.get("num_env_runners")) or cls._coerce_int(training_cfg.get("n_envs")) or 1
            train_batch_size = max(1, n_steps * max(1, n_envs))
        total_timesteps = cls._coerce_int(training_cfg.get("total_timesteps"))
        if total_timesteps is None or total_timesteps <= 0:
            return None
        return max(1, int(math.ceil(total_timesteps / max(1, train_batch_size))))

    @classmethod
    def _infer_completed_iterations(cls, metadata: Dict[str, Any], result: Dict[str, Any]) -> Optional[int]:
        candidate = cls._coerce_int(result.get("completed_iterations"))
        if candidate is not None and candidate >= 0:
            return candidate
        effective_config = metadata.get("effective_config") if isinstance(metadata.get("effective_config"), dict) else {}
        storage_cfg = effective_config.get("storage") if isinstance(effective_config.get("storage"), dict) else {}
        resolved = storage_cfg.get("resolved") if isinstance(storage_cfg.get("resolved"), dict) else {}
        history_path = resolved.get("training_history_path") or result.get("training_history_path")
        if not history_path:
            return None
        path = cls._resolve_workspace_path(metadata, history_path)
        if not path.exists():
            return None
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(rows, list) or not rows:
            return 0
        last_row = rows[-1] if isinstance(rows[-1], dict) else {}
        last_iteration = cls._coerce_int(last_row.get("iteration"))
        if last_iteration is not None and last_iteration >= 0:
            return last_iteration
        return len(rows)

    @classmethod
    def _resolve_workspace_path(cls, metadata: Dict[str, Any], raw_path: Any) -> Path:
        path = Path(str(raw_path)).expanduser()
        if path.is_absolute():
            return path
        effective_config = metadata.get("effective_config") if isinstance(metadata.get("effective_config"), dict) else {}
        runtime_extensions = effective_config.get("runtime_extensions") if isinstance(effective_config.get("runtime_extensions"), dict) else {}
        workspaces = runtime_extensions.get("workspaces") if isinstance(runtime_extensions.get("workspaces"), list) else []
        for item in workspaces:
            if not isinstance(item, dict):
                continue
            uri = str(item.get("uri") or "").strip()
            if not uri.startswith("file://"):
                continue
            parsed = urlparse(uri)
            base = Path(parsed.path)
            if base.exists():
                return (base / path).resolve()
        return path.resolve()

    @classmethod
    def _derive_progress_percent(
        cls,
        *,
        status: Any,
        completed_iterations: Optional[int],
        total_iterations: Optional[int],
        existing: Optional[float],
    ) -> Optional[float]:
        normalized_status = str(status or "").strip().lower()
        completed = max(0, int(completed_iterations or 0))
        total = total_iterations if total_iterations is not None and total_iterations > 0 else None
        if existing is not None:
            normalized_existing = round(max(0.0, min(100.0, existing)), 2)
            # Older running-job snapshots may persist `0.0` even after later
            # compatibility fallbacks infer concrete iteration progress.
            if not (
                normalized_existing == 0.0
                and total is not None
                and completed > 0
                and normalized_status in {"submitted", "running", "pausing", "paused", "canceling"}
            ):
                return normalized_existing
        if total is not None:
            if normalized_status == "succeeded":
                completed = max(completed, total)
            return round(max(0.0, min(100.0, (completed / total) * 100.0)), 2)
        if normalized_status == "succeeded":
            return 100.0
        if normalized_status in {"submitted", "running", "pausing", "paused", "canceling", "canceled", "failed"}:
            return 0.0
        return None

    @classmethod
    def _enrich_progress(cls, payload: Dict[str, Any], snapshot: Any, *, result: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        enriched = copy.deepcopy(payload)
        metadata = copy.deepcopy(getattr(snapshot, "metadata", {}) or {})
        result_payload = copy.deepcopy(result) if isinstance(result, dict) else {}
        completed_iterations = cls._coerce_int(enriched.get("completed_iterations"))
        total_iterations = cls._coerce_int(enriched.get("total_iterations"))
        progress_percent = cls._coerce_float(enriched.get("progress_percent"))
        if completed_iterations is None:
            completed_iterations = cls._infer_completed_iterations(metadata, result_payload)
        if total_iterations is None:
            total_iterations = cls._infer_total_iterations(metadata, result_payload)
        progress_percent = cls._derive_progress_percent(
            status=enriched.get("status"),
            completed_iterations=completed_iterations,
            total_iterations=total_iterations,
            existing=progress_percent,
        )
        enriched["completed_iterations"] = completed_iterations
        enriched["total_iterations"] = total_iterations
        enriched["progress_percent"] = progress_percent
        return enriched

    @staticmethod
    def _status_payload(snapshot: Any) -> Dict[str, Any]:
        payload = {
            "job_id": snapshot.job_id,
            "status": snapshot.status,
            "message": snapshot.message,
            "metadata": copy.deepcopy(getattr(snapshot, "metadata", {}) or {}),
            "completed_iterations": getattr(snapshot, "completed_iterations", None),
            "total_iterations": getattr(snapshot, "total_iterations", None),
            "progress_percent": getattr(snapshot, "progress_percent", None),
        }
        return JobBackendAdapter._enrich_progress(payload, snapshot)

    def submit_job(self, *, ray_address: Optional[str], config: Dict[str, Any]) -> Dict[str, Any]:
        client = get_job_service_client(ray_address=ray_address, config=config)
        return client.submit_job(config)

    def get_job_status(self, *, ray_address: Optional[str], job_id: str, config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        snapshot = None
        if not self._is_ray_jobs_api_backend(ray_address, config):
            snapshot = self._snapshot_from_store(config, job_id)
        if snapshot is None:
            client = get_job_service_client(ray_address=ray_address, config=config)
            snapshot = client.get_job(job_id)
        return self._status_payload(snapshot)

    def list_jobs(
        self,
        *,
        ray_address: Optional[str],
        filters: Optional[Dict[str, Any]] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        filters = filters or {}
        client = get_job_service_client(ray_address=ray_address, config=config)
        items = client.list_jobs(
            status=filters.get("status"),
            statuses=filters.get("statuses"),
            task=filters.get("task"),
            tasks=filters.get("tasks"),
            limit=int(filters.get("limit", 100)),
            offset=int(filters.get("offset", 0)),
        )
        normalized = [
            self._enrich_progress({
                "job_id": item.job_id,
                "status": item.status,
                "message": item.message,
                "task": getattr(item, "task", None),
                "completed_iterations": getattr(item, "completed_iterations", None),
                "total_iterations": getattr(item, "total_iterations", None),
                "progress_percent": getattr(item, "progress_percent", None),
            }, item)
            for item in items
        ]
        return {"items": normalized, "total": len(normalized)}

    def get_job_logs(
        self,
        *,
        ray_address: Optional[str],
        job_id: str,
        tail: int = 200,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload = self._logs_from_store(config, job_id, tail=tail)
        if payload is not None:
            return payload
        client = get_job_service_client(ray_address=ray_address, config=config)
        return copy.deepcopy(client.get_logs(job_id, tail))

    def cancel_job(self, *, ray_address: Optional[str], job_id: str) -> Dict[str, Any]:
        client = get_job_service_client(ray_address=ray_address, config=None)
        snapshot = client.cancel_job(job_id)
        return self._status_payload(snapshot)

    def get_job_result(
        self,
        *,
        ray_address: Optional[str],
        job_id: str,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        snapshot = None
        if not self._is_ray_jobs_api_backend(ray_address, config):
            snapshot = self._snapshot_from_store(config, job_id)
        if snapshot is None:
            client = get_job_service_client(ray_address=ray_address, config=config)
            snapshot = client.get_job(job_id)
        result = copy.deepcopy(snapshot.result) if isinstance(snapshot.result, dict) else {}
        artifacts = result.get("artifacts", []) if isinstance(result, dict) else []
        payload = {
            "job_id": snapshot.job_id,
            "task": getattr(snapshot, "task", None),
            "status": snapshot.status,
            "message": snapshot.message,
            "completed_iterations": getattr(snapshot, "completed_iterations", None),
            "total_iterations": getattr(snapshot, "total_iterations", None),
            "progress_percent": getattr(snapshot, "progress_percent", None),
            "error": copy.deepcopy(getattr(snapshot, "error", None)),
            "submitted_config": copy.deepcopy((getattr(snapshot, "metadata", {}) or {}).get("submitted_config") or {}),
            "effective_config": copy.deepcopy((getattr(snapshot, "metadata", {}) or {}).get("effective_config") or {}),
            "resolved_runtime": copy.deepcopy((getattr(snapshot, "metadata", {}) or {}).get("resolved_runtime") or {}),
            "result": result,
            "artifacts": copy.deepcopy(artifacts),
        }
        return self._enrich_progress(payload, snapshot, result=result)

    def fetch_artifacts(
        self,
        *,
        ray_address: Optional[str],
        job_id: str,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        client = get_job_service_client(ray_address=ray_address, config=config)
        snapshot = client.get_job(job_id)
        result = snapshot.result if isinstance(snapshot.result, dict) else {}
        artifacts = result.get("artifacts", []) if isinstance(result, dict) else []
        return {
            "job_id": snapshot.job_id,
            "artifacts": copy.deepcopy(artifacts),
        }


class ExecutionService:
    _ACTIVE_JOB_STATUSES = {
        JobStatus.SUBMITTED.value,
        JobStatus.RUNNING.value,
        JobStatus.PAUSING.value,
        JobStatus.PAUSED.value,
        JobStatus.CANCELING.value,
    }
    _RUNNING_JOB_STATUSES = {JobStatus.RUNNING.value}

    def __init__(
        self,
        *,
        config_service: Optional[ConfigService] = None,
        artifact_service: Optional[ArtifactService] = None,
        raw_config_service: Optional[RawConfigExecutionService] = None,
        job_backend: Optional[Any] = None,
    ):
        self.config_service = config_service or ConfigService()
        self.artifact_service = artifact_service or ArtifactService()
        self.raw_config_service = raw_config_service or RawConfigExecutionService()
        self.job_backend = job_backend or JobBackendAdapter()
        self.plan_execution_service = PlanExecutionService(self)

    def _uses_ephemeral_local_ray(self, project_dir: Any) -> bool:
        if project_dir is None:
            return False
        return self._system_ray_address(project_dir) is None and self._system_ray_mode(project_dir) in {"remote", "local"}

    def _runtime_dir(self, project_dir: Any) -> Path:
        project = ProjectService().open_project(project_dir)
        path = Path(project["root_dir"]) / ".rayexp" / "runtime"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _ephemeral_registry_path(self, project_dir: Any) -> Path:
        return self._runtime_dir(project_dir) / "ephemeral_jobs.json"

    def _load_ephemeral_registry(self, project_dir: Any) -> Dict[str, Any]:
        path = self._ephemeral_registry_path(project_dir)
        if not path.exists():
            return {"items": {}}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"items": {}}
        if not isinstance(payload, dict):
            return {"items": {}}
        items = payload.get("items")
        if not isinstance(items, dict):
            return {"items": {}}
        return {"items": items}

    def _save_ephemeral_registry(self, project_dir: Any, payload: Dict[str, Any]) -> None:
        path = self._ephemeral_registry_path(project_dir)
        normalized = payload if isinstance(payload, dict) else {"items": {}}
        if not isinstance(normalized.get("items"), dict):
            normalized["items"] = {}
        path.write_text(json.dumps(normalized, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def _record_ephemeral_submission(self, project_dir: Any, *, job_id: str, task: Any) -> None:
        registry = self._load_ephemeral_registry(project_dir)
        registry["items"][job_id] = {
            "job_id": job_id,
            "task": task,
            "status": "submitted",
            "message": (
                "Submitted through process-scoped ephemeral local Ray fallback. "
                "The original worker process has exited, so live status is unavailable until a persistent Ray address is configured."
            ),
            "metadata": {
                "source": "ephemeral_local_fallback",
                "submitted_at": datetime.now(timezone.utc).isoformat(),
            },
            "completed_iterations": 0,
            "total_iterations": None,
            "progress_percent": 0.0,
        }
        self._save_ephemeral_registry(project_dir, registry)

    def _ephemeral_placeholder_job(self, project_dir: Any, job_id: str) -> Optional[Dict[str, Any]]:
        registry = self._load_ephemeral_registry(project_dir)
        item = registry["items"].get(job_id)
        return copy.deepcopy(item) if isinstance(item, dict) else None

    def _filter_ephemeral_jobs(self, project_dir: Any, filters: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        filters = copy.deepcopy(filters) if isinstance(filters, dict) else {}
        registry = self._load_ephemeral_registry(project_dir)
        items = [
            copy.deepcopy(item)
            for item in registry["items"].values()
            if isinstance(item, dict)
        ]
        status = filters.get("status")
        statuses = filters.get("statuses")
        task = filters.get("task")
        tasks = filters.get("tasks")
        if status:
            items = [item for item in items if item.get("status") == status]
        if isinstance(statuses, list) and statuses:
            allowed = {str(value) for value in statuses}
            items = [item for item in items if str(item.get("status")) in allowed]
        if task:
            items = [item for item in items if item.get("task") == task]
        if isinstance(tasks, list) and tasks:
            allowed_tasks = {str(value) for value in tasks}
            items = [item for item in items if str(item.get("task")) in allowed_tasks]
        items.sort(key=lambda item: str(item.get("metadata", {}).get("submitted_at", "")), reverse=True)
        offset = int(filters.get("offset", 0) or 0)
        limit = int(filters.get("limit", 100) or 100)
        sliced = items[offset : offset + limit]
        return {"items": sliced, "total": len(items)}

    def _ephemeral_local_ray_warning(self) -> str:
        return (
            "Current project has no persistent Ray address configured, so direct mode is using a process-scoped ephemeral local Ray instance. "
            "Jobs submitted from a previous CLI command cannot be queried from a new CLI process. "
            "Use 'rayexp ray start-local' or 'rayexp ray connect --address ...' first."
        )

    def _raise_ephemeral_lookup_error(self, exc: Exception) -> None:
        text = str(exc).strip()
        if text:
            message = f"{text}. {self._ephemeral_local_ray_warning()}"
        else:
            message = self._ephemeral_local_ray_warning()
        raise KeyError(message)

    def _system_ray_address(self, project_dir: Any) -> Optional[str]:
        system = self._system_config(project_dir)
        ray_cfg = system.get("ray", {}) if isinstance(system.get("ray"), dict) else {}
        address = ray_cfg.get("address")
        return str(address) if address else None

    def _system_ray_mode(self, project_dir: Any) -> str:
        system = self._system_config(project_dir)
        ray_cfg = system.get("ray", {}) if isinstance(system.get("ray"), dict) else {}
        mode = str(ray_cfg.get("mode", "remote")).strip().lower()
        return mode or "remote"

    def _system_config(self, project_dir: Any) -> Dict[str, Any]:
        project = ProjectService().open_project(project_dir)
        system_config = load_config_to_dict(project["system_config_path"]) or {}
        system = system_config.get("system", {}) if isinstance(system_config, dict) else {}
        return copy.deepcopy(system) if isinstance(system, dict) else {}

    def _job_backend_config(self, project_dir: Any) -> Optional[Dict[str, Any]]:
        if project_dir is None:
            return None
        project = ProjectService().open_project(project_dir)
        system = self._system_config(project_dir)
        if not isinstance(system, dict):
            return None
        payload: Dict[str, Any] = {}
        if isinstance(system.get("ray"), dict):
            payload["ray"] = copy.deepcopy(system.get("ray"))
        if isinstance(system.get("python"), dict):
            payload["python"] = copy.deepcopy(system.get("python"))
        if isinstance(system.get("job_store"), dict):
            resolved_job_store = resolve_job_store_config({"job_store": system.get("job_store")}, project_root=Path(project["root_dir"]))
            if resolved_job_store is not None:
                payload["job_store"] = resolved_job_store
        if isinstance(system.get("artifact_storage"), dict):
            payload["artifact_storage"] = copy.deepcopy(system.get("artifact_storage"))
        return payload or None

    def _coerce_positive_int(self, value: Any) -> Optional[int]:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return None
        return parsed if parsed > 0 else None

    def _coerce_non_negative_float(self, value: Any) -> Optional[float]:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return None
        return parsed if parsed >= 0 else None

    def _active_job_guard_mode(self, runtime_guards: Dict[str, Any]) -> str:
        active_jobs_cfg = runtime_guards.get("active_jobs", {}) if isinstance(runtime_guards, dict) else {}
        mode = str(active_jobs_cfg.get("mode") or "off").strip().lower()
        if mode not in {"off", "warn", "strict"}:
            return "off"
        return mode

    def _parse_iso_timestamp(self, value: Any) -> Optional[datetime]:
        text = str(value or "").strip()
        if not text:
            return None
        try:
            normalized = text.replace("Z", "+00:00")
            parsed = datetime.fromisoformat(normalized)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    def _apply_runtime_guard_overrides(
        self,
        effective_config: Dict[str, Any],
        resolved_runtime: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        guarded_config = copy.deepcopy(effective_config)
        runtime_guards = (
            copy.deepcopy(resolved_runtime.get("runtime_guards", {}))
            if isinstance(resolved_runtime, dict) and isinstance(resolved_runtime.get("runtime_guards"), dict)
            else {}
        )
        progress_watchdog_cfg = runtime_guards.get("progress_watchdog")
        if not isinstance(progress_watchdog_cfg, dict) or not progress_watchdog_cfg:
            return guarded_config
        service_cfg = guarded_config.setdefault("service", {})
        existing_cfg = copy.deepcopy(service_cfg.get("progress_watchdog", {})) if isinstance(service_cfg.get("progress_watchdog"), dict) else {}
        merged_cfg = copy.deepcopy(progress_watchdog_cfg)
        merged_cfg.update(existing_cfg)
        service_cfg["progress_watchdog"] = merged_cfg
        return guarded_config

    def _analyze_active_job_guard(
        self,
        *,
        ray_address: Optional[str],
        backend_config: Optional[Dict[str, Any]],
        runtime_guards: Dict[str, Any],
        requested_jobs: int,
    ) -> Dict[str, Any]:
        active_jobs_cfg = runtime_guards.get("active_jobs", {}) if isinstance(runtime_guards, dict) else {}
        mode = self._active_job_guard_mode(runtime_guards)
        enabled = bool(active_jobs_cfg.get("enabled", False)) and mode != "off"
        if not enabled:
            return {"mode": mode, "enabled": False, "warnings": [], "errors": [], "summary": {}}

        max_active_jobs = self._coerce_positive_int(active_jobs_cfg.get("max_active_jobs"))
        max_running_jobs = self._coerce_positive_int(active_jobs_cfg.get("max_running_jobs"))
        stale_after_seconds = self._coerce_non_negative_float(active_jobs_cfg.get("stale_after_seconds"))
        now = datetime.now(timezone.utc)
        try:
            listing = self.job_backend.list_jobs(
                ray_address=ray_address,
                filters={"statuses": sorted(self._ACTIVE_JOB_STATUSES), "limit": 10000, "offset": 0},
                config=backend_config,
            )
        except Exception as exc:
            return {
                "mode": mode,
                "enabled": enabled,
                "warnings": [f"project runtime guard: failed to inspect active jobs before submit: {exc}"],
                "errors": [],
                "summary": {},
            }

        items = listing.get("items", []) if isinstance(listing, dict) else []
        active_items: List[Dict[str, Any]] = []
        stale_items: List[Dict[str, Any]] = []
        running_count = 0
        for item in items:
            if not isinstance(item, dict):
                continue
            status = str(item.get("status", "")).strip().lower()
            if status not in self._ACTIVE_JOB_STATUSES:
                continue
            updated_at = self._parse_iso_timestamp(
                item.get("updated_at") or item.get("updatedAt") or item.get("created_at") or item.get("createdAt")
            )
            if stale_after_seconds is not None and updated_at is not None:
                age_seconds = max(0.0, (now - updated_at).total_seconds())
                if age_seconds > stale_after_seconds:
                    stale_items.append(copy.deepcopy(item))
                    continue
            active_items.append(copy.deepcopy(item))
            if status in self._RUNNING_JOB_STATUSES:
                running_count += 1

        active_count = len(active_items)
        projected_active_count = active_count + max(1, int(requested_jobs))
        projected_running_count = running_count + max(1, int(requested_jobs))
        summary = {
            "current_active_jobs": active_count,
            "current_running_jobs": running_count,
            "requested_jobs": max(1, int(requested_jobs)),
            "projected_active_jobs": projected_active_count,
            "projected_running_jobs": projected_running_count,
            "ignored_stale_active_jobs": len(stale_items),
            "max_active_jobs": max_active_jobs,
            "max_running_jobs": max_running_jobs,
            "stale_after_seconds": stale_after_seconds,
        }

        warnings: List[str] = []
        errors: List[str] = []
        if stale_items:
            preview = ", ".join(str(item.get("job_id") or "") for item in stale_items[:5] if item.get("job_id"))
            extra = "" if len(stale_items) <= 5 else f", ... ({len(stale_items)} jobs)"
            warnings.append(
                "project runtime guard: ignored stale active jobs older than "
                f"{stale_after_seconds:.0f}s when evaluating submit pressure: {preview}{extra}"
            )

        messages: List[str] = []
        if max_active_jobs is not None and projected_active_count > max_active_jobs:
            messages.append(
                "project runtime guard: active job pressure would exceed limit "
                f"{max_active_jobs} (current_active_jobs={active_count}, requested_jobs={requested_jobs}, "
                f"projected_active_jobs={projected_active_count})."
            )
        if max_running_jobs is not None and projected_running_count > max_running_jobs:
            messages.append(
                "project runtime guard: running job pressure would exceed limit "
                f"{max_running_jobs} (current_running_jobs={running_count}, requested_jobs={requested_jobs}, "
                f"projected_running_jobs={projected_running_count})."
            )
        if messages:
            if mode == "strict":
                errors.extend(messages)
            else:
                warnings.extend(messages)
        return {
            "mode": mode,
            "enabled": enabled,
            "warnings": warnings,
            "errors": errors,
            "summary": summary,
        }

    def validate_experiment(self, project_dir: Any, experiment_ref: Any) -> Dict[str, Any]:
        return self.config_service.validate_experiment(project_dir, experiment_ref)

    def render_experiment(self, project_dir: Any, experiment_ref: Any) -> Dict[str, Any]:
        rendered = copy.deepcopy(self.config_service.render_experiment(project_dir, experiment_ref))
        rendered["artifact_plan"] = self.artifact_service.build_artifact_plan(project_dir, rendered)
        variants = rendered.get("variants")
        if isinstance(variants, list):
            for variant in variants:
                if not isinstance(variant, dict):
                    continue
                variant["artifact_plan"] = self.artifact_service.build_artifact_plan(project_dir, variant)
        return rendered

    def _build_submit_payload(
        self,
        effective_config: Dict[str, Any],
        *,
        backend_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        submit_config = copy.deepcopy(effective_config)
        if isinstance(backend_config, dict) and isinstance(backend_config.get("python"), dict):
            submit_config["python"] = copy.deepcopy(backend_config.get("python"))
        submit_config["__prepared_job_config__"] = self.raw_config_service.prepare_runtime_config(copy.deepcopy(effective_config))
        return submit_config

    def submit_experiment(self, project_dir: Any, experiment_ref: Any) -> Dict[str, Any]:
        validation = self.validate_experiment(project_dir, experiment_ref)
        if not validation["valid"]:
            raise ValueError("; ".join(validation["errors"]))

        rendered = self.render_experiment(project_dir, experiment_ref)
        render_errors = list(rendered.get("errors", [])) if isinstance(rendered.get("errors"), list) else []
        if render_errors:
            raise ValueError("; ".join(str(item) for item in render_errors))
        RuntimeService().activate_project_sources(project_dir)
        ray_address = self._system_ray_address(project_dir)
        warnings = list(validation["warnings"])
        render_warnings = rendered.get("warnings")
        if isinstance(render_warnings, list):
            warnings.extend(str(item) for item in render_warnings)
        if ray_address is None and self._system_ray_mode(project_dir) == "remote":
            warnings.append(
                "system.ray.mode is 'remote' but system.ray.address is empty; direct mode will fall back to an ephemeral local Ray instance, and job state will only exist inside the submitting CLI process."
            )
        variants = rendered.get("variants")
        requested_jobs = len(variants) if isinstance(variants, list) and variants else 1
        job_guard = self._analyze_active_job_guard(
            ray_address=ray_address,
            backend_config=self._job_backend_config(project_dir),
            runtime_guards=rendered.get("resolved_runtime", {}).get("runtime_guards", {}),
            requested_jobs=requested_jobs,
        )
        warnings.extend(job_guard.get("warnings", []))
        if job_guard.get("errors"):
            raise ValueError("; ".join(str(item) for item in job_guard["errors"]))
        backend_config = self._job_backend_config(project_dir)
        if isinstance(variants, list) and len(variants) > 1:
            items = []
            for variant in variants:
                submit_effective_config = self._apply_runtime_guard_overrides(
                    variant["effective_config"],
                    rendered.get("resolved_runtime"),
                )
                backend_result = self.job_backend.submit_job(
                    ray_address=ray_address,
                    config=self._build_submit_payload(submit_effective_config, backend_config=backend_config),
                )
                if self._uses_ephemeral_local_ray(project_dir):
                    self._record_ephemeral_submission(
                        project_dir,
                        job_id=str(backend_result["job_id"]),
                        task=variant["submitted_config"]["task"],
                    )
                items.append(
                    {
                        "variant_index": variant.get("variant_index"),
                        "variant_name": variant.get("variant_name"),
                        "sweep_values": copy.deepcopy(variant.get("sweep_values", {})),
                        "job_id": backend_result["job_id"],
                        "task": variant["submitted_config"]["task"],
                        "status": backend_result.get("status", "submitted"),
                    }
                )
            return {
                "mode": "batch",
                "count": len(items),
                "task": rendered["submitted_config"]["task"],
                "status": "submitted",
                "items": items,
                "warnings": warnings,
            }
        submit_effective_config = self._apply_runtime_guard_overrides(
            rendered["effective_config"],
            rendered.get("resolved_runtime"),
        )
        backend_result = self.job_backend.submit_job(
            ray_address=ray_address,
            config=self._build_submit_payload(submit_effective_config, backend_config=backend_config),
        )
        if self._uses_ephemeral_local_ray(project_dir):
            self._record_ephemeral_submission(
                project_dir,
                job_id=str(backend_result["job_id"]),
                task=rendered["submitted_config"]["task"],
            )

        return {
            "job_id": backend_result["job_id"],
            "task": rendered["submitted_config"]["task"],
            "status": backend_result.get("status", "submitted"),
            "submitted_config": rendered["submitted_config"],
            "effective_config": rendered["effective_config"],
            "resolved_runtime": rendered["resolved_runtime"],
            "artifact_plan": rendered["artifact_plan"],
            "warnings": warnings,
        }

    def submit_config(
        self,
        project_dir: Any,
        *,
        submitted_config: Dict[str, Any],
        effective_config: Optional[Dict[str, Any]] = None,
        resolved_runtime: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        RuntimeService().activate_project_sources(project_dir)
        effective = copy.deepcopy(effective_config if isinstance(effective_config, dict) else submitted_config)
        submitted = copy.deepcopy(submitted_config)
        resolved_runtime_payload = copy.deepcopy(resolved_runtime) if isinstance(resolved_runtime, dict) else {}

        warnings: List[str] = []
        ray_address = self._system_ray_address(project_dir)
        backend_config = self._job_backend_config(project_dir)
        if ray_address is None and self._system_ray_mode(project_dir) == "remote":
            warnings.append(
                "system.ray.mode is 'remote' but system.ray.address is empty; direct mode will fall back to an ephemeral local Ray instance, and job state will only exist inside the submitting CLI process."
            )

        job_guard = self._analyze_active_job_guard(
            ray_address=ray_address,
            backend_config=backend_config,
            runtime_guards=resolved_runtime_payload.get("runtime_guards", {}),
            requested_jobs=1,
        )
        warnings.extend(job_guard.get("warnings", []))
        if job_guard.get("errors"):
            raise ValueError("; ".join(str(item) for item in job_guard["errors"]))

        submit_effective = self._apply_runtime_guard_overrides(effective, resolved_runtime_payload)
        backend_result = self.job_backend.submit_job(
            ray_address=ray_address,
            config=self._build_submit_payload(submit_effective, backend_config=backend_config),
        )
        if self._uses_ephemeral_local_ray(project_dir):
            self._record_ephemeral_submission(
                project_dir,
                job_id=str(backend_result["job_id"]),
                task=submitted.get("task"),
            )
        artifact_plan = self.artifact_service.build_artifact_plan(
            project_dir,
            {"submitted_config": submitted, "effective_config": submit_effective},
        )
        return {
            "job_id": backend_result["job_id"],
            "task": submitted.get("task"),
            "status": backend_result.get("status", "submitted"),
            "submitted_config": submitted,
            "effective_config": effective,
            "resolved_runtime": resolved_runtime_payload,
            "artifact_plan": artifact_plan,
            "warnings": warnings,
        }

    def validate_plan(
        self,
        project_dir: Any,
        plan_ref: Any = None,
        *,
        plan: Optional[Dict[str, Any]] = None,
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if inputs is None:
            return self.plan_execution_service.validate_plan(project_dir, plan_ref, plan=plan)
        return self.plan_execution_service.validate_plan(project_dir, plan_ref, plan=plan, inputs=inputs)

    def render_plan(
        self,
        project_dir: Any,
        plan_ref: Any = None,
        *,
        plan: Optional[Dict[str, Any]] = None,
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if inputs is None:
            return self.plan_execution_service.render_plan(project_dir, plan_ref, plan=plan)
        return self.plan_execution_service.render_plan(project_dir, plan_ref, plan=plan, inputs=inputs)

    def submit_plan(
        self,
        project_dir: Any,
        plan_ref: Any = None,
        *,
        plan: Optional[Dict[str, Any]] = None,
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if inputs is None:
            return self.plan_execution_service.submit_plan(project_dir, plan_ref, plan=plan)
        return self.plan_execution_service.submit_plan(project_dir, plan_ref, plan=plan, inputs=inputs)

    def list_plan_runs(
        self,
        project_dir: Any,
        *,
        status: Any = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Dict[str, Any]:
        return self.plan_execution_service.list_plan_runs(project_dir, status=status, limit=limit, offset=offset)

    def query_plan(self, project_dir: Any, plan_run_id: str) -> Dict[str, Any]:
        return self.plan_execution_service.query_plan(project_dir, plan_run_id)

    def get_plan_result(self, project_dir: Any, plan_run_id: str) -> Dict[str, Any]:
        return self.plan_execution_service.get_plan_result(project_dir, plan_run_id)

    def get_plan_logs(self, project_dir: Any, plan_run_id: str, *, tail: int = 200) -> Dict[str, Any]:
        return self.plan_execution_service.get_plan_logs(project_dir, plan_run_id, tail=tail)

    def run_submitted_plan(self, project_dir: Any, plan_run_id: str) -> Dict[str, Any]:
        return self.plan_execution_service.run_submitted_plan(project_dir, plan_run_id)

    def mark_plan_run_failed(self, project_dir: Any, plan_run_id: str, traceback_text: str) -> Dict[str, Any]:
        from src.service.plan_state_store import FilesystemPlanStateStore

        store = FilesystemPlanStateStore(project_dir)
        snapshot = store.load_snapshot(plan_run_id)
        now = datetime.now(timezone.utc).isoformat()
        snapshot["status"] = "failed"
        snapshot["message"] = "plan runner crashed"
        snapshot["updated_at"] = now
        snapshot["finished_at"] = now
        snapshot.setdefault("errors", []).append({"traceback": traceback_text})
        store.persist_snapshot(snapshot)
        store.append_log(
            plan_run_id,
            {
                "time": now,
                "level": "error",
                "message": "plan runner crashed",
                "data": {"traceback": traceback_text},
            },
        )
        return snapshot

    def query_job(self, job_id: str, *, project_dir: Any = None) -> Dict[str, Any]:
        ray_address = self._system_ray_address(project_dir) if project_dir is not None else None
        try:
            result = self.job_backend.get_job_status(
                ray_address=ray_address,
                job_id=job_id,
                config=self._job_backend_config(project_dir),
            )
        except KeyError as exc:
            if self._uses_ephemeral_local_ray(project_dir):
                placeholder = self._ephemeral_placeholder_job(project_dir, job_id)
                if placeholder is not None:
                    placeholder["warnings"] = [self._ephemeral_local_ray_warning()]
                    return placeholder
                self._raise_ephemeral_lookup_error(exc)
            raise
        if self._uses_ephemeral_local_ray(project_dir):
            result["warnings"] = [self._ephemeral_local_ray_warning()]
        return result

    def list_jobs(self, *, project_dir: Any = None, filters: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        result = self.job_backend.list_jobs(
            ray_address=self._system_ray_address(project_dir) if project_dir is not None else None,
            filters=copy.deepcopy(filters) if isinstance(filters, dict) else {},
            config=self._job_backend_config(project_dir),
        )
        if self._uses_ephemeral_local_ray(project_dir):
            placeholders = self._filter_ephemeral_jobs(project_dir, filters)
            existing_ids = {
                str(item.get("job_id"))
                for item in result.get("items", [])
                if isinstance(item, dict) and item.get("job_id")
            }
            for item in placeholders["items"]:
                if str(item.get("job_id")) not in existing_ids:
                    result.setdefault("items", []).append(item)
            result["total"] = len(result.get("items", []))
            result["warnings"] = [self._ephemeral_local_ray_warning()]
        return result

    def get_job_logs(self, job_id: str, *, project_dir: Any = None, tail: int = 200) -> Dict[str, Any]:
        ray_address = self._system_ray_address(project_dir) if project_dir is not None else None
        try:
            result = self.job_backend.get_job_logs(
                ray_address=ray_address,
                job_id=job_id,
                tail=tail,
                config=self._job_backend_config(project_dir),
            )
        except KeyError as exc:
            if self._uses_ephemeral_local_ray(project_dir):
                self._raise_ephemeral_lookup_error(exc)
            raise
        if self._uses_ephemeral_local_ray(project_dir):
            result["warnings"] = [self._ephemeral_local_ray_warning()]
        return result

    def cancel_job(self, job_id: str, *, project_dir: Any = None) -> Dict[str, Any]:
        ray_address = self._system_ray_address(project_dir) if project_dir is not None else None
        try:
            result = self.job_backend.cancel_job(
                ray_address=ray_address,
                job_id=job_id,
            )
        except KeyError as exc:
            if self._uses_ephemeral_local_ray(project_dir):
                self._raise_ephemeral_lookup_error(exc)
            raise
        if self._uses_ephemeral_local_ray(project_dir):
            result["warnings"] = [self._ephemeral_local_ray_warning()]
        return result

    def get_job_result(
        self,
        job_id: str,
        *,
        project_dir: Any = None,
        view: Any = "full",
        include_config: bool = False,
    ) -> Dict[str, Any]:
        ray_address = self._system_ray_address(project_dir) if project_dir is not None else None
        try:
            result = self.job_backend.get_job_result(
                ray_address=ray_address,
                job_id=job_id,
                config=self._job_backend_config(project_dir),
            )
        except KeyError as exc:
            if self._uses_ephemeral_local_ray(project_dir):
                self._raise_ephemeral_lookup_error(exc)
            raise
        if self._uses_ephemeral_local_ray(project_dir):
            result["warnings"] = [self._ephemeral_local_ray_warning()]
        return filter_job_result_payload(result, view=view, include_config=include_config)

    def fetch_artifacts(self, job_id: str, *, project_dir: Any = None) -> Dict[str, Any]:
        ray_address = self._system_ray_address(project_dir) if project_dir is not None else None
        try:
            result = self.job_backend.fetch_artifacts(
                ray_address=ray_address,
                job_id=job_id,
                config=self._job_backend_config(project_dir),
            )
        except KeyError as exc:
            if self._uses_ephemeral_local_ray(project_dir):
                self._raise_ephemeral_lookup_error(exc)
            raise
        if self._uses_ephemeral_local_ray(project_dir):
            result["warnings"] = [self._ephemeral_local_ray_warning()]
        return result

    def get_job_step_trace(
        self,
        job_id: str,
        *,
        project_dir: Any = None,
        episode: Any = None,
        start_step: Any = None,
        end_step: Any = None,
        limit: Any = None,
    ) -> Dict[str, Any]:
        if start_step is not None and end_step is not None and int(start_step) > int(end_step):
            raise ValueError("--start-step cannot be greater than --end-step")
        result = self.get_job_result(job_id, project_dir=project_dir, view="artifacts", include_config=False)
        step_trace_path = result_step_trace_path(result)
        if not step_trace_path:
            raise FileNotFoundError(
                f"job {job_id} does not expose a step trace path. Enable evaluation.step_trace.enabled first."
            )
        project_root = Path(ProjectService().open_project(project_dir)["root_dir"]) if project_dir is not None else None
        if project_root is not None and not step_trace_path.startswith(("http://", "https://")):
            resolved_path = resolve_project_path(project_root, step_trace_path)
        else:
            cache_dir = None
            if project_root is not None:
                cache_dir = project_root / ".rayexp" / "runtime" / "step-traces"
            resolved_path = materialize_step_trace_source(step_trace_path, cache_dir=cache_dir)
        payload = read_step_trace_records(
            resolved_path,
            episode=None if episode is None else int(episode),
            start_step=None if start_step is None else int(start_step),
            end_step=None if end_step is None else int(end_step),
            limit=None if limit is None else int(limit),
        )
        payload["job_id"] = job_id
        return payload
