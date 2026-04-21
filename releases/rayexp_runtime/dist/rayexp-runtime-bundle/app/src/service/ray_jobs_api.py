from __future__ import annotations

import copy
import json
import shlex
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import urlparse

from ray.job_submission import JobSubmissionClient

import src.ray_manager as rm
from src.service.interfaces import FINAL_JOB_STATUSES, JobSnapshot, JobStatus, job_snapshot_from_dict
from src.service.job_state_store import build_job_state_store
from src.service.ray_job_manager import (
    _build_job_snapshot,
    _normalize_filter_values,
    _pending_wait_metadata,
    _prepare_job_config,
    _task_type_from_config,
    _utc_now_iso,
)


JOB_FINAL_SNAPSHOT_MARKER = "RAYRL_FINAL_SNAPSHOT:"


def _final_status_values() -> set[str]:
    return {item.value for item in FINAL_JOB_STATUSES}


def _safe_copy(value: Any) -> Any:
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


def _dedupe_text_items(values: Iterable[Any]) -> List[str]:
    items: List[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        items.append(text)
    return items


def _normalize_ray_job_status(value: Any) -> Optional[str]:
    text = getattr(value, "value", value)
    normalized = str(text or "").strip().lower()
    if normalized.startswith("jobstatus."):
        normalized = normalized.rsplit(".", 1)[-1]
    mapping = {
        "pending": JobStatus.SUBMITTED.value,
        "running": JobStatus.RUNNING.value,
        "stopping": JobStatus.CANCELING.value,
        "stopped": JobStatus.CANCELED.value,
        "succeeded": JobStatus.SUCCEEDED.value,
        "failed": JobStatus.FAILED.value,
    }
    return mapping.get(normalized, normalized or None)


def _coerce_job_info(info: Any) -> Dict[str, Any]:
    if info is None:
        return {}
    if isinstance(info, dict):
        payload = copy.deepcopy(info)
    elif hasattr(info, "to_dict") and callable(info.to_dict):
        payload = _safe_copy(info.to_dict())
    elif hasattr(info, "__dict__"):
        payload = {key: _safe_copy(value) for key, value in vars(info).items() if not key.startswith("_")}
    else:
        payload = {}
    status = _normalize_ray_job_status(payload.get("status"))
    if status:
        payload["status"] = status
    metadata = payload.get("metadata")
    payload["metadata"] = copy.deepcopy(metadata) if isinstance(metadata, dict) else {}
    return payload


def _derive_dashboard_url(ray_address: Optional[str], config: Optional[Dict[str, Any]]) -> str:
    ray_cfg = config.get("ray", {}) if isinstance(config, dict) and isinstance(config.get("ray"), dict) else {}
    local_cfg = ray_cfg.get("local", {}) if isinstance(ray_cfg.get("local"), dict) else {}
    explicit_url = str(
        ray_cfg.get("jobs_api_url")
        or ray_cfg.get("dashboard_url")
        or local_cfg.get("jobs_api_url")
        or local_cfg.get("dashboard_url")
        or ""
    ).strip()
    if explicit_url:
        return explicit_url.rstrip("/")
    address = str(ray_address or ray_cfg.get("address") or "").strip()
    if address.startswith(("http://", "https://")):
        return address.rstrip("/")
    dashboard_host = str(ray_cfg.get("dashboard_host") or local_cfg.get("dashboard_host") or "").strip()
    dashboard_port = int(ray_cfg.get("dashboard_port") or local_cfg.get("dashboard_port") or 8265)
    if address.startswith("ray://"):
        parsed = urlparse(address)
        host = dashboard_host or parsed.hostname or "127.0.0.1"
        return f"http://{host}:{dashboard_port}"
    if dashboard_host:
        return f"http://{dashboard_host}:{dashboard_port}"
    raise ValueError("unable to derive Ray dashboard URL from ray.address")


def _snapshot_message_for_status(status: str) -> str:
    mapping = {
        JobStatus.SUBMITTED.value: "job submitted to Ray Jobs API",
        JobStatus.RUNNING.value: "job running",
        JobStatus.CANCELING.value: "job cancel requested",
        JobStatus.CANCELED.value: "job canceled",
        JobStatus.SUCCEEDED.value: "job completed",
        JobStatus.FAILED.value: "job failed",
    }
    return mapping.get(status, f"job status: {status}")


def _jobs_api_entrypoint_resources(config: Dict[str, Any]) -> Dict[str, Any]:
    pending_wait = _pending_wait_metadata(config)
    requested = pending_wait.get("requested_actor_resources", {}) if isinstance(pending_wait, dict) else {}
    placement = requested.get("placement_resources", {}) if isinstance(requested.get("placement_resources"), dict) else {}

    def _coerce_non_negative_number(value: Any) -> Optional[float]:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return None
        return parsed if parsed >= 0 else None

    entrypoint_num_cpus = _coerce_non_negative_number(requested.get("num_cpus"))
    entrypoint_num_gpus = _coerce_non_negative_number(requested.get("num_gpus"))
    entrypoint_resources = {
        str(key): float(value)
        for key, value in placement.items()
        if str(key).strip() and _coerce_non_negative_number(value) not in {None, 0.0}
    }
    return {
        "entrypoint_num_cpus": entrypoint_num_cpus,
        "entrypoint_num_gpus": entrypoint_num_gpus,
        "entrypoint_resources": entrypoint_resources,
    }


class RayJobsAPIClient:
    uses_detached_manager = False

    def __init__(
        self,
        *,
        ray_address: str,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.ray_address = str(ray_address or "").strip()
        self.config = copy.deepcopy(config) if isinstance(config, dict) else config
        self.dashboard_url = _derive_dashboard_url(self.ray_address, self.config)
        self.client = JobSubmissionClient(self.dashboard_url)
        self.job_store = build_job_state_store(self.config)

    def _supports_resume(self, config: Dict[str, Any], task: str) -> bool:
        service_cfg = config.get("service", {}) if isinstance(config.get("service"), dict) else {}
        task_options = service_cfg.get("task_options", {}) if isinstance(service_cfg.get("task_options"), dict) else {}
        task_cfg = task_options.get(task, {}) if isinstance(task_options.get(task), dict) else {}
        return bool(task_cfg.get("supports_resume", False))

    def _build_pending_snapshot(self, job_id: str, task: str, config: Dict[str, Any]) -> Dict[str, Any]:
        experiment_record = config.get("__experiment_config_record__", {}) if isinstance(config, dict) else {}
        pending_wait = _pending_wait_metadata(config)
        snapshot = _build_job_snapshot(
            job_id=job_id,
            task=task,
            metadata={
                "ray_address": config.get("ray", {}).get("address"),
                "resources": copy.deepcopy(config.get("ray", {}).get("remote", {})),
                "backend": "ray_jobs_api",
                "dashboard_url": self.dashboard_url,
                "pending_reason": "waiting_for_jobs_api_driver_start",
                "status_hint": "job submitted; waiting for the Ray Jobs API driver to start",
                "requested_actor_resources": copy.deepcopy(pending_wait.get("requested_actor_resources", {})),
                "resource_policy": copy.deepcopy(pending_wait.get("resource_policy", {})),
                "actor_start_timeout_seconds": pending_wait.get("actor_start_timeout_seconds", 0.0),
                "submitted_config": copy.deepcopy(experiment_record.get("submitted_config") or {}),
                "effective_config": copy.deepcopy(experiment_record.get("effective_config") or {}),
                "resolved_runtime": copy.deepcopy(experiment_record.get("resolved_runtime") or {}),
            },
            supports_resume=self._supports_resume(config, task),
        )
        snapshot.message = "job accepted and queued; waiting for the Ray Jobs API driver to start"
        snapshot.updated_at = _utc_now_iso()
        return snapshot.to_dict()

    def _persist_snapshot(self, snapshot: Dict[str, Any]) -> None:
        if self.job_store is None:
            return
        try:
            self.job_store.persist_snapshot(copy.deepcopy(snapshot))
        except Exception:
            pass

    def _append_store_log(
        self,
        job_id: str,
        stage: str,
        message: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self.job_store is None:
            return
        item: Dict[str, Any] = {
            "time": _utc_now_iso(),
            "stage": stage,
            "message": message,
        }
        if isinstance(extra, dict) and extra:
            item["extra"] = copy.deepcopy(extra)
        try:
            self.job_store.append_log(job_id, item)
        except Exception:
            pass

    def _working_dir_local_path(self, config: Optional[Dict[str, Any]]) -> Optional[Path]:
        runtime_extensions = (
            config.get("runtime_extensions", {})
            if isinstance(config, dict) and isinstance(config.get("runtime_extensions"), dict)
            else {}
        )
        resolved_workspaces = runtime_extensions.get("resolved_workspaces", []) or []
        if not isinstance(resolved_workspaces, list):
            return None
        for workspace in resolved_workspaces:
            if not isinstance(workspace, dict):
                continue
            runtime_env_cfg = workspace.get("runtime_env", {})
            if not isinstance(runtime_env_cfg, dict) or not bool(runtime_env_cfg.get("working_dir", False)):
                continue
            local_path = str(workspace.get("local_path") or "").strip()
            if local_path:
                return Path(local_path).expanduser().resolve()
        return None

    def _submission_payload_path(self, job_id: str, config: Optional[Dict[str, Any]]) -> tuple[Path, str]:
        working_dir = self._working_dir_local_path(config)
        if working_dir is not None:
            path = working_dir / ".rayexp" / "runtime" / "ray_jobs_api_submit" / f"{job_id}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            return path, path.relative_to(working_dir).as_posix()
        # Keep fallback payloads under a repo path that is included in the
        # default Ray working_dir bundle. `.cache/` is gitignored, and Ray's
        # packager respects `.gitignore`, which makes the entrypoint config
        # disappear on the remote cluster.
        root = rm.PROJECT_ROOT / ".rayexp" / "ray_jobs_api_submit"
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"{job_id}.json"
        relative = path.relative_to(rm.PROJECT_ROOT).as_posix()
        return path, relative

    def _augment_runtime_env_for_jobs_api(self, runtime_env: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        merged = copy.deepcopy(runtime_env) if isinstance(runtime_env, dict) else {}
        repo_src = (rm.PROJECT_ROOT / "src").resolve()
        if not repo_src.is_dir():
            return merged
        try:
            packaged = rm._package_runtime_env_local_paths({"py_modules": [repo_src.as_posix()]})
        except Exception:
            return merged
        extra_modules = _dedupe_text_items(packaged.get("py_modules", []))
        if not extra_modules:
            return merged
        merged["py_modules"] = _dedupe_text_items(
            list(merged.get("py_modules", []) or []) + extra_modules
        )
        return merged

    def _entrypoint_python_command(self) -> str:
        ray_cfg = self.config.get("ray", {}) if isinstance(self.config, dict) else {}
        jobs_api_py_executable = str(ray_cfg.get("jobs_api_py_executable") or "").strip()
        if jobs_api_py_executable and jobs_api_py_executable.lower() != "null":
            return shlex.quote(jobs_api_py_executable)
        python_cfg = self.config.get("python", {}) if isinstance(self.config, dict) else {}
        executable = str(python_cfg.get("executable") or "").strip()
        if executable and executable.lower() != "null":
            return shlex.quote(executable)
        conda_env = str(python_cfg.get("conda_env") or "").strip()
        if conda_env:
            return f"conda run --no-capture-output -n {shlex.quote(conda_env)} python"
        return "python"

    def _load_store_snapshot(self, job_id: str) -> Optional[Dict[str, Any]]:
        if self.job_store is None:
            return None
        try:
            return copy.deepcopy(self.job_store.get_snapshot(job_id))
        except Exception:
            return None

    def _job_logs_text(self, job_id: str) -> str:
        try:
            return str(self.client.get_job_logs(job_id) or "")
        except Exception:
            return ""

    def _extract_final_snapshot_from_logs(self, job_id: str) -> Optional[Dict[str, Any]]:
        lines = self._job_logs_text(job_id).splitlines()
        for line in reversed(lines):
            if not line.startswith(JOB_FINAL_SNAPSHOT_MARKER):
                continue
            payload = line[len(JOB_FINAL_SNAPSHOT_MARKER) :].strip()
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict) and str(data.get("job_id") or "") == job_id:
                return copy.deepcopy(data)
        return None

    def _preferred_snapshot(
        self,
        job_id: str,
        *,
        fallback: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        final_snapshot = self._extract_final_snapshot_from_logs(job_id)
        if isinstance(final_snapshot, dict):
            return final_snapshot
        if isinstance(fallback, dict):
            return copy.deepcopy(fallback)
        return self._load_store_snapshot(job_id)

    def _get_job_info(self, job_id: str) -> Dict[str, Any]:
        try:
            return _coerce_job_info(self.client.get_job_info(job_id))
        except Exception:
            status = _normalize_ray_job_status(self.client.get_job_status(job_id))
            return {"job_id": job_id, "status": status, "metadata": {}}

    def _snapshot_from_job_info(self, job_id: str, info: Dict[str, Any]) -> Dict[str, Any]:
        metadata = info.get("metadata") if isinstance(info.get("metadata"), dict) else {}
        task = str(metadata.get("rayrl_task") or metadata.get("task") or "unknown")
        status = str(info.get("status") or JobStatus.SUBMITTED.value)
        now = _utc_now_iso()
        snapshot = _build_job_snapshot(
            job_id=job_id,
            task=task,
            metadata={
                "backend": "ray_jobs_api",
                "dashboard_url": self.dashboard_url,
                **copy.deepcopy(metadata),
            },
            supports_resume=False,
        ).to_dict()
        snapshot["status"] = status
        snapshot["message"] = str(info.get("message") or _snapshot_message_for_status(status))
        snapshot["updated_at"] = now
        if status in _final_status_values():
            snapshot["finished_at"] = now
        return snapshot

    def _reconcile_snapshot(self, job_id: str, snapshot: Optional[Dict[str, Any]], info: Dict[str, Any]) -> Dict[str, Any]:
        current = copy.deepcopy(snapshot) if isinstance(snapshot, dict) else self._snapshot_from_job_info(job_id, info)
        info_status = str(info.get("status") or "").strip().lower()
        if not info_status:
            return current
        current_status = str(current.get("status") or "").strip().lower()
        if current_status in _final_status_values():
            return current
        if info_status == JobStatus.RUNNING.value:
            if current_status not in _final_status_values():
                current["status"] = JobStatus.RUNNING.value
                current["message"] = str(current.get("message") or _snapshot_message_for_status(JobStatus.RUNNING.value))
                current["updated_at"] = _utc_now_iso()
            return current
        if info_status == JobStatus.SUBMITTED.value:
            if current_status not in _final_status_values():
                current["status"] = JobStatus.SUBMITTED.value
                current["message"] = str(info.get("message") or _snapshot_message_for_status(JobStatus.SUBMITTED.value))
                current["updated_at"] = _utc_now_iso()
            return current
        current["status"] = info_status
        current["message"] = str(info.get("message") or _snapshot_message_for_status(info_status))
        current["updated_at"] = _utc_now_iso()
        if info_status in _final_status_values() and not current.get("finished_at"):
            current["finished_at"] = current["updated_at"]
        if info_status == JobStatus.FAILED.value and not isinstance(current.get("error"), dict):
            current["error"] = {
                "type": str(info.get("error_type") or "RayJobFailed"),
                "message": str(info.get("message") or "job failed"),
            }
        return current

    def _filtered_snapshots_from_store(
        self,
        *,
        status: Optional[str] = None,
        statuses: Optional[List[str]] = None,
        task: Optional[str] = None,
        tasks: Optional[List[str]] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        if self.job_store is None:
            return []
        return [
            copy.deepcopy(item)
            for item in self.job_store.list_jobs(
                status=status,
                statuses=statuses,
                task=task,
                tasks=tasks,
                limit=limit,
                offset=offset,
            )
        ]

    def _iter_ray_jobs_api_jobs(self) -> Iterable[Dict[str, Any]]:
        listing = self.client.list_jobs()
        items = listing.values() if isinstance(listing, dict) else listing
        for item in items or []:
            payload = _coerce_job_info(item)
            metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
            if str(metadata.get("rayrl_backend") or "") != "jobs_api":
                continue
            yield payload

    def submit_job(self, config: Dict[str, Any]) -> Dict[str, Any]:
        job_id = str(config.get("job_id") or "")
        if not job_id:
            from uuid import uuid4

            job_id = uuid4().hex
        task = _task_type_from_config(config)
        submitted_config = copy.deepcopy(config)
        prepared_override = submitted_config.pop("__prepared_job_config__", None)
        prepared_config = _prepare_job_config(submitted_config, job_id, prepared_config=prepared_override)
        payload_config = copy.deepcopy(submitted_config)
        payload_config["job_id"] = job_id
        payload_config["__prepared_job_config__"] = copy.deepcopy(prepared_config)
        snapshot = self._build_pending_snapshot(job_id, task, prepared_config)
        self._persist_snapshot(snapshot)
        self._append_store_log(job_id, "submit", "job accepted")
        config_path, relative_path = self._submission_payload_path(job_id, prepared_config)
        config_path.write_text(json.dumps(payload_config, ensure_ascii=False, indent=2), encoding="utf-8")
        runtime_env = rm.build_packaged_actor_runtime_env(
            prepared_config,
            include_pip=rm._actor_runtime_env_should_include_pip(prepared_config),
        )
        runtime_env = self._augment_runtime_env_for_jobs_api(runtime_env)
        metadata = {
            "rayrl_backend": "jobs_api",
            "rayrl_job_id": job_id,
            "rayrl_task": task,
        }
        entrypoint_resources = _jobs_api_entrypoint_resources(prepared_config)
        try:
            self.client.submit_job(
                entrypoint=(
                    f"{self._entrypoint_python_command()} -m src.service.ray_jobs_entrypoint "
                    f"--job-id {shlex.quote(job_id)} "
                    f"--config {shlex.quote(relative_path)}"
                ),
                job_id=job_id,
                runtime_env=runtime_env,
                metadata=metadata,
                entrypoint_num_cpus=entrypoint_resources["entrypoint_num_cpus"],
                entrypoint_num_gpus=entrypoint_resources["entrypoint_num_gpus"],
                entrypoint_resources=entrypoint_resources["entrypoint_resources"] or None,
            )
        except Exception as exc:
            snapshot["status"] = JobStatus.FAILED.value
            snapshot["message"] = "failed to submit job to Ray Jobs API"
            snapshot["error"] = {"type": type(exc).__name__, "message": str(exc)}
            snapshot["finished_at"] = _utc_now_iso()
            snapshot["updated_at"] = _utc_now_iso()
            self._persist_snapshot(snapshot)
            self._append_store_log(job_id, "error", snapshot["message"], snapshot["error"])
            raise
        return {
            "job_id": job_id,
            "task": task,
            "status": snapshot["status"],
            "snapshot": snapshot,
        }

    def get_job(self, job_id: str) -> JobSnapshot:
        snapshot = self._preferred_snapshot(job_id)
        info = self._get_job_info(job_id)
        merged = self._reconcile_snapshot(job_id, snapshot, info)
        return job_snapshot_from_dict(merged)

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
        items = self._filtered_snapshots_from_store(
            status=status,
            statuses=statuses,
            task=task,
            tasks=tasks,
            limit=limit,
            offset=offset,
        )
        if not items:
            normalized_statuses = set(_normalize_filter_values(status, statuses))
            normalized_tasks = set(_normalize_filter_values(task, tasks))
            results: List[Dict[str, Any]] = []
            for info in self._iter_ray_jobs_api_jobs():
                snapshot = self._snapshot_from_job_info(str(info.get("job_id") or ""), info)
                item_status = str(snapshot.get("status") or "").lower()
                item_task = str(snapshot.get("task") or "").lower()
                if normalized_statuses and item_status not in normalized_statuses:
                    continue
                if normalized_tasks and item_task not in normalized_tasks:
                    continue
                results.append(snapshot)
            results.sort(key=lambda item: item.get("created_at", ""), reverse=True)
            items = results[offset : offset + max(1, int(limit))]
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
                "job_id": item.job_id,
                "jobId": item.job_id,
                "task": item.task,
                "status": item.status,
                "created_at": item.created_at,
                "updated_at": item.updated_at,
                "createdAt": item.created_at,
                "updatedAt": item.updated_at,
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
        items = self.list_jobs(status=status, statuses=statuses, task=task, tasks=tasks, limit=10000, offset=0)
        by_status: Dict[str, int] = {}
        by_task: Dict[str, int] = {}
        active = 0
        final = 0
        final_statuses = _final_status_values()
        for item in items:
            item_status = str(item.status or "").lower()
            item_task = str(item.task or "").lower()
            by_status[item_status] = by_status.get(item_status, 0) + 1
            by_task[item_task] = by_task.get(item_task, 0) + 1
            if item_status in final_statuses:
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
                items.append(self.get_job(job_id).to_dict())
            except Exception:
                missing_ids.append(job_id)
        return {
            "count": len(items),
            "items": items,
            "missing_ids": missing_ids,
        }

    def _terminal_snapshot(self, job_id: str, *, status: str, message: str) -> JobSnapshot:
        snapshot = self._preferred_snapshot(job_id)
        if snapshot is None:
            info = self._get_job_info(job_id)
            snapshot = self._snapshot_from_job_info(job_id, info)
        snapshot["status"] = status
        snapshot["message"] = message
        snapshot["updated_at"] = _utc_now_iso()
        if status in _final_status_values():
            snapshot["finished_at"] = snapshot.get("finished_at") or snapshot["updated_at"]
        self._persist_snapshot(snapshot)
        return job_snapshot_from_dict(snapshot)

    def cancel_job(self, job_id: str) -> JobSnapshot:
        self.client.stop_job(job_id)
        self._append_store_log(job_id, "cancel", "cancel requested via Ray Jobs API")
        return self._terminal_snapshot(job_id, status=JobStatus.CANCELING.value, message="cancel requested")

    def interrupt_job(self, job_id: str) -> JobSnapshot:
        self.client.stop_job(job_id)
        self._append_store_log(job_id, "interrupt", "interrupt maps to cancel via Ray Jobs API")
        return self._terminal_snapshot(
            job_id,
            status=JobStatus.CANCELING.value,
            message="interrupt maps to cancel for Ray Jobs API backend",
        )

    def resume_job(self, job_id: str) -> JobSnapshot:
        snapshot = self.get_job(job_id).to_dict()
        snapshot["message"] = "resume is not supported for Ray Jobs API backend"
        snapshot.setdefault("metadata", {})
        snapshot["metadata"]["resume_unsupported"] = True
        return job_snapshot_from_dict(snapshot)

    def delete_job(self, job_id: str) -> Dict[str, Any]:
        self.client.delete_job(job_id)
        if self.job_store is not None:
            try:
                return self.job_store.delete_job(job_id)
            except Exception:
                pass
        return {"job_id": job_id, "deleted": True}

    def get_logs(self, job_id: str, tail: int = 200) -> Dict[str, Any]:
        if self.job_store is not None:
            try:
                return copy.deepcopy(self.job_store.get_logs(job_id, tail))
            except Exception:
                pass
        safe_tail = max(1, min(int(tail), 10000))
        lines = self._job_logs_text(job_id).splitlines()
        items = [{"time": None, "stage": "ray_job", "message": line} for line in lines[-safe_tail:]]
        try:
            status = _normalize_ray_job_status(self.client.get_job_status(job_id))
        except Exception:
            status = None
        return {
            "job_id": job_id,
            "status": status or JobStatus.SUBMITTED.value,
            "total": len(lines),
            "tail": safe_tail,
            "items": items,
        }

    def get_latest_frame(self, job_id: str) -> Dict[str, Any]:
        snapshot = self.get_job(job_id)
        return {
            "jobId": job_id,
            "status": snapshot.status,
            "frameCount": 0,
            "frame": None,
        }

    def get_frames(self, job_id: str, limit: int = 100) -> Dict[str, Any]:
        snapshot = self.get_job(job_id)
        return {
            "jobId": job_id,
            "status": snapshot.status,
            "frameCount": 0,
            "items": [],
        }

    def reset(self) -> bool:
        return True

    def warmup(self) -> Dict[str, Any]:
        return {
            "backend": "ray_jobs_api",
            "ray_address": self.ray_address,
            "dashboard_url": self.dashboard_url,
            "version": self.client.get_version(),
            "job_store": self.job_store.signature() if self.job_store is not None else None,
        }

    def close(self) -> None:
        return None
