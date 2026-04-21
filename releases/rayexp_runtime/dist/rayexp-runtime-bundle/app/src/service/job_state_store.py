from __future__ import annotations

import copy
import json
import os
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None

from src.object_storage import (
    ObjectStorageClient,
    build_object_storage_uri,
    is_object_storage_backend,
    join_object_key,
    normalize_object_key,
    parse_object_storage_uri,
)


DEFAULT_JOB_STORE_ROOT = "./artifacts/job_store"
DEFAULT_SHARD_COUNT = 256


def resolve_job_store_config(
    config: Optional[Dict[str, Any]],
    *,
    project_root: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    if not isinstance(config, dict):
        return None

    raw = None
    if isinstance(config.get("job_store"), dict):
        raw = copy.deepcopy(config.get("job_store"))
    else:
        system_cfg = config.get("system")
        if isinstance(system_cfg, dict) and isinstance(system_cfg.get("job_store"), dict):
            raw = copy.deepcopy(system_cfg.get("job_store"))
    if not isinstance(raw, dict):
        return None

    if not bool(raw.get("enabled", False)):
        return None

    backend = str(raw.get("backend") or "filesystem").strip().lower() or "filesystem"
    if backend == "filesystem":
        def _resolve_path(value: Any, default: str) -> str:
            raw_value = str(value or default).strip() or default
            path = Path(raw_value).expanduser()
            if path.is_absolute():
                return path.resolve().as_posix()
            if project_root is not None:
                return (project_root / path).resolve().as_posix()
            return path.resolve().as_posix()

        root_dir = _resolve_path(raw.get("root_dir"), DEFAULT_JOB_STORE_ROOT)
        index_cfg = copy.deepcopy(raw.get("index")) if isinstance(raw.get("index"), dict) else {}
        shard_count = int(index_cfg.get("shard_count", DEFAULT_SHARD_COUNT) or DEFAULT_SHARD_COUNT)
        shard_count = max(1, shard_count)
        index_root_dir = _resolve_path(index_cfg.get("root_dir"), str(Path(root_dir) / "index"))

        return {
            "enabled": True,
            "backend": backend,
            "root_dir": root_dir,
            "jobs_dir": str(Path(root_dir) / "jobs"),
            "index": {
                "enabled": True,
                "mode": "sharded",
                "root_dir": index_root_dir,
                "shard_count": shard_count,
                "authoritative": bool(index_cfg.get("authoritative", True)),
            },
        }

    if is_object_storage_backend(backend):
        bucket = str(raw.get("bucket") or "").strip()
        root_value = str(raw.get("root_dir") or raw.get("root_prefix") or "").strip()
        if root_value.startswith("s3://"):
            parsed_bucket, parsed_key = parse_object_storage_uri(root_value)
            if not bucket:
                bucket = parsed_bucket
            root_prefix = parsed_key
        else:
            root_prefix = normalize_object_key(root_value)
        if not bucket:
            raise ValueError("object-storage job_store requires bucket or s3:// root_dir")

        def _resolve_local_cache_dir(value: Any) -> str:
            raw_value = str(value or "").strip()
            if not raw_value:
                base = project_root if project_root is not None else Path(tempfile.gettempdir())
                return (base / "artifacts" / "cache" / "job_store").resolve().as_posix()
            path = Path(raw_value).expanduser()
            if path.is_absolute():
                return path.resolve().as_posix()
            if project_root is not None:
                return (project_root / path).resolve().as_posix()
            return path.resolve().as_posix()

        index_cfg = copy.deepcopy(raw.get("index")) if isinstance(raw.get("index"), dict) else {}
        shard_count = int(index_cfg.get("shard_count", DEFAULT_SHARD_COUNT) or DEFAULT_SHARD_COUNT)
        shard_count = max(1, shard_count)
        index_root_value = str(index_cfg.get("root_prefix") or index_cfg.get("root_dir") or "").strip()
        if index_root_value.startswith("s3://"):
            parsed_bucket, parsed_key = parse_object_storage_uri(index_root_value)
            if not bucket:
                bucket = parsed_bucket
            index_root_prefix = parsed_key
        else:
            index_root_prefix = normalize_object_key(index_root_value or join_object_key(root_prefix, "index"))

        return {
            "enabled": True,
            "backend": backend,
            "bucket": bucket,
            "root_dir": build_object_storage_uri(bucket, root_prefix),
            "root_prefix": root_prefix,
            "jobs_prefix": join_object_key(root_prefix, "jobs"),
            "local_cache_dir": _resolve_local_cache_dir(raw.get("local_cache_dir")),
            "s3": copy.deepcopy(raw.get("s3")) if isinstance(raw.get("s3"), dict) else {},
            "index": {
                "enabled": True,
                "mode": "sharded",
                "root_dir": build_object_storage_uri(bucket, index_root_prefix),
                "root_prefix": index_root_prefix,
                "shard_count": shard_count,
                "authoritative": bool(index_cfg.get("authoritative", True)),
            },
        }

    raise ValueError(f"unsupported job_store backend: {backend}")


def build_job_state_store(
    config: Optional[Dict[str, Any]],
    *,
    project_root: Optional[Path] = None,
):
    resolved = resolve_job_store_config(config, project_root=project_root)
    if resolved is None:
        return None
    backend = str(resolved.get("backend") or "").strip().lower()
    if backend == "filesystem":
        return FilesystemJobStateStore(resolved)
    if is_object_storage_backend(backend):
        return ObjectStorageJobStateStore(resolved)
    return FilesystemJobStateStore(resolved)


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


class FilesystemJobStateStore:
    def __init__(self, config: Dict[str, Any]):
        self.config = copy.deepcopy(config)
        self.root_dir = Path(self.config["root_dir"]).expanduser().resolve()
        self.jobs_dir = Path(self.config["jobs_dir"]).expanduser().resolve()
        index_cfg = self.config.get("index", {}) if isinstance(self.config.get("index"), dict) else {}
        self.index_root_dir = Path(index_cfg.get("root_dir", self.root_dir / "index")).expanduser().resolve()
        self.shard_count = max(1, int(index_cfg.get("shard_count", DEFAULT_SHARD_COUNT) or DEFAULT_SHARD_COUNT))
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.index_root_dir.mkdir(parents=True, exist_ok=True)

    def signature(self) -> Dict[str, Any]:
        return {
            "backend": "filesystem",
            "root_dir": self.root_dir.as_posix(),
            "index_root_dir": self.index_root_dir.as_posix(),
            "shard_count": self.shard_count,
        }

    def job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / str(job_id)

    def snapshot_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "snapshot.json"

    def logs_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "logs.jsonl"

    def persist_snapshot(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        job_id = str(snapshot.get("job_id") or "").strip()
        if not job_id:
            raise ValueError("snapshot.job_id is required")
        normalized = copy.deepcopy(snapshot)
        job_dir = self.job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        snapshot_path = self.snapshot_path(job_id)
        with self._file_lock(snapshot_path.with_suffix(".lock")):
            self._atomic_write_json(snapshot_path, normalized)
        self._write_index_entry(self._summary_from_snapshot(normalized))
        return normalized

    def append_log(self, job_id: str, item: Dict[str, Any]) -> Dict[str, Any]:
        normalized_job_id = str(job_id or "").strip()
        if not normalized_job_id:
            raise ValueError("job_id is required")
        normalized_item = copy.deepcopy(item)
        logs_path = self.logs_path(normalized_job_id)
        logs_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(normalized_item, ensure_ascii=False, sort_keys=True)
        with self._file_lock(logs_path.with_suffix(".lock")):
            with logs_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        return normalized_item

    def get_snapshot(self, job_id: str) -> Dict[str, Any]:
        resolved_job_id, entry = self._resolve_index_entry(job_id)
        snapshot_path = Path(entry["snapshot_path"]).expanduser().resolve()
        if not snapshot_path.is_file():
            raise KeyError(f"job snapshot missing for indexed job: {resolved_job_id}")
        try:
            payload = json.loads(snapshot_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise KeyError(f"failed to read persisted snapshot for job {resolved_job_id}: {exc}") from exc
        if not isinstance(payload, dict):
            raise KeyError(f"persisted snapshot for job {resolved_job_id} is not a JSON object")
        return payload

    def get_logs(self, job_id: str, tail: int = 200) -> Dict[str, Any]:
        resolved_job_id, entry = self._resolve_index_entry(job_id)
        safe_tail = max(1, min(int(tail), 10000))
        logs_path = Path(entry["logs_path"]).expanduser().resolve()
        items: List[Dict[str, Any]] = []
        if logs_path.is_file():
            try:
                lines = logs_path.read_text(encoding="utf-8").splitlines()
            except OSError as exc:
                raise KeyError(f"failed to read persisted logs for job {resolved_job_id}: {exc}") from exc
            for line in lines[-safe_tail:]:
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    item = {"time": None, "stage": "unknown", "message": line}
                if isinstance(item, dict):
                    items.append(item)
        return {
            "job_id": resolved_job_id,
            "status": str(entry.get("status", "")),
            "total": len(items),
            "tail": safe_tail,
            "items": items,
        }

    def list_jobs(
        self,
        *,
        status: Optional[str] = None,
        statuses: Optional[List[str]] = None,
        task: Optional[str] = None,
        tasks: Optional[List[str]] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        normalized_statuses = set(_normalize_filter_values(status, statuses))
        normalized_tasks = set(_normalize_filter_values(task, tasks))
        items: List[Dict[str, Any]] = []
        for entry in self._iter_index_entries():
            entry_status = str(entry.get("status", "")).lower()
            entry_task = str(entry.get("task", "")).lower()
            if normalized_statuses and entry_status not in normalized_statuses:
                continue
            if normalized_tasks and entry_task not in normalized_tasks:
                continue
            snapshot_path = Path(entry.get("snapshot_path", "")).expanduser().resolve()
            if not snapshot_path.is_file():
                continue
            items.append(copy.deepcopy(entry))
        items.sort(key=lambda item: str(item.get("updated_at", "")), reverse=True)
        safe_offset = max(0, int(offset or 0))
        safe_limit = max(1, min(int(limit or 100), 10000))
        return items[safe_offset : safe_offset + safe_limit]

    def delete_job(self, job_id: str) -> Dict[str, Any]:
        resolved_job_id, entry = self._resolve_index_entry(job_id)
        snapshot_path = Path(entry["snapshot_path"]).expanduser().resolve()
        logs_path = Path(entry["logs_path"]).expanduser().resolve()
        self._delete_index_entry(resolved_job_id)
        for path in [snapshot_path, logs_path]:
            try:
                if path.exists():
                    path.unlink()
            except OSError:
                pass
        job_dir = self.job_dir(resolved_job_id)
        try:
            if job_dir.exists():
                job_dir.rmdir()
        except OSError:
            pass
        return {"job_id": resolved_job_id, "deleted": True}

    def _summary_from_snapshot(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        job_id = str(snapshot.get("job_id") or "")
        summary = {
            "job_id": job_id,
            "jobId": job_id,
            "task": snapshot.get("task"),
            "status": snapshot.get("status"),
            "message": snapshot.get("message"),
            "created_at": snapshot.get("created_at"),
            "updated_at": snapshot.get("updated_at"),
            "createdAt": snapshot.get("createdAt", snapshot.get("created_at")),
            "updatedAt": snapshot.get("updatedAt", snapshot.get("updated_at")),
            "started_at": snapshot.get("started_at"),
            "finished_at": snapshot.get("finished_at"),
            "completed_iterations": snapshot.get("completed_iterations"),
            "total_iterations": snapshot.get("total_iterations"),
            "progress_percent": snapshot.get("progress_percent"),
            "snapshot_path": self.snapshot_path(job_id).resolve().as_posix(),
            "logs_path": self.logs_path(job_id).resolve().as_posix(),
        }
        return summary

    def _shard_name(self, job_id: str) -> str:
        shard = sum(ord(ch) for ch in str(job_id)) % self.shard_count
        return f"{shard:03d}.json"

    def _shard_path(self, shard_name: str) -> Path:
        return self.index_root_dir / shard_name

    def _load_shard(self, shard_path: Path) -> Dict[str, Any]:
        if not shard_path.exists():
            return {"jobs": {}}
        try:
            payload = json.loads(shard_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"jobs": {}}
        if not isinstance(payload, dict):
            return {"jobs": {}}
        jobs = payload.get("jobs")
        if not isinstance(jobs, dict):
            return {"jobs": {}}
        return {"jobs": jobs}

    def _write_shard(self, shard_path: Path, payload: Dict[str, Any]) -> None:
        shard_path.parent.mkdir(parents=True, exist_ok=True)
        self._atomic_write_json(shard_path, payload)

    def _write_index_entry(self, entry: Dict[str, Any]) -> None:
        job_id = str(entry.get("job_id") or "").strip()
        if not job_id:
            raise ValueError("job index entry requires job_id")
        shard_path = self._shard_path(self._shard_name(job_id))
        with self._file_lock(shard_path.with_suffix(".lock")):
            payload = self._load_shard(shard_path)
            payload["jobs"][job_id] = copy.deepcopy(entry)
            self._write_shard(shard_path, payload)

    def _delete_index_entry(self, job_id: str) -> None:
        shard_path = self._shard_path(self._shard_name(job_id))
        with self._file_lock(shard_path.with_suffix(".lock")):
            payload = self._load_shard(shard_path)
            payload.get("jobs", {}).pop(job_id, None)
            self._write_shard(shard_path, payload)

    def _iter_index_entries(self) -> Iterator[Dict[str, Any]]:
        for shard_path in sorted(self.index_root_dir.glob("*.json")):
            payload = self._load_shard(shard_path)
            jobs = payload.get("jobs", {})
            if not isinstance(jobs, dict):
                continue
            for entry in jobs.values():
                if isinstance(entry, dict):
                    yield copy.deepcopy(entry)

    def _resolve_index_entry(self, requested_job_id: str) -> Tuple[str, Dict[str, Any]]:
        requested = str(requested_job_id or "").strip()
        if not requested:
            raise KeyError("job_id is empty")
        exact_shard_path = self._shard_path(self._shard_name(requested))
        exact_payload = self._load_shard(exact_shard_path)
        exact_jobs = exact_payload.get("jobs", {})
        if isinstance(exact_jobs, dict) and requested in exact_jobs:
            return requested, copy.deepcopy(exact_jobs[requested])

        matches: List[Tuple[str, Dict[str, Any]]] = []
        for entry in self._iter_index_entries():
            candidate = str(entry.get("job_id") or "").strip()
            if candidate.startswith(requested):
                matches.append((candidate, entry))
        if not matches:
            raise KeyError(
                f"job_id not found: {requested}. "
                "Use the full 32-character job id, or a unique prefix."
            )
        if len(matches) > 1:
            preview = ", ".join(match[0] for match in matches[:5])
            extra = "" if len(matches) <= 5 else f", ... ({len(matches)} matches)"
            raise KeyError(
                f"job_id prefix is ambiguous: {requested}. "
                f"Matches: {preview}{extra}"
            )
        return matches[0][0], copy.deepcopy(matches[0][1])

    def _atomic_write_json(self, path: Path, payload: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            temp_name = handle.name
        os.replace(temp_name, path)

    @contextmanager
    def _file_lock(self, lock_path: Path):
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+", encoding="utf-8") as handle:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class ObjectStorageJobStateStore:
    def __init__(self, config: Dict[str, Any]):
        self.config = copy.deepcopy(config)
        self.backend = str(self.config.get("backend") or "minio").strip().lower() or "minio"
        self.bucket = str(self.config.get("bucket") or "").strip()
        self.root_prefix = normalize_object_key(self.config.get("root_prefix"))
        self.jobs_prefix = normalize_object_key(self.config.get("jobs_prefix"))
        self.local_cache_dir = Path(str(self.config.get("local_cache_dir"))).expanduser().resolve()
        self.local_cache_dir.mkdir(parents=True, exist_ok=True)
        self.index_cfg = self.config.get("index", {}) if isinstance(self.config.get("index"), dict) else {}
        self.index_root_prefix = normalize_object_key(self.index_cfg.get("root_prefix"))
        self.shard_count = max(1, int(self.index_cfg.get("shard_count", DEFAULT_SHARD_COUNT) or DEFAULT_SHARD_COUNT))
        self.client = ObjectStorageClient.from_storage_config(
            {
                "backend": self.backend,
                "bucket": self.bucket,
                "root_dir": self.config.get("root_dir"),
                "s3": copy.deepcopy(self.config.get("s3") or {}),
            }
        )
        self._lock = threading.RLock()

    def signature(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "bucket": self.bucket,
            "root_dir": build_object_storage_uri(self.bucket, self.root_prefix),
            "index_root_dir": build_object_storage_uri(self.bucket, self.index_root_prefix),
            "shard_count": self.shard_count,
        }

    def snapshot_key(self, job_id: str) -> str:
        return join_object_key(self.jobs_prefix, job_id, "snapshot.json")

    def logs_key(self, job_id: str) -> str:
        return join_object_key(self.jobs_prefix, job_id, "logs.jsonl")

    def persist_snapshot(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        job_id = str(snapshot.get("job_id") or "").strip()
        if not job_id:
            raise ValueError("snapshot.job_id is required")
        normalized = copy.deepcopy(snapshot)
        self._upload_json(self.snapshot_key(job_id), normalized)
        self._write_index_entry(self._summary_from_snapshot(normalized))
        return normalized

    def append_log(self, job_id: str, item: Dict[str, Any]) -> Dict[str, Any]:
        normalized_job_id = str(job_id or "").strip()
        if not normalized_job_id:
            raise ValueError("job_id is required")
        normalized_item = copy.deepcopy(item)
        logs_key = self.logs_key(normalized_job_id)
        lines = self._read_text_lines(logs_key)
        lines.append(json.dumps(normalized_item, ensure_ascii=False, sort_keys=True))
        self._upload_text(logs_key, "\n".join(lines) + "\n")
        return normalized_item

    def get_snapshot(self, job_id: str) -> Dict[str, Any]:
        resolved_job_id, entry = self._resolve_index_entry(job_id)
        payload = self._download_json(str(entry["snapshot_path"]))
        if not isinstance(payload, dict):
            raise KeyError(f"persisted snapshot for job {resolved_job_id} is not a JSON object")
        return payload

    def get_logs(self, job_id: str, tail: int = 200) -> Dict[str, Any]:
        resolved_job_id, entry = self._resolve_index_entry(job_id)
        safe_tail = max(1, min(int(tail), 10000))
        items: List[Dict[str, Any]] = []
        for line in self._read_text_lines(str(entry["logs_path"]))[-safe_tail:]:
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                item = {"time": None, "stage": "unknown", "message": line}
            if isinstance(item, dict):
                items.append(item)
        return {
            "job_id": resolved_job_id,
            "status": str(entry.get("status", "")),
            "total": len(items),
            "tail": safe_tail,
            "items": items,
        }

    def list_jobs(
        self,
        *,
        status: Optional[str] = None,
        statuses: Optional[List[str]] = None,
        task: Optional[str] = None,
        tasks: Optional[List[str]] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        normalized_statuses = set(_normalize_filter_values(status, statuses))
        normalized_tasks = set(_normalize_filter_values(task, tasks))
        items: List[Dict[str, Any]] = []
        for entry in self._iter_index_entries():
            entry_status = str(entry.get("status", "")).lower()
            entry_task = str(entry.get("task", "")).lower()
            if normalized_statuses and entry_status not in normalized_statuses:
                continue
            if normalized_tasks and entry_task not in normalized_tasks:
                continue
            items.append(copy.deepcopy(entry))
        items.sort(key=lambda item: str(item.get("updated_at", "")), reverse=True)
        safe_offset = max(0, int(offset or 0))
        safe_limit = max(1, min(int(limit or 100), 10000))
        return items[safe_offset : safe_offset + safe_limit]

    def delete_job(self, job_id: str) -> Dict[str, Any]:
        resolved_job_id, entry = self._resolve_index_entry(job_id)
        self._delete_index_entry(resolved_job_id)
        delete_object = getattr(self.client, "delete_object", None)
        if callable(delete_object):
            for path_text in [entry.get("snapshot_path"), entry.get("logs_path")]:
                if not path_text:
                    continue
                bucket, key = parse_object_storage_uri(path_text)
                try:
                    delete_object(bucket, key)
                except Exception:
                    pass
        return {"job_id": resolved_job_id, "deleted": True}

    def _summary_from_snapshot(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        job_id = str(snapshot.get("job_id") or "")
        return {
            "job_id": job_id,
            "jobId": job_id,
            "task": snapshot.get("task"),
            "status": snapshot.get("status"),
            "message": snapshot.get("message"),
            "created_at": snapshot.get("created_at"),
            "updated_at": snapshot.get("updated_at"),
            "createdAt": snapshot.get("createdAt", snapshot.get("created_at")),
            "updatedAt": snapshot.get("updatedAt", snapshot.get("updated_at")),
            "started_at": snapshot.get("started_at"),
            "finished_at": snapshot.get("finished_at"),
            "completed_iterations": snapshot.get("completed_iterations"),
            "total_iterations": snapshot.get("total_iterations"),
            "progress_percent": snapshot.get("progress_percent"),
            "snapshot_path": build_object_storage_uri(self.bucket, self.snapshot_key(job_id)),
            "logs_path": build_object_storage_uri(self.bucket, self.logs_key(job_id)),
        }

    def _shard_name(self, job_id: str) -> str:
        shard = sum(ord(ch) for ch in str(job_id)) % self.shard_count
        return f"{shard:03d}.json"

    def _shard_key(self, shard_name: str) -> str:
        return join_object_key(self.index_root_prefix, shard_name)

    def _download_json(self, uri_or_key: str) -> Dict[str, Any]:
        if str(uri_or_key).startswith("s3://"):
            bucket, key = parse_object_storage_uri(uri_or_key)
        else:
            bucket, key = self.bucket, normalize_object_key(uri_or_key)
        local_path = self._materialize_object(bucket, key)
        try:
            payload = json.loads(local_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise KeyError(f"failed to read persisted object s3://{bucket}/{key}: {exc}") from exc
        if not isinstance(payload, dict):
            return {"jobs": {}}
        return payload

    def _read_text_lines(self, uri_or_key: str) -> List[str]:
        try:
            if str(uri_or_key).startswith("s3://"):
                bucket, key = parse_object_storage_uri(uri_or_key)
            else:
                bucket, key = self.bucket, normalize_object_key(uri_or_key)
            local_path = self._materialize_object(bucket, key)
        except Exception:
            return []
        try:
            return local_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []

    def _upload_json(self, key: str, payload: Dict[str, Any]) -> None:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            temp_name = handle.name
        try:
            self.client.upload_file(temp_name, self.bucket, key)
        finally:
            try:
                Path(temp_name).unlink()
            except OSError:
                pass

    def _upload_text(self, key: str, payload: str) -> None:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as handle:
            handle.write(payload)
            temp_name = handle.name
        try:
            self.client.upload_file(temp_name, self.bucket, key)
        finally:
            try:
                Path(temp_name).unlink()
            except OSError:
                pass

    def _materialize_object(self, bucket: str, key: str) -> Path:
        destination = self.local_cache_dir / bucket / key
        try:
            return self.client.download_file(bucket, key, destination)
        except Exception as exc:
            raise KeyError(f"object not found: s3://{bucket}/{key}: {exc}") from exc

    def _load_shard(self, shard_key: str) -> Dict[str, Any]:
        try:
            payload = self._download_json(shard_key)
        except KeyError:
            return {"jobs": {}}
        jobs = payload.get("jobs")
        if not isinstance(jobs, dict):
            return {"jobs": {}}
        return {"jobs": jobs}

    def _write_index_entry(self, entry: Dict[str, Any]) -> None:
        job_id = str(entry.get("job_id") or "").strip()
        if not job_id:
            raise ValueError("job index entry requires job_id")
        shard_key = self._shard_key(self._shard_name(job_id))
        with self._lock:
            payload = self._load_shard(shard_key)
            payload["jobs"][job_id] = copy.deepcopy(entry)
            self._upload_json(shard_key, payload)

    def _delete_index_entry(self, job_id: str) -> None:
        shard_key = self._shard_key(self._shard_name(job_id))
        with self._lock:
            payload = self._load_shard(shard_key)
            payload.get("jobs", {}).pop(job_id, None)
            self._upload_json(shard_key, payload)

    def _iter_index_entries(self) -> Iterator[Dict[str, Any]]:
        objects = self.client.list_objects(self.bucket, prefix=self.index_root_prefix)
        for item in objects:
            key = normalize_object_key(item.get("key"))
            if not key.endswith(".json"):
                continue
            payload = self._load_shard(key)
            jobs = payload.get("jobs", {})
            if not isinstance(jobs, dict):
                continue
            for entry in jobs.values():
                if isinstance(entry, dict):
                    yield copy.deepcopy(entry)

    def _resolve_index_entry(self, requested_job_id: str) -> Tuple[str, Dict[str, Any]]:
        requested = str(requested_job_id or "").strip()
        if not requested:
            raise KeyError("job_id is empty")
        exact_payload = self._load_shard(self._shard_key(self._shard_name(requested)))
        exact_jobs = exact_payload.get("jobs", {})
        if isinstance(exact_jobs, dict) and requested in exact_jobs:
            return requested, copy.deepcopy(exact_jobs[requested])

        matches: List[Tuple[str, Dict[str, Any]]] = []
        for entry in self._iter_index_entries():
            candidate = str(entry.get("job_id") or "").strip()
            if candidate.startswith(requested):
                matches.append((candidate, entry))
        if not matches:
            raise KeyError(
                f"job_id not found: {requested}. "
                "Use the full 32-character job id, or a unique prefix."
            )
        if len(matches) > 1:
            preview = ", ".join(match[0] for match in matches[:5])
            extra = "" if len(matches) <= 5 else f", ... ({len(matches)} matches)"
            raise KeyError(
                f"job_id prefix is ambiguous: {requested}. "
                f"Matches: {preview}{extra}"
            )
        return matches[0][0], copy.deepcopy(matches[0][1])
