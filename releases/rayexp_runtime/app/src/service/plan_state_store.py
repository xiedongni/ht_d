from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None


DEFAULT_PLAN_STORE_ROOT = ".rayexp/plan_store"


def resolve_plan_store_root(project_dir: Any) -> Path:
    base = Path(str(project_dir or tempfile.gettempdir())).expanduser().resolve()
    if base.is_file():
        base = base.parent
    return (base / DEFAULT_PLAN_STORE_ROOT).resolve()


class FilesystemPlanStateStore:
    def __init__(self, project_dir: Any) -> None:
        self.project_dir = Path(str(project_dir)).expanduser().resolve()
        self.root_dir = resolve_plan_store_root(project_dir)
        self.runs_dir = (self.root_dir / "runs").resolve()
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def run_dir(self, run_id: str) -> Path:
        return (self.runs_dir / str(run_id)).resolve()

    def snapshot_path(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "snapshot.json"

    def logs_path(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "logs.jsonl"

    def request_path(self, run_id: str) -> Path:
        return self.run_dir(run_id) / "request.json"

    def create_run(self, snapshot: Dict[str, Any], *, request: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        run_id = str(snapshot.get("run_id") or snapshot.get("plan_run_id") or "").strip()
        if not run_id:
            raise ValueError("snapshot.run_id is required")
        run_dir = self.run_dir(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        if isinstance(request, dict):
            self._atomic_write_json(self.request_path(run_id), copy.deepcopy(request))
        return self.persist_snapshot(snapshot)

    def persist_snapshot(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        run_id = str(snapshot.get("run_id") or snapshot.get("plan_run_id") or "").strip()
        if not run_id:
            raise ValueError("snapshot.run_id is required")
        target = self.snapshot_path(run_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        normalized = copy.deepcopy(snapshot)
        with self._file_lock(target.with_suffix(".lock")):
            self._atomic_write_json(target, normalized)
        return normalized

    def load_snapshot(self, run_id: str) -> Dict[str, Any]:
        target = self.snapshot_path(run_id)
        if not target.is_file():
            raise KeyError(f"plan_run_id not found: {run_id}")
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise KeyError(f"failed to read plan snapshot for {run_id}: {exc}") from exc
        if not isinstance(payload, dict):
            raise KeyError(f"persisted plan snapshot for {run_id} is not a JSON object")
        return payload

    def load_request(self, run_id: str) -> Dict[str, Any]:
        target = self.request_path(run_id)
        if not target.is_file():
            raise KeyError(f"plan request missing for {run_id}")
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise KeyError(f"failed to read plan request for {run_id}: {exc}") from exc
        if not isinstance(payload, dict):
            raise KeyError(f"persisted plan request for {run_id} is not a JSON object")
        return payload

    def append_log(self, run_id: str, item: Dict[str, Any]) -> Dict[str, Any]:
        normalized = copy.deepcopy(item)
        target = self.logs_path(run_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(normalized, ensure_ascii=False, sort_keys=True)
        with self._file_lock(target.with_suffix(".lock")):
            with target.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        return normalized

    def get_logs(self, run_id: str, *, tail: int = 200) -> Dict[str, Any]:
        safe_tail = max(1, min(int(tail or 200), 10000))
        target = self.logs_path(run_id)
        items: List[Dict[str, Any]] = []
        if target.is_file():
            try:
                lines = target.read_text(encoding="utf-8").splitlines()
            except OSError as exc:
                raise KeyError(f"failed to read persisted plan logs for {run_id}: {exc}") from exc
            for line in lines[-safe_tail:]:
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    item = {"time": None, "level": "info", "message": line}
                if isinstance(item, dict):
                    items.append(item)
        snapshot = self.load_snapshot(run_id)
        return {
            "run_id": run_id,
            "plan_run_id": run_id,
            "status": snapshot.get("status"),
            "tail": safe_tail,
            "total": len(items),
            "items": items,
        }

    def list_runs(self, *, limit: int = 100, offset: int = 0, status: Any = None) -> Dict[str, Any]:
        normalized_status = str(status or "").strip().lower()
        items: List[Dict[str, Any]] = []
        for path in sorted(self.runs_dir.glob("*/snapshot.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict):
                continue
            if normalized_status and str(payload.get("status") or "").strip().lower() != normalized_status:
                continue
            items.append(payload)
        items.sort(key=lambda item: str(item.get("updated_at") or item.get("created_at") or ""), reverse=True)
        safe_offset = max(0, int(offset or 0))
        safe_limit = max(1, min(int(limit or 100), 10000))
        sliced = items[safe_offset : safe_offset + safe_limit]
        return {
            "items": sliced,
            "total": len(items),
        }

    def _atomic_write_json(self, path: Path, payload: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(f".{path.name}.tmp")
        temp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temp_path.replace(path)

    def _file_lock(self, path: Path):
        return _FileLock(path)


class _FileLock:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._handle = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a+", encoding="utf-8")
        if fcntl is not None:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._handle is not None:
            if fcntl is not None:
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            self._handle.close()
            self._handle = None
        return False
