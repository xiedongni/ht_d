from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

from src.runtime_extensions import activate_remote_workspaces
from src.service.interfaces import JobStatus
from src.service.ray_job_manager import ManagedJobActor, _build_job_snapshot, _task_type_from_config, _utc_now_iso
from src.service.ray_jobs_api import JOB_FINAL_SNAPSHOT_MARKER


def _rebind_prepared_workspaces_to_cwd(payload: dict) -> dict:
    prepared = payload.get("__prepared_job_config__")
    if not isinstance(prepared, dict):
        return payload
    runtime_extensions = prepared.get("runtime_extensions", {})
    if not isinstance(runtime_extensions, dict):
        return payload
    resolved_workspaces = runtime_extensions.get("resolved_workspaces", [])
    if not isinstance(resolved_workspaces, list):
        return payload

    cwd = Path.cwd().resolve()
    for workspace in resolved_workspaces:
        if not isinstance(workspace, dict):
            continue
        runtime_env_cfg = workspace.get("runtime_env", {})
        if not isinstance(runtime_env_cfg, dict) or not bool(runtime_env_cfg.get("working_dir", False)):
            continue
        workspace["local_path"] = cwd.as_posix()
        path_entries = [str(item).strip() for item in workspace.get("python_path_entries", []) if str(item).strip()]
        if path_entries:
            python_paths = []
            for entry in path_entries:
                resolved = cwd if entry in {"", "."} else (cwd / entry).resolve()
                python_paths.append(resolved.as_posix())
            workspace["python_paths"] = python_paths
    return payload


def _rewrite_in_cluster_ray_address(payload: dict) -> dict:
    def _rewrite_ray_cfg(container: dict) -> None:
        ray_cfg = container.get("ray")
        if not isinstance(ray_cfg, dict):
            return
        address = str(ray_cfg.get("address") or "").strip()
        if address.startswith("ray://"):
            ray_cfg["jobs_api_original_address"] = address
            ray_cfg["jobs_api_in_cluster"] = True
            ray_cfg["address"] = "auto"

    if isinstance(payload, dict):
        _rewrite_ray_cfg(payload)
        prepared = payload.get("__prepared_job_config__")
        if isinstance(prepared, dict):
            _rewrite_ray_cfg(prepared)
    return payload


def _load_config(path: str) -> dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("submitted job config must be a JSON object")
    payload = _rebind_prepared_workspaces_to_cwd(payload)
    activate_remote_workspaces(payload)
    prepared = payload.get("__prepared_job_config__")
    if isinstance(prepared, dict):
        activate_remote_workspaces(prepared)
    return _rewrite_in_cluster_ray_address(payload)


def _emit_final_snapshot(snapshot: dict) -> None:
    print(
        f"{JOB_FINAL_SNAPSHOT_MARKER}{json.dumps(snapshot, ensure_ascii=False, sort_keys=True)}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ray Jobs API entrypoint for RayRL managed jobs")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)

    try:
        actor = ManagedJobActor(args.job_id, _load_config(args.config))
        actor.start()
        worker = actor.worker_thread
        if worker is not None:
            worker.join()
        snapshot = actor.snapshot()
        _emit_final_snapshot(snapshot)
        return 0 if str(snapshot.get("status") or "") == JobStatus.SUCCEEDED.value else 1
    except Exception as exc:
        traceback.print_exc()
        task = "unknown"
        try:
            task = _task_type_from_config(_load_config(args.config))
        except Exception:
            pass
        snapshot = _build_job_snapshot(job_id=args.job_id, task=task).to_dict()
        snapshot["status"] = JobStatus.FAILED.value
        snapshot["message"] = "job failed before managed actor startup"
        snapshot["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        snapshot["updated_at"] = _utc_now_iso()
        snapshot["finished_at"] = snapshot["updated_at"]
        _emit_final_snapshot(snapshot)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
