from __future__ import annotations

import argparse
import ast
import copy
import contextlib
import io
import json
import logging
import os
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
import shutil
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional, TextIO

from omegaconf import OmegaConf

from src.application.services.tensorboard_service import (
    resolve_tensorboard_logdir,
    start_tensorboard,
    stop_tensorboard,
    tensorboard_status,
)
from src.util.yaml_util import load_config_to_dict


GatewayFactory = Callable[[str, Path], Any]
_ACTIVE_PROGRESS_REPORTER: Optional[Callable[[str], None]] = None


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _make_progress_reporter(*, enabled: bool, stream: Optional[TextIO] = None) -> Callable[[str], None]:
    target = stream or sys.stderr

    def _report(message: str) -> None:
        if not enabled:
            return
        try:
            target.write(f"rayexp: {message}\n")
            target.flush()
        except Exception:
            pass

    return _report


@contextlib.contextmanager
def _progress_reporting(reporter: Optional[Callable[[str], None]]):
    global _ACTIVE_PROGRESS_REPORTER
    previous = _ACTIVE_PROGRESS_REPORTER
    _ACTIVE_PROGRESS_REPORTER = reporter
    try:
        yield
    finally:
        _ACTIVE_PROGRESS_REPORTER = previous


def _report_progress(message: str) -> None:
    if _ACTIVE_PROGRESS_REPORTER is not None:
        _ACTIVE_PROGRESS_REPORTER(str(message))


def _scripts_dir() -> Path:
    return _repo_root() / "scripts"


def _try_resolve_project_root(cwd: Any) -> Path | None:
    try:
        return _resolve_project_root(cwd)
    except Exception:
        return None


def _resolve_project_root(cwd: Any) -> Path:
    from src.application.services.project_service import ProjectService

    current = Path(cwd or Path.cwd()).expanduser().resolve()
    return Path(ProjectService().find_project_root(current))


def _system_config(project_dir: Path) -> dict:
    return load_config_to_dict((project_dir / ".rayexp" / "project.yaml").as_posix()) or {}


def _execution_mode(project_dir: Path) -> str:
    config = _system_config(project_dir)
    system = config.get("system", {}) if isinstance(config, dict) else {}
    execution = system.get("execution", {}) if isinstance(system.get("execution"), dict) else {}
    mode = str(execution.get("mode", "direct")).strip().lower()
    return mode or "direct"


def _configured_service_base_url(project_dir: Path) -> str | None:
    config = _system_config(project_dir)
    system = config.get("system", {}) if isinstance(config, dict) else {}
    execution = system.get("execution", {}) if isinstance(system.get("execution"), dict) else {}
    service_cfg = execution.get("service", {}) if isinstance(execution.get("service"), dict) else {}
    base_url = service_cfg.get("base_url")
    text = str(base_url).strip() if base_url is not None else ""
    return text or None


def _project_direct_settings(project_dir: Path) -> dict[str, Any]:
    config = _system_config(project_dir)
    system = config.get("system", {}) if isinstance(config, dict) else {}
    execution = system.get("execution", {}) if isinstance(system.get("execution"), dict) else {}
    direct_cfg = execution.get("direct", {}) if isinstance(execution.get("direct"), dict) else {}
    return {
        "persistent_client": bool(direct_cfg.get("persistent_client", False)),
    }


def _project_daemon_settings(project_dir: Path) -> dict[str, Any]:
    config = _system_config(project_dir)
    system = config.get("system", {}) if isinstance(config, dict) else {}
    execution = system.get("execution", {}) if isinstance(system.get("execution"), dict) else {}
    daemon_cfg = execution.get("daemon", {}) if isinstance(execution.get("daemon"), dict) else {}
    host = str(daemon_cfg.get("host") or "0.0.0.0").strip() or "0.0.0.0"
    try:
        port = int(daemon_cfg.get("port") or 18084)
    except (TypeError, ValueError):
        port = 18084
    return {
        "enabled": bool(daemon_cfg.get("enabled", False)),
        "auto_start": bool(daemon_cfg.get("auto_start", True)),
        "host": host,
        "port": port,
        "base_url": _compose_service_base_url(host, port),
    }


def _default_gateway_factory(mode: str, project_dir: Path):
    from src.application.gateways.direct import DirectExecutionGateway
    from src.application.gateways.service import ServiceExecutionGateway
    from src.application.services.execution_service import ExecutionService

    execution_service = ExecutionService()
    if mode == "service":
        base_url = _configured_service_base_url(project_dir)
        if not base_url:
            raise ValueError("service execution mode requires system.execution.service.base_url")
        return ServiceExecutionGateway(execution_service=execution_service, base_url=base_url, project_dir=project_dir)
    return DirectExecutionGateway(execution_service=execution_service, project_dir=project_dir)


def _post_json_request(base_url: str, path: str, payload: dict[str, Any]) -> dict[str, Any]:
    normalized_path = path if path.startswith("/") else f"/{path}"
    url = f"{str(base_url).rstrip('/')}{normalized_path}"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request) as response:
        body = json.loads(response.read().decode("utf-8"))
    return body if isinstance(body, dict) else {"data": body}


def _load_query_payload(path: Any) -> dict[str, Any]:
    payload = load_config_to_dict(str(path)) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"query payload must be an object: {path}")
    return payload


def _parse_cli_scalar(text: str) -> Any:
    stripped = str(text).strip()
    if not stripped:
        return ""
    try:
        return json.loads(stripped)
    except Exception:
        pass
    try:
        return ast.literal_eval(stripped)
    except Exception:
        return stripped


def _parse_plan_inputs(values: Optional[list[str]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for item in values or []:
        text = str(item or "")
        if "=" not in text:
            raise ValueError(f"invalid --input '{text}', expected key=value")
        key, raw_value = text.split("=", 1)
        key_text = str(key).strip()
        if not key_text:
            raise ValueError(f"invalid --input '{text}', input name is empty")
        result[key_text] = _parse_cli_scalar(raw_value)
    return result


def _query_evaluation_data_local(payload: dict[str, Any]) -> dict[str, Any]:
    from src.evaluation_data_service import query_evaluation_data

    roots = payload.get("roots")
    if not isinstance(roots, list) or not roots:
        raise ValueError("roots must be a non-empty list")
    filters = payload.get("filters") if isinstance(payload.get("filters"), dict) else {}
    storage = payload.get("storage") if isinstance(payload.get("storage"), dict) else None
    recursive = bool(payload.get("recursive", True))
    offset = int(payload.get("offset", 0))
    limit = int(payload.get("limit", 100))
    sort_by = payload.get("sort_by", payload.get("sortBy", "created_at"))
    sort_order = payload.get("sort_order", payload.get("sortOrder", "desc"))
    group_by = payload.get("group_by", payload.get("groupBy"))
    include_artifact_index = bool(payload.get("include_artifact_index", payload.get("includeArtifactIndex", False)))
    include_evaluation_results = bool(
        payload.get("include_evaluation_results", payload.get("includeEvaluationResults", False))
    )
    return query_evaluation_data(
        roots=roots,
        filters=filters,
        storage=storage,
        recursive=recursive,
        offset=offset,
        limit=limit,
        sort_by=sort_by,
        sort_order=sort_order,
        include_artifact_index=include_artifact_index,
        include_evaluation_results=include_evaluation_results,
        group_by=group_by,
    )


def _query_evaluation_data_service(base_url: str, payload: dict[str, Any]) -> dict[str, Any]:
    response = _post_json_request(base_url, "/data/evaluations/query", payload)
    return response.get("data", {}) if isinstance(response, dict) else {}


def _export_data_csv_local(payload: dict[str, Any]) -> dict[str, Any]:
    from src.evaluation_data_service import export_evaluation_query_csv

    roots = payload.get("roots")
    if not isinstance(roots, list) or not roots:
        raise ValueError("roots must be a non-empty list")
    query = payload.get("query")
    output = payload.get("output")
    if not isinstance(query, dict):
        raise ValueError("query must be an object")
    if not isinstance(output, dict):
        raise ValueError("output must be an object")
    filters = payload.get("filters") if isinstance(payload.get("filters"), dict) else {}
    storage = payload.get("storage") if isinstance(payload.get("storage"), dict) else None
    recursive = bool(payload.get("recursive", True))
    return export_evaluation_query_csv(
        roots=roots,
        query=query,
        output=output,
        filters=filters,
        storage=storage,
        recursive=recursive,
    )


def _export_data_csv_service(base_url: str, payload: dict[str, Any]) -> dict[str, Any]:
    response = _post_json_request(base_url, "/data/evaluations/export/csv", payload)
    return response.get("data", {}) if isinstance(response, dict) else {}


def _dump_json(payload: Any, stdout: TextIO) -> None:
    json.dump(payload, stdout, ensure_ascii=False, indent=2, sort_keys=True)
    stdout.write("\n")


def _job_progress_view(payload: Any) -> tuple[Optional[float], Optional[int], Optional[int]]:
    if not isinstance(payload, dict):
        return None, None, None
    progress = payload.get("progress_percent")
    completed = payload.get("completed_iterations")
    total = payload.get("total_iterations")
    summary = payload.get("summary")
    if isinstance(summary, dict):
        if progress in {None, ""}:
            progress = summary.get("progress_percent")
        if completed in {None, ""}:
            completed = summary.get("completed_iterations")
        if total in {None, ""}:
            total = summary.get("total_iterations")
    try:
        progress_value = None if progress in {None, ""} else float(progress)
    except (TypeError, ValueError):
        progress_value = None
    try:
        completed_value = None if completed in {None, ""} else int(completed)
    except (TypeError, ValueError):
        completed_value = None
    try:
        total_value = None if total in {None, ""} else int(total)
    except (TypeError, ValueError):
        total_value = None
    return progress_value, completed_value, total_value


def _format_job_status_text(payload: dict[str, Any]) -> dict[str, Any]:
    formatted = dict(payload)
    progress_percent, completed_iterations, total_iterations = _job_progress_view(payload)
    status = payload.get("status")
    if status is not None and progress_percent is not None:
        formatted["status"] = f"{status} ({progress_percent:.2f}%)"
    if completed_iterations is not None or total_iterations is not None:
        left = "?" if completed_iterations is None else str(completed_iterations)
        right = "?" if total_iterations is None else str(total_iterations)
        formatted.setdefault("progress", f"{left} / {right}")
    return formatted


def _looks_like_env_status_payload(payload: Any) -> bool:
    return isinstance(payload, dict) and all(key in payload for key in ("project", "execution", "python", "ray", "summary"))


def _looks_like_ray_resources_payload(payload: Any) -> bool:
    return isinstance(payload, dict) and all(
        key in payload for key in ("address", "cluster_resources", "available_resources", "used_resources", "nodes", "summary")
    )


def _environment_overall_status(
    *,
    project_ok: bool,
    python_matches: bool,
    ray_connected: bool,
    service_base_url: Optional[str],
    service_reachable: Optional[bool],
) -> str:
    if not project_ok or not python_matches:
        return "misconfigured"
    if service_base_url and service_reachable is False:
        return "degraded"
    if not ray_connected:
        return "degraded"
    return "healthy"


def _format_env_status_text(payload: dict[str, Any]) -> str:
    project = payload.get("project") if isinstance(payload.get("project"), dict) else {}
    execution = payload.get("execution") if isinstance(payload.get("execution"), dict) else {}
    python_payload = payload.get("python") if isinstance(payload.get("python"), dict) else {}
    ray = payload.get("ray") if isinstance(payload.get("ray"), dict) else {}
    service = payload.get("service") if isinstance(payload.get("service"), dict) else {}
    daemon = payload.get("daemon") if isinstance(payload.get("daemon"), dict) else {}
    summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
    doctor = payload.get("doctor") if isinstance(payload.get("doctor"), dict) else {}
    overall_status = summary.get("overall_status") or _environment_overall_status(
        project_ok=bool(summary.get("project_ok", doctor.get("ok"))),
        python_matches=bool(summary.get("python_matches_project_preference", python_payload.get("matches_project_preference"))),
        ray_connected=bool(summary.get("ray_connected", ray.get("configured_client_compatible"))),
        service_base_url=execution.get("service_base_url"),
        service_reachable=summary.get("service_reachable"),
    )

    lines: list[str] = [
        f"overall: {overall_status}",
        f"project: {project.get('name') or '(unknown)'}",
        f"root_dir: {project.get('root_dir') or ''}",
        f"project_ok: {summary.get('project_ok')}",
        f"execution_mode: {execution.get('mode') or ''}",
        f"service_base_url: {execution.get('service_base_url') or ''}",
        f"python_matches_project_preference: {summary.get('python_matches_project_preference')}",
        f"configured_conda_env: {python_payload.get('configured_conda_env') or ''}",
        f"current_conda_env: {python_payload.get('current_conda_env') or ''}",
        f"ray_backend: {summary.get('ray_backend') or ray.get('effective_backend') or ''}",
        f"ray_connected: {summary.get('ray_connected')}",
        f"configured_ray_address: {ray.get('configured_address') or ''}",
        f"configured_address_reachable: {ray.get('configured_address_reachable')}",
        f"configured_client_compatible: {ray.get('configured_client_compatible')}",
        f"service_reachable: {summary.get('service_reachable')}",
        f"daemon_enabled: {summary.get('daemon_enabled')}",
        f"daemon_persistent_client: {summary.get('daemon_persistent_client')}",
        f"daemon_running: {summary.get('daemon_running')}",
        f"daemon_base_url: {daemon.get('base_url') or ''}",
    ]
    if isinstance(doctor.get("checks"), dict):
        failed_checks = [name for name, item in doctor["checks"].items() if not bool((item or {}).get("ok"))]
        lines.append(f"doctor_failed_checks: {json.dumps(failed_checks, ensure_ascii=False)}")
    warnings = ray.get("warnings")
    if isinstance(warnings, list) and warnings:
        lines.append(f"warnings: {json.dumps(warnings, ensure_ascii=False)}")
    return "\n".join(lines) + "\n"


def _environment_check_payload(payload: dict[str, Any]) -> dict[str, Any]:
    project = payload.get("project") if isinstance(payload.get("project"), dict) else {}
    execution = payload.get("execution") if isinstance(payload.get("execution"), dict) else {}
    python_payload = payload.get("python") if isinstance(payload.get("python"), dict) else {}
    ray = payload.get("ray") if isinstance(payload.get("ray"), dict) else {}
    service = payload.get("service") if isinstance(payload.get("service"), dict) else {}
    summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
    doctor = payload.get("doctor") if isinstance(payload.get("doctor"), dict) else {}

    result: dict[str, Any] = {
        "project": {
            "name": project.get("name"),
            "root_dir": project.get("root_dir"),
        },
        "overall": summary.get("overall_status") or "healthy",
        "issues": [],
    }

    if not bool(summary.get("project_ok", doctor.get("ok"))):
        failed_checks = {}
        for name, item in (doctor.get("checks") or {}).items():
            if isinstance(item, dict) and not bool(item.get("ok")):
                failed_checks[name] = item.get("message")
        if failed_checks:
            result["doctor"] = {"failed_checks": failed_checks}
            result["issues"].append("project health checks failed")

    if not bool(summary.get("python_matches_project_preference", python_payload.get("matches_project_preference"))):
        result["python"] = {
            "configured_conda_env": python_payload.get("configured_conda_env"),
            "configured_executable": python_payload.get("configured_executable"),
            "current_conda_env": python_payload.get("current_conda_env"),
            "current_executable": python_payload.get("current_executable"),
        }
        result["issues"].append("current Python environment does not match project preference")

    ray_warnings = ray.get("warnings") if isinstance(ray.get("warnings"), list) else []
    ray_problem = bool(ray_warnings) or not bool(summary.get("ray_connected", ray.get("configured_client_compatible")))
    if ray_problem:
        result["ray"] = {
            "effective_backend": ray.get("effective_backend"),
            "configured_address": ray.get("configured_address"),
            "configured_address_reachable": ray.get("configured_address_reachable"),
            "configured_client_compatible": ray.get("configured_client_compatible"),
            "warnings": ray_warnings,
        }
        if not bool(summary.get("ray_connected", ray.get("configured_client_compatible"))):
            result["issues"].append("Ray backend is not fully connected")
        if ray_warnings:
            result["issues"].extend(str(item) for item in ray_warnings)

    service_base_url = execution.get("service_base_url")
    service_reachable = summary.get("service_reachable")
    if service_base_url and service_reachable is not True:
        result["service"] = {
            "base_url": service_base_url,
            "health": service.get("health"),
        }
        result["issues"].append("configured HTTP service is not reachable")

    deduped_issues: list[str] = []
    seen: set[str] = set()
    for item in result["issues"]:
        text = str(item or "").strip()
        if text and text not in seen:
            deduped_issues.append(text)
            seen.add(text)
    result["issues"] = deduped_issues
    return result


def _dump_text(payload: Any, stdout: TextIO) -> None:
    if _looks_like_env_status_payload(payload):
        stdout.write(_format_env_status_text(payload))
        return
    if _looks_like_ray_resources_payload(payload):
        summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
        lines = [f"address: {payload.get('address') or ''}", f"node_count: {payload.get('node_count')}"]
        for key, item in summary.items():
            if not isinstance(item, dict):
                continue
            total = item.get("total")
            used = item.get("used")
            available = item.get("available")
            lines.append(f"{key}: used={used} available={available} total={total}")
        warnings = payload.get("warnings")
        if isinstance(warnings, list) and warnings:
            lines.append(f"warnings: {json.dumps(warnings, ensure_ascii=False)}")
        stdout.write("\n".join(lines) + "\n")
        return
    if isinstance(payload, dict) and "status" in payload:
        payload = _format_job_status_text(payload)
    if isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(value, (dict, list)):
                stdout.write(f"{key}: {json.dumps(value, ensure_ascii=False, sort_keys=True)}\n")
            else:
                stdout.write(f"{key}: {value}\n")
        return
    stdout.write(f"{payload}\n")


def _emit(payload: Any, stdout: TextIO, as_json: bool) -> None:
    if as_json:
        _dump_json(payload, stdout)
    else:
        _dump_text(payload, stdout)


def _compact_submission_payload(payload: Any) -> Any:
    if not isinstance(payload, dict):
        return payload
    if payload.get("mode") == "batch":
        return {
            "mode": "batch",
            "count": payload.get("count", len(payload.get("items", []))),
            "task": payload.get("task"),
            "status": payload.get("status"),
            "warnings": payload.get("warnings", []),
            "items": payload.get("items", []),
        }
    compact = {
        "job_id": payload.get("job_id"),
        "task": payload.get("task"),
        "status": payload.get("status"),
        "warnings": payload.get("warnings", []),
    }
    if payload.get("job_id"):
        compact["next"] = {
            "status": f"rayexp jobs status {payload['job_id']}",
            "logs": f"rayexp jobs logs {payload['job_id']}",
            "result": f"rayexp jobs result {payload['job_id']}",
        }
    return compact


def _compact_plan_submission_payload(payload: Any) -> Any:
    if not isinstance(payload, dict):
        return payload
    return {
        "plan_run_id": payload.get("plan_run_id") or payload.get("run_id"),
        "plan_name": payload.get("plan_name"),
        "status": payload.get("status"),
        "warnings": payload.get("warnings", []),
        "next": payload.get("next", {}),
    }


def _plan_result_views() -> list[str]:
    return ["full", "summary"]


def _select_plan_result_view(payload: Any, *, view: str) -> Any:
    if not isinstance(payload, dict):
        return payload
    normalized_view = str(view or "full").strip().lower() or "full"
    if normalized_view == "full":
        return payload
    if normalized_view != "summary":
        raise ValueError(f"unsupported plan result view: {view}")
    keys = [
        "run_id",
        "plan_run_id",
        "plan_name",
        "status",
        "message",
        "summary",
        "outputs",
        "warnings",
        "created_at",
        "updated_at",
        "started_at",
        "finished_at",
    ]
    return {key: copy.deepcopy(payload[key]) for key in keys if key in payload}


def _normalize_cli_ref(project_dir: Path, ref: Any) -> Any:
    text = str(ref or "").strip()
    if not text:
        return text
    if text.startswith("http://") or text.startswith("https://") or text.startswith("s3://"):
        return text
    return (project_dir / text).resolve()


def _render_summary_payload(payload: Any) -> Any:
    if not isinstance(payload, dict):
        return payload
    submitted = payload.get("submitted_config") if isinstance(payload.get("submitted_config"), dict) else {}
    sweep = payload.get("sweep") if isinstance(payload.get("sweep"), dict) else None
    variants = payload.get("variants") if isinstance(payload.get("variants"), list) else []

    summary: dict[str, Any] = {
        "task": submitted.get("task"),
        "sweep": {
            "enabled": bool(sweep and sweep.get("enabled")),
            "variant_count": int(sweep.get("variant_count", len(variants))) if isinstance(sweep, dict) else (len(variants) or 1),
            "dimensions": copy.deepcopy(sweep.get("dimensions", [])) if isinstance(sweep, dict) else [],
        },
    }
    if variants:
        summary["variants"] = [
            {
                "variant_index": item.get("variant_index"),
                "variant_name": item.get("variant_name"),
                "sweep_values": copy.deepcopy(item.get("sweep_values", {})),
            }
            for item in variants
            if isinstance(item, dict)
        ]
    else:
        summary["variants"] = []
    return summary


def _validation_migration_hints(errors: Any) -> list[str]:
    if not isinstance(errors, list):
        return []
    hints: list[str] = []
    for item in errors:
        text = str(item or "")
        if "list-style sweep specs are no longer supported" in text:
            hints.append(
                "Replace list-style sweep specs with an explicit descriptor, for example: "
                "experiment.sweep.training.total_timesteps: {kind: values, values: [200000, 400000]}"
            )
        if "nested 'sweep' wrappers are no longer supported" in text:
            hints.append(
                "Remove the nested sweep wrapper and write the descriptor directly under the config path, "
                "for example: experiment.sweep.training.total_timesteps: {kind: values, values: [200000, 400000]}"
            )
        if "explicit descriptor with 'kind'" in text and not any("explicit descriptor" in hint for hint in hints):
            hints.append(
                "Each experiment.sweep.<path> item must define a kind such as "
                "{kind: values, values: [...]} or {kind: range, start: ..., stop: ..., step: ...}."
            )
    deduped: list[str] = []
    seen: set[str] = set()
    for hint in hints:
        if hint not in seen:
            deduped.append(hint)
            seen.add(hint)
    return deduped


def _augment_validation_payload(payload: Any) -> Any:
    if not isinstance(payload, dict):
        return payload
    errors = payload.get("errors")
    warnings = payload.get("warnings")
    result = {
        "valid": bool(payload.get("valid", False)),
        "warnings": warnings if isinstance(warnings, list) else [],
        "errors": errors if isinstance(errors, list) else [],
    }
    migration_hints = _validation_migration_hints(result["errors"])
    if migration_hints:
        result["migration_hints"] = migration_hints
    for key, value in payload.items():
        if key in result:
            continue
        result[key] = value
    return result


def _result_tensorboard_path(payload: Any) -> Optional[str]:
    if not isinstance(payload, dict):
        return None
    paths = payload.get("paths")
    if isinstance(paths, dict):
        candidate = str(paths.get("tensorboard_path") or "").strip()
        if candidate:
            return candidate
    artifact_index = payload.get("artifact_index")
    if isinstance(artifact_index, dict):
        artifacts = artifact_index.get("artifacts")
        if isinstance(artifacts, dict):
            candidate = str(artifacts.get("tensorboardPath") or "").strip()
            if candidate:
                return candidate
    result = payload.get("result")
    if isinstance(result, dict):
        candidate = str(result.get("tensorboard_path") or "").strip()
        if candidate:
            return candidate
    return None


def _load_local_artifact_index_payload(project_dir: Path, job_id: str) -> Optional[dict[str, Any]]:
    job_id_text = str(job_id or "").strip()
    if not job_id_text:
        return None
    matches: list[Path] = []
    for relative in [
        Path("artifacts/exported/jobs"),
        Path("artifacts/persisted/jobs"),
        Path("artifacts/jobs"),
        Path("outputs/jobs"),
    ]:
        root = project_dir / relative
        if not root.is_dir():
            continue
        for child in root.iterdir():
            if child.is_dir() and child.name.startswith(job_id_text):
                matches.append(child)
    if not matches:
        return None
    unique_matches = {path.resolve() for path in matches}
    if len(unique_matches) > 1:
        raise ValueError(
            f"job_id prefix is ambiguous in local artifacts: {job_id_text}. "
            "Use the full 32-character job id, or a unique prefix."
        )
    job_root = next(iter(unique_matches))
    artifact_index_candidates = sorted(job_root.glob("*/artifact_index.json"))
    if not artifact_index_candidates:
        return None
    artifact_index_path = artifact_index_candidates[0]
    artifact_index = json.loads(artifact_index_path.read_text(encoding="utf-8"))
    return {
        "job_id": job_root.name,
        "artifact_index": artifact_index,
        "paths": {
            "artifact_index_path": artifact_index_path.resolve().as_posix(),
        },
    }


def _artifact_tensorboard_logdir_from_job_id(project_dir: Path, job_id: str) -> Optional[str]:
    job_id_text = str(job_id or "").strip()
    if not job_id_text:
        return None
    candidates: list[Path] = []
    for base in [
        project_dir / "artifacts" / "exported" / "jobs" / job_id_text,
        project_dir / "artifacts" / "persisted" / "jobs" / job_id_text,
        project_dir / "artifacts" / "jobs" / job_id_text,
    ]:
        if not base.exists():
            continue
        for path in sorted(base.glob("*/logs/tensorboard")):
            if path.is_dir():
                candidates.append(path.resolve())
    if not candidates:
        return None
    return candidates[0].as_posix()


def _shell_init_script_name(shell_name: str) -> str:
    if shell_name == "fish":
        return "rayexp-shell-init.fish"
    return "rayexp-shell-init.sh"


def _activation_script_name(shell_name: str) -> str:
    if shell_name == "fish":
        return "rayexp-activate.fish"
    return "rayexp-activate.sh"


def _activation_source_command(project_dir: Path | None, shell_name: str | None = None) -> str:
    resolved_shell = shell_name or _detect_shell_name()
    script_path = (_scripts_dir() / _activation_script_name(resolved_shell)).resolve()
    if project_dir is None:
        return f"source {shlex.quote(script_path.as_posix())}"
    return f"source {shlex.quote(script_path.as_posix())} {shlex.quote(project_dir.as_posix())}"


def _shell_init_source_command(shell_name: str | None = None) -> str:
    resolved_shell = shell_name or _detect_shell_name()
    script_path = (_scripts_dir() / _shell_init_script_name(resolved_shell)).resolve()
    return f"source {shlex.quote(script_path.as_posix())}"


def _shell_launcher_command(project_dir: Path | None) -> list[str]:
    launcher = (_scripts_dir() / "rayexp-shell.sh").resolve()
    command = [launcher.as_posix()]
    if project_dir is not None:
        command.append(project_dir.as_posix())
    return command


def _detect_shell_name(explicit_shell: str | None = None) -> str:
    if explicit_shell and explicit_shell != "auto":
        return explicit_shell
    shell_path = str(os.environ.get("SHELL", "")).strip().lower()
    if shell_path.endswith("fish"):
        return "fish"
    if shell_path.endswith("zsh"):
        return "zsh"
    return "bash"


def _default_shell_rc_path(shell_name: str) -> Path:
    home_dir = Path.home()
    if shell_name == "fish":
        return home_dir / ".config" / "fish" / "config.fish"
    if shell_name == "zsh":
        return home_dir / ".zshrc"
    return home_dir / ".bashrc"


def _shell_init_block(shell_name: str) -> str:
    source_command = _shell_init_source_command(shell_name)
    return (
        "# >>> rayexp shell init >>>\n"
        f"{source_command}\n"
        "# <<< rayexp shell init <<<\n"
    )


def _shell_init_marker_present(content: str) -> bool:
    return "# >>> rayexp shell init >>>" in content and "# <<< rayexp shell init <<<" in content


def _remove_shell_init_block(content: str) -> str:
    lines = content.splitlines()
    output_lines: list[str] = []
    inside = False
    for line in lines:
        if line.strip() == "# >>> rayexp shell init >>>":
            inside = True
            continue
        if inside and line.strip() == "# <<< rayexp shell init <<<":
            inside = False
            continue
        if not inside:
            output_lines.append(line)
    cleaned = "\n".join(output_lines).strip("\n")
    return (cleaned + "\n") if cleaned else ""


def _install_shell_init(rc_path: Path, shell_name: str) -> dict[str, Any]:
    block = _shell_init_block(shell_name)
    rc_path.parent.mkdir(parents=True, exist_ok=True)
    existing = rc_path.read_text(encoding="utf-8") if rc_path.exists() else ""
    already_installed = _shell_init_marker_present(existing)
    if not already_installed:
        prefix = "" if not existing or existing.endswith("\n") else "\n"
        rc_path.write_text(existing + prefix + block, encoding="utf-8")
    return {
        "shell": shell_name,
        "rc_file": rc_path.as_posix(),
        "already_installed": already_installed,
        "source_command": _shell_init_source_command(shell_name),
    }


def _uninstall_shell_init(rc_path: Path, shell_name: str) -> dict[str, Any]:
    existing = rc_path.read_text(encoding="utf-8") if rc_path.exists() else ""
    was_installed = _shell_init_marker_present(existing)
    if was_installed:
        rc_path.write_text(_remove_shell_init_block(existing), encoding="utf-8")
    return {
        "shell": shell_name,
        "rc_file": rc_path.as_posix(),
        "removed": was_installed,
        "source_command": _shell_init_source_command(shell_name),
    }


def _shell_init_status(rc_path: Path, shell_name: str) -> dict[str, Any]:
    existing = rc_path.read_text(encoding="utf-8") if rc_path.exists() else ""
    return {
        "shell": shell_name,
        "rc_file": rc_path.as_posix(),
        "exists": rc_path.exists(),
        "installed": _shell_init_marker_present(existing),
        "source_command": _shell_init_source_command(shell_name),
        "repo_root": _repo_root().as_posix(),
        "shell_path": str(os.environ.get("SHELL", "")),
    }


def _system_config_dict(project_dir: Path) -> dict[str, Any]:
    return load_config_to_dict((project_dir / ".rayexp" / "project.yaml").as_posix()) or {}


def _write_system_config_dict(project_dir: Path, config: dict[str, Any]) -> None:
    config_path = project_dir / ".rayexp" / "project.yaml"
    OmegaConf.save(config=OmegaConf.create(config), f=config_path.as_posix())


def _project_ray_settings(project_dir: Path) -> dict[str, Any]:
    config = _system_config_dict(project_dir)
    system = config.get("system", {}) if isinstance(config, dict) else {}
    ray_cfg = system.get("ray", {}) if isinstance(system.get("ray"), dict) else {}
    mode = str(ray_cfg.get("mode", "remote")).strip().lower() or "remote"
    address = str(ray_cfg.get("address") or "").strip() or None
    return {"mode": mode, "address": address}


def _project_runtime_connection_config(project_dir: Path) -> dict[str, Any]:
    config = _system_config_dict(project_dir)
    system = config.get("system", {}) if isinstance(config, dict) else {}
    payload: dict[str, Any] = {}
    if isinstance(system.get("ray"), dict):
        payload["ray"] = copy.deepcopy(system.get("ray", {}))
    if isinstance(system.get("artifact_storage"), dict):
        payload["artifact_storage"] = copy.deepcopy(system.get("artifact_storage", {}))
    if isinstance(system.get("job_store"), dict):
        payload["job_store"] = copy.deepcopy(system.get("job_store", {}))
    return payload


def _project_uses_remote_connection_bundle(project_dir: Path) -> bool:
    config = _project_runtime_connection_config(project_dir)
    if not isinstance(config.get("ray"), dict):
        return False
    client_runtime_env = config["ray"].get("client_runtime_env", {})
    if not isinstance(client_runtime_env, dict):
        client_runtime_env = {}
    if client_runtime_env and not bool(client_runtime_env.get("enabled", True)):
        return False

    storage_cfg = client_runtime_env.get("storage") if isinstance(client_runtime_env.get("storage"), dict) else None
    if storage_cfg is None and isinstance(config.get("artifact_storage"), dict):
        storage_cfg = config.get("artifact_storage")
    if not isinstance(storage_cfg, dict):
        return False
    backend = str(storage_cfg.get("backend") or "").strip().lower()
    return backend in {"http", "http_file_server", "file_server_http"}


def _project_python_settings(project_dir: Path) -> dict[str, Any]:
    config = _system_config_dict(project_dir)
    system = config.get("system", {}) if isinstance(config, dict) else {}
    python_cfg = system.get("python", {}) if isinstance(system.get("python"), dict) else {}
    executable = str(python_cfg.get("executable") or "").strip() or None
    conda_env = str(python_cfg.get("conda_env") or "").strip() or None
    return {"executable": executable, "conda_env": conda_env}


def _requirements_export_command(project_dir: Path) -> list[str]:
    settings = _project_python_settings(project_dir)
    configured_executable = settings.get("executable")
    configured_conda_env = settings.get("conda_env")
    current_conda_env = str(os.environ.get("CONDA_DEFAULT_ENV", "")).strip() or None
    if configured_executable:
        target = Path(str(configured_executable)).expanduser().resolve().as_posix()
        return [target, "-m", "pip", "freeze"]
    if configured_conda_env and configured_conda_env != current_conda_env:
        conda_bin = shutil.which("conda")
        if not conda_bin:
            raise RuntimeError(
                f"Project prefers conda env '{configured_conda_env}', but 'conda' is not available in PATH."
            )
        return [conda_bin, "run", "--no-capture-output", "-n", configured_conda_env, "python", "-m", "pip", "freeze"]
    return [sys.executable, "-m", "pip", "freeze"]


def _export_requirements(project_dir: Path, *, output_path: Optional[str] = None) -> dict[str, Any]:
    command = _requirements_export_command(project_dir)
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError((completed.stderr or completed.stdout or "pip freeze failed").strip())
    content = completed.stdout
    target = Path(output_path).expanduser() if output_path else (project_dir / "requirements.txt")
    if not target.is_absolute():
        target = (project_dir / target).resolve()
    else:
        target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    lines = [line for line in content.splitlines() if line.strip()]
    return {
        "exported": True,
        "project_dir": project_dir.as_posix(),
        "output_path": target.as_posix(),
        "line_count": len(lines),
        "command": command,
    }


def _update_project_ray_settings(project_dir: Path, *, mode: Optional[str] = None, address: Optional[str] = None) -> dict[str, Any]:
    config = _system_config_dict(project_dir)
    system = config.setdefault("system", {})
    if not isinstance(system, dict):
        system = {}
        config["system"] = system
    ray_cfg = system.setdefault("ray", {})
    if not isinstance(ray_cfg, dict):
        ray_cfg = {}
        system["ray"] = ray_cfg
    if mode is not None:
        ray_cfg["mode"] = mode
    ray_cfg["address"] = address or ""
    _write_system_config_dict(project_dir, config)
    return _project_ray_settings(project_dir)


def _remove_path_if_exists(path: Path) -> bool:
    try:
        if path.is_dir():
            shutil.rmtree(path)
            return True
        if path.exists():
            path.unlink()
            return True
    except FileNotFoundError:
        return False
    return False


def _clear_project_runtime_artifacts(project_dir: Path) -> dict[str, Any]:
    from src import runtime_extensions

    runtime_dir = project_dir / ".rayexp" / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    removed_runtime_entries: list[str] = []
    for child in sorted(runtime_dir.iterdir()):
        if _remove_path_if_exists(child):
            removed_runtime_entries.append(child.as_posix())

    remote_workspace_cache = Path(runtime_extensions.REMOTE_WORKSPACE_CACHE)
    removed_remote_workspace_cache = False
    if remote_workspace_cache.exists():
        removed_remote_workspace_cache = _remove_path_if_exists(remote_workspace_cache)
    remote_workspace_cache.mkdir(parents=True, exist_ok=True)

    native_output_dir = project_dir / "outputs" / "native"
    removed_native_output_dir = _remove_path_if_exists(native_output_dir) if native_output_dir.exists() else False

    return {
        "runtime_dir": runtime_dir.as_posix(),
        "removed_runtime_entries": removed_runtime_entries,
        "remote_workspace_cache": remote_workspace_cache.as_posix(),
        "removed_remote_workspace_cache": removed_remote_workspace_cache,
        "native_output_dir": native_output_dir.as_posix(),
        "removed_native_output_dir": removed_native_output_dir,
    }


def _reload_project_runtime(project_dir: Path) -> dict[str, Any]:
    from src.service.ray_job_manager import delete_manager_actor

    settings = _project_ray_settings(project_dir)
    status_before = _ray_status_payload(project_dir)
    cleared = _clear_project_runtime_artifacts(project_dir)

    address = settings.get("address")
    manager_actor = {
        "attempted": bool(address),
        "deleted": False,
        "error": None,
    }
    if address:
        try:
            delete_manager_actor(ray_address=address, config=None)
            manager_actor["deleted"] = True
        except Exception as exc:
            manager_actor["error"] = {
                "type": type(exc).__name__,
                "message": str(exc),
            }

    is_local_runtime = bool(address and _is_local_ray_address(address)) or settings.get("mode") == "local"
    stop_result: dict[str, Any] | None = None
    start_result: dict[str, Any] | None = None
    warmup_result: dict[str, Any] | None = None
    warnings: list[str] = []

    if is_local_runtime:
        stop_result = _stop_local_ray(project_dir, clear_address=False, force=True)
        host, parsed_client_port = _parse_ray_address(address)
        start_host = host or "auto"
        start_result = _start_local_ray(
            project_dir,
            host=start_host,
            port=6379,
            client_port=parsed_client_port or 10001,
            dashboard_port=8265,
            persist=True,
        )
        warmup_result = start_result.get("warmup") if isinstance(start_result, dict) else None
        strategy = "restart_local_ray"
        reloaded = bool(isinstance(start_result, dict) and start_result.get("started"))
    else:
        strategy = "warmup_only"
        if address:
            warmup_result = _warmup_ray_backend(address, project_dir.as_posix())
            reloaded = bool(isinstance(warmup_result, dict) and warmup_result.get("ok"))
            warnings.append(
                "Configured Ray backend is remote; reload-runtime only cleared local caches and warmed the remote manager. It did not restart the remote Ray cluster."
            )
        else:
            warmup_result = {
                "ok": False,
                "reason": "ray address is empty",
            }
            reloaded = True
            warnings.append(
                "No configured Ray address was found. reload-runtime cleared local project caches only."
            )

    return {
        "reloaded": reloaded,
        "strategy": strategy,
        "project_dir": project_dir.as_posix(),
        "ray": settings,
        "cleared": cleared,
        "manager_actor": manager_actor,
        "stop": stop_result,
        "start": start_result,
        "warmup": warmup_result,
        "status_before": status_before,
        "status_after": _ray_status_payload(project_dir),
        "warnings": warnings,
    }


def _service_runtime_dir(project_dir: Path) -> Path:
    path = project_dir / ".rayexp" / "runtime" / "http-service"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _service_state_paths(project_dir: Path, port: int) -> dict[str, Path]:
    runtime_dir = _service_runtime_dir(project_dir)
    suffix = str(int(port))
    return {
        "runtime_dir": runtime_dir,
        "pid": runtime_dir / f"http-service-{suffix}.pid",
        "log": runtime_dir / f"http-service-{suffix}.log",
        "meta": runtime_dir / f"http-service-{suffix}.json",
    }


def _project_service_settings(project_dir: Path) -> dict[str, Any]:
    config = _system_config_dict(project_dir)
    system = config.get("system", {}) if isinstance(config, dict) else {}
    execution = system.get("execution", {}) if isinstance(system.get("execution"), dict) else {}
    service_cfg = execution.get("service", {}) if isinstance(execution.get("service"), dict) else {}
    base_url = str(service_cfg.get("base_url") or "").strip() or None
    mode = str(execution.get("mode", "direct")).strip().lower() or "direct"
    return {
        "mode": mode,
        "base_url": base_url,
    }


def _update_project_daemon_settings(
    project_dir: Path,
    *,
    enabled: Optional[bool] = None,
    persistent_client: Optional[bool] = None,
    auto_start: Optional[bool] = None,
    host: Optional[str] = None,
    port: Optional[int] = None,
) -> dict[str, Any]:
    config = _system_config_dict(project_dir)
    system = config.setdefault("system", {})
    if not isinstance(system, dict):
        system = {}
        config["system"] = system
    execution = system.setdefault("execution", {})
    if not isinstance(execution, dict):
        execution = {}
        system["execution"] = execution
    direct_cfg = execution.setdefault("direct", {})
    if not isinstance(direct_cfg, dict):
        direct_cfg = {}
        execution["direct"] = direct_cfg
    daemon_cfg = execution.setdefault("daemon", {})
    if not isinstance(daemon_cfg, dict):
        daemon_cfg = {}
        execution["daemon"] = daemon_cfg
    if enabled is not None:
        daemon_cfg["enabled"] = bool(enabled)
    if persistent_client is not None:
        direct_cfg["persistent_client"] = bool(persistent_client)
    if auto_start is not None:
        daemon_cfg["auto_start"] = bool(auto_start)
    if host is not None:
        daemon_cfg["host"] = str(host).strip() or "0.0.0.0"
    if port is not None:
        daemon_cfg["port"] = int(port)
    _write_system_config_dict(project_dir, config)
    settings = _project_daemon_settings(project_dir)
    settings["persistent_client"] = _project_direct_settings(project_dir)["persistent_client"]
    return settings


def _update_project_service_settings(
    project_dir: Path,
    *,
    base_url: Optional[str] = None,
    mode: Optional[str] = None,
) -> dict[str, Any]:
    config = _system_config_dict(project_dir)
    system = config.setdefault("system", {})
    if not isinstance(system, dict):
        system = {}
        config["system"] = system
    execution = system.setdefault("execution", {})
    if not isinstance(execution, dict):
        execution = {}
        system["execution"] = execution
    service_cfg = execution.setdefault("service", {})
    if not isinstance(service_cfg, dict):
        service_cfg = {}
        execution["service"] = service_cfg
    if mode is not None:
        execution["mode"] = str(mode)
    if base_url is not None:
        service_cfg["base_url"] = str(base_url)
    _write_system_config_dict(project_dir, config)
    return _project_service_settings(project_dir)


def _service_port_from_base_url(base_url: Optional[str]) -> Optional[int]:
    text = str(base_url or "").strip()
    if not text:
        return None
    try:
        from urllib.parse import urlparse

        parsed = urlparse(text)
    except Exception:
        return None
    if parsed.port is not None:
        return int(parsed.port)
    if parsed.scheme == "https":
        return 443
    if parsed.scheme == "http":
        return 80
    return None


def _service_port(project_dir: Path, explicit_port: Optional[int] = None) -> int:
    if explicit_port is not None:
        return int(explicit_port)
    configured_port = _service_port_from_base_url(_project_service_settings(project_dir).get("base_url"))
    return int(configured_port or 18083)


def _service_host(project_dir: Path, explicit_host: Optional[str] = None) -> str:
    if explicit_host is not None and str(explicit_host).strip():
        return str(explicit_host).strip()
    base_url = _project_service_settings(project_dir).get("base_url")
    if base_url:
        try:
            from urllib.parse import urlparse

            parsed = urlparse(base_url)
            if parsed.hostname:
                return str(parsed.hostname)
        except Exception:
            pass
    return "127.0.0.1"


def _compose_service_base_url(host: str, port: int) -> str:
    normalized_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else str(host).strip()
    return f"http://{normalized_host}:{int(port)}"


def _daemon_enabled(project_dir: Path) -> bool:
    direct_cfg = _project_direct_settings(project_dir)
    daemon_cfg = _project_daemon_settings(project_dir)
    return bool(direct_cfg.get("persistent_client")) or bool(daemon_cfg.get("enabled"))


def _daemon_requires_gateway(args: argparse.Namespace) -> bool:
    return (
        args.command == "run"
        or args.command == "plan"
        or args.command == "jobs"
        or args.command == "artifacts"
        or (args.command == "tensorboard" and args.tensorboard_command == "start" and bool(getattr(args, "job_id", None)))
    )


def _service_probe_url(base_url: str) -> str:
    return f"{str(base_url).rstrip('/')}/health"


def _read_pid_file(path: Path) -> Optional[int]:
    if not path.exists():
        return None
    try:
        text = path.read_text(encoding="utf-8").strip()
        return int(text) if text else None
    except Exception:
        return None


def _process_running(pid: Optional[int]) -> bool:
    if pid is None:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def _discover_http_service_pid(port: int) -> Optional[int]:
    port_text = str(int(port))
    proc_root = Path("/proc")
    if not proc_root.exists():
        return None
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", "ignore").strip()
        except Exception:
            continue
        if "uvicorn" not in cmdline or "src.http_service:app" not in cmdline:
            continue
        parts = [part for part in cmdline.split(" ") if part]
        for index, part in enumerate(parts[:-1]):
            if part == "--port" and parts[index + 1] == port_text:
                try:
                    return int(entry.name)
                except ValueError:
                    return None
    return None


def _cleanup_stale_service_state(project_dir: Path, port: int) -> dict[str, Path]:
    paths = _service_state_paths(project_dir, port)
    pid = _read_pid_file(paths["pid"])
    if pid is not None and not _process_running(pid):
        for key in ("pid", "meta"):
            try:
                paths[key].unlink()
            except FileNotFoundError:
                pass
    discovered_pid = _discover_http_service_pid(port)
    if discovered_pid is not None and _process_running(discovered_pid):
        paths["pid"].write_text(f"{int(discovered_pid)}\n", encoding="utf-8")
    return paths


def _wait_for_service_ready(
    base_url: str,
    *,
    timeout_s: float = 60.0,
    require_backend_ready: bool = False,
) -> dict[str, Any]:
    deadline = time.time() + max(1.0, float(timeout_s))
    last_payload = None
    last_error = None
    url = _service_probe_url(base_url)
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as response:
                last_payload = json.loads(response.read().decode("utf-8"))
            data = last_payload.get("data", {}) if isinstance(last_payload, dict) else {}
            ready = bool(data.get("ready", False))
            if not require_backend_ready or ready:
                return {
                    "reachable": True,
                    "ready": ready,
                    "payload": last_payload,
                }
        except Exception as exc:
            last_error = exc
        time.sleep(0.5)
    return {
        "reachable": last_payload is not None,
        "ready": False,
        "payload": last_payload,
        "error": None if last_error is None else str(last_error),
    }


def _service_health_payload(base_url: str) -> dict[str, Any]:
    url = _service_probe_url(base_url)
    _report_progress(f"probing HTTP service health at {base_url}")
    try:
        with urllib.request.urlopen(url, timeout=3.0) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return {
            "reachable": True,
            "base_url": base_url,
            "health": payload,
        }
    except urllib.error.HTTPError as exc:
        return {
            "reachable": False,
            "base_url": base_url,
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }
    except Exception as exc:
        return {
            "reachable": False,
            "base_url": base_url,
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }


def _service_status_payload(project_dir: Path, *, port: Optional[int] = None, host: Optional[str] = None) -> dict[str, Any]:
    resolved_port = _service_port(project_dir, port)
    paths = _cleanup_stale_service_state(project_dir, resolved_port)
    pid = _read_pid_file(paths["pid"])
    running = _process_running(pid)
    resolved_host = _service_host(project_dir, host)
    base_url = _compose_service_base_url(resolved_host, resolved_port)
    payload = {
        "project_dir": project_dir.as_posix(),
        "port": resolved_port,
        "host": resolved_host,
        "base_url": base_url,
        "pid": pid,
        "running": running,
        "pid_file": paths["pid"].as_posix(),
        "log_path": paths["log"].as_posix(),
        "configured": _project_service_settings(project_dir),
    }
    payload["health"] = _service_health_payload(base_url) if running else {"reachable": False, "base_url": base_url}
    return payload


def _environment_status_payload(project_dir: Path) -> dict[str, Any]:
    _report_progress("collecting project environment status")
    project_service_payload = {
        "project": {
            "root_dir": project_dir.as_posix(),
        },
        "doctor": {},
        "execution": {
            "mode": _execution_mode(project_dir),
            "service_base_url": _configured_service_base_url(project_dir),
        },
        "python": _project_python_payload(project_dir),
        "ray": _ray_status_payload(project_dir),
        "daemon": _daemon_status_payload(project_dir),
    }
    try:
        from src.application.services.project_service import ProjectService

        project_service = ProjectService()
        _report_progress("reading project metadata")
        project_service_payload["project"] = project_service.open_project(project_dir)
        project_service_payload["doctor"] = project_service.doctor_project(project_dir)
    except Exception as exc:
        project_service_payload["doctor"] = {
            "ok": False,
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }

    service_base_url = project_service_payload["execution"]["service_base_url"]
    service_payload = {
        "configured": bool(service_base_url),
        "base_url": service_base_url,
    }
    if service_base_url:
        _report_progress(f"checking configured service endpoint {service_base_url}")
        service_payload["health"] = _service_health_payload(str(service_base_url))
    project_service_payload["service"] = service_payload
    project_ok = bool(project_service_payload.get("doctor", {}).get("ok"))
    python_matches = bool(project_service_payload["python"]["matches_project_preference"])
    ray_connected = bool(project_service_payload["ray"]["configured_client_compatible"])
    service_reachable = bool(service_payload.get("health", {}).get("reachable")) if service_base_url else None
    project_service_payload["summary"] = {
        "project_ok": project_ok,
        "execution_mode": project_service_payload["execution"]["mode"],
        "python_matches_project_preference": python_matches,
        "ray_backend": project_service_payload["ray"]["effective_backend"],
        "ray_connected": ray_connected,
        "service_reachable": service_reachable,
        "daemon_enabled": bool(project_service_payload["daemon"].get("enabled")),
        "daemon_persistent_client": bool(project_service_payload["daemon"].get("persistent_client")),
        "daemon_running": bool(project_service_payload["daemon"].get("running")),
        "overall_status": _environment_overall_status(
            project_ok=project_ok,
            python_matches=python_matches,
            ray_connected=ray_connected,
            service_base_url=service_base_url,
            service_reachable=service_reachable,
        ),
    }
    return project_service_payload


def _write_service_meta(project_dir: Path, port: int, payload: dict[str, Any]) -> None:
    paths = _service_state_paths(project_dir, port)
    paths["meta"].write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _start_service(
    project_dir: Path,
    *,
    host: str = "0.0.0.0",
    port: int = 18083,
    app_module: str = "src.http_service:app",
    reset_manager: bool = False,
    ray_address: Optional[str] = None,
    warmup: bool = True,
    warmup_ray_address: Optional[str] = None,
    persist_config: bool = True,
) -> dict[str, Any]:
    resolved_port = int(port)
    resolved_host = str(host).strip() or "0.0.0.0"
    paths = _cleanup_stale_service_state(project_dir, resolved_port)
    existing_pid = _read_pid_file(paths["pid"])
    base_url = _compose_service_base_url(resolved_host, resolved_port)
    if _process_running(existing_pid):
        payload = _service_status_payload(project_dir, port=resolved_port, host=resolved_host)
        payload["started"] = False
        payload["already_running"] = True
        return payload

    default_ray_address = ray_address or _project_ray_settings(project_dir).get("address")
    effective_warmup_address = warmup_ray_address or default_ray_address
    prewarm_payload: Optional[dict[str, Any]] = None
    if warmup and effective_warmup_address:
        _report_progress(f"warming up Ray backend at {effective_warmup_address}")
        prewarm_payload = _warmup_ray_backend(effective_warmup_address, project_dir.as_posix())
        if not bool(prewarm_payload.get("ok", False)):
            _report_progress(
                "Ray backend warmup failed; continuing without blocking service startup: "
                f"{json.dumps(prewarm_payload, ensure_ascii=False)}"
            )
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{_repo_root().as_posix()}:{env.get('PYTHONPATH', '')}".rstrip(":")
    env["RAYRL_RESET_MANAGER_ON_START"] = "1" if reset_manager else "0"
    env["RAYRL_RESET_MANAGER_RAY_ADDRESS"] = str(default_ray_address or "")
    env["RAYRL_WARMUP_ON_START"] = "0"
    env["RAYRL_WARMUP_RAY_ADDRESS"] = str(effective_warmup_address or "")
    env["RAYEXP_PROJECT_DIR"] = project_dir.as_posix()
    if default_ray_address:
        env["RAY_ADDRESS"] = str(default_ray_address)

    command = [
        sys.executable,
        "-m",
        "uvicorn",
        app_module,
        "--host",
        resolved_host,
        "--port",
        str(resolved_port),
        "--log-level",
        "warning",
    ]
    process = _start_background_process(command, paths["log"], env=env)
    paths["pid"].write_text(f"{int(process.pid)}\n", encoding="utf-8")

    ready = _wait_for_service_ready(base_url, require_backend_ready=False)
    if not ready.get("reachable", False):
        log_tail = _tail_text_file(paths["log"])
        try:
            os.killpg(int(process.pid), signal.SIGTERM)
        except Exception:
            pass
        raise RuntimeError(
            f"HTTP service did not become ready at {base_url}. "
            f"Last probe error: {ready.get('error') or ready.get('payload')}. "
            f"Recent logs:\n{log_tail}"
        )

    if persist_config:
        _update_project_service_settings(project_dir, base_url=base_url, mode="service")

    payload = _service_status_payload(project_dir, port=resolved_port, host=resolved_host)
    payload.update(
        {
            "started": True,
            "already_running": False,
            "app_module": app_module,
            "ray_address": default_ray_address,
            "warmup_enabled": bool(warmup),
            "warmup": prewarm_payload,
            "warmup_ok": bool(prewarm_payload.get("ok", False)) if isinstance(prewarm_payload, dict) else None,
            "persisted_config": bool(persist_config),
        }
    )
    _write_service_meta(project_dir, resolved_port, payload)
    return payload


def _stop_service(project_dir: Path, *, port: Optional[int] = None, force: bool = False) -> dict[str, Any]:
    resolved_port = _service_port(project_dir, port)
    paths = _cleanup_stale_service_state(project_dir, resolved_port)
    pid = _read_pid_file(paths["pid"])
    if pid is None or not _process_running(pid):
        return {
            "stopped": False,
            "already_stopped": True,
            "port": resolved_port,
            "pid": pid,
            "log_path": paths["log"].as_posix(),
        }

    try:
        os.killpg(int(pid), signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.time() + 10.0
    while time.time() < deadline:
        if not _process_running(pid):
            break
        time.sleep(0.2)
    forced = False
    if _process_running(pid) and force:
        forced = True
        try:
            os.killpg(int(pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        deadline = time.time() + 5.0
        while time.time() < deadline and _process_running(pid):
            time.sleep(0.1)

    for key in ("pid", "meta"):
        try:
            paths[key].unlink()
        except FileNotFoundError:
            pass
    return {
        "stopped": not _process_running(pid),
        "already_stopped": False,
        "forced": forced,
        "port": resolved_port,
        "pid": pid,
        "log_path": paths["log"].as_posix(),
    }


def _service_logs(project_dir: Path, *, port: Optional[int] = None, tail: int = 200) -> dict[str, Any]:
    resolved_port = _service_port(project_dir, port)
    paths = _service_state_paths(project_dir, resolved_port)
    log_path = paths["log"]
    if not log_path.exists():
        return {
            "port": resolved_port,
            "log_path": log_path.as_posix(),
            "lines": [],
        }
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        lines = []
    return {
        "port": resolved_port,
        "log_path": log_path.as_posix(),
        "lines": lines[-max(0, int(tail)):],
    }


def _service_logs_follow(project_dir: Path, *, port: Optional[int] = None) -> int:
    resolved_port = _service_port(project_dir, port)
    paths = _service_state_paths(project_dir, resolved_port)
    log_path = paths["log"]
    if not log_path.exists():
        raise FileNotFoundError(f"service log file not found: {log_path}")
    completed = subprocess.run(["tail", "-f", log_path.as_posix()])
    return int(completed.returncode)


def _reset_service_manager(project_dir: Path, *, ray_address: Optional[str] = None) -> dict[str, Any]:
    from src.service.ray_job_manager import delete_manager_actor

    config = _project_runtime_connection_config(project_dir)
    effective_ray_address = ray_address or _project_ray_settings(project_dir).get("address")
    return delete_manager_actor(ray_address=effective_ray_address, config=config)


def _daemon_status_payload(project_dir: Path) -> dict[str, Any]:
    settings = _project_daemon_settings(project_dir)
    direct_settings = _project_direct_settings(project_dir)
    service_payload = _service_status_payload(project_dir, port=settings["port"], host=settings["host"])
    return {
        "project_dir": project_dir.as_posix(),
        "enabled": bool(settings["enabled"]),
        "persistent_client": bool(direct_settings["persistent_client"]),
        "auto_start": bool(settings["auto_start"]),
        "host": settings["host"],
        "port": settings["port"],
        "base_url": settings["base_url"],
        "running": bool(service_payload.get("running")),
        "pid": service_payload.get("pid"),
        "log_path": service_payload.get("log_path"),
        "health": service_payload.get("health"),
    }


def _start_daemon(
    project_dir: Path,
    *,
    host: Optional[str] = None,
    port: Optional[int] = None,
    ray_address: Optional[str] = None,
    reset_manager: bool = False,
    warmup: bool = True,
    warmup_ray_address: Optional[str] = None,
    persist_config: bool = True,
) -> dict[str, Any]:
    daemon_settings = _project_daemon_settings(project_dir)
    resolved_host = str(host or daemon_settings["host"]).strip() or daemon_settings["host"]
    resolved_port = int(port or daemon_settings["port"])
    payload = _start_service(
        project_dir,
        host=resolved_host,
        port=resolved_port,
        reset_manager=reset_manager,
        ray_address=ray_address,
        warmup=warmup,
        warmup_ray_address=warmup_ray_address,
        persist_config=False,
    )
    if persist_config:
        settings = _update_project_daemon_settings(
            project_dir,
            enabled=True,
            persistent_client=True,
            host=resolved_host,
            port=resolved_port,
        )
    else:
        settings = _project_daemon_settings(project_dir)
        settings["persistent_client"] = _project_direct_settings(project_dir)["persistent_client"]
    return {
        "started": bool(payload.get("started", False)),
        "already_running": bool(payload.get("already_running", False)),
        "enabled": bool(settings.get("enabled")),
        "persistent_client": bool(settings.get("persistent_client")),
        "auto_start": bool(settings.get("auto_start", True)),
        "host": resolved_host,
        "port": resolved_port,
        "base_url": _compose_service_base_url(resolved_host, resolved_port),
        "pid": payload.get("pid"),
        "log_path": payload.get("log_path"),
        "ray_address": payload.get("ray_address"),
        "health": payload.get("health"),
        "persisted_config": bool(persist_config),
    }


def _stop_daemon(
    project_dir: Path,
    *,
    force: bool = False,
    keep_config: bool = False,
) -> dict[str, Any]:
    settings = _project_daemon_settings(project_dir)
    payload = _stop_service(project_dir, port=settings["port"], force=force)
    if not keep_config:
        settings = _update_project_daemon_settings(
            project_dir,
            enabled=False,
            persistent_client=False,
        )
    else:
        settings["persistent_client"] = _project_direct_settings(project_dir)["persistent_client"]
    return {
        **payload,
        "enabled": bool(settings.get("enabled")),
        "persistent_client": bool(settings.get("persistent_client")),
        "auto_start": bool(settings.get("auto_start", True)),
        "host": settings["host"],
        "port": settings["port"],
        "base_url": settings["base_url"],
        "keep_config": bool(keep_config),
    }


def _ensure_daemon_ready(project_dir: Path, *, auto_start: bool = True) -> dict[str, Any]:
    settings = _project_daemon_settings(project_dir)
    status = _daemon_status_payload(project_dir)
    health = status.get("health") if isinstance(status.get("health"), dict) else {}
    if bool(status.get("running")) and bool(health.get("reachable")):
        return status
    if not auto_start:
        return status
    _report_progress(f"starting local rayexp daemon at {settings['base_url']}")
    return _start_daemon(
        project_dir,
        host=settings["host"],
        port=settings["port"],
        persist_config=False,
    )


def _project_python_payload(project_dir: Optional[Path]) -> dict[str, Any]:
    settings = _project_python_settings(project_dir) if project_dir is not None else {"executable": None, "conda_env": None}
    current_executable = sys.executable
    current_conda_env = str(os.environ.get("CONDA_DEFAULT_ENV", "")).strip() or None
    current_version = ".".join(str(part) for part in sys.version_info[:3])
    executable_matches = settings["executable"] is None or Path(current_executable).resolve().as_posix() == Path(settings["executable"]).expanduser().resolve().as_posix()
    conda_matches = settings["conda_env"] is None or current_conda_env == settings["conda_env"]
    return {
        "configured_executable": settings["executable"],
        "configured_conda_env": settings["conda_env"],
        "current_executable": current_executable,
        "current_conda_env": current_conda_env,
        "current_version": current_version,
        "matches_project_preference": executable_matches and conda_matches,
    }


def _raw_project_dir_argument(argv: list[str]) -> Optional[str]:
    for idx, item in enumerate(argv):
        if item == "--project-dir" and idx + 1 < len(argv):
            return argv[idx + 1]
        if item.startswith("--project-dir="):
            return item.split("=", 1)[1]
    return None


def _reexec_candidate_project_dir(argv: list[str], cwd: Any) -> Optional[Path]:
    explicit = _raw_project_dir_argument(argv)
    if explicit:
        try:
            return Path(explicit).expanduser().resolve()
        except Exception:
            return None
    env_project = str(os.environ.get("RAYEXP_PROJECT_DIR", "")).strip()
    if env_project:
        try:
            return Path(env_project).expanduser().resolve()
        except Exception:
            return None
    return _try_resolve_project_root(cwd or Path.cwd())


def _should_skip_python_reexec(argv: list[str]) -> bool:
    if os.environ.get("RAYEXP_PYTHON_REEXEC") == "1":
        return True
    if not argv:
        return False
    command = argv[0]
    return command in {"init", "adopt", "activate", "shell", "shell-init", "self", "__complete", "__completion-script"}


def _preferred_python_reexec_command(project_dir: Path, argv: list[str]) -> Optional[list[str]]:
    settings = _project_python_settings(project_dir)
    configured_executable = settings["executable"]
    configured_conda_env = settings["conda_env"]
    if configured_executable:
        target = Path(configured_executable).expanduser().resolve().as_posix()
        if Path(sys.executable).resolve().as_posix() == target:
            return None
        return [target, "-m", "src.cli.app", *argv]
    if configured_conda_env:
        current_conda_env = str(os.environ.get("CONDA_DEFAULT_ENV", "")).strip()
        if current_conda_env == configured_conda_env:
            return None
        conda_bin = shutil.which("conda")
        if not conda_bin:
            raise RuntimeError(
                f"Project requires conda env '{configured_conda_env}', but 'conda' is not available in PATH."
            )
        return [conda_bin, "run", "--no-capture-output", "-n", configured_conda_env, "python", "-m", "src.cli.app", *argv]
    return None


def _maybe_reexec_into_project_python(argv: list[str], *, cwd: Any, stdout: Optional[TextIO]) -> Optional[int]:
    if stdout is not None and stdout is not sys.stdout:
        return None
    if _should_skip_python_reexec(argv):
        return None
    project_dir = _reexec_candidate_project_dir(argv, cwd)
    if project_dir is None:
        return None
    command = _preferred_python_reexec_command(project_dir, argv)
    if not command:
        return None
    env = os.environ.copy()
    env["RAYEXP_PYTHON_REEXEC"] = "1"
    completed = subprocess.run(command, env=env)
    return int(completed.returncode)


def _parse_ray_address(ray_address: Optional[str]) -> tuple[Optional[str], Optional[int]]:
    text = str(ray_address or "").strip()
    if not text:
        return None, None
    normalized = text.replace("ray://", "", 1)
    host, sep, port_text = normalized.partition(":")
    if not host:
        return None, None
    try:
        return host, int(port_text) if sep else 10001
    except ValueError:
        return host, None


def _detect_primary_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            detected = str(sock.getsockname()[0]).strip()
            if detected:
                return detected
    except OSError:
        pass
    try:
        detected = str(socket.gethostbyname(socket.gethostname())).strip()
        if detected:
            return detected
    except OSError:
        pass
    return "127.0.0.1"


def _resolve_local_ray_host(host: Optional[str]) -> str:
    text = str(host or "").strip().lower()
    if not text or text == "auto":
        return _detect_primary_ip()
    if text == "localhost":
        return "127.0.0.1"
    return str(host).strip()


def _tcp_probe(host: Optional[str], port: Optional[int], *, timeout_s: float = 0.5) -> bool:
    if not host or not port:
        return False
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _ray_client_connection_ok(ray_address: Optional[str]) -> bool:
    text = str(ray_address or "").strip()
    if not text:
        return False
    _report_progress(f"checking Ray client compatibility for {text}")
    script = (
        "import ray,sys\n"
        "addr=sys.argv[1]\n"
        "ray.init(address=addr, ignore_reinit_error=True, log_to_driver=False)\n"
        "ray.shutdown()\n"
    )
    completed = subprocess.run([sys.executable, "-c", script, text], capture_output=True, text=True)
    return completed.returncode == 0


def _ray_cli_command(*args: str) -> list[str]:
    return [sys.executable, "-m", "ray.scripts.scripts", *args]


def _local_daemon_address(client_port: int) -> str:
    return f"ray://127.0.0.1:{client_port}"


def _is_local_ray_address(ray_address: Optional[str]) -> bool:
    host, _ = _parse_ray_address(ray_address)
    return host in {"127.0.0.1", "localhost", _detect_primary_ip()}


def _candidate_local_ray_addresses(client_port: int, requested_host: Optional[str] = None) -> list[str]:
    candidates: list[str] = []
    for host in [requested_host, "127.0.0.1", "localhost", _detect_primary_ip()]:
        if host is None:
            continue
        normalized = _resolve_local_ray_host(host)
        address = f"ray://{normalized}:{client_port}"
        if address not in candidates:
            candidates.append(address)
    return candidates


def _wait_for_ray_ready(addresses: list[str], *, timeout_s: float = 20.0, poll_interval_s: float = 0.5) -> str | None:
    deadline = time.time() + max(0.5, timeout_s)
    while time.time() < deadline:
        for address in addresses:
            host, port = _parse_ray_address(address)
            if _tcp_probe(host, port, timeout_s=min(0.5, poll_interval_s)) and _ray_client_connection_ok(address):
                return address
        time.sleep(poll_interval_s)
    return None


def _compact_ray_command_payload(payload: dict[str, Any], *, debug_enabled: bool) -> dict[str, Any]:
    if debug_enabled:
        return payload
    compact = dict(payload)
    for key in ("stdout", "stderr"):
        value = compact.get(key)
        if isinstance(value, str) and value.strip():
            compact.pop(key, None)
    return compact


def _start_local_ray_process(command: list[str], log_path: Path) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("a", encoding="utf-8")
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
        return process
    except Exception:
        log_file.close()
        raise
    finally:
        try:
            log_file.close()
        except Exception:
            pass


def _start_background_process(command: list[str], log_path: Path, *, env: Optional[dict[str, str]] = None) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("a", encoding="utf-8")
    process_env = os.environ.copy()
    if isinstance(env, dict):
        process_env.update({str(key): str(value) for key, value in env.items()})
    repo_root = _repo_root().as_posix()
    process_env["PYTHONPATH"] = f"{repo_root}:{process_env.get('PYTHONPATH', '')}".rstrip(":")
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
            cwd=repo_root,
            env=process_env,
        )
        return process
    except Exception:
        log_file.close()
        raise
    finally:
        try:
            log_file.close()
        except Exception:
            pass


def _tail_text_file(path: Path, *, max_chars: int = 4000) -> str:
    if not path.exists():
        return ""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text[-max_chars:]


def _local_ray_log_path(project_dir: Optional[Path], client_port: int) -> Path:
    if project_dir is not None:
        return project_dir / ".rayexp" / "runtime" / f"local-ray-{client_port}.log"
    return Path(tempfile.gettempdir()) / f"rayexp-local-ray-{client_port}.log"


def _ray_warmup_log_path(project_dir: Optional[Path], suffix: str) -> Path:
    if project_dir is not None:
        return project_dir / ".rayexp" / "runtime" / f"ray-warmup-{suffix}.log"
    return Path(tempfile.gettempdir()) / f"rayexp-ray-warmup-{suffix}.log"


def _warmup_ray_backend(ray_address: Optional[str], project_dir: Optional[str] = None) -> dict[str, Any]:
    started_at = time.perf_counter()
    attempts: list[dict[str, Any]] = []
    max_attempts = 3
    retry_delay_s = 1.0
    from src.service import get_job_service_client

    warmup_config = None
    project_dir_text = str(project_dir or "").strip()
    if project_dir_text:
        project_root = Path(project_dir_text).expanduser().resolve()
        warmup_config = _project_runtime_connection_config(project_root)
        if isinstance(warmup_config.get("ray"), dict) and ray_address:
            warmup_config["ray"]["address"] = str(ray_address)

    for attempt in range(1, max_attempts + 1):
        try:
            client = get_job_service_client(ray_address=ray_address, config=warmup_config)
            warmup = getattr(client, "warmup", None)
            result = warmup() if callable(warmup) else {}
            return {
                "ok": True,
                "attempt": attempt,
                "attempts": attempts,
                "elapsed_s": round(time.perf_counter() - started_at, 3),
                "result": result if isinstance(result, dict) else {"value": result},
            }
        except Exception as exc:
            attempt_payload = {
                "attempt": attempt,
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                },
            }
            attempts.append(attempt_payload)
            if attempt >= max_attempts:
                return {
                    "ok": False,
                    "attempt": attempt,
                    "attempts": attempts,
                    "elapsed_s": round(time.perf_counter() - started_at, 3),
                    "error": attempt_payload["error"],
                }
            time.sleep(retry_delay_s)


def _spawn_ray_warmup(ray_address: Optional[str], *, project_dir: Optional[Path], suffix: str) -> dict[str, Any]:
    address = str(ray_address or "").strip()
    if not address:
        return {
            "submitted": False,
            "reason": "ray address is empty",
        }
    log_path = _ray_warmup_log_path(project_dir, suffix)
    if log_path.exists():
        try:
            log_path.unlink()
        except OSError:
            pass
    command = [
        sys.executable,
        "-c",
        (
            "import json,sys;"
            "from src.cli.app import _warmup_ray_backend;"
            "print(json.dumps(_warmup_ray_backend(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None), ensure_ascii=False))"
        ),
        address,
        str(project_dir.as_posix() if project_dir is not None else ""),
    ]
    process = _start_background_process(command, log_path)
    return {
        "submitted": True,
        "address": address,
        "pid": process.pid,
        "log_path": log_path.as_posix(),
        "mode": "background",
    }


def _ray_status_payload(project_dir: Optional[Path]) -> dict[str, Any]:
    warnings: list[str] = []
    settings = _project_ray_settings(project_dir) if project_dir is not None else {"mode": "remote", "address": None}
    python_payload = _project_python_payload(project_dir)
    configured_mode = settings["mode"]
    configured_address = settings["address"]
    _report_progress("loading Ray configuration")
    host, port = _parse_ray_address(configured_address)
    configured_reachable = _tcp_probe(host, port) if configured_address else False
    configured_client_compatible = _ray_client_connection_ok(configured_address) if configured_reachable and configured_address else False
    local_daemon_address = _local_daemon_address(10001)
    local_daemon_running = False
    local_daemon_compatible = False
    for candidate in _candidate_local_ray_addresses(10001):
        local_host, local_port = _parse_ray_address(candidate)
        if not _tcp_probe(local_host, local_port):
            continue
        local_daemon_address = candidate
        local_daemon_running = True
        local_daemon_compatible = _ray_client_connection_ok(candidate)
        break

    if configured_address:
        effective_backend = "remote_cluster" if not _is_local_ray_address(configured_address) else "local_persistent_cluster"
        persistent_jobs = True
        if configured_reachable and not configured_client_compatible:
            warnings.append(
                "The configured Ray address is reachable, but the current Python environment cannot attach to it. Restart the local Ray daemon from this environment or connect to a compatible remote cluster."
            )
    elif configured_mode == "remote":
        effective_backend = "local_ephemeral_fallback"
        persistent_jobs = False
        warnings.append(
            "system.ray.mode is 'remote' but system.ray.address is empty; CLI direct mode will fall back to an ephemeral local Ray instance."
        )
    else:
        effective_backend = "local_ephemeral"
        persistent_jobs = False

    if not configured_address:
        warnings.append(
            "Without a configured Ray address, job state is process-scoped in direct mode. Use 'rayexp ray start-local' or 'rayexp ray connect --address ...' for persistent job management."
        )
    if not python_payload["matches_project_preference"] and (
        python_payload["configured_executable"] or python_payload["configured_conda_env"]
    ):
        warnings.append(
            "Current CLI Python does not match the project's configured Python environment. Local Ray start/direct execution may fail until the CLI is re-run in the configured environment."
        )

    return {
        "project_dir": project_dir.as_posix() if project_dir is not None else None,
        "configured_mode": configured_mode,
        "configured_address": configured_address,
        "configured_address_reachable": configured_reachable,
        "configured_client_compatible": configured_client_compatible,
        "effective_backend": effective_backend,
        "persistent_jobs_supported": persistent_jobs,
        "local_daemon": {
            "address": local_daemon_address,
            "running": local_daemon_running,
            "client_compatible": local_daemon_compatible,
        },
        "python": python_payload,
        "warnings": warnings,
    }


def _normalize_resource_value(value: Any) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    if abs(numeric) < 1e-9:
        return 0.0
    return numeric


def _sorted_resource_dict(payload: dict[str, Any]) -> dict[str, float]:
    normalized: dict[str, float] = {}
    for key, value in (payload or {}).items():
        text = str(key)
        numeric = _normalize_resource_value(value)
        if numeric == 0.0:
            continue
        normalized[text] = numeric
    return {key: normalized[key] for key in sorted(normalized)}


def _resource_summary(cluster_resources: dict[str, float], available_resources: dict[str, float]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for key in ("CPU", "GPU", "memory", "object_store_memory"):
        total = _normalize_resource_value(cluster_resources.get(key))
        available = _normalize_resource_value(available_resources.get(key))
        if total == 0.0 and available == 0.0:
            continue
        used = max(0.0, total - available)
        summary[key] = {
            "used": used,
            "available": available,
            "total": total,
        }
    return summary


def _ray_resources_payload(project_dir: Optional[Path]) -> dict[str, Any]:
    if project_dir is None:
        raise FileNotFoundError("ray resources requires a project directory or a current rayexp project")
    settings = _project_ray_settings(project_dir)
    address = settings.get("address")
    if not address:
        raise ValueError(
            "ray resources requires a configured Ray address; use 'rayexp ray start-local' or 'rayexp ray connect --address ...' first"
        )

    _report_progress(f"connecting to Ray cluster {address}")
    import ray

    ray.init(address=address, ignore_reinit_error=True, log_to_driver=False, logging_level=logging.ERROR)
    try:
        _report_progress("fetching Ray cluster resources")
        cluster_resources = _sorted_resource_dict(ray.cluster_resources())
        available_resources = _sorted_resource_dict(ray.available_resources())
        used_resources: dict[str, float] = {}
        for key in sorted(set(cluster_resources) | set(available_resources)):
            total = _normalize_resource_value(cluster_resources.get(key))
            available = _normalize_resource_value(available_resources.get(key))
            used = max(0.0, total - available)
            if total == 0.0 and available == 0.0 and used == 0.0:
                continue
            used_resources[key] = used

        _report_progress("fetching Ray node inventory")
        raw_nodes = ray.nodes()
        nodes: list[dict[str, Any]] = []
        for item in raw_nodes:
            if not isinstance(item, dict):
                continue
            node_resources = _sorted_resource_dict(item.get("Resources") if isinstance(item.get("Resources"), dict) else {})
            nodes.append(
                {
                    "node_id": item.get("NodeID"),
                    "node_name": item.get("NodeName") or item.get("NodeManagerHostname") or item.get("NodeManagerAddress"),
                    "node_ip": item.get("NodeManagerAddress"),
                    "alive": bool(item.get("Alive")),
                    "resources": node_resources,
                    "labels": item.get("Labels") if isinstance(item.get("Labels"), dict) else {},
                }
            )
        return {
            "project_dir": project_dir.as_posix(),
            "address": address,
            "node_count": len(nodes),
            "cluster_resources": cluster_resources,
            "available_resources": available_resources,
            "used_resources": used_resources,
            "nodes": nodes,
            "summary": _resource_summary(cluster_resources, available_resources),
            "warnings": [],
        }
    finally:
        with contextlib.suppress(Exception):
            ray.shutdown()


def _run_ray_command(command: list[str]) -> dict[str, Any]:
    normalized_command = list(command)
    if normalized_command and normalized_command[0] == "ray":
        normalized_command = _ray_cli_command(*normalized_command[1:])
    try:
        completed = subprocess.run(normalized_command, capture_output=True, text=True)
    except FileNotFoundError as exc:
        return {
            "ok": False,
            "returncode": 127,
            "stdout": "",
            "stderr": str(exc),
            "command": normalized_command,
        }
    return {
        "ok": completed.returncode == 0,
        "returncode": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "command": normalized_command,
    }


def _start_local_ray(project_dir: Optional[Path], *, host: str, port: int, client_port: int, dashboard_port: int, persist: bool) -> dict[str, Any]:
    requested_host = str(host or "").strip() or "auto"
    bind_host = _resolve_local_ray_host(host)
    candidate_addresses = _candidate_local_ray_addresses(client_port, bind_host)
    log_path = _local_ray_log_path(project_dir, client_port)

    ready_address = _wait_for_ray_ready(candidate_addresses, timeout_s=1.0, poll_interval_s=0.2)
    if ready_address is not None:
        if persist and project_dir is not None:
            _update_project_ray_settings(project_dir, mode="local", address=ready_address)
        return {
            "started": True,
            "reused_existing": True,
            "address": ready_address,
            "requested_host": requested_host,
            "bind_host": bind_host,
            "persisted": bool(persist and project_dir is not None),
            "project_dir": project_dir.as_posix() if project_dir is not None else None,
            "log_path": log_path.as_posix(),
            "status": _ray_status_payload(project_dir) if project_dir is not None else None,
        }

    for candidate in candidate_addresses:
        host_probe, port_probe = _parse_ray_address(candidate)
        if _tcp_probe(host_probe, port_probe) and not _ray_client_connection_ok(candidate):
            _run_ray_command(["ray", "stop", "--force"])
            break

    if log_path.exists():
        try:
            log_path.unlink()
        except OSError:
            pass

    command = _ray_cli_command(
        "start",
        "--head",
        "--block",
        "--node-ip-address",
        bind_host,
        "--port",
        str(port),
        "--ray-client-server-port",
        str(client_port),
        "--dashboard-host",
        "127.0.0.1",
        "--dashboard-port",
        str(dashboard_port),
        "--disable-usage-stats",
        "--log-style",
        "record",
        "--log-color",
        "false",
    )
    process = _start_local_ray_process(command, log_path)
    ready_address = _wait_for_ray_ready(candidate_addresses, timeout_s=25.0, poll_interval_s=0.5)

    if ready_address is None:
        return {
            "started": False,
            "address": f"ray://{bind_host}:{client_port}",
            "requested_host": requested_host,
            "bind_host": bind_host,
            "persisted": False,
            "project_dir": project_dir.as_posix() if project_dir is not None else None,
            "log_path": log_path.as_posix(),
            "log_tail": _tail_text_file(log_path),
            "returncode": process.poll(),
            "status": _ray_status_payload(project_dir) if project_dir is not None else None,
        }

    if persist and project_dir is not None:
        _update_project_ray_settings(project_dir, mode="local", address=ready_address)
    return {
        "started": True,
        "address": ready_address,
        "requested_host": requested_host,
        "bind_host": bind_host,
        "restarted_existing": False,
        "persisted": bool(persist and project_dir is not None),
        "project_dir": project_dir.as_posix() if project_dir is not None else None,
        "log_path": log_path.as_posix(),
        "warmup": _spawn_ray_warmup(ready_address, project_dir=project_dir, suffix=f"local-{client_port}"),
        "status": _ray_status_payload(project_dir) if project_dir is not None else None,
    }


def _stop_local_ray(project_dir: Optional[Path], *, clear_address: bool, force: bool) -> dict[str, Any]:
    command = ["ray", "stop"]
    if force:
        command.append("--force")
    result = _run_ray_command(command)
    cleared = False
    if clear_address and project_dir is not None:
        current = _project_ray_settings(project_dir)
        if _is_local_ray_address(current.get("address")):
            _update_project_ray_settings(project_dir, mode="local", address=None)
            cleared = True
    return {
        "stopped": result["ok"],
        "cleared_project_address": cleared,
        "stdout": result["stdout"],
        "stderr": result["stderr"],
        "status": _ray_status_payload(project_dir) if project_dir is not None else None,
    }


def _connect_project_ray(project_dir: Path, address: str) -> dict[str, Any]:
    settings = _update_project_ray_settings(project_dir, mode="remote", address=address)
    return {
        "connected": True,
        "project_dir": project_dir.as_posix(),
        "ray": settings,
        "warmup": _spawn_ray_warmup(address, project_dir=project_dir, suffix="remote"),
        "status": _ray_status_payload(project_dir),
    }


def _disconnect_project_ray(project_dir: Path) -> dict[str, Any]:
    current = _project_ray_settings(project_dir)
    mode = "local" if current.get("mode") == "local" else "remote"
    settings = _update_project_ray_settings(project_dir, mode=mode, address=None)
    return {
        "disconnected": True,
        "project_dir": project_dir.as_posix(),
        "ray": settings,
        "status": _ray_status_payload(project_dir),
    }


@contextlib.contextmanager
def _suppress_internal_output(enabled: bool):
    if not enabled:
        yield
        return
    devnull = open(os.devnull, "w", encoding="utf-8")
    stdout_fd = os.dup(1)
    stderr_fd = os.dup(2)
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(devnull.fileno(), 1)
        os.dup2(devnull.fileno(), 2)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            yield
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        os.dup2(stdout_fd, 1)
        os.dup2(stderr_fd, 2)
        os.close(stdout_fd)
        os.close(stderr_fd)
        devnull.close()


def _invoke_internal(debug_enabled: bool, fn: Callable[..., Any], *args, **kwargs):
    with _suppress_internal_output(not debug_enabled):
        return fn(*args, **kwargs)


def _parser_subparsers(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    mapping: dict[str, argparse.ArgumentParser] = {}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            mapping.update(action.choices)
    return mapping


def _parser_options(parser: argparse.ArgumentParser) -> list[str]:
    options: list[str] = []
    for action in parser._actions:
        for opt in action.option_strings:
            if opt and opt not in options:
                options.append(opt)
    return options


def _parser_positionals(parser: argparse.ArgumentParser) -> list[argparse.Action]:
    return [
        action
        for action in parser._actions
        if not action.option_strings and getattr(action, "dest", "") not in {"help", argparse.SUPPRESS}
    ]


def _candidate_project_root(words: list[str], fallback_project_root: Path | None = None) -> Path | None:
    for idx, word in enumerate(words):
        if word == "--project-dir" and idx + 1 < len(words):
            try:
                return Path(words[idx + 1]).expanduser().resolve()
            except Exception:
                return None
        if word.startswith("--project-dir="):
            try:
                return Path(word.split("=", 1)[1]).expanduser().resolve()
            except Exception:
                return None
    if fallback_project_root is not None:
        return fallback_project_root
    try:
        return _try_resolve_project_root(Path.cwd())
    except Exception:
        return None


def _job_id_candidates(project_root: Path | None) -> list[str]:
    if project_root is None:
        return []
    candidates: list[str] = []
    seen: set[str] = set()

    def _add(value: Any) -> None:
        text = str(value or "").strip()
        if text and text not in seen:
            seen.add(text)
            candidates.append(text)

    for relative in [
        Path(".rayexp/runtime/ephemeral_jobs.json"),
    ]:
        path = project_root / relative
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        items = payload.get("items", {}) if isinstance(payload, dict) else {}
        if isinstance(items, dict):
            for job_id in items.keys():
                _add(job_id)

    for relative in [
        Path("artifacts/exported/jobs"),
        Path("artifacts/persisted/jobs"),
        Path("artifacts/jobs"),
        Path("outputs/jobs"),
    ]:
        root = project_root / relative
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if child.is_dir():
                _add(child.name)

    return candidates


def _plan_run_id_candidates(project_root: Path | None) -> list[str]:
    if project_root is None:
        return []
    root = project_root / ".rayexp" / "plan_store" / "runs"
    if not root.is_dir():
        return []
    return sorted(child.name for child in root.iterdir() if child.is_dir())


def _complete_path_like(action: argparse.Action | None, current: str, project_root: Path | None) -> list[str]:
    if action is None:
        return []
    dest = str(getattr(action, "dest", "") or "")
    if dest == "experiment_ref" and project_root is not None:
        base = project_root / "experiments"
        if base.is_dir():
            current_path = Path(current) if current else Path("")
            search_root = base / current_path.parent if current_path.parent != Path(".") else base
            prefix = current_path.name
            if not search_root.exists() or not search_root.is_dir():
                return []
            return sorted(
                path.relative_to(project_root).as_posix()
                for path in search_root.rglob("*")
                if path.is_file()
                and path.suffix in {".yaml", ".yml"}
                and path.name.startswith(prefix)
            )
    if dest == "config_ref" and project_root is not None:
        base = project_root / "configs"
        if base.is_dir():
            current_path = Path(current) if current else Path("")
            search_root = base / current_path.parent if current_path.parent != Path(".") else base
            prefix = current_path.name
            if not search_root.exists() or not search_root.is_dir():
                return []
            return sorted(
                path.relative_to(project_root).as_posix()
                for path in search_root.rglob("*")
                if path.is_file()
                and path.suffix in {".yaml", ".yml"}
                and path.name.startswith(prefix)
            )
    if dest == "plan_ref" and project_root is not None:
        base = project_root / "plans"
        if base.is_dir():
            current_path = Path(current) if current else Path("")
            search_root = base / current_path.parent if current_path.parent != Path(".") else base
            prefix = current_path.name
            if not search_root.exists() or not search_root.is_dir():
                return []
            return sorted(
                path.relative_to(project_root).as_posix()
                for path in search_root.rglob("*")
                if path.is_file()
                and path.suffix in {".yaml", ".yml"}
                and path.name.startswith(prefix)
            )
    if dest in {"project_dir", "rc_file"}:
        base_dir = Path(".")
        return sorted(path.as_posix() for path in base_dir.glob(f"{current or '*'}*"))
    if dest == "job_id":
        return [candidate for candidate in _job_id_candidates(project_root) if candidate.startswith(current)]
    if dest == "plan_run_id":
        return [candidate for candidate in _plan_run_id_candidates(project_root) if candidate.startswith(current)]
    if getattr(action, "choices", None):
        return [str(choice) for choice in action.choices]
    return []


def _action_requires_value(action: argparse.Action) -> bool:
    if not action.option_strings:
        return False
    if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction, argparse._HelpAction)):
        return False
    if getattr(action, "nargs", None) == 0:
        return False
    return True


def _completion_kind_for_dest(dest: str) -> str | None:
    normalized = str(dest or "").strip()
    if normalized in {"experiment_ref", "config_ref", "plan_ref", "job_id", "plan_run_id", "query_ref"}:
        return normalized
    return None


def _iter_completion_contexts(
    parser: argparse.ArgumentParser,
    *,
    path: tuple[str, ...] = (),
    seen: set[tuple[str, ...]] | None = None,
):
    registry = seen if seen is not None else set()
    if path in registry:
        return
    registry.add(path)
    yield path, parser
    for name, child in sorted(_parser_subparsers(parser).items()):
        if str(name).startswith("__"):
            continue
        yield from _iter_completion_contexts(child, path=(*path, str(name)), seen=registry)


def _completion_metadata(parser: argparse.ArgumentParser) -> dict[str, Any]:
    contexts: list[dict[str, Any]] = []
    global_options = [opt for opt in _parser_options(parser) if opt and opt != "--help"]
    option_requires_value: set[str] = set()

    for path, current_parser in _iter_completion_contexts(parser):
        if path:
            subcommands = [name for name in _parser_subparsers(current_parser) if not str(name).startswith("__")]
            option_candidates = [
                opt
                for opt in _parser_options(current_parser)
                if opt and opt != "--help"
            ]
            positional_kinds = [
                _completion_kind_for_dest(getattr(action, "dest", ""))
                for action in _parser_positionals(current_parser)
            ]
            option_value_choices: dict[str, list[str]] = {}
            for action in current_parser._actions:
                if getattr(action, "choices", None) and action.option_strings:
                    choices = [str(choice) for choice in action.choices]
                    for option in action.option_strings:
                        if option and option != "--help":
                            option_value_choices[option] = choices
                if _action_requires_value(action):
                    option_requires_value.update(action.option_strings)
            contexts.append(
                {
                    "path": list(path),
                    "subcommands": sorted(subcommands),
                    "options": option_candidates,
                    "positionals": positional_kinds,
                    "option_value_choices": option_value_choices,
                }
            )
            continue

        for action in current_parser._actions:
            if _action_requires_value(action):
                option_requires_value.update(action.option_strings)

    return {
        "global_options": global_options,
        "contexts": contexts,
        "option_requires_value": sorted(
            option for option in option_requires_value if option and option != "--help"
        ),
        "top_commands": sorted(
            name for name in _parser_subparsers(parser) if not str(name).startswith("__")
        ),
    }


def _bash_case_pattern(parts: list[str]) -> str:
    return ":".join(parts)


def _render_bash_completion_script(parser: argparse.ArgumentParser) -> str:
    metadata = _completion_metadata(parser)
    lines: list[str] = [
        "# Autogenerated by rayexp __completion-script --shell bash",
        "",
        "_rayexp_top_commands() {",
        f"  printf '%s\\n' {' '.join(metadata['top_commands'])}",
        "}",
        "",
        "_rayexp_subcommands() {",
        "  case \"$1\" in",
    ]

    contexts = [item for item in metadata["contexts"] if len(item["path"]) == 1 and item["subcommands"]]
    for context in contexts:
        lines.append(f"    {context['path'][0]}) printf '%s\\n' {' '.join(context['subcommands'])} ;;")
    lines.extend(["  esac", "}", ""])

    lines.extend(
        [
            "_rayexp_option_requires_value() {",
            "  case \"$1\" in",
        ]
    )
    for option in metadata["option_requires_value"]:
        lines.append(f"    {option}) return 0 ;;")
    lines.extend(["  esac", "  return 1", "}", ""])

    lines.extend(
        [
            "_rayexp_option_candidates() {",
            "  local top=\"${1:-}\"",
            "  local sub=\"${2:-}\"",
            f"  printf '%s\\n' {' '.join(metadata['global_options'])}",
            "  case \"${top}:${sub}\" in",
        ]
    )
    for context in metadata["contexts"]:
        options = [opt for opt in context["options"] if opt not in metadata["global_options"]]
        if not options:
            continue
        path = list(context["path"])
        if len(path) == 1:
            path.append("")
        lines.append(f"    {_bash_case_pattern(path)}) printf '%s\\n' {' '.join(options)} ;;")
    lines.extend(["  esac", "}", ""])

    lines.extend(
        [
            "_rayexp_option_value_choices() {",
            "  local option=\"$1\"",
            "  local top=\"${2:-}\"",
            "  local sub=\"${3:-}\"",
            "  case \"${option}:${top}:${sub}\" in",
        ]
    )
    for context in metadata["contexts"]:
        path = list(context["path"])
        if len(path) == 1:
            path.append("")
        for option, choices in sorted(context["option_value_choices"].items()):
            lines.append(f"    {option}:{_bash_case_pattern(path)}) printf '%s\\n' {' '.join(choices)} ;;")
    lines.extend(["  esac", "}", ""])

    lines.extend(
        [
            "_rayexp_positional_kind() {",
            "  local top=\"${1:-}\"",
            "  local sub=\"${2:-}\"",
            "  local count=\"${3:-0}\"",
            "  case \"${top}:${sub}:${count}\" in",
        ]
    )
    for context in metadata["contexts"]:
        path = list(context["path"])
        if len(path) == 1:
            path.append("")
        base_count = len([segment for segment in path if segment])
        for offset, kind in enumerate(context["positionals"], start=1):
            if not kind:
                continue
            lines.append(f"    {_bash_case_pattern(path + [str(base_count + offset - 1)])}) printf '%s\\n' {kind} ;;")
    lines.extend(["  esac", "}", ""])
    return "\n".join(lines) + "\n"


def _render_fish_completion_script(parser: argparse.ArgumentParser) -> str:
    metadata = _completion_metadata(parser)
    lines: list[str] = [
        "# Autogenerated by rayexp __completion-script --shell fish",
        "",
        "function __rayexp_static_candidates --argument top sub",
        "    if test -z \"$top\"",
        f"        printf '%s\\n' {' '.join(metadata['top_commands'])}",
        "        return 0",
        "    end",
        "    if test -z \"$sub\"",
        "        switch $top",
    ]
    contexts = [item for item in metadata["contexts"] if len(item["path"]) == 1 and item["subcommands"]]
    for context in contexts:
        lines.append(f"            case {context['path'][0]}")
        lines.append(f"                printf '%s\\n' {' '.join(context['subcommands'])}")
    lines.extend(["        end", "    end", "end", ""])

    lines.extend(
        [
            "function __rayexp_option_requires_value --argument option",
            "    switch $option",
        ]
    )
    for option in metadata["option_requires_value"]:
        lines.append(f"        case {option}")
        lines.append("            return 0")
    lines.extend(["    end", "    return 1", "end", ""])

    lines.extend(
        [
            "function __rayexp_option_candidates --argument top sub",
            f"    printf '%s\\n' {' '.join(metadata['global_options'])}",
            "    switch \"$top:$sub\"",
        ]
    )
    for context in metadata["contexts"]:
        options = [opt for opt in context["options"] if opt not in metadata["global_options"]]
        if not options:
            continue
        path = list(context["path"])
        if len(path) == 1:
            path.append("")
        lines.append(f"        case \"{_bash_case_pattern(path)}\"")
        lines.append(f"            printf '%s\\n' {' '.join(options)}")
    lines.extend(["    end", "end", ""])

    lines.extend(
        [
            "function __rayexp_option_value_choices --argument option top sub",
            "    switch \"$option:$top:$sub\"",
        ]
    )
    for context in metadata["contexts"]:
        path = list(context["path"])
        if len(path) == 1:
            path.append("")
        for option, choices in sorted(context["option_value_choices"].items()):
            lines.append(f"        case \"{option}:{_bash_case_pattern(path)}\"")
            lines.append(f"            printf '%s\\n' {' '.join(choices)}")
    lines.extend(["    end", "end", ""])

    lines.extend(
        [
            "function __rayexp_positional_kind --argument top sub count",
            "    switch \"$top:$sub:$count\"",
        ]
    )
    for context in metadata["contexts"]:
        path = list(context["path"])
        if len(path) == 1:
            path.append("")
        base_count = len([segment for segment in path if segment])
        for offset, kind in enumerate(context["positionals"], start=1):
            if not kind:
                continue
            lines.append(f"        case \"{_bash_case_pattern(path + [str(base_count + offset - 1)])}\"")
            lines.append(f"            printf '%s\\n' {kind}")
    lines.extend(["    end", "end", ""])
    return "\n".join(lines) + "\n"


def _resolve_completion_context(parser: argparse.ArgumentParser, words: list[str], current_index: int) -> tuple[argparse.ArgumentParser, list[str]]:
    current_parser = parser
    consumed_positionals: list[str] = []
    idx = 1
    while idx < min(current_index, len(words)):
        word = words[idx]
        if word.startswith("-"):
            idx += 1
            continue
        subparsers = _parser_subparsers(current_parser)
        if word in subparsers:
            current_parser = subparsers[word]
        else:
            consumed_positionals.append(word)
        idx += 1
    return current_parser, consumed_positionals


def _dynamic_completion_candidates(
    parser: argparse.ArgumentParser,
    words: list[str],
    current_index: int,
    *,
    project_root: Path | None = None,
) -> list[str]:
    current_word = words[current_index] if current_index < len(words) else ""
    project_root = _candidate_project_root(words, fallback_project_root=project_root)
    current_parser, consumed_positionals = _resolve_completion_context(parser, words, current_index)
    previous_word = words[current_index - 1] if current_index > 0 else ""

    for action in current_parser._actions:
        if previous_word in action.option_strings:
            return _complete_path_like(action, current_word, project_root)

    suggestions: list[str] = []
    if current_word.startswith("-"):
        return [opt for opt in _parser_options(current_parser) if opt.startswith(current_word)]

    subparsers = _parser_subparsers(current_parser)
    suggestions.extend(name for name in subparsers if name.startswith(current_word) and not name.startswith("__"))

    positionals = _parser_positionals(current_parser)
    if consumed_positionals:
        positionals = positionals[len(consumed_positionals) :]
    if positionals:
        suggestions.extend(_complete_path_like(positionals[0], current_word, project_root))

    if not suggestions:
        suggestions.extend(opt for opt in _parser_options(current_parser) if opt.startswith(current_word))

    seen: set[str] = set()
    ordered: list[str] = []
    for item in suggestions:
        if item and item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _job_result_views() -> list[str]:
    from src.application.services.result_view_service import JOB_RESULT_VIEWS

    return sorted(JOB_RESULT_VIEWS)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rayexp")
    parser.add_argument("--project-dir", dest="project_dir", default=None)
    parser.add_argument("--debug", action="store_true", dest="debug")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("status")

    inspect_parser = subparsers.add_parser("inspect")
    inspect_parser.add_argument("--json", action="store_true", dest="json_output")

    doctor_parser = subparsers.add_parser("doctor")
    doctor_parser.add_argument("--json", action="store_true", dest="json_output")

    env_parser = subparsers.add_parser("env")
    env_subparsers = env_parser.add_subparsers(dest="env_command", required=True)

    env_status_parser = env_subparsers.add_parser("status")
    env_status_parser.add_argument("--check", action="store_true", dest="check_only")
    env_status_parser.add_argument("--json", action="store_true", dest="json_output")

    init_parser = subparsers.add_parser("init")
    init_parser.add_argument("--name", default=None)
    init_parser.add_argument("--profile", choices=["cli", "http"], default="cli")
    init_parser.add_argument("--mode", choices=["direct", "service"], default=None)
    init_parser.add_argument("--ray-address", dest="ray_address", default=None)
    init_parser.add_argument("--service-base-url", dest="service_base_url", default=None)
    init_parser.add_argument("--python-executable", dest="python_executable", default=None)
    init_parser.add_argument("--python-conda-env", dest="python_conda_env", default=None)
    init_parser.add_argument("--json", action="store_true", dest="json_output")

    adopt_parser = subparsers.add_parser("adopt")
    adopt_parser.add_argument("--name", default=None)
    adopt_parser.add_argument("--profile", choices=["cli", "http"], default="cli")
    adopt_parser.add_argument("--mode", choices=["direct", "service"], default=None)
    adopt_parser.add_argument("--ray-address", dest="ray_address", default=None)
    adopt_parser.add_argument("--service-base-url", dest="service_base_url", default=None)
    adopt_parser.add_argument("--python-executable", dest="python_executable", default=None)
    adopt_parser.add_argument("--python-conda-env", dest="python_conda_env", default=None)
    adopt_parser.add_argument("--json", action="store_true", dest="json_output")

    activate_parser = subparsers.add_parser("activate", aliases=["shell"])
    activate_parser.add_argument("--print-script", action="store_true", dest="print_script")

    shell_init_parser = subparsers.add_parser("shell-init")
    shell_init_parser.add_argument("--shell", choices=["auto", "bash", "zsh", "fish"], default="auto")
    shell_init_parser.add_argument("--rc-file", dest="rc_file", default=None)
    shell_init_parser.add_argument("--install", action="store_true", dest="install")
    shell_init_parser.add_argument("--print-script", action="store_true", dest="print_script")
    shell_init_parser.add_argument("--json", action="store_true", dest="json_output")

    complete_parser = subparsers.add_parser("__complete", help=argparse.SUPPRESS)
    complete_parser.add_argument("--shell", choices=["bash", "zsh", "fish"], default="bash")
    complete_parser.add_argument("--index", dest="index", type=int, required=True)
    complete_parser.add_argument("words", nargs=argparse.REMAINDER)

    completion_script_parser = subparsers.add_parser("__completion-script", help=argparse.SUPPRESS)
    completion_script_parser.add_argument("--shell", choices=["bash", "fish"], required=True)

    self_parser = subparsers.add_parser("self")
    self_subparsers = self_parser.add_subparsers(dest="self_command", required=True)

    self_install_parser = self_subparsers.add_parser("install")
    self_install_parser.add_argument("--shell", choices=["auto", "bash", "zsh", "fish"], default="auto")
    self_install_parser.add_argument("--rc-file", dest="rc_file", default=None)
    self_install_parser.add_argument("--json", action="store_true", dest="json_output")

    self_uninstall_parser = self_subparsers.add_parser("uninstall")
    self_uninstall_parser.add_argument("--shell", choices=["auto", "bash", "zsh", "fish"], default="auto")
    self_uninstall_parser.add_argument("--rc-file", dest="rc_file", default=None)
    self_uninstall_parser.add_argument("--json", action="store_true", dest="json_output")

    self_doctor_parser = self_subparsers.add_parser("doctor")
    self_doctor_parser.add_argument("--shell", choices=["auto", "bash", "zsh", "fish"], default="auto")
    self_doctor_parser.add_argument("--rc-file", dest="rc_file", default=None)
    self_doctor_parser.add_argument("--json", action="store_true", dest="json_output")

    ray_parser = subparsers.add_parser("ray")
    ray_subparsers = ray_parser.add_subparsers(dest="ray_command", required=True)

    ray_status_parser = ray_subparsers.add_parser("status")
    ray_status_parser.add_argument("--json", action="store_true", dest="json_output")

    ray_resources_parser = ray_subparsers.add_parser("resources")
    ray_resources_parser.add_argument("--json", action="store_true", dest="json_output")

    ray_connect_parser = ray_subparsers.add_parser("connect")
    ray_connect_parser.add_argument("--address", required=True)
    ray_connect_parser.add_argument("--json", action="store_true", dest="json_output")

    ray_disconnect_parser = ray_subparsers.add_parser("disconnect")
    ray_disconnect_parser.add_argument("--json", action="store_true", dest="json_output")

    ray_warmup_parser = ray_subparsers.add_parser("warmup")
    ray_warmup_parser.add_argument("--json", action="store_true", dest="json_output")

    ray_start_local_parser = ray_subparsers.add_parser("start-local")
    ray_start_local_parser.add_argument("--host", default="auto")
    ray_start_local_parser.add_argument("--port", type=int, default=6379)
    ray_start_local_parser.add_argument("--client-port", dest="client_port", type=int, default=10001)
    ray_start_local_parser.add_argument("--dashboard-port", dest="dashboard_port", type=int, default=8265)
    ray_start_local_parser.add_argument("--no-persist", action="store_true", dest="no_persist")
    ray_start_local_parser.add_argument("--json", action="store_true", dest="json_output")

    ray_stop_local_parser = ray_subparsers.add_parser("stop-local")
    ray_stop_local_parser.add_argument("--force", action="store_true", dest="force")
    ray_stop_local_parser.add_argument("--keep-address", action="store_true", dest="keep_address")
    ray_stop_local_parser.add_argument("--json", action="store_true", dest="json_output")

    service_parser = subparsers.add_parser("service")
    service_subparsers = service_parser.add_subparsers(dest="service_command", required=True)

    service_start_parser = service_subparsers.add_parser("start")
    service_start_parser.add_argument("--host", default="0.0.0.0")
    service_start_parser.add_argument("--port", type=int, default=None)
    service_start_parser.add_argument("--app-module", dest="app_module", default="src.http_service:app")
    service_start_parser.add_argument("--reset-manager", action="store_true", dest="reset_manager")
    service_start_parser.add_argument("--ray-address", dest="ray_address", default=None)
    service_start_parser.add_argument("--no-warmup", action="store_true", dest="no_warmup")
    service_start_parser.add_argument("--warmup-ray-address", dest="warmup_ray_address", default=None)
    service_start_parser.add_argument("--no-persist-config", action="store_true", dest="no_persist_config")
    service_start_parser.add_argument("--json", action="store_true", dest="json_output")

    service_stop_parser = service_subparsers.add_parser("stop")
    service_stop_parser.add_argument("--port", type=int, default=None)
    service_stop_parser.add_argument("--force", action="store_true", dest="force")
    service_stop_parser.add_argument("--json", action="store_true", dest="json_output")

    service_restart_parser = service_subparsers.add_parser("restart")
    service_restart_parser.add_argument("--host", default="0.0.0.0")
    service_restart_parser.add_argument("--port", type=int, default=None)
    service_restart_parser.add_argument("--app-module", dest="app_module", default="src.http_service:app")
    service_restart_parser.add_argument("--reset-manager", action="store_true", dest="reset_manager")
    service_restart_parser.add_argument("--ray-address", dest="ray_address", default=None)
    service_restart_parser.add_argument("--no-warmup", action="store_true", dest="no_warmup")
    service_restart_parser.add_argument("--warmup-ray-address", dest="warmup_ray_address", default=None)
    service_restart_parser.add_argument("--no-persist-config", action="store_true", dest="no_persist_config")
    service_restart_parser.add_argument("--force", action="store_true", dest="force")
    service_restart_parser.add_argument("--json", action="store_true", dest="json_output")

    service_status_parser = service_subparsers.add_parser("status")
    service_status_parser.add_argument("--host", default=None)
    service_status_parser.add_argument("--port", type=int, default=None)
    service_status_parser.add_argument("--json", action="store_true", dest="json_output")

    service_health_parser = service_subparsers.add_parser("health")
    service_health_parser.add_argument("--host", default=None)
    service_health_parser.add_argument("--port", type=int, default=None)
    service_health_parser.add_argument("--json", action="store_true", dest="json_output")

    service_logs_parser = service_subparsers.add_parser("logs")
    service_logs_parser.add_argument("--port", type=int, default=None)
    service_logs_parser.add_argument("--tail", type=int, default=200)
    service_logs_parser.add_argument("--json", action="store_true", dest="json_output")

    service_logs_follow_parser = service_subparsers.add_parser("logs-follow")
    service_logs_follow_parser.add_argument("--port", type=int, default=None)

    service_reset_parser = service_subparsers.add_parser("reset-manager")
    service_reset_parser.add_argument("--ray-address", dest="ray_address", default=None)
    service_reset_parser.add_argument("--json", action="store_true", dest="json_output")

    project_parser = subparsers.add_parser("project")
    project_subparsers = project_parser.add_subparsers(dest="project_command", required=True)

    project_reload_runtime_parser = project_subparsers.add_parser("reload-runtime")
    project_reload_runtime_parser.add_argument("--json", action="store_true", dest="json_output")

    project_export_requirements_parser = project_subparsers.add_parser("export-requirements")
    project_export_requirements_parser.add_argument("--output", default=None)
    project_export_requirements_parser.add_argument("--json", action="store_true", dest="json_output")

    config_parser = subparsers.add_parser("config")
    config_subparsers = config_parser.add_subparsers(dest="config_command", required=True)

    config_list_parser = config_subparsers.add_parser("list")
    config_list_parser.add_argument("--json", action="store_true", dest="json_output")

    config_show_parser = config_subparsers.add_parser("show")
    config_show_parser.add_argument("config_ref")
    config_show_parser.add_argument("--json", action="store_true", dest="json_output")

    validate_parser = config_subparsers.add_parser("validate")
    validate_parser.add_argument("experiment_ref")
    validate_parser.add_argument("--json", action="store_true", dest="json_output")

    render_parser = config_subparsers.add_parser("render")
    render_parser.add_argument("experiment_ref")
    render_parser.add_argument("--view", choices=["full", "summary"], default="full")

    experiment_parser = subparsers.add_parser("experiment")
    experiment_subparsers = experiment_parser.add_subparsers(dest="experiment_command", required=True)

    experiment_list_parser = experiment_subparsers.add_parser("list")
    experiment_list_parser.add_argument("--json", action="store_true", dest="json_output")

    experiment_describe_parser = experiment_subparsers.add_parser("describe")
    experiment_describe_parser.add_argument("experiment_ref")
    experiment_describe_parser.add_argument("--json", action="store_true", dest="json_output")

    experiment_clone_parser = experiment_subparsers.add_parser("clone")
    experiment_clone_parser.add_argument("experiment_ref")
    experiment_clone_parser.add_argument("target_name")
    experiment_clone_parser.add_argument("--json", action="store_true", dest="json_output")

    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("experiment_ref")
    run_parser.add_argument("--json", action="store_true", dest="json_output")

    plan_parser = subparsers.add_parser("plan")
    plan_subparsers = plan_parser.add_subparsers(dest="plan_command", required=True)

    plan_validate_parser = plan_subparsers.add_parser("validate")
    plan_validate_parser.add_argument("plan_ref")
    plan_validate_parser.add_argument("--input", action="append", dest="plan_inputs", default=[])
    plan_validate_parser.add_argument("--json", action="store_true", dest="json_output")

    plan_render_parser = plan_subparsers.add_parser("render")
    plan_render_parser.add_argument("plan_ref")
    plan_render_parser.add_argument("--input", action="append", dest="plan_inputs", default=[])
    plan_render_parser.add_argument("--json", action="store_true", dest="json_output")

    plan_run_parser = plan_subparsers.add_parser("run")
    plan_run_parser.add_argument("plan_ref")
    plan_run_parser.add_argument("--input", action="append", dest="plan_inputs", default=[])
    plan_run_parser.add_argument("--json", action="store_true", dest="json_output")

    plan_list_parser = plan_subparsers.add_parser("list")
    plan_list_parser.add_argument("--status", dest="status", default=None)
    plan_list_parser.add_argument("--json", action="store_true", dest="json_output")

    plan_status_parser = plan_subparsers.add_parser("status")
    plan_status_parser.add_argument("plan_run_id")
    plan_status_parser.add_argument("--json", action="store_true", dest="json_output")

    plan_result_parser = plan_subparsers.add_parser("result")
    plan_result_parser.add_argument("plan_run_id")
    plan_result_parser.add_argument("--view", choices=_plan_result_views(), default="full")
    plan_result_parser.add_argument("--json", action="store_true", dest="json_output")

    plan_logs_parser = plan_subparsers.add_parser("logs")
    plan_logs_parser.add_argument("plan_run_id")
    plan_logs_parser.add_argument("--tail", type=int, default=200)
    plan_logs_parser.add_argument("--json", action="store_true", dest="json_output")

    jobs_parser = subparsers.add_parser("jobs")
    jobs_subparsers = jobs_parser.add_subparsers(dest="jobs_command", required=True)

    jobs_status_parser = jobs_subparsers.add_parser("status")
    jobs_status_parser.add_argument("job_id")
    jobs_status_parser.add_argument("--json", action="store_true", dest="json_output")

    jobs_list_parser = jobs_subparsers.add_parser("list")
    jobs_list_parser.add_argument("--status", dest="status", default=None)
    jobs_list_parser.add_argument("--json", action="store_true", dest="json_output")

    jobs_logs_parser = jobs_subparsers.add_parser("logs")
    jobs_logs_parser.add_argument("job_id")
    jobs_logs_parser.add_argument("--tail", type=int, default=200)
    jobs_logs_parser.add_argument("--json", action="store_true", dest="json_output")

    jobs_result_parser = jobs_subparsers.add_parser("result")
    jobs_result_parser.add_argument("job_id")
    jobs_result_parser.add_argument("--view", choices=_job_result_views(), default="full")
    jobs_result_parser.add_argument("--include-config", action="store_true", dest="include_config")
    jobs_result_parser.add_argument("--json", action="store_true", dest="json_output")

    jobs_step_trace_parser = jobs_subparsers.add_parser("step-trace")
    jobs_step_trace_parser.add_argument("job_id")
    jobs_step_trace_parser.add_argument("--episode", type=int, default=None)
    jobs_step_trace_parser.add_argument("--start-step", dest="start_step", type=int, default=None)
    jobs_step_trace_parser.add_argument("--end-step", dest="end_step", type=int, default=None)
    jobs_step_trace_parser.add_argument("--limit", type=int, default=20)
    jobs_step_trace_parser.add_argument("--json", action="store_true", dest="json_output")

    jobs_cancel_parser = jobs_subparsers.add_parser("cancel")
    jobs_cancel_parser.add_argument("job_id")
    jobs_cancel_parser.add_argument("--json", action="store_true", dest="json_output")

    artifacts_parser = subparsers.add_parser("artifacts")
    artifacts_subparsers = artifacts_parser.add_subparsers(dest="artifacts_command", required=True)

    artifacts_list_parser = artifacts_subparsers.add_parser("list")
    artifacts_list_parser.add_argument("job_id")
    artifacts_list_parser.add_argument("--json", action="store_true", dest="json_output")

    artifacts_pull_parser = artifacts_subparsers.add_parser("pull")
    artifacts_pull_parser.add_argument("job_id")
    artifacts_pull_parser.add_argument("--json", action="store_true", dest="json_output")

    tensorboard_parser = subparsers.add_parser("tensorboard")
    tensorboard_subparsers = tensorboard_parser.add_subparsers(dest="tensorboard_command", required=True)

    tensorboard_start_parser = tensorboard_subparsers.add_parser("start")
    tensorboard_start_parser.add_argument("--job-id", dest="job_id", default=None)
    tensorboard_start_parser.add_argument("--logdir", default=None)
    tensorboard_start_parser.add_argument("--host", default="127.0.0.1")
    tensorboard_start_parser.add_argument("--port", type=int, default=6006)
    tensorboard_start_parser.add_argument("--include-config", action="store_true", dest="include_config")
    tensorboard_start_parser.add_argument("--json", action="store_true", dest="json_output")

    tensorboard_status_parser = tensorboard_subparsers.add_parser("status")
    tensorboard_status_parser.add_argument("--json", action="store_true", dest="json_output")

    tensorboard_stop_parser = tensorboard_subparsers.add_parser("stop")
    tensorboard_stop_parser.add_argument("--json", action="store_true", dest="json_output")

    data_parser = subparsers.add_parser("data")
    data_subparsers = data_parser.add_subparsers(dest="data_command", required=True)

    data_query_parser = data_subparsers.add_parser("query")
    data_query_parser.add_argument("query_ref")
    data_query_parser.add_argument("--json", action="store_true", dest="json_output")

    data_export_csv_parser = data_subparsers.add_parser("export-csv")
    data_export_csv_parser.add_argument("query_ref")
    data_export_csv_parser.add_argument("--output", default=None)
    data_export_csv_parser.add_argument("--json", action="store_true", dest="json_output")
    return parser


def main(
    argv: Optional[list[str]] = None,
    *,
    cwd: Any = None,
    stdout: Optional[TextIO] = None,
    gateway_factory: Optional[GatewayFactory] = None,
) -> int:
    raw_argv = list(argv if argv is not None else sys.argv[1:])
    reexec_code = _maybe_reexec_into_project_python(raw_argv, cwd=cwd, stdout=stdout)
    if reexec_code is not None:
        return reexec_code
    from src.application.services.project_service import ProjectService

    parser = _build_parser()
    args = parser.parse_args(raw_argv)
    output = stdout or sys.stdout
    progress_reporter = _make_progress_reporter(
        enabled=bool(getattr(sys.stderr, "isatty", lambda: False)()),
        stream=sys.stderr,
    )
    project_service = ProjectService()
    invocation_cwd = args.project_dir or cwd or Path.cwd()

    if args.command == "init":
        project = project_service.init_project(
            invocation_cwd,
            name=args.name,
            profile=args.profile,
            mode=args.mode,
            ray_address=args.ray_address,
            service_base_url=args.service_base_url,
            python_executable=args.python_executable,
            python_conda_env=args.python_conda_env,
        )
        _dump_json({"project": project}, output)
        return 0

    if args.command == "adopt":
        project = project_service.adopt_project(
            invocation_cwd,
            name=args.name,
            profile=args.profile,
            mode=args.mode,
            ray_address=args.ray_address,
            service_base_url=args.service_base_url,
            python_executable=args.python_executable,
            python_conda_env=args.python_conda_env,
        )
        _dump_json({"project": project}, output)
        return 0

    if args.command in {"activate", "shell"}:
        shell_name = _detect_shell_name()
        project_dir = _try_resolve_project_root(invocation_cwd)
        if bool(getattr(args, "print_script", False)):
            _dump_text(_activation_source_command(project_dir, shell_name), output)
            return 0
        command = _shell_launcher_command(project_dir)
        env = os.environ.copy()
        env["RAYEXP_TARGET_SHELL"] = str(os.environ.get("SHELL", "")).strip() or f"/bin/{shell_name}"
        env["PYTHONPATH"] = f"{_repo_root().as_posix()}:{env.get('PYTHONPATH', '')}".rstrip(":")
        completed = subprocess.run(command, cwd=(project_dir or Path(invocation_cwd)).as_posix(), env=env)
        return int(completed.returncode)

    if args.command == "shell-init":
        shell_name = _detect_shell_name(getattr(args, "shell", "auto"))
        rc_path = Path(args.rc_file).expanduser().resolve() if args.rc_file else _default_shell_rc_path(shell_name)
        if bool(getattr(args, "print_script", False)) and not bool(getattr(args, "install", False)):
            _emit(
                {
                    "shell": shell_name,
                    "rc_file": rc_path.as_posix(),
                    "source_command": _shell_init_source_command(shell_name),
                },
                output,
                bool(getattr(args, "json_output", False)),
            )
            return 0
        install_result = _install_shell_init(rc_path, shell_name)
        _emit(
            {
                "installed": True,
                **install_result,
            },
            output,
            bool(getattr(args, "json_output", False)),
        )
        return 0

    if args.command == "__complete":
        words = list(args.words)
        if words and words[0] == "--":
            words = words[1:]
        if not words:
            return 0
        project_root = None
        if getattr(args, "project_dir", None):
            project_root = Path(args.project_dir).expanduser().resolve()
        elif os.environ.get("RAYEXP_PROJECT_DIR"):
            project_root = Path(str(os.environ["RAYEXP_PROJECT_DIR"])).expanduser().resolve()
        else:
            project_root = _try_resolve_project_root(invocation_cwd)
        candidates = _dynamic_completion_candidates(
            parser,
            words,
            max(0, int(args.index)),
            project_root=project_root,
        )
        output.write("\n".join(candidates))
        if candidates:
            output.write("\n")
        return 0

    if args.command == "__completion-script":
        if args.shell == "bash":
            output.write(_render_bash_completion_script(parser))
        else:
            output.write(_render_fish_completion_script(parser))
        return 0

    if args.command == "self":
        shell_name = _detect_shell_name(getattr(args, "shell", "auto"))
        rc_path = Path(args.rc_file).expanduser().resolve() if args.rc_file else _default_shell_rc_path(shell_name)
        if args.self_command == "install":
            _emit(
                {
                    "installed": True,
                    **_install_shell_init(rc_path, shell_name),
                },
                output,
                bool(getattr(args, "json_output", False)),
            )
            return 0
        if args.self_command == "uninstall":
            _emit(
                _uninstall_shell_init(rc_path, shell_name),
                output,
                bool(getattr(args, "json_output", False)),
            )
            return 0
        if args.self_command == "doctor":
            _emit(
                _shell_init_status(rc_path, shell_name),
                output,
                bool(getattr(args, "json_output", False)),
            )
            return 0

    if args.command == "ray":
        project_dir = _try_resolve_project_root(invocation_cwd)
        if args.ray_command == "status":
            with _progress_reporting(progress_reporter):
                payload = _ray_status_payload(project_dir)
            _emit(payload, output, bool(getattr(args, "json_output", False)))
            return 0
        if args.ray_command == "resources":
            with _progress_reporting(progress_reporter):
                payload = _ray_resources_payload(project_dir)
            _emit(payload, output, bool(getattr(args, "json_output", False)))
            return 0
        if args.ray_command == "start-local":
            payload = _compact_ray_command_payload(
                _invoke_internal(
                    bool(getattr(args, "debug", False)),
                    _start_local_ray,
                    project_dir,
                    host=args.host,
                    port=args.port,
                    client_port=args.client_port,
                    dashboard_port=args.dashboard_port,
                    persist=not bool(args.no_persist),
                ),
                debug_enabled=bool(getattr(args, "debug", False)),
            )
            _emit(payload, output, bool(getattr(args, "json_output", False)))
            return 0
        if args.ray_command == "stop-local":
            payload = _compact_ray_command_payload(
                _invoke_internal(
                    bool(getattr(args, "debug", False)),
                    _stop_local_ray,
                    project_dir,
                    clear_address=not bool(args.keep_address),
                    force=bool(args.force),
                ),
                debug_enabled=bool(getattr(args, "debug", False)),
            )
            _emit(payload, output, bool(getattr(args, "json_output", False)))
            return 0
        if args.ray_command == "warmup":
            if project_dir is None:
                raise FileNotFoundError("ray warmup requires a project directory or a current rayexp project")
            settings = _project_ray_settings(project_dir)
            ray_address = settings.get("address")
            if not ray_address:
                raise ValueError("ray warmup requires a configured Ray address; use 'rayexp ray start-local' or 'rayexp ray connect --address ...' first")
            payload = _invoke_internal(
                bool(getattr(args, "debug", False)),
                _warmup_ray_backend,
                ray_address,
            )
            _emit(payload, output, bool(getattr(args, "json_output", False)))
            return 0
        if project_dir is None:
            raise FileNotFoundError("ray project command requires a project directory or a current rayexp project")
        if args.ray_command == "connect":
            _emit(_connect_project_ray(project_dir, args.address), output, bool(getattr(args, "json_output", False)))
            return 0
        if args.ray_command == "disconnect":
            _emit(_disconnect_project_ray(project_dir), output, bool(getattr(args, "json_output", False)))
            return 0

    if args.command == "service":
        project_dir = _resolve_project_root(invocation_cwd)
        if args.service_command == "start":
            payload = _invoke_internal(
                bool(getattr(args, "debug", False)),
                _start_service,
                project_dir,
                host=args.host,
                port=_service_port(project_dir, args.port),
                app_module=args.app_module,
                reset_manager=bool(args.reset_manager),
                ray_address=args.ray_address,
                warmup=not bool(args.no_warmup),
                warmup_ray_address=args.warmup_ray_address,
                persist_config=not bool(args.no_persist_config),
            )
            _emit(payload, output, bool(getattr(args, "json_output", False)))
            return 0
        if args.service_command == "stop":
            payload = _invoke_internal(
                bool(getattr(args, "debug", False)),
                _stop_service,
                project_dir,
                port=args.port,
                force=bool(args.force),
            )
            _emit(payload, output, bool(getattr(args, "json_output", False)))
            return 0
        if args.service_command == "restart":
            _invoke_internal(
                bool(getattr(args, "debug", False)),
                _stop_service,
                project_dir,
                port=args.port,
                force=bool(args.force),
            )
            payload = _invoke_internal(
                bool(getattr(args, "debug", False)),
                _start_service,
                project_dir,
                host=args.host,
                port=_service_port(project_dir, args.port),
                app_module=args.app_module,
                reset_manager=bool(args.reset_manager),
                ray_address=args.ray_address,
                warmup=not bool(args.no_warmup),
                warmup_ray_address=args.warmup_ray_address,
                persist_config=not bool(args.no_persist_config),
            )
            _emit(payload, output, bool(getattr(args, "json_output", False)))
            return 0
        if args.service_command == "status":
            with _progress_reporting(progress_reporter):
                payload = _service_status_payload(
                    project_dir,
                    port=args.port,
                    host=args.host,
                )
            _emit(payload, output, bool(getattr(args, "json_output", False)))
            return 0
        if args.service_command == "health":
            port = _service_port(project_dir, args.port)
            host = _service_host(project_dir, args.host)
            with _progress_reporting(progress_reporter):
                payload = _service_health_payload(_compose_service_base_url(host, port))
            _emit(payload, output, bool(getattr(args, "json_output", False)))
            return 0
        if args.service_command == "logs":
            payload = _invoke_internal(
                bool(getattr(args, "debug", False)),
                _service_logs,
                project_dir,
                port=args.port,
                tail=args.tail,
            )
            _emit(payload, output, bool(getattr(args, "json_output", False)))
            return 0
        if args.service_command == "logs-follow":
            return _service_logs_follow(project_dir, port=args.port)
        if args.service_command == "reset-manager":
            payload = _invoke_internal(
                bool(getattr(args, "debug", False)),
                _reset_service_manager,
                project_dir,
                ray_address=args.ray_address,
            )
            _emit(payload, output, bool(getattr(args, "json_output", False)))
            return 0

    if args.command == "project":
        project_dir = _resolve_project_root(invocation_cwd)
        if args.project_command == "reload-runtime":
            payload = _invoke_internal(
                bool(getattr(args, "debug", False)),
                _reload_project_runtime,
                project_dir,
            )
            _emit(payload, output, bool(getattr(args, "json_output", False)))
            return 0
        if args.project_command == "export-requirements":
            payload = _invoke_internal(
                bool(getattr(args, "debug", False)),
                _export_requirements,
                project_dir,
                output_path=args.output,
            )
            _emit(payload, output, bool(getattr(args, "json_output", False)))
            return 0

    project_dir = _resolve_project_root(invocation_cwd)
    project = project_service.open_project(project_dir)
    from src.application.services.config_service import ConfigService

    config_service = ConfigService()

    if args.command == "status":
        with _progress_reporting(progress_reporter):
            payload = {"project": project, "ray": _ray_status_payload(project_dir)}
        _dump_json(payload, output)
        return 0

    if args.command == "inspect":
        _emit(_invoke_internal(bool(getattr(args, "debug", False)), project_service.inspect_project, project_dir), output, bool(getattr(args, "json_output", False)))
        return 0

    if args.command == "doctor":
        with _progress_reporting(progress_reporter):
            doctor_payload = project_service.doctor_project(project_dir)
            doctor_payload["ray"] = _ray_status_payload(project_dir)
        _emit(doctor_payload, output, bool(getattr(args, "json_output", False)))
        return 0

    if args.command == "env" and args.env_command == "status":
        with _progress_reporting(progress_reporter):
            payload = _environment_status_payload(project_dir)
        if bool(getattr(args, "check_only", False)):
            payload = _environment_check_payload(payload)
        _emit(payload, output, bool(getattr(args, "json_output", False)))
        return 0

    if args.command == "config" and args.config_command == "list":
        _emit(
            _invoke_internal(bool(getattr(args, "debug", False)), config_service.list_configs, project_dir),
            output,
            bool(getattr(args, "json_output", False)),
        )
        return 0

    if args.command == "config" and args.config_command == "show":
        _emit(
            _invoke_internal(bool(getattr(args, "debug", False)), config_service.show_config, project_dir, args.config_ref),
            output,
            bool(getattr(args, "json_output", False)),
        )
        return 0

    if args.command == "experiment" and args.experiment_command == "list":
        _emit(
            _invoke_internal(bool(getattr(args, "debug", False)), config_service.list_experiments, project_dir),
            output,
            bool(getattr(args, "json_output", False)),
        )
        return 0

    if args.command == "experiment" and args.experiment_command == "describe":
        _emit(
            _invoke_internal(
                bool(getattr(args, "debug", False)),
                config_service.describe_experiment,
                project_dir,
                args.experiment_ref,
            ),
            output,
            bool(getattr(args, "json_output", False)),
        )
        return 0

    if args.command == "experiment" and args.experiment_command == "clone":
        _emit(
            _invoke_internal(
                bool(getattr(args, "debug", False)),
                config_service.clone_experiment,
                project_dir,
                args.experiment_ref,
                args.target_name,
            ),
            output,
            bool(getattr(args, "json_output", False)),
        )
        return 0

    mode = _execution_mode(project_dir)
    gateway_mode = mode
    if mode == "direct" and _daemon_enabled(project_dir) and _daemon_requires_gateway(args):
        with _progress_reporting(progress_reporter):
            daemon_status = _ensure_daemon_ready(project_dir, auto_start=_project_daemon_settings(project_dir)["auto_start"])
        daemon_base_url = daemon_status.get("base_url")
        if not daemon_base_url:
            raise RuntimeError("rayexp daemon did not provide a valid base_url")
        if gateway_factory is None:
            from src.application.gateways.service import ServiceExecutionGateway
            from src.application.services.execution_service import ExecutionService

            gateway = ServiceExecutionGateway(
                execution_service=ExecutionService(),
                base_url=str(daemon_base_url),
                project_dir=project_dir,
            )
        else:
            gateway_mode = "service"
            gateway = gateway_factory(gateway_mode, project_dir)
    else:
        gateway = (gateway_factory or _default_gateway_factory)(gateway_mode, project_dir)

    if args.command == "tensorboard":
        if args.tensorboard_command == "status":
            _emit(tensorboard_status(project_dir=project_dir), output, bool(getattr(args, "json_output", False)))
            return 0
        if args.tensorboard_command == "stop":
            _emit(stop_tensorboard(project_dir=project_dir), output, bool(getattr(args, "json_output", False)))
            return 0
        if args.tensorboard_command == "start":
            logdir_value = str(args.logdir or "").strip() or None
            if logdir_value is None:
                if not args.job_id:
                    raise ValueError("tensorboard start requires either --logdir or --job-id")
                result_payload = None
                try:
                    result_payload = _invoke_internal(
                        bool(getattr(args, "debug", False)),
                        gateway.get_job_result,
                        args.job_id,
                        view="artifacts",
                        include_config=bool(getattr(args, "include_config", False)),
                    )
                except Exception:
                    result_payload = None
                logdir_value = _result_tensorboard_path(result_payload) if result_payload is not None else None
                if not logdir_value:
                    logdir_value = _artifact_tensorboard_logdir_from_job_id(project_dir, args.job_id)
                if not logdir_value:
                    raise ValueError(
                        "job result does not expose a tensorboard path, and no persisted tensorboard directory was found under project artifacts; enable training.tensorboard_log or logging.tensorboard_export.enabled first"
                    )
            logdir = resolve_tensorboard_logdir(logdir_value, project_dir=project_dir)
            payload = start_tensorboard(
                logdir=logdir,
                project_dir=project_dir,
                host=str(args.host).strip() or "127.0.0.1",
                port=int(args.port),
                source_logdir=logdir_value,
                source_job_id=str(args.job_id or "").strip() or None,
            )
            _emit(payload, output, bool(getattr(args, "json_output", False)))
            return 0

    if args.command == "config" and args.config_command == "validate":
        experiment_ref = _normalize_cli_ref(project_dir, args.experiment_ref)
        payload = _invoke_internal(bool(getattr(args, "debug", False)), gateway.validate_experiment, project_dir, experiment_ref)
        _emit(_augment_validation_payload(payload), output, bool(getattr(args, "json_output", False)))
        return 0

    if args.command == "config" and args.config_command == "render":
        experiment_ref = _normalize_cli_ref(project_dir, args.experiment_ref)
        payload = _invoke_internal(bool(getattr(args, "debug", False)), gateway.render_experiment, project_dir, experiment_ref)
        view = str(getattr(args, "view", "full") or "full").strip().lower()
        if view == "summary":
            payload = _render_summary_payload(payload)
        _dump_json(payload, output)
        return 0

    if args.command == "run":
        experiment_ref = _normalize_cli_ref(project_dir, args.experiment_ref)
        payload = _invoke_internal(bool(getattr(args, "debug", False)), gateway.submit_experiment, project_dir, experiment_ref)
        _emit(
            payload if bool(getattr(args, "json_output", False)) else _compact_submission_payload(payload),
            output,
            bool(getattr(args, "json_output", False)),
        )
        return 0

    if args.command == "plan" and args.plan_command == "validate":
        plan_ref = _normalize_cli_ref(project_dir, args.plan_ref)
        plan_inputs = _parse_plan_inputs(getattr(args, "plan_inputs", None))
        if plan_inputs:
            payload = _invoke_internal(
                bool(getattr(args, "debug", False)),
                gateway.validate_plan,
                project_dir,
                plan_ref,
                inputs=plan_inputs,
            )
        else:
            payload = _invoke_internal(bool(getattr(args, "debug", False)), gateway.validate_plan, project_dir, plan_ref)
        _emit(payload, output, bool(getattr(args, "json_output", False)))
        return 0

    if args.command == "plan" and args.plan_command == "render":
        plan_ref = _normalize_cli_ref(project_dir, args.plan_ref)
        plan_inputs = _parse_plan_inputs(getattr(args, "plan_inputs", None))
        if plan_inputs:
            payload = _invoke_internal(
                bool(getattr(args, "debug", False)),
                gateway.render_plan,
                project_dir,
                plan_ref,
                inputs=plan_inputs,
            )
        else:
            payload = _invoke_internal(bool(getattr(args, "debug", False)), gateway.render_plan, project_dir, plan_ref)
        _dump_json(payload, output)
        return 0

    if args.command == "plan" and args.plan_command == "run":
        plan_ref = _normalize_cli_ref(project_dir, args.plan_ref)
        plan_inputs = _parse_plan_inputs(getattr(args, "plan_inputs", None))
        if plan_inputs:
            payload = _invoke_internal(
                bool(getattr(args, "debug", False)),
                gateway.submit_plan,
                project_dir,
                plan_ref,
                inputs=plan_inputs,
            )
        else:
            payload = _invoke_internal(bool(getattr(args, "debug", False)), gateway.submit_plan, project_dir, plan_ref)
        _emit(
            payload if bool(getattr(args, "json_output", False)) else _compact_plan_submission_payload(payload),
            output,
            bool(getattr(args, "json_output", False)),
        )
        return 0

    if args.command == "plan" and args.plan_command == "list":
        filters = {}
        if args.status:
            filters["status"] = args.status
        _emit(
            _invoke_internal(bool(getattr(args, "debug", False)), gateway.list_plan_runs, filters or None),
            output,
            bool(getattr(args, "json_output", False)),
        )
        return 0

    if args.command == "plan" and args.plan_command == "status":
        _emit(
            _invoke_internal(bool(getattr(args, "debug", False)), gateway.query_plan, args.plan_run_id),
            output,
            bool(getattr(args, "json_output", False)),
        )
        return 0

    if args.command == "plan" and args.plan_command == "result":
        payload = _invoke_internal(bool(getattr(args, "debug", False)), gateway.get_plan_result, args.plan_run_id)
        _emit(
            _select_plan_result_view(payload, view=args.view),
            output,
            bool(getattr(args, "json_output", False)),
        )
        return 0

    if args.command == "plan" and args.plan_command == "logs":
        _emit(
            _invoke_internal(bool(getattr(args, "debug", False)), gateway.get_plan_logs, args.plan_run_id, tail=args.tail),
            output,
            bool(getattr(args, "json_output", False)),
        )
        return 0

    if args.command == "data" and args.data_command == "query":
        query_ref = Path(args.query_ref)
        if not query_ref.is_absolute():
            query_ref = (project_dir / query_ref).resolve()
        payload = _load_query_payload(query_ref)
        execution_mode = _execution_mode(project_dir)
        if execution_mode == "service":
            base_url = _configured_service_base_url(project_dir)
            if not base_url:
                raise ValueError("service execution mode requires system.execution.service.base_url")
            result = _invoke_internal(bool(getattr(args, "debug", False)), _query_evaluation_data_service, base_url, payload)
        else:
            result = _invoke_internal(bool(getattr(args, "debug", False)), _query_evaluation_data_local, payload)
        _emit(result, output, bool(getattr(args, "json_output", False)))
        return 0

    if args.command == "data" and args.data_command == "export-csv":
        query_ref = Path(args.query_ref)
        if not query_ref.is_absolute():
            query_ref = (project_dir / query_ref).resolve()
        payload = _load_query_payload(query_ref)
        if args.output:
            payload["output"] = payload.get("output", {}) if isinstance(payload.get("output"), dict) else {}
            payload["output"]["path"] = str(args.output)
        execution_mode = _execution_mode(project_dir)
        if execution_mode == "service":
            base_url = _configured_service_base_url(project_dir)
            if not base_url:
                raise ValueError("service execution mode requires system.execution.service.base_url")
            result = _invoke_internal(bool(getattr(args, "debug", False)), _export_data_csv_service, base_url, payload)
        else:
            result = _invoke_internal(bool(getattr(args, "debug", False)), _export_data_csv_local, payload)
        _emit(result, output, bool(getattr(args, "json_output", False)))
        return 0

    if args.command == "jobs" and args.jobs_command == "status":
        _emit(
            _invoke_internal(bool(getattr(args, "debug", False)), gateway.query_job, args.job_id),
            output,
            bool(getattr(args, "json_output", False)),
        )
        return 0

    if args.command == "jobs" and args.jobs_command == "list":
        filters = {}
        if args.status:
            filters["status"] = args.status
        _emit(
            _invoke_internal(bool(getattr(args, "debug", False)), gateway.list_jobs, filters or None),
            output,
            bool(getattr(args, "json_output", False)),
        )
        return 0

    if args.command == "jobs" and args.jobs_command == "logs":
        _emit(
            _invoke_internal(bool(getattr(args, "debug", False)), gateway.get_job_logs, args.job_id, tail=args.tail),
            output,
            bool(getattr(args, "json_output", False)),
        )
        return 0

    if args.command == "jobs" and args.jobs_command == "result":
        _emit(
            _invoke_internal(
                bool(getattr(args, "debug", False)),
                gateway.get_job_result,
                args.job_id,
                view=args.view,
                include_config=bool(getattr(args, "include_config", False)),
            ),
            output,
            bool(getattr(args, "json_output", False)),
        )
        return 0

    if args.command == "jobs" and args.jobs_command == "step-trace":
        from src.application.services.step_trace_service import (
            read_step_trace_records,
            resolve_project_path,
            result_step_trace_path,
        )

        if args.start_step is not None and args.end_step is not None and int(args.start_step) > int(args.end_step):
            raise ValueError("--start-step cannot be greater than --end-step")
        try:
            payload = _invoke_internal(
                bool(getattr(args, "debug", False)),
                gateway.get_job_step_trace,
                args.job_id,
                episode=args.episode,
                start_step=args.start_step,
                end_step=args.end_step,
                limit=args.limit,
            )
        except (AttributeError, NotImplementedError):
            result_payload = _invoke_internal(
                bool(getattr(args, "debug", False)),
                gateway.get_job_result,
                args.job_id,
                view="artifacts",
                include_config=False,
            )
            step_trace_path = result_step_trace_path(result_payload)
            if not step_trace_path:
                raise FileNotFoundError(
                    f"job {args.job_id} does not expose a step trace path. Enable evaluation.step_trace.enabled first."
                )
            resolved_path = resolve_project_path(project_dir, step_trace_path)
            if not resolved_path.is_file():
                raise FileNotFoundError(f"step trace file not found: {resolved_path}")
            payload = read_step_trace_records(
                resolved_path,
                episode=args.episode,
                start_step=args.start_step,
                end_step=args.end_step,
                limit=args.limit,
            )
            payload["job_id"] = args.job_id
        except Exception:
            result_payload = _load_local_artifact_index_payload(project_dir, args.job_id)
            if result_payload is None:
                raise
            step_trace_path = result_step_trace_path(result_payload)
            if not step_trace_path:
                raise FileNotFoundError(
                    f"job {args.job_id} does not expose a step trace path. Enable evaluation.step_trace.enabled first."
                )
            resolved_path = resolve_project_path(project_dir, step_trace_path)
            if not resolved_path.is_file():
                raise FileNotFoundError(f"step trace file not found: {resolved_path}")
            payload = read_step_trace_records(
                resolved_path,
                episode=args.episode,
                start_step=args.start_step,
                end_step=args.end_step,
                limit=args.limit,
            )
            payload["job_id"] = args.job_id
        _emit(payload, output, bool(getattr(args, "json_output", False)))
        return 0

    if args.command == "jobs" and args.jobs_command == "cancel":
        _emit(
            _invoke_internal(bool(getattr(args, "debug", False)), gateway.cancel_job, args.job_id),
            output,
            bool(getattr(args, "json_output", False)),
        )
        return 0

    if args.command == "artifacts" and args.artifacts_command == "list":
        _emit(
            _invoke_internal(bool(getattr(args, "debug", False)), gateway.fetch_artifacts, args.job_id),
            output,
            bool(getattr(args, "json_output", False)),
        )
        return 0

    if args.command == "artifacts" and args.artifacts_command == "pull":
        _emit(
            _invoke_internal(bool(getattr(args, "debug", False)), gateway.fetch_artifacts, args.job_id),
            output,
            bool(getattr(args, "json_output", False)),
        )
        return 0

    raise ValueError(f"unsupported command: {args.command}")


def console_main() -> int:
    debug_enabled = "--debug" in sys.argv[1:]
    try:
        return main()
    except Exception as exc:
        if debug_enabled:
            traceback.print_exc()
        else:
            sys.stderr.write(f"rayexp error: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(console_main())
