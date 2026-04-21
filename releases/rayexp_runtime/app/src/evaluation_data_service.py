from __future__ import annotations

import copy
import csv
import gzip
import hashlib
import json
import tempfile
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from src.object_storage import (
    ObjectStorageClient,
    build_object_storage_uri,
    is_object_storage_uri,
    materialize_object_storage_artifact,
    parse_object_storage_uri,
)
from src.application.services.step_trace_service import read_step_trace_records


_LOCAL_SKIP_MARKERS = (
    "/runtime_resources/",
    "/working_dir_files/",
    "/.cache/remote_workspaces/",
    "/.rayexp/runtime/",
)
_SUMMARY_SORT_KEYS = {
    "created_at",
    "job_id",
    "task",
    "win_rate",
    "success_rate",
    "mean_reward",
    "mean_episode_length",
    "num_episodes",
}
_QUERY_DATASETS = {"evaluation_records", "evaluation_steps"}
_QUERY_OPERATORS = {
    "=",
    "==",
    "!=",
    ">",
    ">=",
    "<",
    "<=",
    "in",
    "not_in",
    "contains",
    "startswith",
    "endswith",
    "is_null",
    "is_not_null",
}
_AGGREGATIONS = {"count", "sum", "avg", "min", "max"}


def _parent_dir(path_value: Any, levels: int = 1) -> Optional[str]:
    text = str(path_value or "").strip()
    if not text:
        return None
    parsed = urllib.parse.urlparse(text)
    if parsed.scheme == "s3":
        bucket, key = parse_object_storage_uri(text)
        key_path = Path(key)
        for _ in range(max(0, int(levels))):
            key_path = key_path.parent
        parent_key = str(key_path).strip(".")
        return build_object_storage_uri(bucket, parent_key) if parent_key else build_object_storage_uri(bucket, "")
    if parsed.scheme in {"http", "https"}:
        if parsed.path.endswith("/"):
            base = text.rstrip("/")
        else:
            base = text.rsplit("/", 1)[0] if "/" in text else text
        current = base
        for _ in range(max(0, int(levels)) - 1):
            current = current.rsplit("/", 1)[0] if "/" in current else current
        return current
    candidate = Path(text).expanduser()
    for _ in range(max(0, int(levels))):
        candidate = candidate.parent
    return candidate.resolve().as_posix()


def _record_directories(
    *,
    source_path: Any,
    extracted_paths: Dict[str, Any],
    storage_info: Dict[str, Any],
) -> Dict[str, Any]:
    evaluation_results_path = extracted_paths.get("evaluation_results_path")
    artifact_index_path = extracted_paths.get("artifact_index_path") or source_path
    task_root = storage_info.get("taskRoot") if isinstance(storage_info, dict) else None
    evaluation_dir = _parent_dir(evaluation_results_path, levels=1) if evaluation_results_path else None
    if not task_root and artifact_index_path:
        task_root = _parent_dir(artifact_index_path, levels=1)
    if not evaluation_dir and task_root:
        parsed = urllib.parse.urlparse(str(task_root))
        if parsed.scheme == "s3":
            evaluation_dir = str(task_root).rstrip("/") + "/evaluation"
        elif parsed.scheme in {"http", "https"}:
            evaluation_dir = str(task_root).rstrip("/") + "/evaluation"
        else:
            evaluation_dir = (Path(str(task_root)).expanduser().resolve() / "evaluation").as_posix()
    return {
        "task_root_path": str(task_root) if task_root else None,
        "evaluation_dir_path": str(evaluation_dir) if evaluation_dir else None,
    }


def _group_records_by_job(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[str, Dict[str, Any]] = {}
    for record in records:
        job_id = str(record.get("job_id") or "").strip() or "__unknown__"
        group = groups.get(job_id)
        if group is None:
            group = {
                "job_id": None if job_id == "__unknown__" else job_id,
                "count": 0,
                "tasks": [],
                "created_at_latest": None,
                "paths": {
                    "task_root_paths": [],
                    "evaluation_dir_paths": [],
                    "evaluation_results_paths": [],
                    "service_log_paths": [],
                    "coordinator_log_paths": [],
                },
                "items": [],
            }
            groups[job_id] = group
        group["count"] += 1
        group["items"].append(record)
        task = str(record.get("task") or "").strip()
        if task and task not in group["tasks"]:
            group["tasks"].append(task)
        created_at = str(record.get("created_at") or "").strip()
        if created_at and (not group["created_at_latest"] or created_at > str(group["created_at_latest"])):
            group["created_at_latest"] = created_at
        paths = record.get("paths") if isinstance(record.get("paths"), dict) else {}
        for source_key, group_key in (
            ("task_root_path", "task_root_paths"),
            ("evaluation_dir_path", "evaluation_dir_paths"),
            ("evaluation_results_path", "evaluation_results_paths"),
            ("service_log_path", "service_log_paths"),
            ("coordinator_log_path", "coordinator_log_paths"),
        ):
            value = str(paths.get(source_key) or "").strip()
            if value and value not in group["paths"][group_key]:
                group["paths"][group_key].append(value)

    ordered = list(groups.values())
    ordered.sort(key=lambda item: str(item.get("created_at_latest") or ""), reverse=True)
    return ordered


def _materialize_source(path_or_url: Any, *, storage: Optional[Dict[str, Any]] = None, cache_name: str = "artifact.json") -> Path:
    text = str(path_or_url or "").strip()
    if not text:
        raise ValueError("path is required")

    if is_object_storage_uri(text):
        return Path(
            materialize_object_storage_artifact(
                text,
                storage_cfg=storage or {},
                cache_dir=Path(tempfile.gettempdir()) / "rayrl_evaluation_data",
                filename=cache_name,
            )
        )

    parsed = urllib.parse.urlparse(text)
    if parsed.scheme in {"http", "https"}:
        cache_dir = Path(tempfile.gettempdir()) / "rayrl_evaluation_data"
        cache_dir.mkdir(parents=True, exist_ok=True)
        target = cache_dir / cache_name
        urllib.request.urlretrieve(text, target.as_posix())
        return target
    if parsed.scheme == "file":
        return Path(urllib.request.url2pathname(parsed.path)).expanduser().resolve()
    return Path(text).expanduser().resolve()


def _read_json_source(path_or_url: Any, *, storage: Optional[Dict[str, Any]] = None, cache_name: str = "artifact.json") -> Dict[str, Any]:
    path = _materialize_source(path_or_url, storage=storage, cache_name=cache_name)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"JSON document must be an object: {path_or_url}")
    return data


def _is_local_source(path_or_url: Any) -> bool:
    text = str(path_or_url or "").strip()
    if not text:
        return False
    parsed = urllib.parse.urlparse(text)
    return not parsed.scheme or parsed.scheme == "file"


def _should_skip_local_path(path: Path) -> bool:
    normalized = path.as_posix()
    return any(marker in normalized for marker in _LOCAL_SKIP_MARKERS)


def _resolve_local_relative_reference(base_source: Any, value: Any) -> Any:
    text = str(value or "").strip()
    if not text:
        return value
    parsed = urllib.parse.urlparse(text)
    if parsed.scheme or text.startswith("/"):
        return value
    if not _is_local_source(base_source):
        return value

    base_path = _materialize_source(base_source, cache_name="base.json")
    candidates: List[Path] = []
    anchor = base_path.parent
    for parent in [anchor, *anchor.parents]:
        candidate = (parent / text).resolve()
        candidates.append(candidate)
        if candidate.exists():
            return candidate.as_posix()
    if candidates:
        return candidates[0].as_posix()
    return value


def _extract_artifact_paths(artifact_index: Dict[str, Any], *, source_path: Any) -> Dict[str, Any]:
    artifacts = artifact_index.get("artifacts") if isinstance(artifact_index.get("artifacts"), dict) else {}
    return {
        "artifact_index_path": str(source_path),
        "evaluation_results_path": _resolve_local_relative_reference(source_path, artifacts.get("evaluationResultsPath")),
        "step_trace_path": _resolve_local_relative_reference(source_path, artifacts.get("stepTracePath")),
        "model_path": _resolve_local_relative_reference(source_path, artifacts.get("modelPath")),
        "checkpoint_path": _resolve_local_relative_reference(source_path, artifacts.get("checkpointPath")),
        "tensorboard_path": _resolve_local_relative_reference(source_path, artifacts.get("tensorboardPath")),
        "training_history_path": _resolve_local_relative_reference(source_path, artifacts.get("trainingHistoryPath")),
        "service_log_path": _resolve_local_relative_reference(source_path, artifacts.get("serviceLogPath")),
        "coordinator_log_path": _resolve_local_relative_reference(source_path, artifacts.get("coordinatorLogPath")),
    }


def _safe_float(value: Any) -> Optional[float]:
    if value in {None, ""}:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> Optional[int]:
    if value in {None, ""}:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _record_id(source_path: Any, job_id: Any, task: Any) -> str:
    raw = f"{job_id or ''}|{task or ''}|{source_path or ''}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _build_record_from_sources(
    *,
    artifact_index_source: Optional[Any],
    evaluation_results_source: Optional[Any],
    storage: Optional[Dict[str, Any]] = None,
    include_artifact_index: bool = False,
    include_evaluation_results: bool = False,
) -> Optional[Dict[str, Any]]:
    artifact_index = None
    if artifact_index_source:
        artifact_index = _read_json_source(
            artifact_index_source,
            storage=storage,
            cache_name=f"artifact-index-{hashlib.sha1(str(artifact_index_source).encode()).hexdigest()[:12]}.json",
        )
    evaluation_results_path = evaluation_results_source
    extracted_paths: Dict[str, Any] = {}
    if artifact_index is not None:
        extracted_paths = _extract_artifact_paths(artifact_index, source_path=artifact_index_source)
        evaluation_results_path = evaluation_results_path or extracted_paths.get("evaluation_results_path")

    if not evaluation_results_path:
        return None

    evaluation_results = _read_json_source(
        evaluation_results_path,
        storage=storage,
        cache_name=f"evaluation-results-{hashlib.sha1(str(evaluation_results_path).encode()).hexdigest()[:12]}.json",
    )
    task = None
    job_id = None
    created_at = None
    storage_info = {}
    if artifact_index is not None:
        task = artifact_index.get("task")
        job_id = artifact_index.get("jobId")
        created_at = artifact_index.get("createdAt")
        storage_info = copy.deepcopy(artifact_index.get("storage") or {})

    metrics = {
        "success": bool(evaluation_results.get("success", False)),
        "num_episodes": _safe_int(evaluation_results.get("num_episodes")),
        "mean_reward": _safe_float(evaluation_results.get("mean_reward")),
        "mean_episode_length": _safe_float(
            evaluation_results.get("mean_episode_length", evaluation_results.get("mean_length"))
        ),
        "success_rate": _safe_float(evaluation_results.get("success_rate")),
        "win_rate": _safe_float(evaluation_results.get("win_rate")),
    }
    step_trace = evaluation_results.get("step_trace") if isinstance(evaluation_results.get("step_trace"), dict) else {}
    if not extracted_paths.get("step_trace_path"):
        extracted_paths["step_trace_path"] = _resolve_local_relative_reference(
            evaluation_results_path, step_trace.get("path")
        )

    record = {
        "id": _record_id(artifact_index_source or evaluation_results_path, job_id, task),
        "job_id": str(job_id or ""),
        "task": str(task or ""),
        "created_at": created_at,
        "source_type": "artifact_index" if artifact_index is not None else "evaluation_results",
        "source_path": str(artifact_index_source or evaluation_results_path),
        "paths": {
            **extracted_paths,
            "evaluation_results_path": str(evaluation_results_path),
            **_record_directories(
                source_path=artifact_index_source or evaluation_results_path,
                extracted_paths={**extracted_paths, "evaluation_results_path": str(evaluation_results_path)},
                storage_info=storage_info,
            ),
        },
        "storage": storage_info,
        "metrics": {key: value for key, value in metrics.items() if value is not None},
        "step_trace": {
            "enabled": bool(step_trace.get("enabled")) if step_trace else bool(extracted_paths.get("step_trace_path")),
            "path": extracted_paths.get("step_trace_path"),
            "records": _safe_int(step_trace.get("records")),
        },
    }
    if include_artifact_index and artifact_index is not None:
        record["artifact_index"] = artifact_index
    if include_evaluation_results:
        record["evaluation_results"] = evaluation_results
    return record


def _list_s3_sources(root: str, *, storage: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    bucket, prefix = parse_object_storage_uri(root)
    client = ObjectStorageClient.from_storage_config(storage or {})
    objects = client.list_objects(bucket, prefix=prefix)
    artifact_keys = [item["key"] for item in objects if str(item.get("key", "")).endswith("artifact_index.json")]
    artifact_key_set = set(artifact_keys)
    eval_keys = [item["key"] for item in objects if str(item.get("key", "")).endswith("evaluation_results.json")]
    sources = [{"artifact_index_source": build_object_storage_uri(bucket, key), "evaluation_results_source": None} for key in artifact_keys]
    for key in eval_keys:
        sibling_index = key[: -len("evaluation/evaluation_results.json")] + "artifact_index.json" if key.endswith(
            "evaluation/evaluation_results.json"
        ) else None
        if sibling_index and sibling_index in artifact_key_set:
            continue
        sources.append({"artifact_index_source": None, "evaluation_results_source": build_object_storage_uri(bucket, key)})
    return sources


def _list_local_sources(root: Any, *, recursive: bool = True) -> List[Dict[str, Any]]:
    path = _materialize_source(root, cache_name="local-root")
    if path.is_file():
        if path.name == "artifact_index.json":
            return [{"artifact_index_source": path.as_posix(), "evaluation_results_source": None}]
        if path.name == "evaluation_results.json":
            return [{"artifact_index_source": None, "evaluation_results_source": path.as_posix()}]
        raise ValueError(f"unsupported local file source: {path}")

    if not path.is_dir():
        raise FileNotFoundError(f"path not found: {path}")

    artifact_paths = []
    eval_paths = []
    iterator: Iterable[Path]
    if recursive:
        iterator = path.rglob("*.json")
    else:
        iterator = path.glob("*.json")
    for candidate in iterator:
        if _should_skip_local_path(candidate):
            continue
        if candidate.name == "artifact_index.json":
            artifact_paths.append(candidate.resolve())
        elif candidate.name == "evaluation_results.json":
            eval_paths.append(candidate.resolve())

    artifact_set = {candidate.parent.parent / "artifact_index.json" for candidate in eval_paths}
    sources = [{"artifact_index_source": candidate.as_posix(), "evaluation_results_source": None} for candidate in artifact_paths]
    for candidate in eval_paths:
        sibling_index = candidate.parent.parent / "artifact_index.json"
        if sibling_index in artifact_set and sibling_index.exists():
            continue
        sources.append({"artifact_index_source": None, "evaluation_results_source": candidate.as_posix()})
    return sources


def _iter_sources(roots: List[Any], *, storage: Optional[Dict[str, Any]] = None, recursive: bool = True) -> List[Dict[str, Any]]:
    collected: List[Dict[str, Any]] = []
    for root in roots:
        text = str(root or "").strip()
        if not text:
            continue
        if is_object_storage_uri(text):
            collected.extend(_list_s3_sources(text, storage=storage))
            continue
        parsed = urllib.parse.urlparse(text)
        if parsed.scheme in {"http", "https"} and text.endswith(".json"):
            if text.endswith("artifact_index.json"):
                collected.append({"artifact_index_source": text, "evaluation_results_source": None})
            elif text.endswith("evaluation_results.json"):
                collected.append({"artifact_index_source": None, "evaluation_results_source": text})
            else:
                raise ValueError(f"unsupported HTTP source: {text}")
            continue
        collected.extend(_list_local_sources(text, recursive=recursive))
    return collected


def _matches_filters(record: Dict[str, Any], filters: Dict[str, Any]) -> bool:
    if not filters:
        return True

    job_ids = filters.get("job_ids")
    if job_ids:
        allowed = {str(item) for item in job_ids}
        if str(record.get("job_id", "")) not in allowed:
            return False

    tasks = filters.get("tasks")
    if tasks:
        allowed = {str(item).strip().lower() for item in tasks}
        if str(record.get("task", "")).strip().lower() not in allowed:
            return False

    backends = filters.get("storage_backends")
    if backends:
        allowed = {str(item).strip().lower() for item in backends}
        backend = str((record.get("storage") or {}).get("backend", "")).strip().lower()
        if backend not in allowed:
            return False

    has_step_trace = filters.get("has_step_trace")
    if has_step_trace is not None:
        record_has_step_trace = bool((record.get("step_trace") or {}).get("path"))
        if bool(has_step_trace) != record_has_step_trace:
            return False

    paths = record.get("paths") if isinstance(record.get("paths"), dict) else {}
    for filter_key, path_key in (
        ("has_service_log", "service_log_path"),
        ("has_coordinator_log", "coordinator_log_path"),
        ("has_evaluation_dir", "evaluation_dir_path"),
    ):
        expected = filters.get(filter_key)
        if expected is not None and bool(expected) != bool(paths.get(path_key)):
            return False

    text = str(filters.get("text") or "").strip().lower()
    if text:
        haystacks = [
            str(record.get("job_id", "")),
            str(record.get("task", "")),
            str(record.get("source_path", "")),
            str(paths.get("evaluation_results_path", "")),
            str(paths.get("artifact_index_path", "")),
            str(paths.get("evaluation_dir_path", "")),
            str(paths.get("task_root_path", "")),
            str(paths.get("service_log_path", "")),
            str(paths.get("coordinator_log_path", "")),
        ]
        if not any(text in value.lower() for value in haystacks):
            return False

    range_fields = {
        "win_rate": (filters.get("min_win_rate"), filters.get("max_win_rate")),
        "success_rate": (filters.get("min_success_rate"), filters.get("max_success_rate")),
        "mean_reward": (filters.get("min_mean_reward"), filters.get("max_mean_reward")),
        "mean_episode_length": (filters.get("min_mean_episode_length"), filters.get("max_mean_episode_length")),
        "num_episodes": (filters.get("min_num_episodes"), filters.get("max_num_episodes")),
    }
    metrics = record.get("metrics") if isinstance(record.get("metrics"), dict) else {}
    for field, (min_value, max_value) in range_fields.items():
        value = metrics.get(field)
        if value is None:
            if min_value is not None or max_value is not None:
                return False
            continue
        if min_value is not None and float(value) < float(min_value):
            return False
        if max_value is not None and float(value) > float(max_value):
            return False

    created_after = filters.get("created_after")
    created_before = filters.get("created_before")
    created_at = record.get("created_at")
    if created_at and (created_after or created_before):
        try:
            created_dt = datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
            if created_after and created_dt < datetime.fromisoformat(str(created_after).replace("Z", "+00:00")):
                return False
            if created_before and created_dt > datetime.fromisoformat(str(created_before).replace("Z", "+00:00")):
                return False
        except Exception:
            return False

    return True


def _sort_value(record: Dict[str, Any], sort_by: str) -> Any:
    if sort_by == "created_at":
        return str(record.get("created_at") or "")
    if sort_by in {"job_id", "task"}:
        return str(record.get(sort_by) or "")
    metrics = record.get("metrics") if isinstance(record.get("metrics"), dict) else {}
    return metrics.get(sort_by)


def _discover_evaluation_records(
    *,
    roots: List[Any],
    filters: Optional[Dict[str, Any]] = None,
    storage: Optional[Dict[str, Any]] = None,
    recursive: bool = True,
    sort_by: str = "created_at",
    sort_order: str = "desc",
    include_artifact_index: bool = False,
    include_evaluation_results: bool = False,
) -> Dict[str, Any]:
    if not roots:
        raise ValueError("roots is required")
    sort_by_normalized = str(sort_by or "created_at").strip().lower()
    if sort_by_normalized not in _SUMMARY_SORT_KEYS:
        raise ValueError(f"unsupported sort_by: {sort_by}")
    reverse = str(sort_order or "desc").strip().lower() != "asc"

    source_refs = _iter_sources(roots, storage=storage, recursive=recursive)
    records_by_key: Dict[str, Dict[str, Any]] = {}
    for source in source_refs:
        try:
            record = _build_record_from_sources(
                artifact_index_source=source.get("artifact_index_source"),
                evaluation_results_source=source.get("evaluation_results_source"),
                storage=storage,
                include_artifact_index=include_artifact_index,
                include_evaluation_results=include_evaluation_results,
            )
        except FileNotFoundError:
            continue
        if record is None:
            continue
        key = f"{record.get('job_id')}|{record.get('task')}" if record.get("job_id") else str(record.get("source_path"))
        previous = records_by_key.get(key)
        if previous is None or (record.get("source_type") == "artifact_index" and previous.get("source_type") != "artifact_index"):
            records_by_key[key] = record

    filtered = [record for record in records_by_key.values() if _matches_filters(record, filters or {})]
    sortable = [record for record in filtered if _sort_value(record, sort_by_normalized) is not None]
    missing = [record for record in filtered if _sort_value(record, sort_by_normalized) is None]
    sortable.sort(key=lambda item: _sort_value(item, sort_by_normalized), reverse=reverse)
    records = sortable + missing
    return {
        "roots": [str(root) for root in roots],
        "discovered_sources": len(source_refs),
        "sort_by": sort_by_normalized,
        "sort_order": "desc" if reverse else "asc",
        "records": records,
    }


def _normalize_select_item(item: Any, index: int) -> Dict[str, Any]:
    if isinstance(item, str):
        expr = str(item).strip()
        if not expr or expr == "*":
            raise ValueError("select '*' is not supported; enumerate fields explicitly")
        return {"expr": expr, "alias": expr, "agg": None}
    if not isinstance(item, dict):
        raise ValueError(f"select[{index}] must be a string or object")
    expr = str(item.get("expr") or "").strip()
    agg = str(item.get("agg") or "").strip().lower() or None
    if agg is not None and agg not in _AGGREGATIONS:
        raise ValueError(f"select[{index}].agg unsupported: {agg}")
    if agg is None and not expr:
        raise ValueError(f"select[{index}].expr is required")
    if agg == "count" and not expr:
        expr = "*"
    if agg is not None and expr == "":
        raise ValueError(f"select[{index}].expr is required for aggregation")
    alias = str(item.get("alias") or "").strip()
    if not alias:
        alias = expr if agg is None else ("count" if agg == "count" and expr == "*" else f"{agg}_{expr.replace('.', '_')}")
    return {"expr": expr, "alias": alias, "agg": agg}


def _normalize_order_item(item: Any, index: int) -> Dict[str, Any]:
    if isinstance(item, str):
        expr = str(item).strip()
        if not expr:
            raise ValueError(f"order_by[{index}] cannot be empty")
        return {"expr": expr, "direction": "asc"}
    if not isinstance(item, dict):
        raise ValueError(f"order_by[{index}] must be a string or object")
    expr = str(item.get("expr") or "").strip()
    if not expr:
        raise ValueError(f"order_by[{index}].expr is required")
    direction = str(item.get("direction") or "asc").strip().lower()
    if direction not in {"asc", "desc"}:
        raise ValueError(f"order_by[{index}].direction must be 'asc' or 'desc'")
    return {"expr": expr, "direction": direction}


def _normalize_condition(item: Any, index: int, *, clause: str) -> Dict[str, Any]:
    if not isinstance(item, dict):
        raise ValueError(f"{clause}[{index}] must be an object")
    expr = str(item.get("expr") or "").strip()
    if not expr:
        raise ValueError(f"{clause}[{index}].expr is required")
    op = str(item.get("op") or "=").strip().lower()
    if op not in _QUERY_OPERATORS:
        raise ValueError(f"{clause}[{index}].op unsupported: {op}")
    return {"expr": expr, "op": op, "value": copy.deepcopy(item.get("value"))}


def _normalize_group_by(values: Any) -> List[str]:
    if values is None:
        return []
    if not isinstance(values, list):
        raise ValueError("group_by must be a list when provided")
    normalized: List[str] = []
    for index, item in enumerate(values):
        expr = str(item or "").strip()
        if not expr:
            raise ValueError(f"group_by[{index}] cannot be empty")
        normalized.append(expr)
    return normalized


def _normalize_query_spec(query: Any) -> Dict[str, Any]:
    if not isinstance(query, dict):
        raise ValueError("query must be an object")
    dataset = str(query.get("from") or "").strip().lower()
    if dataset not in _QUERY_DATASETS:
        raise ValueError(f"query.from unsupported: {dataset}")
    select_raw = query.get("select")
    if not isinstance(select_raw, list) or not select_raw:
        raise ValueError("query.select must be a non-empty list")
    select = [_normalize_select_item(item, index) for index, item in enumerate(select_raw)]
    where = [_normalize_condition(item, index, clause="query.where") for index, item in enumerate(query.get("where", []) or [])]
    having = [_normalize_condition(item, index, clause="query.having") for index, item in enumerate(query.get("having", []) or [])]
    group_by = _normalize_group_by(query.get("group_by", query.get("groupBy")))
    order_by = [_normalize_order_item(item, index) for index, item in enumerate(query.get("order_by", query.get("orderBy", [])) or [])]
    offset = int(query.get("offset", 0) or 0)
    limit = query.get("limit")
    limit_value = None if limit in {None, ""} else int(limit)
    if offset < 0:
        raise ValueError("query.offset must be >= 0")
    if limit_value is not None and limit_value < 0:
        raise ValueError("query.limit must be >= 0")
    return {
        "from": dataset,
        "select": select,
        "where": where,
        "having": having,
        "group_by": group_by,
        "order_by": order_by,
        "offset": offset,
        "limit": limit_value,
    }


def _resolve_expr_value(row: Dict[str, Any], expr: str) -> Any:
    if expr in row:
        return row.get(expr)
    current: Any = row
    for segment in str(expr).split("."):
        if isinstance(current, dict) and segment in current:
            current = current[segment]
        else:
            return None
    return current


def _compare_condition(actual: Any, op: str, expected: Any) -> bool:
    if op in {"=", "=="}:
        return actual == expected
    if op == "!=":
        return actual != expected
    if op == "is_null":
        return actual is None
    if op == "is_not_null":
        return actual is not None
    if actual is None:
        return False
    if op in {">", ">=", "<", "<="}:
        try:
            left = float(actual)
            right = float(expected)
        except (TypeError, ValueError):
            return False
        if op == ">":
            return left > right
        if op == ">=":
            return left >= right
        if op == "<":
            return left < right
        return left <= right
    if op == "in":
        return actual in expected if isinstance(expected, (list, tuple, set)) else False
    if op == "not_in":
        return actual not in expected if isinstance(expected, (list, tuple, set)) else False
    if op == "contains":
        if isinstance(actual, (list, tuple, set)):
            return expected in actual
        return str(expected) in str(actual)
    if op == "startswith":
        return str(actual).startswith(str(expected))
    if op == "endswith":
        return str(actual).endswith(str(expected))
    return False


def _matches_conditions(row: Dict[str, Any], conditions: Sequence[Dict[str, Any]]) -> bool:
    for condition in conditions:
        actual = _resolve_expr_value(row, condition["expr"])
        if not _compare_condition(actual, condition["op"], condition.get("value")):
            return False
    return True


def _project_row(row: Dict[str, Any], select: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {item["alias"]: copy.deepcopy(_resolve_expr_value(row, item["expr"])) for item in select}


def _aggregate_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    select: Sequence[Dict[str, Any]],
    group_by: Sequence[str],
) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    if group_by:
        for row in rows:
            key = tuple(_resolve_expr_value(row, expr) for expr in group_by)
            grouped.setdefault(key, []).append(row)
    else:
        grouped[tuple()] = list(rows)

    result_rows: List[Dict[str, Any]] = []
    for key, members in grouped.items():
        aggregated: Dict[str, Any] = {}
        for index, expr in enumerate(group_by):
            aggregated[expr] = key[index]
        for item in select:
            agg = item["agg"]
            expr = item["expr"]
            alias = item["alias"]
            if agg is None:
                if expr not in group_by:
                    raise ValueError(f"non-aggregated select expr '{expr}' must appear in group_by")
                aggregated[alias] = copy.deepcopy(_resolve_expr_value(members[0], expr))
                continue
            values = [_resolve_expr_value(member, expr) for member in members] if expr != "*" else []
            if agg == "count":
                aggregated[alias] = len(members) if expr == "*" else sum(1 for value in values if value is not None)
            elif agg == "sum":
                numeric = [float(value) for value in values if value is not None]
                aggregated[alias] = sum(numeric) if numeric else 0.0
            elif agg == "avg":
                numeric = [float(value) for value in values if value is not None]
                aggregated[alias] = (sum(numeric) / len(numeric)) if numeric else None
            elif agg == "min":
                non_null = [value for value in values if value is not None]
                aggregated[alias] = min(non_null) if non_null else None
            elif agg == "max":
                non_null = [value for value in values if value is not None]
                aggregated[alias] = max(non_null) if non_null else None
        result_rows.append(aggregated)
    return result_rows


def _sort_rows(rows: List[Dict[str, Any]], order_by: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ordered = list(rows)
    for item in reversed(order_by):
        expr = item["expr"]
        reverse = item["direction"] == "desc"
        ordered.sort(key=lambda row: (_resolve_expr_value(row, expr) is None, _resolve_expr_value(row, expr)), reverse=reverse)
    return ordered


def _iter_step_rows(
    records: Sequence[Dict[str, Any]],
    *,
    storage: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for record in records:
        step_trace_path = ((record.get("paths") or {}).get("step_trace_path"))
        if not step_trace_path:
            continue
        resolved_trace = _materialize_source(
            step_trace_path,
            storage=storage,
            cache_name=f"step-trace-{record.get('id')}.jsonl",
        )
        with resolved_trace.open("r", encoding="utf-8") as handle:
            for line in handle:
                text = line.strip()
                if not text:
                    continue
                item = json.loads(text)
                if not isinstance(item, dict):
                    continue
                row = {
                    "job_id": record.get("job_id"),
                    "task": record.get("task"),
                    "created_at": record.get("created_at"),
                    "source_path": record.get("source_path"),
                    "metrics": copy.deepcopy(record.get("metrics") or {}),
                    "paths": copy.deepcopy(record.get("paths") or {}),
                    "storage": copy.deepcopy(record.get("storage") or {}),
                    "episode": item.get("episode"),
                    "step": item.get("step"),
                    "simTime": item.get("simTime"),
                    "reward": item.get("reward"),
                    "done": item.get("done"),
                    "observation": copy.deepcopy(item.get("observation")),
                    "action": copy.deepcopy(item.get("action")),
                    "info": copy.deepcopy(item.get("info")),
                }
                for extra_key, extra_value in item.items():
                    if extra_key in row:
                        continue
                    row[extra_key] = copy.deepcopy(extra_value)
                rows.append(row)
    return rows


def execute_evaluation_query(
    *,
    roots: List[Any],
    query: Dict[str, Any],
    filters: Optional[Dict[str, Any]] = None,
    storage: Optional[Dict[str, Any]] = None,
    recursive: bool = True,
) -> Dict[str, Any]:
    normalized_query = _normalize_query_spec(query)
    discovery = _discover_evaluation_records(
        roots=roots,
        filters=filters,
        storage=storage,
        recursive=recursive,
        sort_by="created_at",
        sort_order="desc",
        include_artifact_index=False,
        include_evaluation_results=False,
    )
    if normalized_query["from"] == "evaluation_records":
        base_rows = discovery["records"]
    else:
        base_rows = _iter_step_rows(discovery["records"], storage=storage)

    filtered_rows = [row for row in base_rows if _matches_conditions(row, normalized_query["where"])]
    has_aggregation = bool(normalized_query["group_by"]) or any(item["agg"] is not None for item in normalized_query["select"])
    if has_aggregation:
        result_rows = _aggregate_rows(
            filtered_rows,
            select=normalized_query["select"],
            group_by=normalized_query["group_by"],
        )
        result_rows = [row for row in result_rows if _matches_conditions(row, normalized_query["having"])]
    else:
        if normalized_query["having"]:
            raise ValueError("query.having requires group_by or aggregate select items")
        result_rows = [_project_row(row, normalized_query["select"]) for row in filtered_rows]

    if normalized_query["order_by"]:
        result_rows = _sort_rows(result_rows, normalized_query["order_by"])

    offset = normalized_query["offset"]
    limit = normalized_query["limit"]
    sliced = result_rows[offset : offset + limit] if limit is not None else result_rows[offset:]
    columns = [item["alias"] for item in normalized_query["select"]]
    return {
        "dataset": normalized_query["from"],
        "columns": columns,
        "rows": sliced,
        "total_rows": len(result_rows),
        "returned_rows": len(sliced),
        "discovered_sources": discovery["discovered_sources"],
    }


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, cls=json.JSONEncoder)
    return value


def _write_csv_file(
    path: Path,
    *,
    columns: Sequence[str],
    rows: Sequence[Dict[str, Any]],
    compression: Optional[str] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer_open = gzip.open if str(compression or "").strip().lower() == "gzip" else open
    mode = "wt"
    with writer_open(path, mode, encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _csv_cell(row.get(column)) for column in columns})


def export_evaluation_query_csv(
    *,
    roots: List[Any],
    query: Dict[str, Any],
    output: Dict[str, Any],
    filters: Optional[Dict[str, Any]] = None,
    storage: Optional[Dict[str, Any]] = None,
    recursive: bool = True,
) -> Dict[str, Any]:
    path_value = output.get("path") or output.get("target")
    path_text = str(path_value or "").strip()
    if not path_text:
        raise ValueError("output.path is required")
    compression = str(output.get("compression") or "").strip().lower() or None
    if compression not in {None, "gzip"}:
        raise ValueError("output.compression must be empty or 'gzip'")

    executed = execute_evaluation_query(
        roots=roots,
        query=query,
        filters=filters,
        storage=storage,
        recursive=recursive,
    )
    columns = executed["columns"]
    rows = executed["rows"]

    local_output_path: Path
    output_uri: Optional[str] = None
    output_download_url: Optional[str] = None
    output_bucket: Optional[str] = None
    output_key: Optional[str] = None
    output_presign_expiration_s: Optional[int] = None
    if is_object_storage_uri(path_text):
        bucket, key = parse_object_storage_uri(path_text)
        suffix = ".csv.gz" if compression == "gzip" else ".csv"
        temp_path = Path(tempfile.gettempdir()) / f"rayrl-export-{hashlib.sha1(path_text.encode('utf-8')).hexdigest()[:12]}{suffix}"
        _write_csv_file(temp_path, columns=columns, rows=rows, compression=compression)
        client = ObjectStorageClient.from_storage_config(storage or {})
        uploaded = client.upload_file(temp_path, bucket, key)
        local_output_path = temp_path
        output_uri = uploaded["uri"]
        output_bucket = uploaded.get("bucket")
        output_key = uploaded.get("key")
        output_presign_expiration_s = getattr(client, "presign_expiration_s", None)
        try:
            output_download_url = client.presign_get_url(bucket, key)
        except Exception:
            output_download_url = None
    else:
        local_output_path = Path(path_text).expanduser().resolve()
        _write_csv_file(local_output_path, columns=columns, rows=rows, compression=compression)

    output_payload: Dict[str, Any] = {
        "path": output_uri or local_output_path.as_posix(),
        "compression": compression,
        "format": "csv",
    }
    if output_bucket:
        output_payload["bucket"] = output_bucket
    if output_key:
        output_payload["key"] = output_key
    if output_uri:
        output_payload["s3_uri"] = output_uri
    if output_download_url:
        output_payload["download_url"] = output_download_url
    if output_presign_expiration_s:
        output_payload["presign_expiration_s"] = int(output_presign_expiration_s)

    return {
        "dataset": executed["dataset"],
        "columns": list(columns),
        "row_count": int(len(rows)),
        "total_rows": int(executed["total_rows"]),
        "returned_rows": int(executed["returned_rows"]),
        "discovered_sources": int(executed["discovered_sources"]),
        "output": output_payload,
    }


def query_evaluation_data(
    *,
    roots: List[Any],
    filters: Optional[Dict[str, Any]] = None,
    storage: Optional[Dict[str, Any]] = None,
    recursive: bool = True,
    offset: int = 0,
    limit: int = 100,
    sort_by: str = "created_at",
    sort_order: str = "desc",
    include_artifact_index: bool = False,
    include_evaluation_results: bool = False,
    group_by: Optional[str] = None,
) -> Dict[str, Any]:
    discovery = _discover_evaluation_records(
        roots=roots,
        filters=filters,
        storage=storage,
        recursive=recursive,
        sort_by=sort_by,
        sort_order=sort_order,
        include_artifact_index=include_artifact_index,
        include_evaluation_results=include_evaluation_results,
    )
    filtered = discovery["records"]
    sliced = filtered[offset : offset + limit]
    payload = {
        "roots": discovery["roots"],
        "discovered_sources": discovery["discovered_sources"],
        "total": len(filtered),
        "offset": int(offset),
        "limit": int(limit),
        "sort_by": discovery["sort_by"],
        "sort_order": discovery["sort_order"],
        "items": sliced,
    }
    group_by_normalized = str(group_by or "").strip().lower()
    if group_by_normalized:
        if group_by_normalized != "job_id":
            raise ValueError(f"unsupported group_by: {group_by}")
        payload["group_by"] = "job_id"
        payload["groups_total"] = len(_group_records_by_job(filtered))
        payload["groups"] = _group_records_by_job(sliced)
    return payload


def get_evaluation_data_detail(
    *,
    path: Any,
    storage: Optional[Dict[str, Any]] = None,
    include_artifact_index: bool = True,
    include_evaluation_results: bool = True,
    step_trace_query: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    text = str(path or "").strip()
    if not text:
        raise ValueError("path is required")

    artifact_index_source = text if text.endswith("artifact_index.json") else None
    evaluation_results_source = text if text.endswith("evaluation_results.json") else None
    if artifact_index_source is None and evaluation_results_source is None:
        resolved = _materialize_source(text, storage=storage, cache_name="detail-source")
        if resolved.is_dir():
            artifact_index_candidate = resolved / "artifact_index.json"
            if artifact_index_candidate.exists():
                artifact_index_source = artifact_index_candidate.as_posix()
            else:
                evaluation_candidate = resolved / "evaluation" / "evaluation_results.json"
                if evaluation_candidate.exists():
                    evaluation_results_source = evaluation_candidate.as_posix()
        elif resolved.name == "artifact_index.json":
            artifact_index_source = resolved.as_posix()
        elif resolved.name == "evaluation_results.json":
            evaluation_results_source = resolved.as_posix()
    record = _build_record_from_sources(
        artifact_index_source=artifact_index_source,
        evaluation_results_source=evaluation_results_source,
        storage=storage,
        include_artifact_index=include_artifact_index,
        include_evaluation_results=include_evaluation_results,
    )
    if record is None:
        raise FileNotFoundError(f"could not resolve evaluation data from path: {path}")

    payload = {"record": record}
    if step_trace_query:
        step_trace_path = (record.get("paths") or {}).get("step_trace_path")
        if not step_trace_path:
            raise FileNotFoundError(f"step trace not found for evaluation data: {path}")
        resolved_trace = _materialize_source(
            step_trace_path,
            storage=storage,
            cache_name=f"step-trace-{record.get('id')}.jsonl",
        )
        payload["step_trace"] = read_step_trace_records(
            resolved_trace,
            episode=step_trace_query.get("episode"),
            start_step=step_trace_query.get("start_step"),
            end_step=step_trace_query.get("end_step"),
            limit=step_trace_query.get("limit"),
        )
    return payload
