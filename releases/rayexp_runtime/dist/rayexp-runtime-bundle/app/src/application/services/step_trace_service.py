from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

from src.http_file_storage import is_directory_bundle, is_http_url, materialize_http_artifact
from src.object_storage import is_object_storage_uri, materialize_object_storage_artifact


def result_step_trace_path(payload: Any) -> Optional[str]:
    if not isinstance(payload, dict):
        return None
    step_trace = payload.get("step_trace")
    if isinstance(step_trace, dict):
        candidate = str(step_trace.get("path") or "").strip()
        if candidate:
            return candidate
    paths = payload.get("paths")
    if isinstance(paths, dict):
        candidate = str(paths.get("step_trace_path") or "").strip()
        if candidate:
            return candidate
    artifact_index = payload.get("artifact_index")
    if isinstance(artifact_index, dict):
        artifacts = artifact_index.get("artifacts")
        if isinstance(artifacts, dict):
            candidate = str(artifacts.get("stepTracePath") or "").strip()
            if candidate:
                return candidate
    result = payload.get("result")
    if isinstance(result, dict):
        candidate = str(result.get("step_trace_path") or "").strip()
        if candidate:
            return candidate
        nested = result.get("step_trace")
        if isinstance(nested, dict):
            candidate = str(nested.get("path") or "").strip()
            if candidate:
                return candidate
    return None


def resolve_project_path(project_dir: Path, raw_path: Any) -> Path:
    text = str(raw_path or "").strip()
    if not text:
        raise ValueError("path is empty")
    candidate = Path(text).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    return (project_dir / candidate).resolve()


def materialize_step_trace_source(path_or_url: Any, *, cache_dir: Any = None, storage: Optional[Dict[str, Any]] = None) -> Path:
    text = str(path_or_url or "").strip()
    if not text:
        raise ValueError("step trace path is empty")
    if is_object_storage_uri(text):
        local_path = Path(
            materialize_object_storage_artifact(
                text,
                storage_cfg=storage or {},
                cache_dir=cache_dir or (Path(tempfile.gettempdir()) / "rayexp_step_traces"),
            )
        )
        return local_path.resolve()
    if is_http_url(text):
        local_path = Path(
            materialize_http_artifact(
                text,
                cache_dir=cache_dir or (Path(tempfile.gettempdir()) / "rayexp_step_traces"),
            )
        )
        if is_directory_bundle(local_path.as_posix()):
            raise ValueError(f"step trace source must be a file, got directory bundle: {text}")
        return local_path.resolve()
    return Path(text).expanduser().resolve()


def read_step_trace_records(
    path: Path,
    *,
    episode: Optional[int] = None,
    start_step: Optional[int] = None,
    end_step: Optional[int] = None,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    total_records = 0
    matched_records: list[dict[str, Any]] = []
    min_step = None
    max_step = None

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            total_records += 1
            row = json.loads(text)
            if not isinstance(row, dict):
                continue
            row_episode = row.get("episode")
            row_step = row.get("step")
            if episode is not None and row_episode != episode:
                continue
            if start_step is not None:
                try:
                    if int(row_step) < int(start_step):
                        continue
                except (TypeError, ValueError):
                    continue
            if end_step is not None:
                try:
                    if int(row_step) > int(end_step):
                        continue
                except (TypeError, ValueError):
                    continue
            matched_records.append(row)
            try:
                step_value = int(row_step)
            except (TypeError, ValueError):
                step_value = None
            if step_value is not None:
                min_step = step_value if min_step is None else min(min_step, step_value)
                max_step = step_value if max_step is None else max(max_step, step_value)
            if limit is not None and limit > 0 and len(matched_records) >= limit:
                break

    return {
        "path": path.as_posix(),
        "total_records": total_records,
        "returned_records": len(matched_records),
        "episode": episode,
        "start_step": start_step,
        "end_step": end_step,
        "limit": limit,
        "step_range": {
            "min": min_step,
            "max": max_step,
        },
        "items": matched_records,
    }


def iter_step_trace_lines(
    path: Path,
    *,
    episode: Optional[int] = None,
    start_step: Optional[int] = None,
    end_step: Optional[int] = None,
    limit: Optional[int] = None,
) -> Iterator[bytes]:
    returned = 0
    with path.open("rb") as handle:
        for raw_line in handle:
            text = raw_line.decode("utf-8").strip()
            if not text:
                continue
            row = json.loads(text)
            if not isinstance(row, dict):
                continue
            row_episode = row.get("episode")
            row_step = row.get("step")
            if episode is not None and row_episode != episode:
                continue
            if start_step is not None:
                try:
                    if int(row_step) < int(start_step):
                        continue
                except (TypeError, ValueError):
                    continue
            if end_step is not None:
                try:
                    if int(row_step) > int(end_step):
                        continue
                except (TypeError, ValueError):
                    continue
            normalized = raw_line if raw_line.endswith(b"\n") else raw_line + b"\n"
            yield normalized
            returned += 1
            if limit is not None and limit > 0 and returned >= limit:
                break
