from __future__ import annotations

import copy
import errno
import fnmatch
import hashlib
import importlib
import os
import shutil
import sys
import uuid
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

from src.config_runtime import copy_config_value
from src.http_file_storage import HTTPFileStorageClient, normalize_base_url, normalize_remote_path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REMOTE_WORKSPACE_CACHE = PROJECT_ROOT / ".cache" / "remote_workspaces"


def _normalize_descriptor(descriptor: Mapping[str, Any]) -> Dict[str, Any]:
    data = copy.deepcopy(dict(descriptor))
    uri = data.get("uri") or data.get("path")
    if not uri:
        raise ValueError("remote workspace requires 'uri' or 'path'")
    data["uri"] = str(uri)
    data.setdefault("name", Path(urllib.parse.urlparse(data["uri"]).path).stem or "workspace")
    data.setdefault("format", "auto")
    if data.get("remote_path") is not None:
        data["remote_path"] = str(data.get("remote_path"))
    data.setdefault("python_paths", ["."])
    data.setdefault("add_to_pythonpath", True)
    exclude_patterns = data.get("exclude_patterns", [])
    if not isinstance(exclude_patterns, list):
        exclude_patterns = []
    data["exclude_patterns"] = [str(item).strip() for item in exclude_patterns if str(item).strip()]
    runtime_env = data.get("runtime_env", {})
    if not isinstance(runtime_env, dict):
        runtime_env = {}
    data["runtime_env"] = copy.deepcopy(runtime_env)
    data["runtime_env"].setdefault("py_modules", True)
    data["runtime_env"].setdefault("working_dir", False)
    return data


def _descriptor_cache_key(descriptor: Mapping[str, Any]) -> str:
    stable = {
        "uri": descriptor.get("uri"),
        "format": descriptor.get("format"),
        "remote_path": descriptor.get("remote_path"),
        "repo_relative_path": descriptor.get("repo_relative_path"),
        "python_paths": list(descriptor.get("python_paths", [])),
        "exclude_patterns": list(descriptor.get("exclude_patterns", [])),
        "runtime_env": copy.deepcopy(descriptor.get("runtime_env", {})),
    }
    source_uri = str(descriptor.get("uri") or "")
    if not _is_remote_uri(source_uri):
        try:
            local_source = _resolve_repo_relative_source(descriptor) or _resolve_local_source(source_uri)
        except Exception:
            local_source = None
        if isinstance(local_source, Path) and local_source.exists():
            stable["local_source_fingerprint"] = _local_source_fingerprint(
                local_source,
                exclude_patterns=list(descriptor.get("exclude_patterns", [])),
            )
    payload = repr(sorted(stable.items())).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _local_source_fingerprint(path: Path, *, exclude_patterns: List[str]) -> List[Tuple[str, str, int, int]]:
    if path.is_file():
        stat = path.stat()
        return [(path.name, "file", int(stat.st_size), _file_content_digest(path))]

    fingerprint: List[Tuple[str, str, int, int]] = []
    for item in sorted(path.rglob("*")):
        relative = item.relative_to(path).as_posix()
        if _matches_exclude_pattern(relative, exclude_patterns):
            continue
        if item.is_dir():
            continue
        stat = item.stat()
        fingerprint.append(
            (
                relative,
                "file",
                int(stat.st_size),
                _file_content_digest(item),
            )
        )
    return fingerprint


def _file_content_digest(path: Path) -> int:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return int.from_bytes(digest.digest()[:8], byteorder="big", signed=False)


def _matches_exclude_pattern(relative_path: str, exclude_patterns: List[str]) -> bool:
    for pattern in exclude_patterns:
        normalized = str(pattern).strip()
        if not normalized:
            continue
        if fnmatch.fnmatch(relative_path, normalized):
            return True
        if relative_path == normalized:
            return True
        if relative_path.startswith(f"{normalized.rstrip('/')}/"):
            return True
    return False


def _is_remote_uri(uri: str) -> bool:
    return urllib.parse.urlparse(uri).scheme in {"http", "https"}


def _resolve_local_source(uri: str) -> Path:
    parsed = urllib.parse.urlparse(uri)
    if parsed.scheme == "file":
        return Path(urllib.request.url2pathname(parsed.path)).resolve()
    return Path(uri).resolve()


def _resolve_repo_relative_source(descriptor: Mapping[str, Any]) -> Path | None:
    relative_path = str(descriptor.get("repo_relative_path") or "").strip()
    if not relative_path:
        return None
    candidate = (PROJECT_ROOT / relative_path).resolve()
    if candidate.exists():
        return candidate
    return None


def _download_remote_file(uri: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(uri) as response, destination.open("wb") as output:
        shutil.copyfileobj(response, output)
    return destination


def _copy_directory(source: Path, destination: Path, *, exclude_patterns: List[str] | None = None) -> Path:
    return _materialize_directory_atomically(
        destination,
        lambda target: shutil.copytree(
            source,
            target,
            ignore=shutil.ignore_patterns(*(exclude_patterns or [])),
        ),
    )


def _extract_zip(archive_path: Path, destination: Path) -> Path:
    def _extract(target: Path) -> None:
        target.mkdir(parents=True, exist_ok=False)
        with zipfile.ZipFile(archive_path, "r") as archive:
            archive.extractall(target)

    return _materialize_directory_atomically(destination, _extract)


def _resolve_file_server_directory_source(uri: str, remote_path: Any = None) -> Tuple[str, str]:
    if remote_path not in {None, ""}:
        return normalize_base_url(uri), normalize_remote_path(remote_path)

    parsed = urllib.parse.urlparse(uri)
    query_path = urllib.parse.parse_qs(parsed.query).get("path", [""])[0]
    if not query_path:
        raise ValueError("file-server directory workspace requires 'remote_path' or a file-server URL with ?path=...")

    for suffix in ("/files/download", "/files/list"):
        if parsed.path.endswith(suffix):
            base_path = parsed.path[: -len(suffix)]
            base_url = urllib.parse.urlunparse((parsed.scheme, parsed.netloc, base_path, "", "", ""))
            return normalize_base_url(base_url), normalize_remote_path(query_path)

    raise ValueError(f"unsupported file-server directory URI: {uri}")


def _materialize_http_directory(base_url: str, remote_path: str, destination: Path) -> Path:
    client = HTTPFileStorageClient(base_url)
    return _materialize_directory_atomically(
        destination,
        lambda target: client.download_tree(remote_path, target),
    )


def _remove_path(path: Path) -> None:
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
        return
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _materialize_directory_atomically(destination: Path, builder) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return destination

    temp_path = destination.parent / f".{destination.name}.tmp.{uuid.uuid4().hex}"
    try:
        builder(temp_path)
        try:
            os.rename(temp_path, destination)
        except OSError as exc:
            if exc.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                raise
    except Exception:
        _remove_path(temp_path)
        raise

    if temp_path.exists():
        _remove_path(temp_path)
    return destination


def _resolve_python_path_entries(local_root: Path, entries: List[str]) -> Tuple[List[str], List[str]]:
    python_paths: List[str] = []
    python_path_entries: List[str] = []
    root_resolved = local_root.resolve()
    for entry in entries:
        resolved = (local_root / entry).resolve() if entry not in {"", "."} else root_resolved
        if not resolved.exists():
            raise FileNotFoundError(f"python path '{entry}' not found in remote workspace {local_root}")
        python_paths.append(resolved.as_posix())
        relative = resolved.relative_to(root_resolved).as_posix()
        python_path_entries.append(relative or ".")
    return python_paths, python_path_entries


def materialize_remote_workspace(descriptor: Mapping[str, Any]) -> Dict[str, Any]:
    normalized = _normalize_descriptor(descriptor)
    cache_key = _descriptor_cache_key(normalized)
    cache_dir = REMOTE_WORKSPACE_CACHE / cache_key
    materialized_root = cache_dir / "workspace"
    source_uri = normalized["uri"]
    fmt = str(normalized.get("format", "auto")).lower()

    def _materialize_once() -> Path:
        if _is_remote_uri(source_uri):
            if fmt in {"http_directory", "file_server_directory"} or (
                fmt == "auto" and normalized.get("remote_path") not in {None, ""}
            ):
                base_url, remote_path = _resolve_file_server_directory_source(source_uri, normalized.get("remote_path"))
                normalized["uri"] = base_url
                normalized["remote_path"] = remote_path
                return _materialize_http_directory(base_url, remote_path, materialized_root)

            parsed_name = Path(urllib.parse.urlparse(source_uri).path).name or f"{normalized['name']}.zip"
            archive_path = cache_dir / parsed_name
            if not archive_path.exists():
                _download_remote_file(source_uri, archive_path)
            if fmt in {"auto", "zip"} and archive_path.suffix == ".zip":
                return _extract_zip(archive_path, materialized_root)
            raise ValueError(f"unsupported remote workspace format for uri={source_uri}")

        repo_relative_source = _resolve_repo_relative_source(normalized)
        if repo_relative_source is not None:
            local_source = repo_relative_source
        else:
            local_source = _resolve_local_source(source_uri)
        if local_source.is_dir():
            return _copy_directory(
                local_source,
                materialized_root,
                exclude_patterns=list(normalized.get("exclude_patterns", [])),
            )
        if local_source.is_file() and local_source.suffix == ".zip":
            return _extract_zip(local_source, materialized_root)
        raise ValueError(f"unsupported local workspace source: {local_source}")

    python_path_spec = [str(entry) for entry in normalized.get("python_paths", ["."])]
    local_root = _materialize_once()
    try:
        python_paths, python_path_entries = _resolve_python_path_entries(local_root, python_path_spec)
    except FileNotFoundError:
        _remove_path(materialized_root)
        local_root = _materialize_once()
        python_paths, python_path_entries = _resolve_python_path_entries(local_root, python_path_spec)

    resolved = copy.deepcopy(normalized)
    resolved["cache_key"] = cache_key
    resolved["local_path"] = local_root.resolve().as_posix()
    resolved["python_paths"] = python_paths
    resolved["python_path_entries"] = python_path_entries
    return resolved


def ensure_remote_workspaces(config: Dict[str, Any]) -> Dict[str, Any]:
    runtime_extensions = config.setdefault("runtime_extensions", {})
    workspaces = runtime_extensions.get("workspaces", []) or []
    existing_resolved = runtime_extensions.get("resolved_workspaces", []) or []

    def _resolved_workspace_paths_available(items: List[Dict[str, Any]]) -> bool:
        for workspace in items:
            if not isinstance(workspace, Mapping):
                return False
            local_path = str(workspace.get("local_path", "")).strip()
            python_paths = [str(path).strip() for path in workspace.get("python_paths", []) if str(path).strip()]
            if local_path and not Path(local_path).exists():
                return False
            for path in python_paths:
                if not Path(path).exists():
                    return False
        return True

    if existing_resolved and _resolved_workspace_paths_available(existing_resolved):
        activate_remote_workspaces(config)
        return config

    resolved_workspaces: List[Dict[str, Any]] = []

    for descriptor in workspaces:
        resolved_workspaces.append(materialize_remote_workspace(descriptor))

    runtime_extensions["resolved_workspaces"] = resolved_workspaces
    activate_remote_workspaces(config)
    return config


def activate_remote_workspaces(config: Mapping[str, Any]) -> None:
    runtime_extensions = config.get("runtime_extensions", {}) if isinstance(config, Mapping) else {}
    resolved_workspaces = runtime_extensions.get("resolved_workspaces", []) or []
    python_paths: List[str] = []

    for workspace in resolved_workspaces:
        if not bool(workspace.get("add_to_pythonpath", True)):
            continue
        for path in workspace.get("python_paths", []):
            if path not in sys.path:
                sys.path.insert(0, path)
            python_paths.append(path)

    if python_paths:
        current = os.environ.get("PYTHONPATH", "")
        merged = ":".join(python_paths + ([current] if current else []))
        os.environ["PYTHONPATH"] = merged
        importlib.invalidate_caches()


def build_remote_runtime_env(config: Mapping[str, Any]) -> Dict[str, Any]:
    runtime_extensions = config.get("runtime_extensions", {}) if isinstance(config, Mapping) else {}
    resolved_workspaces = runtime_extensions.get("resolved_workspaces", []) or []

    py_modules: List[str] = []
    working_dir: str | None = None
    for workspace in resolved_workspaces:
        runtime_env_cfg = workspace.get("runtime_env", {}) if isinstance(workspace, Mapping) else {}
        local_path = str(workspace.get("local_path", "")).strip()
        use_working_dir = bool(runtime_env_cfg.get("working_dir", False))
        python_paths = [str(path).strip() for path in workspace.get("python_paths", []) if str(path).strip()]

        if use_working_dir and local_path:
            if working_dir and working_dir != local_path:
                raise ValueError("only one remote workspace can request runtime_env.working_dir")
            working_dir = local_path

        if bool(runtime_env_cfg.get("py_modules", True)):
            if python_paths:
                py_modules.extend(python_paths)
            elif local_path:
                py_modules.append(local_path)

    runtime_env: Dict[str, Any] = {}
    if working_dir:
        runtime_env["working_dir"] = working_dir
    if py_modules:
        runtime_env["py_modules"] = py_modules
    return runtime_env
