from __future__ import annotations

import os
import subprocess
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _utc_iso_from_timestamp(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()


def _unescape_mount_field(value: str) -> str:
    try:
        return value.encode("utf-8").decode("unicode_escape")
    except Exception:
        return value


def _path_kind(raw_path: str, resolved: Path, source_scheme: str) -> str:
    if source_scheme == "file":
        return "file_url"
    if source_scheme in {"smb", "cifs"}:
        return "network_uri"
    if source_scheme == "nfs":
        return "nfs_uri"
    if raw_path.startswith("//"):
        return "network_path"
    resolved_text = resolved.as_posix()
    if resolved_text.startswith(("/mnt/", "/media/", "/net/", "/nfs/")):
        return "mounted_network_path"
    return "local_path"


def resolve_browse_path(raw_path: Any) -> Tuple[Path, Dict[str, Any]]:
    text = str(raw_path or "").strip()
    if not text:
        raise ValueError("'path' is required")

    parsed = urllib.parse.urlparse(text)
    source_scheme = parsed.scheme.lower()

    if source_scheme == "file":
        path_text = urllib.request.url2pathname(parsed.path or "")
        if parsed.netloc and parsed.netloc not in {"", "localhost"}:
            path_text = f"//{parsed.netloc}{path_text}"
        resolved = Path(path_text)
    elif source_scheme in {"nfs", "smb", "cifs"}:
        path_text = f"//{parsed.netloc}{urllib.request.url2pathname(parsed.path or '')}"
        resolved = Path(path_text)
    elif text.startswith("//"):
        resolved = Path(text)
    else:
        resolved = Path(text).expanduser()
        if not resolved.is_absolute():
            resolved = resolved.resolve()

    metadata = {
        "originalPath": text,
        "resolvedPath": resolved.as_posix(),
        "pathKind": _path_kind(text, resolved, source_scheme),
        "sourceScheme": source_scheme or None,
    }
    return resolved, metadata


def _entry_to_dict(entry: os.DirEntry[str]) -> Dict[str, Any]:
    stat = entry.stat(follow_symlinks=False)
    entry_path = Path(entry.path)
    return {
        "name": entry.name,
        "path": entry_path.as_posix(),
        "type": "directory" if entry.is_dir(follow_symlinks=False) else "file",
        "isSymlink": entry.is_symlink(),
        "sizeBytes": int(stat.st_size),
        "modifiedAt": _utc_iso_from_timestamp(float(stat.st_mtime)),
    }


def browse_path(raw_path: Any, *, include_hidden: bool = False, limit: int = 1000) -> Dict[str, Any]:
    path, metadata = resolve_browse_path(raw_path)
    safe_limit = max(1, min(int(limit), 5000))

    if not path.exists():
        raise FileNotFoundError(f"path not found: {metadata['resolvedPath']}")

    stat = path.stat()
    response: Dict[str, Any] = {
        **metadata,
        "exists": True,
        "name": path.name or path.as_posix(),
        "isDirectory": path.is_dir(),
        "isFile": path.is_file(),
        "isSymlink": path.is_symlink(),
        "sizeBytes": int(stat.st_size),
        "modifiedAt": _utc_iso_from_timestamp(float(stat.st_mtime)),
        "parentPath": path.parent.as_posix() if path.parent != path else path.as_posix(),
    }

    if path.is_dir():
        items: List[Dict[str, Any]] = []
        with os.scandir(path) as iterator:
            for entry in iterator:
                if not include_hidden and entry.name.startswith("."):
                    continue
                items.append(_entry_to_dict(entry))

        items.sort(key=lambda item: (item["type"] != "directory", item["name"].lower(), item["name"]))
        response["items"] = items[:safe_limit]
        response["count"] = len(response["items"])
        response["truncated"] = len(items) > safe_limit
    else:
        response["items"] = []
        response["count"] = 0
        response["truncated"] = False

    return response


def parse_mounts_text(mounts_text: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for raw_line in mounts_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 4:
            continue

        source = _unescape_mount_field(parts[0])
        mount_point = _unescape_mount_field(parts[1])
        fs_type = _unescape_mount_field(parts[2]).lower()
        options_raw = _unescape_mount_field(parts[3])

        if fs_type not in {"nfs", "nfs4"}:
            continue

        server = None
        export_path = None
        if ":" in source:
            server, export_path = source.split(":", 1)

        items.append(
            {
                "source": source,
                "mountPoint": mount_point,
                "fsType": fs_type,
                "server": server,
                "exportPath": export_path,
                "options": [item for item in options_raw.split(",") if item],
            }
        )

    items.sort(key=lambda item: (item["mountPoint"], item["source"]))
    return items


def list_nfs_mounts(mounts_path: str = "/proc/self/mounts") -> Dict[str, Any]:
    path = Path(mounts_path)
    mounts_text = path.read_text(encoding="utf-8", errors="replace")
    items = parse_mounts_text(mounts_text)
    return {
        "count": len(items),
        "items": items,
    }


def mount_nfs_share(
    *,
    server: Any,
    export_path: Any,
    mount_point: Any,
    port: Any = None,
    fs_type: Any = "nfs",
    options: Any = None,
) -> Dict[str, Any]:
    server_text = str(server or "").strip()
    export_text = str(export_path or "").strip()
    mount_point_text = str(mount_point or "").strip()
    fs_type_text = str(fs_type or "nfs").strip().lower()

    if not server_text:
        raise ValueError("'server' is required")
    if not export_text:
        raise ValueError("'export_path' is required")
    if not mount_point_text:
        raise ValueError("'mount_point' is required")
    if fs_type_text not in {"nfs", "nfs4"}:
        raise ValueError("'fs_type' must be 'nfs' or 'nfs4'")

    resolved_mount_point = Path(mount_point_text).expanduser().resolve()
    resolved_mount_point.mkdir(parents=True, exist_ok=True)

    mount_source = f"{server_text}:{export_text}"
    mount_options: List[str] = []
    if options is None:
        mount_options = []
    elif isinstance(options, str):
        mount_options = [item.strip() for item in options.split(",") if item.strip()]
    elif isinstance(options, (list, tuple)):
        mount_options = [str(item).strip() for item in options if str(item).strip()]
    else:
        raise ValueError("'options' must be a string or list")

    if port not in {None, ""}:
        port_value = int(port)
        if port_value <= 0:
            raise ValueError("'port' must be a positive integer")
        port_option = f"port={port_value}"
        mountport_option = f"mountport={port_value}"
        if port_option not in mount_options:
            mount_options.append(port_option)
        if mountport_option not in mount_options:
            mount_options.append(mountport_option)

    command = ["mount", "-t", fs_type_text]
    if mount_options:
        command.extend(["-o", ",".join(mount_options)])
    command.extend([mount_source, resolved_mount_point.as_posix()])

    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
    )

    mounts = list_nfs_mounts()
    return {
        "mounted": True,
        "source": mount_source,
        "mountPoint": resolved_mount_point.as_posix(),
        "fsType": fs_type_text,
        "options": mount_options,
        "command": command,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "mounts": mounts,
    }


def unmount_nfs_share(
    *,
    mount_point: Any,
    lazy: Any = False,
    force: Any = False,
) -> Dict[str, Any]:
    mount_point_text = str(mount_point or "").strip()
    if not mount_point_text:
        raise ValueError("'mount_point' is required")

    resolved_mount_point = Path(mount_point_text).expanduser().resolve()

    command = ["umount"]
    if bool(force):
        command.append("-f")
    if bool(lazy):
        command.append("-l")
    command.append(resolved_mount_point.as_posix())

    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
    )

    mounts = list_nfs_mounts()
    return {
        "unmounted": True,
        "mountPoint": resolved_mount_point.as_posix(),
        "command": command,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "mounts": mounts,
    }
