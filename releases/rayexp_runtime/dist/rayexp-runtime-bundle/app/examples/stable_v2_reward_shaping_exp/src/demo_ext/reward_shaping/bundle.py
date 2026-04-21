from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from src.http_file_storage import is_http_url, materialize_http_artifact
from src.object_storage import is_object_storage_uri, materialize_object_storage_artifact


BUNDLE_META_FILENAME = "_bundle_meta.json"
PAYLOAD_DIRNAME = "payload"


def create_directory_bundle(
    source_dir: str | Path,
    bundle_path: str | Path,
    *,
    bundle_type: str,
    metadata: dict[str, Any] | None = None,
) -> Path:
    source = Path(source_dir).expanduser().resolve()
    if not source.is_dir():
        raise NotADirectoryError(f"bundle source is not a directory: {source}")
    target = Path(bundle_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "bundle_type": str(bundle_type),
        "payload_dir": PAYLOAD_DIRNAME,
        "metadata": dict(metadata or {}),
    }
    with zipfile.ZipFile(target.as_posix(), mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(BUNDLE_META_FILENAME, json.dumps(meta, ensure_ascii=True, indent=2))
        for file_path in sorted(source.rglob("*")):
            if not file_path.is_file():
                continue
            relative = file_path.relative_to(source).as_posix()
            archive.write(file_path.as_posix(), arcname=f"{PAYLOAD_DIRNAME}/{relative}")
    return target


def _default_cache_dir() -> Path:
    return (Path(tempfile.gettempdir()) / "rayexp_reward_shaping_bundles").resolve()


def materialize_local_path(
    source: str | Path,
    *,
    cache_dir: str | Path | None = None,
    storage_cfg: dict[str, Any] | None = None,
) -> Path:
    text = str(source).strip()
    if not text:
        raise ValueError("bundle source is empty")
    cache_root = Path(cache_dir).expanduser().resolve() if cache_dir is not None else _default_cache_dir()
    cache_root.mkdir(parents=True, exist_ok=True)
    if is_http_url(text):
        return Path(materialize_http_artifact(text, cache_dir=cache_root)).expanduser().resolve()
    if is_object_storage_uri(text):
        return Path(
            materialize_object_storage_artifact(text, storage_cfg=storage_cfg or {}, cache_dir=cache_root)
        ).expanduser().resolve()
    return Path(text).expanduser().resolve()


def resolve_directory_bundle(
    source: str | Path,
    *,
    cache_dir: str | Path | None = None,
    storage_cfg: dict[str, Any] | None = None,
    expected_type: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    local_path = materialize_local_path(source, cache_dir=cache_dir, storage_cfg=storage_cfg)
    if local_path.is_dir():
        return local_path, {"bundle_type": None, "metadata": {}, "source_path": local_path.as_posix()}
    if not zipfile.is_zipfile(local_path.as_posix()):
        return local_path, {"bundle_type": None, "metadata": {}, "source_path": local_path.as_posix()}

    stat = local_path.stat()
    digest = hashlib.sha1(
        f"{local_path.as_posix()}::{stat.st_size}::{int(stat.st_mtime)}".encode("utf-8")
    ).hexdigest()[:16]
    extract_root = (Path(cache_dir).expanduser().resolve() if cache_dir is not None else _default_cache_dir()) / digest
    payload_root = extract_root / PAYLOAD_DIRNAME
    meta_path = extract_root / BUNDLE_META_FILENAME

    if not meta_path.exists() or not payload_root.exists():
        if extract_root.exists():
            shutil.rmtree(extract_root)
        extract_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(local_path.as_posix(), mode="r") as archive:
            archive.extractall(extract_root.as_posix())

    meta = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    bundle_type = meta.get("bundle_type")
    if expected_type and bundle_type not in {None, expected_type}:
        raise ValueError(f"unexpected bundle_type={bundle_type}, expected={expected_type}")
    return payload_root if payload_root.exists() else extract_root, meta
