from __future__ import annotations

import hashlib
import shutil
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, quote, urlparse

import requests


DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_UPLOAD_RETRY_COUNT = 3
UPLOAD_RETRY_BACKOFF_SECONDS = 0.5
DIRECTORY_BUNDLE_MARKER = ".rayrl_directory_bundle"


def is_http_url(value: Any) -> bool:
    text = str(value or "").strip()
    if not text:
        return False
    return urlparse(text).scheme.lower() in {"http", "https"}


def normalize_base_url(base_url: Any) -> str:
    text = str(base_url or "").strip().rstrip("/")
    if not text:
        raise ValueError("file server base_url is required")
    if not is_http_url(text):
        raise ValueError(f"invalid file server base_url: {text}")
    return text


def normalize_remote_path(path: Any) -> str:
    text = str(path or "").strip()
    if not text or text == ".":
        return "."
    normalized = PurePosixPath("/" + text.lstrip("/")).as_posix().lstrip("/")
    return normalized or "."


def join_remote_path(*parts: Any) -> str:
    clean_parts = []
    for part in parts:
        text = str(part or "").strip().strip("/")
        if text and text != ".":
            clean_parts.append(text)
    if not clean_parts:
        return "."
    return PurePosixPath(*clean_parts).as_posix()


def _download_url(base_url: str, remote_path: str) -> str:
    safe_path = normalize_remote_path(remote_path)
    return f"{normalize_base_url(base_url)}/files/download?path={quote(safe_path, safe='/')}"


class HTTPFileStorageClient:
    def __init__(
        self,
        base_url: Any,
        *,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        upload_retry_count: int = DEFAULT_UPLOAD_RETRY_COUNT,
    ):
        self.base_url = normalize_base_url(base_url)
        self.timeout_seconds = float(timeout_seconds)
        self.upload_retry_count = max(1, int(upload_retry_count))

    def build_download_url(self, remote_path: Any) -> str:
        return _download_url(self.base_url, normalize_remote_path(remote_path))

    def _request(self, method: str, path: str, **kwargs):
        url = f"{self.base_url}{path}"
        timeout = kwargs.pop("timeout", self.timeout_seconds)
        response = requests.request(method=method, url=url, timeout=timeout, **kwargs)
        return response

    def _request_json(self, method: str, path: str, **kwargs) -> Dict[str, Any]:
        response = self._request(method, path, **kwargs)
        try:
            payload = response.json()
        except Exception:
            payload = {"detail": response.text}
        if response.status_code >= 400:
            raise RuntimeError(f"{method} {path} failed with {response.status_code}: {payload}")
        return payload

    def write_text(self, remote_path: Any, content: str, *, encoding: str = "utf-8") -> Dict[str, Any]:
        return self._request_json(
            "POST",
            "/files/write-text",
            json={
                "path": normalize_remote_path(remote_path),
                "content": str(content),
                "encoding": encoding,
            },
        )

    def make_directory(self, remote_path: Any) -> Dict[str, Any]:
        return self._request_json(
            "POST",
            "/files/mkdir",
            json={"path": normalize_remote_path(remote_path)},
        )

    def read_text(self, remote_path: Any, *, encoding: str = "utf-8") -> Dict[str, Any]:
        return self._request_json(
            "POST",
            "/files/read-text",
            json={"path": normalize_remote_path(remote_path), "encoding": encoding},
        )

    def list_path(self, remote_path: Any = ".", *, include_hidden: bool = False, limit: int = 1000) -> Dict[str, Any]:
        return self._request_json(
            "POST",
            "/files/list",
            json={
                "path": normalize_remote_path(remote_path),
                "include_hidden": bool(include_hidden),
                "limit": int(limit),
            },
        )

    def upload_file(self, local_path: Any, remote_path: Any) -> Dict[str, Any]:
        source = Path(str(local_path)).expanduser().resolve()
        if not source.exists():
            raise FileNotFoundError(f"local upload source not found: {source}")
        normalized_remote_path = normalize_remote_path(remote_path)
        last_error: Optional[Exception] = None
        timeout = max(self.timeout_seconds, 300.0)
        for attempt in range(1, self.upload_retry_count + 1):
            try:
                with source.open("rb") as fp:
                    response = self._request(
                        "POST",
                        "/files/upload",
                        data={"path": normalized_remote_path},
                        files={"file": (source.name, fp)},
                        timeout=timeout,
                    )
                try:
                    payload = response.json()
                except Exception:
                    payload = {"detail": response.text}
                if response.status_code >= 400:
                    error = RuntimeError(
                        f"POST /files/upload failed with {response.status_code} for "
                        f"local='{source.as_posix()}' remote='{normalized_remote_path}': {payload}"
                    )
                    if response.status_code >= 500 and attempt < self.upload_retry_count:
                        last_error = error
                        time.sleep(UPLOAD_RETRY_BACKOFF_SECONDS * attempt)
                        continue
                    raise error
                return payload
            except requests.RequestException as exc:
                last_error = exc
                if attempt >= self.upload_retry_count:
                    break
                time.sleep(UPLOAD_RETRY_BACKOFF_SECONDS * attempt)

        if last_error is None:
            last_error = RuntimeError("upload failed without an explicit error")
        raise RuntimeError(
            f"POST /files/upload failed after {self.upload_retry_count} attempts for "
            f"local='{source.as_posix()}' remote='{normalized_remote_path}': {last_error}"
        ) from last_error

    def upload_tree(self, local_dir: Any, remote_dir: Any) -> Dict[str, Any]:
        source_root = Path(str(local_dir)).expanduser().resolve()
        if not source_root.is_dir():
            raise ValueError(f"local upload tree source must be a directory: {source_root}")

        remote_root = normalize_remote_path(remote_dir)
        uploaded_files = 0
        created_directories = 0

        self.make_directory(remote_root)
        created_directories += 1

        for path in sorted(source_root.rglob("*")):
            relative = path.relative_to(source_root).as_posix()
            target_remote_path = join_remote_path(remote_root, relative)
            if path.is_dir():
                self.make_directory(target_remote_path)
                created_directories += 1
                continue
            self.upload_file(path, target_remote_path)
            uploaded_files += 1

        return {
            "remotePath": remote_root,
            "uploadedFiles": uploaded_files,
            "createdDirectories": created_directories,
        }

    def download_file(self, remote_path_or_url: Any, destination: Any) -> Path:
        target = Path(str(destination)).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)

        source_text = str(remote_path_or_url or "").strip()
        if not source_text:
            raise ValueError("download source is required")

        url = source_text if is_http_url(source_text) else self.build_download_url(source_text)
        with requests.get(url, timeout=self.timeout_seconds, stream=True) as response:
            response.raise_for_status()
            with target.open("wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        output.write(chunk)
        return target

    def download_tree(self, remote_dir: Any, destination_dir: Any) -> Path:
        remote_root = normalize_remote_path(remote_dir)
        destination_root = Path(str(destination_dir)).expanduser().resolve()
        destination_root.mkdir(parents=True, exist_ok=True)
        self._download_tree_recursive(remote_root, destination_root)
        return destination_root

    def _download_tree_recursive(self, remote_dir: str, destination_dir: Path) -> None:
        listing = self.list_path(remote_dir, include_hidden=True, limit=5000)
        data = listing.get("data", {})
        if not bool(data.get("isDirectory", False)):
            raise ValueError(f"remote path is not a directory: {remote_dir}")

        destination_dir.mkdir(parents=True, exist_ok=True)
        for item in data.get("items", []):
            item_name = str(item.get("name") or "").strip()
            if not item_name:
                continue
            item_remote_path = join_remote_path(remote_dir, item_name)
            item_destination = destination_dir / item_name
            if str(item.get("type")) == "directory":
                self._download_tree_recursive(item_remote_path, item_destination)
                continue
            self.download_file(item_remote_path, item_destination)


def materialize_http_artifact(
    source_url: Any,
    *,
    cache_dir: Any = None,
    filename: Optional[str] = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> str:
    url = str(source_url or "").strip()
    if not is_http_url(url):
        raise ValueError(f"not an HTTP URL: {url}")

    cache_root_raw = cache_dir or (Path(tempfile.gettempdir()) / "rayrl_http_storage_downloads")
    cache_root = Path(str(cache_root_raw)).expanduser().resolve()
    cache_root.mkdir(parents=True, exist_ok=True)

    parsed = urlparse(url)
    source_name = Path(parsed.path).name
    if source_name == "download":
        query_path = parse_qs(parsed.query).get("path", [""])[0]
        if query_path:
            source_name = Path(query_path).name
    suffix = Path(source_name).suffix or ".bin"
    if filename:
        inferred_name = filename
    else:
        url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
        if source_name:
            stem = Path(source_name).stem
            inferred_name = f"{stem}-{url_hash}{suffix}"
        else:
            inferred_name = f"{url_hash}{suffix}"
    destination = cache_root / inferred_name
    if destination.exists():
        return destination.as_posix()

    with requests.get(url, timeout=timeout_seconds, stream=True) as response:
        response.raise_for_status()
        with destination.open("wb") as output:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    output.write(chunk)
    return destination.as_posix()


def create_directory_bundle(source_dir: Any, destination_archive: Any) -> str:
    source = Path(str(source_dir)).expanduser().resolve()
    if not source.is_dir():
        raise ValueError(f"directory bundle source must be a directory: {source}")

    archive_path = Path(str(destination_archive)).expanduser().resolve()
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(DIRECTORY_BUNDLE_MARKER, "1")
        for item in sorted(source.rglob("*")):
            if item.is_file():
                archive.write(item, arcname=item.relative_to(source).as_posix())
    return archive_path.as_posix()


def is_directory_bundle(archive_path: Any) -> bool:
    path = Path(str(archive_path)).expanduser().resolve()
    if not path.is_file() or not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path, "r") as archive:
        return DIRECTORY_BUNDLE_MARKER in archive.namelist()


def extract_directory_bundle(archive_path: Any, destination_dir: Any) -> str:
    archive_file = Path(str(archive_path)).expanduser().resolve()
    destination = Path(str(destination_dir)).expanduser().resolve()
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_file, "r") as archive:
        archive.extractall(destination)
    marker = destination / DIRECTORY_BUNDLE_MARKER
    if marker.exists():
        marker.unlink()
    return destination.as_posix()
