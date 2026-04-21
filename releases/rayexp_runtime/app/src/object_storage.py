from __future__ import annotations

import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Optional
from urllib.parse import urlparse


OBJECT_STORAGE_BACKENDS = {"s3", "s3_compatible", "minio"}


def is_object_storage_backend(value: Any) -> bool:
    return str(value or "").strip().lower() in OBJECT_STORAGE_BACKENDS


def is_object_storage_uri(value: Any) -> bool:
    text = str(value or "").strip()
    if not text:
        return False
    return urlparse(text).scheme.lower() == "s3"


def normalize_object_key(path: Any) -> str:
    text = str(path or "").strip()
    if not text or text == ".":
        return ""
    return PurePosixPath("/" + text.lstrip("/")).as_posix().lstrip("/")


def join_object_key(*parts: Any) -> str:
    clean_parts = []
    for part in parts:
        text = str(part or "").strip().strip("/")
        if text and text != ".":
            clean_parts.append(text)
    if not clean_parts:
        return ""
    return PurePosixPath(*clean_parts).as_posix()


def parse_object_storage_uri(uri: Any) -> tuple[str, str]:
    text = str(uri or "").strip()
    if not is_object_storage_uri(text):
        raise ValueError(f"not an object storage URI: {text}")
    parsed = urlparse(text)
    bucket = str(parsed.netloc or "").strip()
    key = normalize_object_key(parsed.path)
    if not bucket:
        raise ValueError(f"object storage URI bucket is empty: {text}")
    return bucket, key


def build_object_storage_uri(bucket: Any, key: Any = "") -> str:
    bucket_text = str(bucket or "").strip()
    if not bucket_text:
        raise ValueError("object storage bucket is required")
    normalized_key = normalize_object_key(key)
    if not normalized_key:
        return f"s3://{bucket_text}"
    return f"s3://{bucket_text}/{normalized_key}"


def _resolve_object_storage_credentials(storage_cfg: Dict[str, Any]) -> Dict[str, Any]:
    s3_cfg = storage_cfg.get("s3", {}) if isinstance(storage_cfg.get("s3"), dict) else {}
    verify_ssl = s3_cfg.get("verify_ssl", storage_cfg.get("verify_ssl", True))
    if isinstance(verify_ssl, str):
        verify_ssl = verify_ssl.strip().lower() not in {"0", "false", "no", "off"}
    return {
        "endpoint_url": s3_cfg.get("endpoint_url") or storage_cfg.get("endpoint_url"),
        "access_key_id": (
            s3_cfg.get("access_key_id")
            or s3_cfg.get("aws_access_key_id")
            or s3_cfg.get("access_key")
            or storage_cfg.get("access_key_id")
            or storage_cfg.get("aws_access_key_id")
            or storage_cfg.get("access_key")
        ),
        "secret_access_key": (
            s3_cfg.get("secret_access_key")
            or s3_cfg.get("aws_secret_access_key")
            or s3_cfg.get("secret_key")
            or storage_cfg.get("secret_access_key")
            or storage_cfg.get("aws_secret_access_key")
            or storage_cfg.get("secret_key")
        ),
        "session_token": s3_cfg.get("session_token") or storage_cfg.get("session_token"),
        "region_name": s3_cfg.get("region_name") or storage_cfg.get("region_name") or "us-east-1",
        "verify_ssl": bool(verify_ssl),
        "addressing_style": s3_cfg.get("addressing_style") or storage_cfg.get("addressing_style") or "path",
        "presign_expiration_s": int(s3_cfg.get("presign_expiration_s") or storage_cfg.get("presign_expiration_s") or 604800),
    }


class ObjectStorageClient:
    def __init__(
        self,
        *,
        endpoint_url: Any = None,
        access_key_id: Any = None,
        secret_access_key: Any = None,
        session_token: Any = None,
        region_name: Any = "us-east-1",
        verify_ssl: bool = True,
        addressing_style: str = "path",
        presign_expiration_s: int = 604800,
    ) -> None:
        self.endpoint_url = str(endpoint_url or "").strip() or None
        self.access_key_id = str(access_key_id or "").strip() or None
        self.secret_access_key = str(secret_access_key or "").strip() or None
        self.session_token = str(session_token or "").strip() or None
        self.region_name = str(region_name or "us-east-1").strip() or "us-east-1"
        self.verify_ssl = bool(verify_ssl)
        self.addressing_style = str(addressing_style or "path").strip() or "path"
        self.presign_expiration_s = max(1, int(presign_expiration_s))
        self._client = None

    @classmethod
    def from_storage_config(cls, storage_cfg: Dict[str, Any]) -> "ObjectStorageClient":
        kwargs = _resolve_object_storage_credentials(storage_cfg)
        return cls(**kwargs)

    def _build_client(self):
        try:
            import boto3
            from botocore.client import Config
        except Exception as exc:
            raise RuntimeError(
                "boto3 is required for object storage backends. Install boto3/botocore in the active environment."
            ) from exc
        return boto3.client(
            "s3",
            endpoint_url=self.endpoint_url,
            aws_access_key_id=self.access_key_id,
            aws_secret_access_key=self.secret_access_key,
            aws_session_token=self.session_token,
            region_name=self.region_name,
            verify=self.verify_ssl,
            config=Config(signature_version="s3v4", s3={"addressing_style": self.addressing_style}),
        )

    @property
    def client(self):
        if self._client is None:
            self._client = self._build_client()
        return self._client

    def upload_file(self, local_path: Any, bucket: Any, key: Any) -> Dict[str, Any]:
        source = Path(str(local_path)).expanduser().resolve()
        if not source.exists():
            raise FileNotFoundError(f"local upload source not found: {source}")
        bucket_text = str(bucket or "").strip()
        key_text = normalize_object_key(key)
        if not bucket_text or not key_text:
            raise ValueError("object storage upload requires bucket and key")
        self.client.upload_file(source.as_posix(), bucket_text, key_text)
        return {
            "bucket": bucket_text,
            "key": key_text,
            "uri": build_object_storage_uri(bucket_text, key_text),
        }

    def download_file(self, bucket: Any, key: Any, destination: Any) -> Path:
        bucket_text = str(bucket or "").strip()
        key_text = normalize_object_key(key)
        if not bucket_text or not key_text:
            raise ValueError("object storage download requires bucket and key")
        target = Path(str(destination)).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        self.client.download_file(bucket_text, key_text, target.as_posix())
        return target

    def list_objects(self, bucket: Any, *, prefix: Any = "", max_items: Optional[int] = None) -> list[Dict[str, Any]]:
        bucket_text = str(bucket or "").strip()
        if not bucket_text:
            raise ValueError("object storage list requires bucket")
        prefix_text = normalize_object_key(prefix)
        paginator = self.client.get_paginator("list_objects_v2")
        page_iterator = paginator.paginate(Bucket=bucket_text, Prefix=prefix_text)
        items: list[Dict[str, Any]] = []
        for page in page_iterator:
            for entry in page.get("Contents", []) or []:
                key = normalize_object_key(entry.get("Key"))
                if not key:
                    continue
                items.append(
                    {
                        "bucket": bucket_text,
                        "key": key,
                        "uri": build_object_storage_uri(bucket_text, key),
                        "size": int(entry.get("Size", 0)),
                        "last_modified": None if entry.get("LastModified") is None else str(entry.get("LastModified")),
                    }
                )
                if max_items is not None and len(items) >= int(max_items):
                    return items
        return items

    def presign_get_url(self, bucket: Any, key: Any, *, expires_in: Optional[int] = None) -> str:
        bucket_text = str(bucket or "").strip()
        key_text = normalize_object_key(key)
        if not bucket_text or not key_text:
            raise ValueError("object storage presign requires bucket and key")
        return str(
            self.client.generate_presigned_url(
                "get_object",
                Params={"Bucket": bucket_text, "Key": key_text},
                ExpiresIn=int(expires_in or self.presign_expiration_s),
            )
        )

    def delete_object(self, bucket: Any, key: Any) -> Dict[str, Any]:
        bucket_text = str(bucket or "").strip()
        key_text = normalize_object_key(key)
        if not bucket_text or not key_text:
            raise ValueError("object storage delete requires bucket and key")
        self.client.delete_object(Bucket=bucket_text, Key=key_text)
        return {
            "bucket": bucket_text,
            "key": key_text,
            "uri": build_object_storage_uri(bucket_text, key_text),
            "deleted": True,
        }


def materialize_object_storage_artifact(
    source_uri: Any,
    *,
    storage_cfg: Dict[str, Any],
    cache_dir: Any = None,
    filename: Optional[str] = None,
) -> str:
    bucket, key = parse_object_storage_uri(source_uri)
    cache_root_raw = cache_dir or (Path(tempfile.gettempdir()) / "rayexp_object_storage_downloads")
    cache_root = Path(str(cache_root_raw)).expanduser().resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    target_name = filename or (Path(key).name if key else "artifact.bin")
    target = cache_root / target_name
    client = ObjectStorageClient.from_storage_config(storage_cfg)
    return client.download_file(bucket, key, target).as_posix()
