from __future__ import annotations

from pathlib import Path

import pytest

from src.service.job_state_store import build_job_state_store, resolve_job_store_config


def _store_config(tmp_path: Path) -> dict:
    return {
        "job_store": {
            "enabled": True,
            "backend": "filesystem",
            "root_dir": "./artifacts/job_store",
            "index": {
                "root_dir": "./artifacts/job_store/index",
                "shard_count": 8,
                "authoritative": True,
            },
        }
    }


def _minio_store_config(tmp_path: Path) -> dict:
    return {
        "job_store": {
            "enabled": True,
            "backend": "minio",
            "bucket": "job-store-bucket",
            "root_dir": "rayexp/job-store",
            "local_cache_dir": "./artifacts/cache/job_store",
            "s3": {
                "endpoint_url": "http://127.0.0.1:9000",
                "access_key_id": "minioadmin",
                "secret_access_key": "minioadmin",
                "region_name": "us-east-1",
                "addressing_style": "path",
                "verify_ssl": False,
            },
            "index": {
                "root_dir": "rayexp/job-store/index",
                "shard_count": 8,
                "authoritative": True,
            },
        }
    }


class _FakeObjectClient:
    def __init__(self):
        self.objects = {}

    def upload_file(self, local_path, bucket, key):
        self.objects[(str(bucket), str(key))] = Path(local_path).read_text(encoding="utf-8")
        return {"uri": f"s3://{bucket}/{key}"}

    def download_file(self, bucket, key, destination):
        bucket_key = (str(bucket), str(key))
        if bucket_key not in self.objects:
            raise FileNotFoundError(f"missing object: {bucket_key}")
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(self.objects[bucket_key], encoding="utf-8")
        return destination

    def list_objects(self, bucket, *, prefix="", max_items=None):
        prefix_text = str(prefix or "").strip("/")
        items = []
        for (bucket_name, key), value in sorted(self.objects.items()):
            if bucket_name != str(bucket):
                continue
            if prefix_text and not str(key).startswith(prefix_text):
                continue
            items.append(
                {
                    "bucket": bucket_name,
                    "key": key,
                    "uri": f"s3://{bucket_name}/{key}",
                    "size": len(value.encode("utf-8")),
                    "last_modified": "2026-04-10T00:00:00Z",
                }
            )
            if max_items is not None and len(items) >= int(max_items):
                break
        return items

    def delete_object(self, bucket, key):
        self.objects.pop((str(bucket), str(key)), None)
        return {"deleted": True}


def test_job_state_store_resolves_project_relative_paths(tmp_path: Path):
    resolved = resolve_job_store_config(_store_config(tmp_path), project_root=tmp_path)

    assert resolved is not None
    assert resolved["root_dir"] == (tmp_path / "artifacts" / "job_store").resolve().as_posix()
    assert resolved["index"]["root_dir"] == (tmp_path / "artifacts" / "job_store" / "index").resolve().as_posix()


def test_job_state_store_can_persist_and_query_snapshots_and_logs(tmp_path: Path):
    store = build_job_state_store(_store_config(tmp_path), project_root=tmp_path)
    assert store is not None

    snapshot = {
        "job_id": "abc12300000000000000000000000001",
        "task": "train",
        "status": "running",
        "message": "job running",
        "created_at": "2026-04-09T00:00:00+00:00",
        "updated_at": "2026-04-09T00:00:01+00:00",
        "completed_iterations": 2,
        "total_iterations": 10,
        "progress_percent": 20.0,
    }
    store.persist_snapshot(snapshot)
    store.append_log(snapshot["job_id"], {"time": "2026-04-09T00:00:01+00:00", "stage": "running", "message": "ok"})

    loaded = store.get_snapshot("abc12300000000000000000000000001")
    prefixed = store.get_snapshot("abc123000000000000000000000000")
    logs = store.get_logs(snapshot["job_id"], tail=20)
    listing = store.list_jobs(status="running", limit=10, offset=0)

    assert loaded["job_id"] == snapshot["job_id"]
    assert prefixed["job_id"] == snapshot["job_id"]
    assert logs["items"][0]["message"] == "ok"
    assert listing[0]["job_id"] == snapshot["job_id"]
    assert listing[0]["progress_percent"] == 20.0


def test_job_state_store_rejects_ambiguous_prefixes(tmp_path: Path):
    store = build_job_state_store(_store_config(tmp_path), project_root=tmp_path)
    assert store is not None

    for suffix in ["01", "02"]:
        store.persist_snapshot(
            {
                "job_id": f"abc123000000000000000000000000{suffix}",
                "task": "train",
                "status": "submitted",
                "message": "queued",
                "created_at": "2026-04-09T00:00:00+00:00",
                "updated_at": "2026-04-09T00:00:00+00:00",
            }
        )

    with pytest.raises(KeyError) as exc_info:
        store.get_snapshot("abc123")

    assert "job_id prefix is ambiguous" in str(exc_info.value)


def test_job_state_store_supports_minio_backend(monkeypatch, tmp_path: Path):
    from src.service import job_state_store as job_state_store_module

    fake_client = _FakeObjectClient()
    monkeypatch.setattr(
        job_state_store_module.ObjectStorageClient,
        "from_storage_config",
        lambda cfg: fake_client,
    )

    resolved = resolve_job_store_config(_minio_store_config(tmp_path), project_root=tmp_path)
    assert resolved is not None
    assert resolved["backend"] == "minio"
    assert resolved["root_dir"] == "s3://job-store-bucket/rayexp/job-store"
    assert resolved["index"]["root_dir"] == "s3://job-store-bucket/rayexp/job-store/index"

    store = build_job_state_store(_minio_store_config(tmp_path), project_root=tmp_path)
    assert store is not None

    snapshot = {
        "job_id": "miniojob000000000000000000000000001",
        "task": "train",
        "status": "running",
        "message": "job running",
        "created_at": "2026-04-10T00:00:00+00:00",
        "updated_at": "2026-04-10T00:00:01+00:00",
        "completed_iterations": 1,
        "total_iterations": 4,
        "progress_percent": 25.0,
    }
    store.persist_snapshot(snapshot)
    store.append_log(snapshot["job_id"], {"time": "2026-04-10T00:00:01+00:00", "stage": "running", "message": "ok"})

    loaded = store.get_snapshot(snapshot["job_id"])
    prefixed = store.get_snapshot("miniojob000000000000000000000000")
    logs = store.get_logs(snapshot["job_id"])
    listing = store.list_jobs(status="running")

    assert loaded["job_id"] == snapshot["job_id"]
    assert prefixed["job_id"] == snapshot["job_id"]
    assert logs["items"][0]["message"] == "ok"
    assert listing[0]["job_id"] == snapshot["job_id"]


def test_job_state_store_supports_resolved_minio_config(monkeypatch, tmp_path: Path):
    from src.service import job_state_store as job_state_store_module

    fake_client = _FakeObjectClient()
    monkeypatch.setattr(
        job_state_store_module.ObjectStorageClient,
        "from_storage_config",
        lambda cfg: fake_client,
    )

    resolved = resolve_job_store_config(_minio_store_config(tmp_path), project_root=tmp_path)
    assert resolved is not None

    store = build_job_state_store({"job_store": resolved}, project_root=tmp_path)
    assert store is not None
    assert store.signature()["index_root_dir"] == "s3://job-store-bucket/rayexp/job-store/index"

    snapshot = {
        "job_id": "resolvedminio000000000000000000000001",
        "task": "train",
        "status": "running",
        "message": "job running",
        "created_at": "2026-04-10T00:00:00+00:00",
        "updated_at": "2026-04-10T00:00:01+00:00",
        "completed_iterations": 2,
        "total_iterations": 8,
        "progress_percent": 25.0,
    }
    store.persist_snapshot(snapshot)

    loaded = store.get_snapshot(snapshot["job_id"])
    assert loaded["job_id"] == snapshot["job_id"]
