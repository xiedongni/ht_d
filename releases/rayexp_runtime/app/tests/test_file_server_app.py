from __future__ import annotations

import importlib
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient


def _build_client(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("FILE_SERVER_ROOT", str(tmp_path))
    module = importlib.import_module("dockers.file_server.app")
    module = importlib.reload(module)
    return TestClient(module.app), module


def test_file_server_health_root_and_text_workflow(tmp_path: Path, monkeypatch):
    client, module = _build_client(tmp_path, monkeypatch)
    with client:
        health_response = client.get("/health")
        assert health_response.status_code == 200
        assert health_response.json()["data"]["rootDir"] == str(tmp_path)

        root_response = client.get("/files/root")
        assert root_response.status_code == 200
        assert root_response.json()["data"]["rootDir"] == str(tmp_path)

        write_response = client.post(
            "/files/write-text",
            json={"path": "jobs/demo-run/result.json", "content": '{"status":"ok"}', "encoding": "utf-8"},
        )
        assert write_response.status_code == 200
        assert (tmp_path / "jobs" / "demo-run" / "result.json").exists()

        list_response = client.post("/files/list", json={"path": "jobs"})
        assert list_response.status_code == 200
        assert list_response.json()["data"]["relativePath"] == "jobs"

        read_response = client.post("/files/read-text", json={"path": "jobs/demo-run/result.json"})
        assert read_response.status_code == 200
        assert read_response.json()["data"]["content"] == '{"status":"ok"}'

        download_response = client.get("/files/download", params={"path": "jobs/demo-run/result.json"})
        assert download_response.status_code == 200
        assert download_response.text == '{"status":"ok"}'

        assert module.FILE_SERVER_ROOT == tmp_path


def test_file_server_upload_delete_and_validation(tmp_path: Path, monkeypatch):
    client, _ = _build_client(tmp_path, monkeypatch)
    with client:
        upload_response = client.post(
            "/files/upload",
            data={"path": "uploads/model.bin"},
            files={"file": ("model.bin", b"abc123", "application/octet-stream")},
        )
        assert upload_response.status_code == 200
        assert upload_response.json()["data"]["sizeBytes"] == 6

        list_response = client.post("/files/list", json={"path": "uploads"})
        assert list_response.status_code == 200
        assert list_response.json()["data"]["count"] == 1

        delete_response = client.delete("/files/delete", params={"path": "uploads/model.bin"})
        assert delete_response.status_code == 200
        assert not (tmp_path / "uploads" / "model.bin").exists()

        escape_response = client.post("/files/list", json={"path": "../../etc"})
        assert escape_response.status_code == 400
        assert escape_response.json()["detail"]["type"] == "validation_error"


def test_file_server_mount_and_unmount_errors_are_detailed(tmp_path: Path, monkeypatch):
    client, module = _build_client(tmp_path, monkeypatch)

    def _raise_mount(**_: object):
        exc = subprocess.CalledProcessError(
            returncode=32,
            cmd=["mount", "-t", "nfs", "192.168.99.242:/HT", str(tmp_path)],
            output="",
            stderr="permission denied",
        )
        exc.stdout = ""
        exc.stderr = "permission denied"
        raise exc

    def _raise_umount(**_: object):
        exc = subprocess.CalledProcessError(
            returncode=32,
            cmd=["umount", str(tmp_path)],
            output="",
            stderr="not mounted",
        )
        exc.stdout = ""
        exc.stderr = "not mounted"
        raise exc

    with client:
        monkeypatch.setattr(module, "mount_nfs_share", _raise_mount)
        mount_response = client.post(
            "/files/mount-nfs",
            json={"server": "192.168.99.242", "export_path": "/HT", "mount_point": str(tmp_path), "port": 2050},
        )
        assert mount_response.status_code == 500
        assert mount_response.json()["detail"]["type"] == "nfs_mount_error"
        assert mount_response.json()["detail"]["stderr"] == "permission denied"
        assert "hint" in mount_response.json()["detail"]

        monkeypatch.setattr(module, "unmount_nfs_share", _raise_umount)
        unmount_response = client.post("/files/unmount-nfs", json={"mount_point": str(tmp_path)})
        assert unmount_response.status_code == 500
        assert unmount_response.json()["detail"]["type"] == "nfs_unmount_error"
        assert unmount_response.json()["detail"]["stderr"] == "not mounted"
