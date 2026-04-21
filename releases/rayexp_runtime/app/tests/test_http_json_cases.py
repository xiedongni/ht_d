from __future__ import annotations

from contextlib import ExitStack
import os
from pathlib import Path
import time
from typing import Iterator

import pytest

import src.http_service as http_service
import src.ray_manager as rm
from src.http_file_storage import HTTPFileStorageClient
from src.service import get_job_service_client
from tests.http_json_runner import HttpJsonCaseRunner, build_requests_session, load_http_json_case, run_http_service
from tests.remote_workspace_support import build_remote_workspace_root
from tests.test_http_storage_workflow import _run_file_server


CASE_ROOT = Path(__file__).resolve().parent / "http_cases" / "cases"
CASE_PATHS = sorted(CASE_ROOT.glob("*.json"))


def _prepare_case_context(tmp_path: Path) -> dict:
    external_base_url = str(os.environ.get("RAYRL_HTTP_BASE_URL", "")).strip().rstrip("/")
    using_external_service = bool(external_base_url)

    browse_root = tmp_path / "browse_root"
    subdir = browse_root / "subdir"
    hidden = browse_root / ".hidden"
    file_path = browse_root / "example.txt"
    subdir.mkdir(parents=True, exist_ok=True)
    hidden.write_text("secret", encoding="utf-8")
    file_path.write_text("hello", encoding="utf-8")

    return {
        "tmp_dir": tmp_path.as_posix(),
        "base_url": external_base_url,
        "using_external_service": using_external_service,
        "using_embedded_service": not using_external_service,
        "browse_root": browse_root.as_posix(),
        "browse_root_uri": browse_root.resolve().as_uri(),
        "network_browse_root": f"//{browse_root.resolve().as_posix().lstrip('/')}",
        "missing_job_id": "missing-job-id",
        "mock_nfs_server": "192.168.99.242",
        "mock_nfs_export_path": "/shared/jobs",
        "mock_nfs_mount_point": (tmp_path / "mnt" / "rayrl_nfs").as_posix(),
        "mock_ray_address": "ray://192.168.99.242:10001",
        "expected_nfs_mount_count": 0 if using_external_service else 1,
        "expect_mock_nfs_details": not using_external_service,
        "enable_nfs_mutation_tests": not using_external_service,
        "remote_workspace_remote_path": "workspaces/http_json_custom_runtime",
        "remote_workspace_storage_root": "http-json-remote-workspace",
    }


@pytest.fixture()
def http_json_case_env(tmp_path: Path, monkeypatch) -> Iterator[dict]:
    context = _prepare_case_context(tmp_path)
    external_base_url = context["base_url"]

    workspace_root = build_remote_workspace_root(tmp_path / "http_json_remote_workspace")

    with ExitStack() as stack:
        file_server_base_url, file_server_root = stack.enter_context(_run_file_server(tmp_path / "http_json_file_server"))
        HTTPFileStorageClient(file_server_base_url).upload_tree(workspace_root, context["remote_workspace_remote_path"])
        context["file_server_base_url"] = file_server_base_url
        context["file_server_root"] = file_server_root.as_posix()

        if external_base_url:
            session = build_requests_session()
            try:
                yield {"base_url": external_base_url, "session": session, "context": context}
            finally:
                session.close()
            return

        mock_mount_point = context["mock_nfs_mount_point"]
        mock_source = f"{context['mock_nfs_server']}:{context['mock_nfs_export_path']}"

        def fake_list_nfs_mounts():
            return {
                "count": 1,
                "items": [
                    {
                        "source": mock_source,
                        "mountPoint": mock_mount_point,
                        "fsType": "nfs",
                        "server": context["mock_nfs_server"],
                        "exportPath": context["mock_nfs_export_path"],
                        "options": ["rw", "port=2050", "mountport=2050"],
                    }
                ],
            }

        def fake_mount_nfs_share(**kwargs):
            return {
                "mounted": True,
                "source": f"{kwargs.get('server')}:{kwargs.get('export_path')}",
                "mountPoint": str(kwargs.get("mount_point")),
                "fsType": str(kwargs.get("fs_type", "nfs")),
                "options": list(kwargs.get("options") or []),
                "command": ["mount", "-t", str(kwargs.get("fs_type", "nfs"))],
                "stdout": "mounted",
                "stderr": "",
                "mounts": fake_list_nfs_mounts(),
            }

        def fake_unmount_nfs_share(**kwargs):
            return {
                "unmounted": True,
                "mountPoint": str(kwargs.get("mount_point")),
                "lazy": bool(kwargs.get("lazy", False)),
                "force": bool(kwargs.get("force", False)),
                "command": ["umount", str(kwargs.get("mount_point"))],
                "stdout": "unmounted",
                "stderr": "",
                "mounts": {"count": 0, "items": []},
            }

        def fake_delete_manager_actor(ray_address=None, config=None):
            del config
            return {
                "name": "rayrl_job_manager",
                "namespace": "rayrl_service",
                "found": False,
                "deleted": False,
                "ray_address": ray_address,
            }

        original_submit_job = http_service._submit_job

        def delayed_submit_job(payload, task=None):
            delay_seconds = 0.0
            if isinstance(payload, dict):
                service_cfg = payload.get("service", {}) if isinstance(payload.get("service"), dict) else {}
                delay_seconds = float(service_cfg.get("test_submit_delay_seconds", 0.0) or 0.0)
                raw_config = payload.get("config") if "config" in payload else payload
                if isinstance(raw_config, dict):
                    raw_service_cfg = (
                        raw_config.get("service", {}) if isinstance(raw_config.get("service"), dict) else {}
                    )
                    delay_seconds = float(raw_service_cfg.get("test_submit_delay_seconds", delay_seconds) or delay_seconds)
            if task == "evaluate" and delay_seconds > 0:
                time.sleep(delay_seconds)
            return original_submit_job(payload, task=task)

        monkeypatch.setattr(http_service, "list_nfs_mounts", fake_list_nfs_mounts)
        monkeypatch.setattr(http_service, "mount_nfs_share", fake_mount_nfs_share)
        monkeypatch.setattr(http_service, "unmount_nfs_share", fake_unmount_nfs_share)
        monkeypatch.setattr(http_service, "delete_manager_actor", fake_delete_manager_actor)
        monkeypatch.setattr(http_service, "_submit_job", delayed_submit_job)

        rm.close_ray()
        with run_http_service(http_service.app) as base_url:
            session = build_requests_session()
            context["base_url"] = base_url
            try:
                yield {"base_url": base_url, "session": session, "context": context}
            finally:
                session.close()
                try:
                    client = get_job_service_client(ray_address=None)
                    client.reset()
                except Exception:
                    pass
                rm.close_ray()


@pytest.mark.parametrize("case_path", CASE_PATHS, ids=lambda path: path.stem)
def test_http_json_cases(case_path: Path, http_json_case_env) -> None:
    case = load_http_json_case(case_path)
    runner = HttpJsonCaseRunner(
        base_url=http_json_case_env["base_url"],
        session=http_json_case_env["session"],
        context=http_json_case_env["context"],
    )
    runner.run_case(case)
