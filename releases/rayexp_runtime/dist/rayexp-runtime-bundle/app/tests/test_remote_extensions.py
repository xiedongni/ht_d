from __future__ import annotations

import http.server
import shutil
import socketserver
import sys
import threading
import time
import zipfile
from pathlib import Path

import src.runtime_extensions as runtime_extensions
from src.engine.auto_config import AnyModule
from src.entry_service import prepare_runtime_config, run_config
from src.http_file_storage import HTTPFileStorageClient
from tests.remote_workspace_support import build_remote_workspace_root
from tests.framework import build_tiny_training_config, wait_for_job_status
from tests.test_http_storage_workflow import _run_file_server
from tests.resource_helpers import require_min_resources


def _require_managed_job_resources() -> None:
    require_min_resources(
        min_memory_gib=2.5,
        min_cpus=2,
        reason="managed-job remote workspace tests need enough local resources to run service and Ray workers together",
    )


def _build_remote_workspace_archive(tmp_path: Path) -> Path:
    workspace_root = build_remote_workspace_root(tmp_path)
    archive_path = tmp_path / "remote_workspace.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for file_path in workspace_root.rglob("*"):
            if file_path.is_file():
                archive.write(file_path, file_path.relative_to(workspace_root))
    return archive_path


class _QuietHttpHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        del format, args


class _ThreadingHttpServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def _start_archive_server(directory: Path) -> tuple[_ThreadingHttpServer, str]:
    handler = lambda *args, **kwargs: _QuietHttpHandler(*args, directory=directory.as_posix(), **kwargs)
    server = _ThreadingHttpServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}"


def _remote_workspace_zip_config(archive_url: str) -> dict:
    return {
        "workspaces": [
            {
                "name": "remote_workspace",
                "uri": archive_url,
                "format": "zip",
                "python_paths": ["."],
                "add_to_pythonpath": True,
                "runtime_env": {"py_modules": True},
            }
        ]
    }


def _remote_workspace_directory_config(base_url: str, remote_path: str) -> dict:
    return {
        "workspaces": [
            {
                "name": "remote_workspace",
                "uri": base_url,
                "remote_path": remote_path,
                "format": "http_directory",
                "python_paths": ["."],
                "add_to_pythonpath": True,
                "runtime_env": {
                    "working_dir": True,
                    "py_modules": False,
                },
            }
        ]
    }


def _clear_remote_workspace_modules() -> None:
    for module_name in ["remote_pkg.remote_env", "remote_pkg", "vendor_lib.helpers", "vendor_lib"]:
        sys.modules.pop(module_name, None)


def test_remote_workspace_supports_anymodule_import(tmp_workspace: Path):
    archive_path = _build_remote_workspace_archive(tmp_workspace)
    server, base_url = _start_archive_server(tmp_workspace)
    try:
        _clear_remote_workspace_modules()
        config = prepare_runtime_config(
            {
                "runtime_extensions": _remote_workspace_zip_config(f"{base_url}/{archive_path.name}"),
            }
        )
        instance = AnyModule({"module": "remote_pkg.remote_env", "name": "RemoteTinyCounterEnv"})()
        obs, info = instance.reset()
        assert config["runtime_extensions"]["resolved_workspaces"]
        assert float(obs[0]) == 7.0
        assert info["source"] == "remote_workspace"
        assert info["toolOutput"] == "tool:reset"
        assert info["dllSignature"] == "demo-dll-signature"
    finally:
        server.shutdown()
        server.server_close()


def test_remote_workspace_supports_sync_training(tmp_workspace: Path):
    archive_path = _build_remote_workspace_archive(tmp_workspace)
    server, base_url = _start_archive_server(tmp_workspace)
    try:
        _clear_remote_workspace_modules()
        config = build_tiny_training_config(tmp_workspace / "sync_remote")
        config["environment"]["module"] = "remote_pkg.remote_env"
        config["environment"]["class"] = "RemoteTinyCounterEnv"
        config["runtime_extensions"] = _remote_workspace_zip_config(f"{base_url}/{archive_path.name}")

        result = run_config(config)
        assert result["result"]["train_success"] is True
    finally:
        server.shutdown()
        server.server_close()


def test_remote_workspace_supports_managed_job_training(job_client, tmp_workspace: Path):
    _require_managed_job_resources()
    archive_path = _build_remote_workspace_archive(tmp_workspace)
    server, base_url = _start_archive_server(tmp_workspace)
    try:
        _clear_remote_workspace_modules()
        config = build_tiny_training_config(tmp_workspace / "async_remote")
        config["environment"]["module"] = "remote_pkg.remote_env"
        config["environment"]["class"] = "RemoteTinyCounterEnv"
        config["runtime_extensions"] = _remote_workspace_zip_config(f"{base_url}/{archive_path.name}")

        submission = job_client.submit_job(config)
        finished = wait_for_job_status(job_client, submission["job_id"], {"succeeded"})
        assert finished.result is not None
        assert finished.result["train_success"] is True
    finally:
        server.shutdown()
        server.server_close()


def test_remote_workspace_directory_on_file_server_supports_anymodule_import(tmp_workspace: Path):
    workspace_root = build_remote_workspace_root(tmp_workspace / "file_server_directory_import")
    with _run_file_server(tmp_workspace / "real_file_server_import") as (base_url, _server_root):
        client = HTTPFileStorageClient(base_url)
        client.upload_tree(workspace_root, "workspaces/custom_runtime_bundle")

        _clear_remote_workspace_modules()
        config = prepare_runtime_config(
            {
                "runtime_extensions": _remote_workspace_directory_config(
                    base_url,
                    "workspaces/custom_runtime_bundle",
                ),
            }
        )
        instance = AnyModule({"module": "remote_pkg.remote_env", "name": "RemoteTinyCounterEnv"})()
        obs, info = instance.reset()

        assert config["runtime_extensions"]["resolved_workspaces"]
        assert float(obs[0]) == 7.0
        assert info["toolOutput"] == "tool:reset"
        assert info["dllSignature"] == "demo-dll-signature"


def test_remote_workspace_directory_on_file_server_supports_sync_training(tmp_workspace: Path):
    workspace_root = build_remote_workspace_root(tmp_workspace / "file_server_directory_sync")
    with _run_file_server(tmp_workspace / "real_file_server_sync") as (base_url, _server_root):
        client = HTTPFileStorageClient(base_url)
        client.upload_tree(workspace_root, "workspaces/custom_runtime_bundle")

        _clear_remote_workspace_modules()
        config = build_tiny_training_config(tmp_workspace / "sync_remote_file_server")
        config["environment"]["module"] = "remote_pkg.remote_env"
        config["environment"]["class"] = "RemoteTinyCounterEnv"
        config["runtime_extensions"] = _remote_workspace_directory_config(
            base_url,
            "workspaces/custom_runtime_bundle",
        )

        result = run_config(config)
        assert result["result"]["train_success"] is True


def test_remote_workspace_directory_on_file_server_supports_managed_job_training(job_client, tmp_workspace: Path):
    _require_managed_job_resources()
    workspace_root = build_remote_workspace_root(tmp_workspace / "file_server_directory_job")
    with _run_file_server(tmp_workspace / "real_file_server_job") as (base_url, _server_root):
        client = HTTPFileStorageClient(base_url)
        client.upload_tree(workspace_root, "workspaces/custom_runtime_bundle")

        _clear_remote_workspace_modules()
        config = build_tiny_training_config(tmp_workspace / "async_remote_file_server")
        config["environment"]["module"] = "remote_pkg.remote_env"
        config["environment"]["class"] = "RemoteTinyCounterEnv"
        config["runtime_extensions"] = _remote_workspace_directory_config(
            base_url,
            "workspaces/custom_runtime_bundle",
        )

        submission = job_client.submit_job(config)
        finished = wait_for_job_status(job_client, submission["job_id"], {"succeeded"})
        assert finished.result is not None
        assert finished.result["train_success"] is True


def test_local_workspace_materialization_is_atomic_under_concurrency(monkeypatch, tmp_path: Path):
    workspace_root = tmp_path / "workspace"
    module_dir = workspace_root / "src" / "demo_pkg"
    module_dir.mkdir(parents=True, exist_ok=True)
    (module_dir / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")

    cache_root = tmp_path / "cache"
    monkeypatch.setattr(runtime_extensions, "REMOTE_WORKSPACE_CACHE", cache_root)

    original_copytree = shutil.copytree
    first_copy_started = threading.Event()
    allow_copy_finish = threading.Event()

    def slow_copytree(src, dst, *args, **kwargs):
        del args, kwargs
        Path(dst).mkdir(parents=True, exist_ok=False)
        if not first_copy_started.is_set():
            first_copy_started.set()
            allow_copy_finish.wait(timeout=5)
        return original_copytree(src, dst, dirs_exist_ok=True)

    monkeypatch.setattr(runtime_extensions.shutil, "copytree", slow_copytree)

    descriptor = {
        "name": "workspace",
        "uri": workspace_root.as_uri(),
        "format": "auto",
        "python_paths": ["src"],
        "add_to_pythonpath": True,
        "runtime_env": {"py_modules": True},
    }

    results = []
    errors = []

    def _worker():
        try:
            results.append(runtime_extensions.materialize_remote_workspace(descriptor))
        except Exception as exc:  # pragma: no cover - exercised on regression.
            errors.append(exc)

    thread_1 = threading.Thread(target=_worker)
    thread_2 = threading.Thread(target=_worker)
    thread_1.start()
    assert first_copy_started.wait(timeout=5)
    thread_2.start()
    time.sleep(0.1)
    allow_copy_finish.set()
    thread_1.join(timeout=5)
    thread_2.join(timeout=5)

    assert not errors
    assert len(results) == 2
    for item in results:
        local_path = Path(item["local_path"])
        assert (local_path / "src" / "demo_pkg" / "__init__.py").is_file()
        assert item["python_paths"]


def test_local_workspace_can_fall_back_to_repo_relative_path(monkeypatch, tmp_path: Path):
    packaged_repo_root = tmp_path / "packaged_repo"
    workspace_root = packaged_repo_root / "examples" / "stable_v2_demo"
    module_dir = workspace_root / "src" / "demo_pkg"
    module_dir.mkdir(parents=True, exist_ok=True)
    (module_dir / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")

    cache_root = tmp_path / "cache"
    monkeypatch.setattr(runtime_extensions, "PROJECT_ROOT", packaged_repo_root)
    monkeypatch.setattr(runtime_extensions, "REMOTE_WORKSPACE_CACHE", cache_root)

    descriptor = {
        "name": "stable_v2_demo",
        "uri": "file:///nonexistent/client/workspace/examples/stable_v2_demo",
        "repo_relative_path": "examples/stable_v2_demo",
        "format": "auto",
        "python_paths": ["src"],
        "add_to_pythonpath": True,
        "runtime_env": {"working_dir": True, "py_modules": False},
    }

    result = runtime_extensions.materialize_remote_workspace(descriptor)

    local_path = Path(result["local_path"])
    assert (local_path / "src" / "demo_pkg" / "__init__.py").is_file()
    assert result["python_path_entries"] == ["src"]


def test_local_workspace_content_change_invalidates_cache_key(monkeypatch, tmp_path: Path):
    workspace_root = tmp_path / "workspace"
    module_dir = workspace_root / "src" / "demo_pkg"
    module_dir.mkdir(parents=True, exist_ok=True)
    module_file = module_dir / "__init__.py"
    module_file.write_text("VALUE = 1\n", encoding="utf-8")

    cache_root = tmp_path / "cache"
    monkeypatch.setattr(runtime_extensions, "REMOTE_WORKSPACE_CACHE", cache_root)

    descriptor = {
        "name": "workspace",
        "uri": workspace_root.as_uri(),
        "format": "auto",
        "python_paths": ["src"],
        "add_to_pythonpath": True,
        "runtime_env": {"working_dir": True, "py_modules": False},
    }

    first = runtime_extensions.materialize_remote_workspace(descriptor)
    first_cache_key = first["cache_key"]
    first_local_path = Path(first["local_path"])
    assert (first_local_path / "src" / "demo_pkg" / "__init__.py").read_text(encoding="utf-8") == "VALUE = 1\n"

    module_file.write_text("VALUE = 2\n", encoding="utf-8")

    second = runtime_extensions.materialize_remote_workspace(descriptor)
    second_cache_key = second["cache_key"]
    second_local_path = Path(second["local_path"])

    assert second_cache_key != first_cache_key
    assert second_local_path != first_local_path
    assert (second_local_path / "src" / "demo_pkg" / "__init__.py").read_text(encoding="utf-8") == "VALUE = 2\n"
