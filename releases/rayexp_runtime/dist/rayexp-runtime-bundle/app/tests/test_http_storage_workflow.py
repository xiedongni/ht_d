from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import pytest

from tests.framework import build_tiny_training_config, wait_for_job_status


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextmanager
def _run_file_server(tmp_path: Path):
    port = _find_free_port()
    log_path = tmp_path / "file_server.log"
    project_root = Path(__file__).resolve().parents[1]
    file_root = tmp_path / "root"
    tmp_path.mkdir(parents=True, exist_ok=True)

    base_env = os.environ.copy()
    existing_pythonpath = base_env.get("PYTHONPATH", "")
    pythonpath_parts = [project_root.as_posix()]
    if existing_pythonpath:
        pythonpath_parts.append(existing_pythonpath)
    base_env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)
    base_env["FILE_SERVER_ROOT"] = file_root.as_posix()
    base_url = f"http://127.0.0.1:{port}"

    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "dockers.file_server.app:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=project_root,
            env=base_env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )

    deadline = time.time() + 30.0
    last_error = None
    try:
        while time.time() < deadline:
            if process.poll() is not None:
                logs = log_path.read_text(encoding="utf-8")
                raise AssertionError(f"file server exited before becoming ready\n{logs}")
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=1.0) as response:
                    if response.status == 200:
                        yield base_url, file_root
                        return
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last_error = exc
            time.sleep(0.2)

        logs = log_path.read_text(encoding="utf-8")
        raise AssertionError(f"file server did not become ready: {last_error}\n{logs}")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


def _build_http_storage_config(tmp_path: Path, base_url: str, *, task: str) -> dict:
    config = build_tiny_training_config(tmp_path / task, task=task)
    config["storage"] = {
        "enabled": True,
        "backend": "http_file_server",
        "root_dir": "rayrl-http-storage",
        "local_cache_dir": (tmp_path / "local_cache").as_posix(),
        "file_server": {
            "base_url": base_url,
        },
    }
    return config


@pytest.mark.integration
def test_job_service_can_train_and_evaluate_with_http_file_storage(job_client, tmp_workspace: Path):
    with _run_file_server(tmp_workspace / "file_server") as (base_url, server_root):
        train_config = _build_http_storage_config(tmp_workspace, base_url, task="train")
        train_submission = job_client.submit_job(train_config)
        train_job_id = train_submission["job_id"]

        train_finished = wait_for_job_status(job_client, train_job_id, {"succeeded"})
        train_result = train_finished.result
        assert train_result is not None
        assert train_result["train_success"] is True
        assert train_result["model_path"].startswith(f"{base_url}/files/download?")
        assert train_result["checkpoint_path"] == train_result["model_path"]
        assert train_result["artifact_index_path"].startswith(f"{base_url}/files/download?")

        train_task_root = server_root / "rayrl-http-storage" / "jobs" / train_job_id / "train"
        train_model_path = train_task_root / "checkpoints" / "model.zip"
        train_service_log = train_task_root / "logs" / "service" / "train.log"
        train_coordinator_log = train_task_root / "logs" / "coordinator" / "training.log"
        train_index_path = train_task_root / "artifact_index.json"

        assert train_model_path.exists()
        assert train_service_log.exists()
        assert train_coordinator_log.exists()
        assert train_index_path.exists()

        train_index = json.loads(train_index_path.read_text(encoding="utf-8"))
        assert train_index["storage"]["backend"] == "http_file_server"
        assert train_index["artifacts"]["modelPath"] == train_result["model_path"]
        assert train_index["artifacts"]["serviceLogPath"].startswith(f"{base_url}/files/download?")
        assert train_index["config"]["submitted"]["task"] == "train"
        assert train_index["config"]["effective"]["training"]["framework"] == "torch"
        assert train_index["config"]["resolvedRuntime"]["training"]["training_kwargs"]["train_batch_size"] > 0

        eval_config = _build_http_storage_config(tmp_workspace, base_url, task="evaluate")
        eval_config["model_path"] = train_result["model_path"]
        eval_submission = job_client.submit_job(eval_config)
        eval_job_id = eval_submission["job_id"]

        eval_finished = wait_for_job_status(job_client, eval_job_id, {"succeeded"})
        eval_result = eval_finished.result
        assert eval_result is not None
        assert eval_result["mean_reward"] is not None
        assert eval_result["model_path"] == train_result["model_path"]
        assert eval_result["output_path"].startswith(f"{base_url}/files/download?")
        assert eval_result["artifact_index_path"].startswith(f"{base_url}/files/download?")

        eval_task_root = server_root / "rayrl-http-storage" / "jobs" / eval_job_id / "evaluate"
        eval_service_log = eval_task_root / "logs" / "service" / "evaluate.log"
        eval_coordinator_log = eval_task_root / "logs" / "coordinator" / "training.log"
        eval_results_path = eval_task_root / "evaluation" / "evaluation_results.json"
        eval_index_path = eval_task_root / "artifact_index.json"

        assert eval_service_log.exists()
        assert eval_coordinator_log.exists()
        assert eval_results_path.exists()
        assert eval_index_path.exists()

        eval_index = json.loads(eval_index_path.read_text(encoding="utf-8"))
        assert eval_index["artifacts"]["evaluationResultsPath"] == eval_result["output_path"]
        assert eval_index["source"]["modelPath"] == train_result["model_path"]
        assert eval_index["config"]["submitted"]["task"] == "evaluate"
        assert eval_index["config"]["effective"]["evaluation"]["num_episodes"] == 2
        assert eval_index["config"]["resolvedRuntime"]["training"]["training_kwargs"]["train_batch_size"] > 0
