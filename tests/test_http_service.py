from __future__ import annotations

import copy
import gzip
import json
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import src.file_browser as file_browser
import src.http_service as http_service
import src.ray_manager as ray_manager
import src.service.ray_job_manager as ray_job_manager
from src.file_browser import mount_nfs_share, parse_mounts_text, unmount_nfs_share
from src.entry_service import build_experiment_config_record
from tests.framework import (
    ServiceHttpClient,
    build_tiny_training_config,
    wait_for_job_status,
    with_iteration_sleep,
)
from tests.test_http_storage_workflow import _run_file_server


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextmanager
def _run_http_service(tmp_path: Path):
    port = _find_free_port()
    log_path = tmp_path / "http_service.log"
    project_root = Path(__file__).resolve().parents[1]

    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "src.http_service:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            cwd=project_root,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 30.0
    last_error = None
    ready = False
    try:
        while time.time() < deadline:
            if process.poll() is not None:
                logs = log_path.read_text(encoding="utf-8")
                raise AssertionError(f"HTTP service exited before becoming ready.\n{logs}")
            try:
                with urllib.request.urlopen(f"{base_url}/health", timeout=1.0) as response:
                    if response.status == 200:
                        ready = True
                        break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last_error = exc
            time.sleep(0.2)

        if not ready:
            logs = log_path.read_text(encoding="utf-8")
            raise AssertionError(f"HTTP service did not become ready: {last_error}\n{logs}")

        yield base_url
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


def _curl_json(*args: str) -> dict:
    result = subprocess.run(
        ["curl", "-sS", *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def _post_json_bytes(base_url: str, path: str, payload: dict, *, headers: dict | None = None) -> tuple[dict, bytes]:
    request_headers = {"Content-Type": "application/json"}
    if headers:
        request_headers.update(headers)
    request = urllib.request.Request(
        f"{base_url}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers=request_headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=10.0) as response:
        return {key.lower(): value for key, value in response.headers.items()}, response.read()


def _legacy_conflicting_payload() -> dict:
    return {
        "task": "train",
        "ray": {
            "address": "ray://192.168.99.242:10001",
            "remote": {
                "num_cpus_per_task": 1,
                "num_gpus_per_task": 0,
            },
        },
        "training": {
            "module": "src.impl.rllib_rl",
            "name": "RLlibRL",
            "algorithm": "PPO",
            "framework": "torch",
            "total_timesteps": 64,
            "n_envs": 1,
            "n_steps": 8,
            "batch_size": 8,
            "n_epochs": 1,
            "checkpoint_dir": "./checkpoints/test",
            "rllib": {
                "disable_env_checking": True,
                "num_env_runners": 1,
                "num_envs_per_env_runner": 1,
                "num_cpus_per_env_runner": 1,
                "num_gpus_per_env_runner": 0,
                "num_learners": 0,
                "num_gpus_per_learner": 0,
                "train_batch_size": 8,
                "minibatch_size": 8,
                "rollout_fragment_length": 8,
            },
        },
        "environment": {
            "module": "src.envs.ob_gym_multi_satellite",
            "class": "MultiAgentOrbitalSatelliteGraphEnv",
            "training_agent_key": "red_0",
            "multi_agent_env": True,
            "num_red": 2,
            "num_blue": 1,
            "agents": {
                "red_0": {"config_path": "configs/agents/red_agent.yaml"},
                "red_1": {"config_path": "configs/agents/red_agent.yaml"},
            },
        },
        "service": {
            "disable_train_runtime_env": True,
        },
    }


def _write_evaluation_artifact_bundle(
    task_root: Path,
    *,
    job_id: str,
    task: str,
    created_at: str,
    win_rate: float,
    success_rate: float,
    mean_reward: float,
    mean_episode_length: float,
    num_episodes: int,
    include_step_trace: bool = True,
) -> dict:
    evaluation_dir = task_root / "evaluation"
    checkpoint_dir = task_root / "checkpoints"
    service_log_dir = task_root / "logs" / "service"
    coordinator_log_dir = task_root / "logs" / "coordinator"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    service_log_dir.mkdir(parents=True, exist_ok=True)
    coordinator_log_dir.mkdir(parents=True, exist_ok=True)
    service_log_path = service_log_dir / f"{task}.log"
    coordinator_log_path = coordinator_log_dir / "training.log"
    service_log_path.write_text("service log", encoding="utf-8")
    coordinator_log_path.write_text("coordinator log", encoding="utf-8")

    step_trace_path = evaluation_dir / "evaluation_steps.jsonl"
    if include_step_trace:
        step_trace_path.write_text(
            "\n".join(
                [
                    json.dumps({"episode": 1, "step": 0, "reward": 0.1, "info": {"phase": "init"}}),
                    json.dumps({"episode": 1, "step": 1, "reward": 0.2, "info": {"phase": "track"}}),
                    json.dumps({"episode": 1, "step": 2, "reward": 1.0, "info": {"phase": "capture"}}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )

    evaluation_results_path = evaluation_dir / "evaluation_results.json"
    evaluation_results_path.write_text(
        json.dumps(
            {
                "success": True,
                "num_episodes": num_episodes,
                "mean_reward": mean_reward,
                "mean_episode_length": mean_episode_length,
                "success_rate": success_rate,
                "win_rate": win_rate,
                "step_trace_path": step_trace_path.as_posix() if include_step_trace else None,
                "step_trace": {
                    "enabled": include_step_trace,
                    "path": step_trace_path.as_posix() if include_step_trace else None,
                    "records": 3 if include_step_trace else 0,
                },
                "metrics": {
                    "win_rate": win_rate,
                    "success_rate": success_rate,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    artifact_index_path = task_root / "artifact_index.json"
    artifact_index_path.write_text(
        json.dumps(
            {
                "jobId": job_id,
                "task": task,
                "createdAt": created_at,
                "storage": {
                    "backend": "filesystem",
                    "taskRoot": task_root.as_posix(),
                },
                "artifacts": {
                    "evaluationResultsPath": evaluation_results_path.as_posix(),
                    "stepTracePath": step_trace_path.as_posix() if include_step_trace else None,
                    "modelPath": (checkpoint_dir / "model.zip").as_posix(),
                    "serviceLogPath": service_log_path.as_posix(),
                    "coordinatorLogPath": coordinator_log_path.as_posix(),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "artifact_index_path": artifact_index_path,
        "evaluation_results_path": evaluation_results_path,
        "step_trace_path": step_trace_path if include_step_trace else None,
        "task_root_path": task_root,
        "evaluation_dir_path": evaluation_dir,
        "service_log_path": service_log_path,
        "coordinator_log_path": coordinator_log_path,
    }


def test_http_service_health_and_list_endpoints(job_client):
    del job_client
    client = ServiceHttpClient()

    health_response = client.health()
    assert health_response.status_code == 200
    assert health_response.json()["data"]["status"] == "up"

    list_response = client.list_jobs()
    assert list_response.status_code == 200
    assert list_response.json()["data"]["count"] == 0


def test_http_service_project_experiment_endpoints_use_application_execution_service(monkeypatch):
    calls = []
    fake_service = type("FakeExecutionService", (), {})()

    monkeypatch.setattr(http_service, "_PROJECT_EXECUTION_SERVICE", fake_service)

    monkeypatch.setattr(http_service, "_prepare_runtime_config_lazy", lambda config: copy.deepcopy(config))

    class _DummyProjectClient:
        def submit_job(self, config):
            calls.append(("submit_job", copy.deepcopy(config)))
            return {"job_id": "job-project-001", "task": "train", "status": "submitted"}

    monkeypatch.setattr(
        http_service._PROJECT_EXECUTION_SERVICE,
        "validate_experiment",
        lambda project_dir, experiment_ref: calls.append(("validate", project_dir, experiment_ref)) or {"valid": True, "errors": [], "warnings": []},
        raising=False,
    )
    monkeypatch.setattr(
        http_service._PROJECT_EXECUTION_SERVICE,
        "render_experiment",
        lambda project_dir, experiment_ref: calls.append(("render", project_dir, experiment_ref)) or {
            "submitted_config": {"task": "train"},
            "effective_config": {"task": "train", "ray": {"address": "ray://example:10001"}},
            "resolved_runtime": {},
            "artifact_plan": {},
        },
        raising=False,
    )
    monkeypatch.setattr(
        http_service,
        "_project_job_client",
        lambda project_dir: calls.append(("project_job_client", project_dir)) or _DummyProjectClient(),
    )

    with TestClient(http_service.app) as client:
        validate_response = client.post(
            "/experiments/validate",
            json={"project_dir": "/tmp/project-demo", "experiment_ref": "experiments/train_demo.yaml"},
        )
        render_response = client.post(
            "/experiments/render",
            json={"projectDir": "/tmp/project-demo", "experimentRef": "experiments/train_demo.yaml"},
        )
        submit_response = client.post(
            "/experiments/submit",
            json={"project_dir": "/tmp/project-demo", "experiment_ref": "experiments/train_demo.yaml"},
        )
        submit_via_jobs_response = client.post(
            "/jobs/submit",
            json={"project_dir": "/tmp/project-demo", "experiment_ref": "experiments/train_demo.yaml"},
        )

    assert validate_response.status_code == 200
    assert render_response.status_code == 200
    assert submit_response.status_code == 200
    assert submit_via_jobs_response.status_code == 200
    assert submit_response.json()["data"]["job_id"] == "job-project-001"
    assert submit_via_jobs_response.json()["data"]["job_id"] == "job-project-001"
    assert calls.count(("validate", "/tmp/project-demo", "experiments/train_demo.yaml")) >= 3
    assert calls.count(("render", "/tmp/project-demo", "experiments/train_demo.yaml")) >= 2
    assert calls.count(("project_job_client", "/tmp/project-demo")) == 2
    submit_job_calls = [item for item in calls if item[0] == "submit_job"]
    assert submit_job_calls == [
        ("submit_job", {"task": "train", "ray": {"address": "ray://example:10001"}, "__prepared_job_config__": {"task": "train", "ray": {"address": "ray://example:10001"}}}),
        ("submit_job", {"task": "train", "ray": {"address": "ray://example:10001"}, "__prepared_job_config__": {"task": "train", "ray": {"address": "ray://example:10001"}}}),
    ]


def test_http_service_project_plan_endpoints_use_application_execution_service(monkeypatch):
    calls = []
    fake_service = type("FakeExecutionService", (), {})()
    monkeypatch.setattr(http_service, "_PROJECT_EXECUTION_SERVICE", fake_service)

    monkeypatch.setattr(
        http_service._PROJECT_EXECUTION_SERVICE,
        "validate_plan",
        lambda project_dir, plan_ref, plan=None, inputs=None: calls.append(
            ("validate", project_dir, plan_ref, copy.deepcopy(plan), copy.deepcopy(inputs))
        ) or {
            "valid": True,
            "errors": [],
            "warnings": [],
            "plan_name": "demo",
            "step_count": 1,
        },
        raising=False,
    )
    monkeypatch.setattr(
        http_service._PROJECT_EXECUTION_SERVICE,
        "render_plan",
        lambda project_dir, plan_ref, plan=None, inputs=None: calls.append(
            ("render", project_dir, plan_ref, copy.deepcopy(plan), copy.deepcopy(inputs))
        ) or {
            "valid": True,
            "errors": [],
            "warnings": [],
            "plan_name": "inline-demo",
            "steps": [{"id": "train"}],
        },
        raising=False,
    )
    monkeypatch.setattr(
        http_service._PROJECT_EXECUTION_SERVICE,
        "submit_plan",
        lambda project_dir, plan_ref, plan=None, inputs=None: calls.append(
            ("submit", project_dir, plan_ref, copy.deepcopy(plan), copy.deepcopy(inputs))
        ) or {
            "run_id": "plan-run-001",
            "status": "submitted",
        },
        raising=False,
    )
    monkeypatch.setattr(
        http_service._PROJECT_EXECUTION_SERVICE,
        "list_plan_runs",
        lambda project_dir, status=None, limit=100, offset=0: calls.append(("list", project_dir, status, limit, offset)) or {
            "items": [{"run_id": "plan-run-001", "status": "running"}],
            "total": 1,
        },
        raising=False,
    )
    monkeypatch.setattr(
        http_service._PROJECT_EXECUTION_SERVICE,
        "query_plan",
        lambda project_dir, plan_run_id: calls.append(("status", project_dir, plan_run_id)) or {
            "run_id": plan_run_id,
            "status": "running",
        },
        raising=False,
    )
    monkeypatch.setattr(
        http_service._PROJECT_EXECUTION_SERVICE,
        "get_plan_result",
        lambda project_dir, plan_run_id: calls.append(("result", project_dir, plan_run_id)) or {
            "run_id": plan_run_id,
            "status": "succeeded",
            "outputs": {"model_path": "/tmp/model.zip"},
        },
        raising=False,
    )
    monkeypatch.setattr(
        http_service._PROJECT_EXECUTION_SERVICE,
        "get_plan_logs",
        lambda project_dir, plan_run_id, tail=200: calls.append(("logs", project_dir, plan_run_id, tail)) or {
            "run_id": plan_run_id,
            "tail": tail,
            "items": [{"message": "plan runner started"}],
        },
        raising=False,
    )

    inline_plan = {
        "name": "inline-demo",
        "steps": [{"id": "train", "experiment_ref": "experiments/train_demo.yaml"}],
    }

    with TestClient(http_service.app) as client:
        validate_response = client.post(
            "/plans/validate",
            json={
                "project_dir": "/tmp/project-demo",
                "plan_ref": "plans/demo.yaml",
                "inputs": {"baseline_total_timesteps": 2048},
            },
        )
        render_response = client.post(
            "/plans/render",
            json={
                "projectDir": "/tmp/project-demo",
                "plan": inline_plan,
                "inputs": {"baseline_total_timesteps": 1024},
            },
        )
        run_response = client.post(
            "/plans/run",
            json={
                "project_dir": "/tmp/project-demo",
                "planDocument": inline_plan,
                "inputs": {"baseline_total_timesteps": 512},
            },
        )
        list_response = client.get(
            "/plans",
            params={"project_dir": "/tmp/project-demo", "status": "running", "limit": 10, "offset": 2},
        )
        status_response = client.get("/plans/plan-run-001", params={"project_dir": "/tmp/project-demo"})
        result_response = client.get("/plans/plan-run-001/result", params={"project_dir": "/tmp/project-demo"})
        logs_response = client.get(
            "/plans/plan-run-001/logs",
            params={"project_dir": "/tmp/project-demo", "tail": 5},
        )

    assert validate_response.status_code == 200
    assert render_response.status_code == 200
    assert run_response.status_code == 200
    assert list_response.status_code == 200
    assert status_response.status_code == 200
    assert result_response.status_code == 200
    assert logs_response.status_code == 200
    assert run_response.json()["data"]["run_id"] == "plan-run-001"
    assert result_response.json()["data"]["outputs"]["model_path"] == "/tmp/model.zip"

    assert calls == [
        ("validate", "/tmp/project-demo", "plans/demo.yaml", None, {"baseline_total_timesteps": 2048}),
        ("render", "/tmp/project-demo", None, inline_plan, {"baseline_total_timesteps": 1024}),
        ("submit", "/tmp/project-demo", None, inline_plan, {"baseline_total_timesteps": 512}),
        ("list", "/tmp/project-demo", "running", 10, 2),
        ("status", "/tmp/project-demo", "plan-run-001"),
        ("result", "/tmp/project-demo", "plan-run-001"),
        ("logs", "/tmp/project-demo", "plan-run-001", 5),
    ]


def test_http_service_project_job_endpoints_can_use_project_dir(monkeypatch):
    fake_service = type("FakeExecutionService", (), {})()
    monkeypatch.setattr(http_service, "_PROJECT_EXECUTION_SERVICE", fake_service)

    class _DummyProjectClient:
        def summarize_jobs(self, statuses=None, tasks=None):
            return {"count": 1, "active": 1, "final": 0, "by_status": {"running": 1}, "by_task": {"train": 1}}

        def list_jobs(self, statuses=None, tasks=None, limit=100, offset=0):
            return [
                type(
                    "DummyJob",
                    (),
                    {
                        "to_dict": lambda self: {
                            "job_id": "job-project-001",
                            "jobId": "job-project-001",
                            "task": "train",
                            "status": "running",
                            "message": "job running",
                            "metadata": {},
                            "completed_iterations": 0,
                            "total_iterations": 10,
                            "progress_percent": 0.0,
                            "created_at": "now",
                            "updated_at": "now",
                            "createdAt": "now",
                            "updatedAt": "now",
                        }
                    },
                )()
            ]

    monkeypatch.setattr(http_service, "_project_job_client", lambda project_dir: _DummyProjectClient())

    monkeypatch.setattr(
        http_service._PROJECT_EXECUTION_SERVICE,
        "list_jobs",
        lambda project_dir=None, filters=None: {
            "items": [{"job_id": "job-project-001", "status": "running", "task": "train"}],
            "total": 1,
        },
        raising=False,
    )
    monkeypatch.setattr(
        http_service._PROJECT_EXECUTION_SERVICE,
        "query_job",
        lambda job_id, project_dir=None: {
            "job_id": job_id,
            "jobId": job_id,
            "task": "train",
            "status": "succeeded",
            "message": "job completed",
            "progress_percent": 100.0,
        },
        raising=False,
    )
    monkeypatch.setattr(
        http_service._PROJECT_EXECUTION_SERVICE,
        "get_job_result",
        lambda job_id, project_dir=None, view="full", include_config=False: {
            "job_id": job_id,
            "jobId": job_id,
            "task": "train",
            "status": "succeeded",
            "message": "job completed",
            "summary": {"progress_percent": 100.0},
        },
        raising=False,
    )
    monkeypatch.setattr(
        http_service._PROJECT_EXECUTION_SERVICE,
        "get_job_step_trace",
        lambda job_id, project_dir=None, episode=None, start_step=None, end_step=None, limit=None: {
            "job_id": job_id,
            "records": [{"episode": 1, "step": 2}],
            "count": 1,
        },
        raising=False,
    )
    monkeypatch.setattr(
        http_service._PROJECT_EXECUTION_SERVICE,
        "cancel_job",
        lambda job_id, project_dir=None: {"job_id": job_id, "status": "canceled"},
        raising=False,
    )
    monkeypatch.setattr(
        http_service._PROJECT_EXECUTION_SERVICE,
        "get_job_logs",
        lambda job_id, project_dir=None, tail=200: {"job_id": job_id, "logs": ["line-1"], "tail": tail},
        raising=False,
    )

    with TestClient(http_service.app) as client:
        list_response = client.get("/jobs", params={"project_dir": "/tmp/project-demo"})
        status_response = client.get("/jobs/job-project-001", params={"project_dir": "/tmp/project-demo"})
        result_response = client.get("/jobs/job-project-001/result", params={"project_dir": "/tmp/project-demo"})
        step_trace_response = client.get(
            "/jobs/job-project-001/step-trace",
            params={"project_dir": "/tmp/project-demo", "start_step": 2, "end_step": 2},
        )
        cancel_response = client.post("/jobs/job-project-001/cancel", params={"project_dir": "/tmp/project-demo"})
        logs_response = client.get("/jobs/job-project-001/logs", params={"project_dir": "/tmp/project-demo", "tail": 5})

    assert list_response.status_code == 200
    assert list_response.json()["data"]["items"][0]["job_id"] == "job-project-001"
    assert status_response.status_code == 200
    assert status_response.json()["data"]["job_id"] == "job-project-001"
    assert result_response.status_code == 200
    assert result_response.json()["data"]["job_id"] == "job-project-001"
    assert step_trace_response.status_code == 200
    assert step_trace_response.json()["data"]["count"] == 1
    assert cancel_response.status_code == 200
    assert cancel_response.json()["data"]["status"] == "canceled"
    assert logs_response.status_code == 200
    assert logs_response.json()["data"]["tail"] == 5


def test_http_service_can_call_project_local_function(tmp_path: Path):
    project_dir = tmp_path / "demo_project"
    (project_dir / ".rayexp").mkdir(parents=True, exist_ok=True)
    (project_dir / "src").mkdir(parents=True, exist_ok=True)
    (project_dir / ".rayexp" / "project.yaml").write_text("project:\n  name: demo_project\n", encoding="utf-8")
    (project_dir / "src" / "custom_api.py").write_text(
        "\n".join(
            [
                "def build_payload(prefix: str, value: int, items=None):",
                "    return {",
                "        'message': f'{prefix}-{value}',",
                "        'count': int(value) * 2,",
                "        'items': list(items or []),",
                "    }",
                "",
            ]
        ),
        encoding="utf-8",
    )

    with TestClient(http_service.app) as client:
        response = client.post(
            "/functions/call",
            json={
                "project_dir": project_dir.as_posix(),
                "module": "custom_api",
                "class": "build_payload",
                "kwargs": {"prefix": "demo", "value": 7, "items": [1, 2, 3]},
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["data"]["project_dir"] == project_dir.as_posix()
    assert body["data"]["module"] == "custom_api"
    assert body["data"]["name"] == "build_payload"
    assert body["data"]["result"] == {
        "message": "demo-7",
        "count": 14,
        "items": [1, 2, 3],
    }


def test_http_service_can_call_project_local_function_via_name_alias(tmp_path: Path):
    project_dir = tmp_path / "demo_project"
    (project_dir / ".rayexp").mkdir(parents=True, exist_ok=True)
    (project_dir / "src").mkdir(parents=True, exist_ok=True)
    (project_dir / ".rayexp" / "project.yaml").write_text("project:\n  name: demo_project\n", encoding="utf-8")
    module_name = "custom_api_name_alias"
    (project_dir / "src" / f"{module_name}.py").write_text(
        "\n".join(
            [
                "def build_payload(value: int):",
                "    return {'value': int(value), 'double': int(value) * 2}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    with TestClient(http_service.app) as client:
        response = client.post(
            "/functions/call",
            json={
                "project_dir": project_dir.as_posix(),
                "module": module_name,
                "name": "build_payload",
                "kwargs": {"value": 9},
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["data"]["name"] == "build_payload"
    assert body["data"]["result"] == {"value": 9, "double": 18}


def test_http_service_rejects_async_project_function(tmp_path: Path):
    project_dir = tmp_path / "demo_project"
    (project_dir / ".rayexp").mkdir(parents=True, exist_ok=True)
    (project_dir / "src").mkdir(parents=True, exist_ok=True)
    (project_dir / ".rayexp" / "project.yaml").write_text("project:\n  name: demo_project\n", encoding="utf-8")
    module_name = "custom_api_async"
    (project_dir / "src" / f"{module_name}.py").write_text(
        "\n".join(
            [
                "async def build_payload(value: int):",
                "    return {'value': int(value)}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    with TestClient(http_service.app) as client:
        response = client.post(
            "/functions/call",
            json={
                "project_dir": project_dir.as_posix(),
                "module": module_name,
                "method": "build_payload",
                "kwargs": {"value": 3},
            },
        )

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert detail["type"] == "function_call_error"
    assert "async project functions are not supported" in detail["message"]


def test_http_service_startup_can_warmup_ray_connection(monkeypatch):
    calls = []

    class _DummyClient:
        pass

    def fake_get_job_service_client(ray_address=None, config=None):
        calls.append({"ray_address": ray_address, "config": config})
        return _DummyClient()

    monkeypatch.setenv("RAYRL_WARMUP_ON_START", "1")
    monkeypatch.setenv("RAYRL_WARMUP_RAY_ADDRESS", "ray://192.168.99.242:10001")
    monkeypatch.setattr(http_service, "get_job_service_client", fake_get_job_service_client)

    with TestClient(http_service.app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    startup = body["data"]["startup"]["ray_warmup"]
    if calls:
        assert calls == [{"ray_address": "ray://192.168.99.242:10001", "config": None}]
        assert startup["enabled"] is True
        assert startup["succeeded"] is True
    else:
        assert startup["enabled"] is False
        assert startup["skipped"] is True
        assert "main thread" in startup["reason"]


def test_health_reports_not_ready_when_startup_warmup_failed(monkeypatch):
    with TestClient(http_service.app) as client:
        monkeypatch.setitem(
            http_service._STARTUP_STATE,
            "ray_warmup",
            {
                "enabled": True,
                "ray_address": "ray://192.168.99.242:10001",
                "succeeded": False,
                "error": "warmup failed",
            },
        )
        response = client.get("/health")

    assert response.status_code == 200
    body = response.json()["data"]
    assert body["ready"] is False
    assert body["status"] == "degraded"


def test_job_client_without_config_uses_default_ray_address(monkeypatch):
    calls = []

    class _DummyClient:
        def warmup(self):
            return {"ok": True}

    def fake_get_job_service_client(ray_address=None, config=None):
        calls.append({"ray_address": ray_address, "config": config})
        return _DummyClient()

    monkeypatch.setenv("RAYRL_WARMUP_RAY_ADDRESS", "ray://192.168.99.242:10001")
    monkeypatch.setattr(http_service, "get_job_service_client", fake_get_job_service_client)
    http_service._JOB_CLIENT_CACHE.clear()

    http_service._job_client()

    assert calls == [{"ray_address": "ray://192.168.99.242:10001", "config": {}}]


def test_startup_warmup_skips_when_no_default_ray_address(monkeypatch):
    calls = []

    def fake_get_job_service_client(ray_address=None, config=None):
        calls.append({"ray_address": ray_address, "config": config})
        raise AssertionError("startup warmup should be skipped without a configured default ray address")

    monkeypatch.delenv("RAYRL_WARMUP_RAY_ADDRESS", raising=False)
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    monkeypatch.setenv("RAYRL_WARMUP_ON_START", "1")
    monkeypatch.setattr(http_service, "get_job_service_client", fake_get_job_service_client)
    monkeypatch.setitem(http_service.__dict__, "_LAST_KNOWN_RAY_ADDRESS", None)

    http_service.warmup_ray_job_client_on_startup()

    assert calls == []
    assert http_service._STARTUP_STATE["ray_warmup"] == {
        "enabled": False,
        "skipped": True,
        "reason": "no default ray address configured",
    }


def test_job_client_without_config_reuses_last_known_ray_address(monkeypatch):
    calls = []

    class _DummyClient:
        def warmup(self):
            return {"ok": True}

    def fake_get_job_service_client(ray_address=None, config=None):
        calls.append({"ray_address": ray_address, "config": config})
        return _DummyClient()

    ray_address = "ray://192.168.99.242:10001"
    config = {"ray": {"address": ray_address}}

    monkeypatch.delenv("RAYRL_WARMUP_RAY_ADDRESS", raising=False)
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    monkeypatch.setattr(http_service, "get_job_service_client", fake_get_job_service_client)
    monkeypatch.setattr(http_service.ray, "is_initialized", lambda: False)
    monkeypatch.setitem(http_service.__dict__, "_LAST_KNOWN_RAY_ADDRESS", None)
    http_service._JOB_CLIENT_CACHE.clear()

    http_service._job_client(config)
    http_service._JOB_CLIENT_CACHE.clear()
    http_service._job_client()

    assert calls == [
        {"ray_address": ray_address, "config": config},
        {"ray_address": ray_address, "config": {}},
    ]


def test_remote_job_client_cache_is_thread_local(monkeypatch):
    calls = []
    ray_address = "ray://192.168.99.242:10001"
    barrier = threading.Barrier(2)
    results = []
    result_lock = threading.Lock()

    class _DummyClient:
        def __init__(self, label: str):
            self.label = label

    def fake_get_job_service_client(ray_address=None, config=None):
        client = _DummyClient(f"client-{len(calls) + 1}")
        calls.append(
            {
                "ray_address": ray_address,
                "config": config,
                "thread_id": threading.get_ident(),
                "client": client,
            }
        )
        return client

    def worker():
        barrier.wait(timeout=5.0)
        client = http_service._job_client()
        with result_lock:
            results.append((threading.get_ident(), client.label))

    monkeypatch.setenv("RAYRL_WARMUP_RAY_ADDRESS", ray_address)
    monkeypatch.setattr(http_service, "get_job_service_client", fake_get_job_service_client)
    monkeypatch.setattr(http_service.ray, "is_initialized", lambda: False)
    http_service._JOB_CLIENT_CACHE.clear()

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10.0)
        assert not thread.is_alive()

    assert len(calls) == 2
    assert len({item["thread_id"] for item in calls}) == 2
    assert len({item["client"].label for item in calls}) == 2
    assert len(results) == 2
    cache_keys = list(http_service._JOB_CLIENT_CACHE.keys())
    assert len(cache_keys) == 2
    assert all(str(key).startswith(f"{ray_address}::thread:") for key in cache_keys)


def test_remote_job_client_falls_back_to_warmup_client_when_thread_connection_fails(monkeypatch):
    calls = []
    ray_address = "ray://192.168.99.242:10001"
    results = []
    result_lock = threading.Lock()

    class _DummyClient:
        def __init__(self, label: str):
            self.label = label

        def warmup(self):
            return {"ok": True}

    warmed_client = _DummyClient("warmed-client")

    def fake_get_job_service_client(ray_address=None, config=None):
        calls.append({"ray_address": ray_address, "config": config, "thread_id": threading.get_ident()})
        if config is None:
            return warmed_client
        raise RuntimeError("Starting Ray client server failed")

    def worker():
        client = http_service._job_client({"ray": {"address": ray_address}, "training": {"module": "m", "name": "n"}})
        with result_lock:
            results.append((threading.get_ident(), client.label))

    monkeypatch.setenv("RAYRL_WARMUP_ON_START", "1")
    monkeypatch.setenv("RAYRL_WARMUP_RAY_ADDRESS", ray_address)
    monkeypatch.setattr(http_service, "get_job_service_client", fake_get_job_service_client)
    monkeypatch.setattr(http_service.ray, "is_initialized", lambda: False)
    http_service._JOB_CLIENT_CACHE.clear()

    http_service.warmup_ray_job_client_on_startup()
    deadline = time.time() + 5.0
    while time.time() < deadline:
        entry = http_service._JOB_CLIENT_CACHE.get(ray_address)
        if isinstance(entry, dict) and entry.get("client") is warmed_client:
            break
        time.sleep(0.05)
    else:
        raise AssertionError("startup warmup did not populate remote job client cache")

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join(timeout=10.0)
    assert not thread.is_alive()

    assert results == [(results[0][0], "warmed-client")]
    assert calls == [{"ray_address": ray_address, "config": None, "thread_id": calls[0]["thread_id"]}]


def test_job_client_without_any_ray_address_raises_clear_error(monkeypatch):
    monkeypatch.delenv("RAYRL_WARMUP_RAY_ADDRESS", raising=False)
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    monkeypatch.setitem(http_service.__dict__, "_LAST_KNOWN_RAY_ADDRESS", None)
    monkeypatch.setattr(http_service.ray, "is_initialized", lambda: False)
    http_service._JOB_CLIENT_CACHE.clear()

    with pytest.raises(ValueError, match="ray address is not configured"):
        http_service._job_client()


def test_job_client_reuses_warmup_manager_when_runtime_env_changes(monkeypatch):
    calls = []
    deleted = []

    class _DummyClient:
        def __init__(self, label: str):
            self.label = label

        def warmup(self):
            return {"ok": True}

    def fake_get_job_service_client(ray_address=None, config=None):
        client = _DummyClient(f"client-{len(calls) + 1}")
        calls.append({"ray_address": ray_address, "config": config, "client": client})
        return client

    def fake_delete_manager_actor(ray_address=None, config=None):
        deleted.append({"ray_address": ray_address, "config": config})
        return {"deleted": True}

    ray_address = "ray://192.168.99.242:10001"
    config = {
        "ray": {
            "address": ray_address,
            "runtime_env": {
                "pip": ["omegaconf==2.3.0"],
            },
        },
        "training": {
            "module": "src.impl.rllib_rl",
            "name": "RLlibRL",
            "algorithm": "PPO",
        },
    }

    monkeypatch.setattr(http_service, "get_job_service_client", fake_get_job_service_client)
    monkeypatch.setattr(http_service, "delete_manager_actor", fake_delete_manager_actor)
    monkeypatch.setenv("RAYRL_WARMUP_ON_START", "1")
    monkeypatch.setenv("RAYRL_WARMUP_RAY_ADDRESS", ray_address)
    http_service._JOB_CLIENT_CACHE.clear()

    http_service.warmup_ray_job_client_on_startup()
    warmed_entry = http_service._JOB_CLIENT_CACHE[ray_address]
    assert warmed_entry["manager_runtime_env_signature"] == ""

    client = http_service._job_client(config)

    assert client.label == "client-1"
    assert calls == [
        {"ray_address": ray_address, "config": None, "client": calls[0]["client"]},
    ]
    assert deleted == []
    refreshed_entry = http_service._JOB_CLIENT_CACHE[ray_address]
    assert refreshed_entry["client"] is client
    assert refreshed_entry["manager_runtime_env_signature"] == http_service._manager_runtime_env_signature(config)


def test_job_client_recreates_cached_manager_when_manager_config_changes(monkeypatch):
    calls = []
    deleted = []

    class _DummyClient:
        def __init__(self, label: str):
            self.label = label

        def warmup(self):
            return {"ok": True}

    def fake_get_job_service_client(ray_address=None, config=None):
        client = _DummyClient(f"client-{len(calls) + 1}")
        calls.append({"ray_address": ray_address, "config": config, "client": client})
        return client

    def fake_delete_manager_actor(ray_address=None, config=None):
        deleted.append({"ray_address": ray_address, "config": config})
        return {"deleted": True}

    ray_address = "ray://192.168.99.242:10001"
    config = {
        "ray": {"address": ray_address},
        "job_store": {
            "enabled": True,
            "backend": "minio",
            "bucket": "ht-artifacts",
            "root_dir": "tutorial/stable_v2_demo/job_store",
        },
    }

    monkeypatch.setattr(http_service, "get_job_service_client", fake_get_job_service_client)
    monkeypatch.setattr(http_service, "delete_manager_actor", fake_delete_manager_actor)
    http_service._JOB_CLIENT_CACHE.clear()
    http_service._JOB_CLIENT_CACHE[ray_address] = {
        "client": _DummyClient("warmup-client"),
        "manager_runtime_env_signature": "",
        "manager_config_signature": "",
    }

    client = http_service._job_client(config)

    assert client.label == "client-1"
    assert len(calls) == 1
    assert calls[0]["config"] == config
    assert deleted == [{"ray_address": ray_address, "config": config}]
    refreshed_entry = http_service._JOB_CLIENT_CACHE[ray_address]
    assert refreshed_entry["client"] is client
    assert refreshed_entry["manager_config_signature"] == http_service._manager_client_config_signature(config)


def test_job_client_recreates_uncached_remote_manager_when_validation_fails(monkeypatch):
    calls = []
    deleted = []

    class _DummyClient:
        def __init__(self, label: str, *, fail_warmup: bool):
            self.label = label
            self._fail_warmup = fail_warmup

        def warmup(self):
            if self._fail_warmup:
                raise ModuleNotFoundError("No module named 'numpy'")
            return {"ok": True}

    def fake_get_job_service_client(ray_address=None, config=None):
        fail_warmup = len(calls) == 0
        client = _DummyClient(f"client-{len(calls) + 1}", fail_warmup=fail_warmup)
        calls.append({"ray_address": ray_address, "config": config, "client": client})
        return client

    def fake_delete_manager_actor(ray_address=None, config=None):
        deleted.append({"ray_address": ray_address, "config": config})
        return {"deleted": True}

    ray_address = "ray://192.168.99.242:10001"
    config = {
        "ray": {
            "address": ray_address,
            "runtime_env": {
                "pip": ["omegaconf==2.3.0"],
            },
        },
        "training": {
            "module": "src.impl.rllib_rl",
            "name": "RLlibRL",
            "algorithm": "PPO",
        },
    }

    monkeypatch.setattr(http_service, "get_job_service_client", fake_get_job_service_client)
    monkeypatch.setattr(http_service, "delete_manager_actor", fake_delete_manager_actor)
    http_service._JOB_CLIENT_CACHE.clear()

    client = http_service._job_client(config)

    assert client.label == "client-2"
    assert len(calls) == 2
    assert all(item["config"] == config for item in calls)
    assert deleted == [{"ray_address": ray_address, "config": config}]
    cached_entry = http_service._JOB_CLIENT_CACHE[ray_address]
    assert cached_entry["client"] is client
    assert cached_entry["manager_runtime_env_signature"] == http_service._manager_runtime_env_signature(config)


def test_train_async_rejects_legacy_conflicting_agent_configs_before_submit(monkeypatch):
    calls = []

    def fake_get_job_service_client(ray_address=None, config=None):
        calls.append({"ray_address": ray_address, "config": config})
        raise AssertionError("job service client should not be called for invalid config")

    payload_config = _legacy_conflicting_payload()

    monkeypatch.setattr(http_service, "get_job_service_client", fake_get_job_service_client)

    client = ServiceHttpClient()
    response = client.train_async(payload_config)

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["type"] == "validation_error"
    assert "environment.agents.red_0" in detail["message"]
    assert "RLlibRL" in detail["message"] or "SBRL" in detail["message"]
    assert "environment.agents.red_1" in detail["message"]
    assert all(item["config"] is None for item in calls)


def test_train_async_allows_rllib_agent_config_when_marked_inference_only(monkeypatch):
    class _DummyClient:
        def warmup(self):
            return {"ok": True}

        def submit_job(self, config):
            return {
                "job_id": "job-inference-agent-ok",
                "task": str(config.get("task", "train")),
                "snapshot": {
                    "job_id": "job-inference-agent-ok",
                    "task": str(config.get("task", "train")),
                    "status": "submitted",
                    "metadata": {
                        "submitted_config": copy.deepcopy(config),
                        "effective_config": copy.deepcopy(config),
                        "resolved_runtime": {},
                    },
                },
            }

    payload_config = _legacy_conflicting_payload()
    payload_config["environment"]["agents"].pop("red_0", None)
    payload_config["environment"]["agents"]["red_1"] = {
        "config_path": "configs/agents/red_agent.yaml",
        "inference_only": True,
    }

    monkeypatch.setattr(http_service, "get_job_service_client", lambda ray_address=None, config=None: _DummyClient())
    http_service._JOB_CLIENT_CACHE.clear()

    client = ServiceHttpClient()
    response = client.train_async(payload_config)

    assert response.status_code == 200
    assert response.json()["data"]["job_id"] == "job-inference-agent-ok"


def test_submit_job_passes_prepared_config_and_stable_job_id(monkeypatch):
    captured = {}

    class _DummyClient:
        def warmup(self):
            return {"ok": True}

        def submit_job(self, config):
            captured["config"] = copy.deepcopy(config)
            return {
                "job_id": str(config["job_id"]),
                "task": str(config.get("task", "train")),
                "snapshot": {
                    "job_id": str(config["job_id"]),
                    "task": str(config.get("task", "train")),
                    "status": "submitted",
                    "metadata": {
                        "submitted_config": {"job_id": str(config["job_id"])},
                        "effective_config": copy.deepcopy(config.get("__prepared_job_config__") or {}),
                        "resolved_runtime": {},
                    },
                },
            }

    prepared = {
        "task": "train",
        "job_id": "preset-job-id",
        "training": {"module": "src.impl.rllib_rl", "name": "RLlibRL", "algorithm": "PPO"},
    }

    monkeypatch.setattr(http_service, "_prepare_runtime_config_lazy", lambda config: copy.deepcopy(prepared))
    monkeypatch.setattr(http_service, "get_job_service_client", lambda ray_address=None, config=None: _DummyClient())
    http_service._JOB_CLIENT_CACHE.clear()

    payload = {
        "config": {
            "task": "train",
            "job_id": "preset-job-id",
            "training": {"module": "src.impl.rllib_rl", "name": "RLlibRL", "algorithm": "PPO"},
        }
    }
    result = http_service._submit_job(payload, task="train")

    assert result["data"]["job_id"] == "preset-job-id"
    assert captured["config"]["job_id"] == "preset-job-id"
    assert captured["config"]["__prepared_job_config__"] == prepared


def test_submit_job_does_not_init_local_ray_when_jobs_api_backend_is_requested(monkeypatch):
    init_calls = []

    class _DummyClient:
        def submit_job(self, config):
            return {
                "job_id": str(config["job_id"]),
                "task": str(config.get("task", "evaluate")),
                "snapshot": {
                    "job_id": str(config["job_id"]),
                    "task": str(config.get("task", "evaluate")),
                    "status": "submitted",
                    "metadata": {
                        "submitted_config": {},
                        "effective_config": {},
                        "resolved_runtime": {},
                    },
                },
            }

    monkeypatch.setattr(http_service, "_prepare_runtime_config_lazy", lambda config: copy.deepcopy(config))
    monkeypatch.setattr(http_service, "get_job_service_client", lambda ray_address=None, config=None: _DummyClient())
    monkeypatch.setattr(http_service.ray, "is_initialized", lambda: False)
    monkeypatch.setattr(http_service.rm, "init_ray_connect", lambda **kwargs: init_calls.append(kwargs))
    http_service._JOB_CLIENT_CACHE.clear()

    payload = {
        "config": {
            "task": "evaluate",
            "job_id": "jobs-api-only-1",
            "ray": {
                "address": None,
                "job_submission_backend": "jobs_api",
                "local": {
                    "dashboard_host": "127.0.0.1",
                    "dashboard_port": 8265,
                },
            },
        }
    }
    result = http_service._submit_job(payload, task="evaluate")

    assert result["data"]["job_id"] == "jobs-api-only-1"
    assert init_calls == []


def test_submit_job_applies_service_project_backend_defaults(monkeypatch):
    captured = {}

    class _DummyClient:
        def submit_job(self, config):
            captured["config"] = copy.deepcopy(config)
            return {
                "job_id": str(config["job_id"]),
                "task": str(config.get("task", "evaluate")),
                "snapshot": {
                    "job_id": str(config["job_id"]),
                    "task": str(config.get("task", "evaluate")),
                    "status": "submitted",
                    "metadata": {
                        "submitted_config": {},
                        "effective_config": copy.deepcopy(config.get("__prepared_job_config__") or {}),
                        "resolved_runtime": {},
                    },
                },
            }

    project_backend = {
        "ray": {
            "address": "ray://192.0.2.10:10001",
            "job_submission_backend": "jobs_api",
            "dashboard_host": "127.0.0.1",
            "dashboard_port": 8265,
        },
        "python": {
            "conda_env": "marl_ray_310",
        },
        "job_store": {
            "enabled": True,
            "backend": "filesystem",
            "root_dir": "/tmp/project-job-store",
        },
    }

    monkeypatch.setattr(http_service, "_prepare_runtime_config_lazy", lambda config: copy.deepcopy(config))
    monkeypatch.setattr(http_service, "get_job_service_client", lambda ray_address=None, config=None: _DummyClient())
    monkeypatch.setattr(http_service, "_project_backend_config", lambda project_dir: copy.deepcopy(project_backend))
    monkeypatch.setattr(http_service, "_service_project_dir", lambda: "/tmp/http_project_demo")
    http_service._JOB_CLIENT_CACHE.clear()

    payload = {
        "config": {
            "task": "evaluate",
            "job_id": "project-defaults-1",
            "training": {"module": "src.impl.rllib_rl", "name": "RLlibRL", "algorithm": "PPO"},
        }
    }
    result = http_service._submit_job(payload, task="evaluate")

    assert result["data"]["job_id"] == "project-defaults-1"
    assert captured["config"]["ray"]["address"] == "ray://192.0.2.10:10001"
    assert captured["config"]["ray"]["job_submission_backend"] == "jobs_api"
    assert captured["config"]["python"]["conda_env"] == "marl_ray_310"
    assert captured["config"]["job_store"]["root_dir"] == "/tmp/project-job-store"


def test_http_service_can_list_and_describe_config_templates(job_client):
    del job_client
    client = ServiceHttpClient()

    list_response = client.get("/config/templates")
    assert list_response.status_code == 200
    items = list_response.json()["data"]["items"]
    template_names = {item["name"] for item in items}
    assert "env_tiny_counter" in template_names
    assert "training_rllib_ppo" in template_names
    assert "training_rllib_dqn" in template_names
    assert "training_rllib_ppo_multi_agent" in template_names
    assert all(item["slot"] for item in items)
    assert all("kind" not in item for item in items)

    detail_response = client.get("/config/templates/training_rllib_ppo_multi_agent")
    assert detail_response.status_code == 200
    detail = detail_response.json()["data"]
    assert detail["slot"] == "training"
    assert detail["target"]["module"] == "src.impl.rllib_rl"
    assert "use_kl_loss" in detail["schema"]["fields"]
    assert "rllib" in detail["schema"]["fields"]

    module_list_response = client.get("/config/templates", params={"slot": "environment"})
    assert module_list_response.status_code == 200
    module_items = module_list_response.json()["data"]["items"]
    assert any(item["name"] == "env_tiny_counter" for item in module_items)
    assert all(item["slot"] == "environment" for item in module_items)

    resolve_response = client.post(
        "/config/templates/resolve",
        json={
            "slot": "environment",
            "module": "src.envs.ob_gym_multi_satellite",
            "class": "MultiAgentOrbitalSatelliteGraphEnv",
        },
    )
    assert resolve_response.status_code == 200
    resolved = resolve_response.json()["data"]
    assert resolved["name"] == "env_satellite_graph_chase"
    assert resolved["target"]["component"] == "MultiAgentOrbitalSatelliteGraphEnv"

    filtered_training = client.get(
        "/config/templates",
        params={
            "slot": "training",
            "module": "src.impl.rllib_rl",
            "component_name": "RLlibRL",
            "filters": json.dumps({"algorithm": "SAC"}),
        },
    )
    assert filtered_training.status_code == 200
    filtered_names = {item["name"] for item in filtered_training.json()["data"]["items"]}
    assert filtered_names == {"training_rllib_sac"}

    ui_schema_response = client.post(
        "/config/templates/ui-schema",
        json={
            "slot": "training",
            "module": "src.impl.rllib_rl",
            "component_name": "RLlibRL",
            "filters": {"algorithm": "SAC"},
        },
    )
    assert ui_schema_response.status_code == 200
    ui_schema = ui_schema_response.json()["data"]
    assert ui_schema["selection"]["resolved"] is True
    assert ui_schema["selection"]["selected_template"]["name"] == "training_rllib_sac"
    assert ui_schema["form"]["defaults"]["algorithm"] == "SAC"
    assert any(item["path"] == "training_intensity" for item in ui_schema["form"]["optional_fields"])
    assert ui_schema["form"]["fields"]["training_intensity"]["nullable"] is True


def test_http_service_project_ui_schema_default_template_submits_satellite_job_successfully(
    job_client,
    tmp_workspace: Path,
    monkeypatch,
):
    project_dir = Path(__file__).resolve().parents[1] / "examples" / "http_project_demo"
    project_backend = {
        "ray": {
            "mode": "local",
            "address": None,
        },
        "job_store": {
            "enabled": True,
            "backend": "filesystem",
            "root_dir": (tmp_workspace / "job_store").as_posix(),
            "index": {
                "root_dir": (tmp_workspace / "job_store_index").as_posix(),
                "shard_count": 32,
                "authoritative": True,
            },
        },
        "artifact_storage": {
            "enabled": True,
            "backend": "filesystem",
            "root_dir": (tmp_workspace / "artifact_storage").as_posix(),
        },
    }

    monkeypatch.setattr(http_service, "_project_backend_config", lambda project_path: copy.deepcopy(project_backend))
    monkeypatch.setattr(
        http_service._project_execution_service(),
        "_job_backend_config",
        lambda project_path: copy.deepcopy(project_backend),
    )
    monkeypatch.setattr(
        http_service._project_execution_service(),
        "_system_ray_address",
        lambda project_path: None,
    )
    http_service._JOB_CLIENT_CACHE.clear()

    client = ServiceHttpClient()
    ui_schema_response = client.post(
        "/config/templates/ui-schema",
        json={"project_dir": project_dir.as_posix()},
    )
    assert ui_schema_response.status_code == 200
    ui_schema = ui_schema_response.json()["data"]

    assert ui_schema["selection"]["resolved"] is True
    assert ui_schema["selection"]["selected_template"]["name"] == "job_http_project_demo_satellite_quick_smoke"
    defaults = copy.deepcopy(ui_schema["form"]["defaults"])
    assert defaults["runtime_extensions"]["workspaces"][0]["uri"] == project_dir.resolve().as_uri()
    assert ui_schema["form_error"] is None
    assert "simulation" not in defaults["environment"]
    assert defaults["environment"]["max_episode_steps"] == 24
    assert defaults["environment"]["task"]["type"] == "multi_agent_satellite_capture"
    assert ui_schema["raw_form"]["defaults"]["environment"]["simulation_ref"] == "satellite_1v1_http_quick_hybrid_smoke_simulation"

    job_root = tmp_workspace / f"project_ui_schema_satellite_{time.time_ns()}"
    defaults["job_id"] = f"project-ui-schema-satellite-{time.time_ns()}"
    defaults["training"]["checkpoint_dir"] = (job_root / "checkpoints").as_posix()
    defaults["evaluation"]["output_dir"] = (job_root / "evaluation").as_posix()
    defaults["storage"]["root_dir"] = (job_root / "artifacts").as_posix()

    submit_response = client.post(
        "/jobs/submit",
        json={
            "project_dir": project_dir.as_posix(),
            "config": defaults,
        },
    )
    assert submit_response.status_code == 200
    job_id = submit_response.json()["data"]["job_id"]

    finished = wait_for_job_status(job_client, job_id, {"succeeded"}, timeout=240.0)
    assert finished.status == "succeeded"

    result_response = client.get(
        f"/jobs/{job_id}/result",
        params={"project_dir": project_dir.as_posix()},
    )
    assert result_response.status_code == 200
    result_data = result_response.json()["data"]
    assert result_data["status"] == "succeeded"
    assert result_data["result"]["train_success"] is True
    assert result_data["result"]["evaluation_results"] is not None


def test_http_service_project_template_catalog_lists_satellite_template_family(job_client):
    del job_client
    client = ServiceHttpClient()
    project_dir = Path(__file__).resolve().parents[1] / "examples" / "http_project_demo"

    response = client.get("/config/templates", params={"project_dir": project_dir.as_posix()})
    assert response.status_code == 200
    items = response.json()["data"]["items"]
    project_items = [item for item in items if item.get("source_type") == "project"]

    slot_names = {}
    for item in project_items:
        slot_names.setdefault(item["slot"], set()).add(item["name"])

    assert "training_http_project_demo_satellite_ppo_noise_smoke" in slot_names["training"]
    assert "training_http_project_demo_satellite_ppo_step_trace_demo" in slot_names["training"]
    assert "env_http_project_demo_satellite_sensor_only_sparse_eval_gaussian_mul_noise" in slot_names["environment"]
    assert "env_http_project_demo_satellite_remote_capture_easy" in slot_names["environment"]
    assert "simulation_http_project_demo_satellite_reward_study_guidance" in slot_names["simulation"]
    assert "blue_policy_satellite_greedy_tangential_mixture_v1" in slot_names["blue_policy"]
    assert "blue_policy_satellite_zigzag_escape_v1" in slot_names["blue_policy"]

    detail_response = client.get(
        "/config/templates/env_http_project_demo_satellite_sensor_only_sparse_eval_gaussian_mul_noise",
        params={"project_dir": project_dir.as_posix()},
    )
    assert detail_response.status_code == 200
    detail = detail_response.json()["data"]
    assert detail["default_config"]["simulation_ref"] == "satellite_1v1_sensor_only_sparse_eval_gaussian_mul_noise_simulation"
    assert detail["default_config"]["wrappers"][0]["distribution"] == "gaussian"

    ui_schema_response = client.post(
        "/config/templates/ui-schema",
        json={
            "project_dir": project_dir.as_posix(),
            "template_name": "env_http_project_demo_satellite_sensor_only_sparse_eval_gaussian_mul_noise",
        },
    )
    assert ui_schema_response.status_code == 200
    ui_schema = ui_schema_response.json()["data"]
    assert ui_schema["form_error"] is None
    assert "simulation" not in ui_schema["form"]["defaults"]
    assert ui_schema["form"]["defaults"]["max_episode_steps"] == 8
    assert ui_schema["form"]["defaults"]["observation_mode"] == "sensor_only"
    form_paths = {item["path"] for item in ui_schema["form"]["optional_fields"]}
    assert "max_episode_steps" in form_paths
    assert "simulation" not in ui_schema["raw_form"]["defaults"]

    preserved_response = client.post(
        "/config/templates/ui-schema",
        json={
            "project_dir": project_dir.as_posix(),
            "template_name": "env_http_project_demo_satellite_sensor_only_sparse_eval_gaussian_mul_noise",
            "preserve_environment_sections": True,
        },
    )
    assert preserved_response.status_code == 200
    preserved_ui_schema = preserved_response.json()["data"]
    assert preserved_ui_schema["form"]["defaults"]["simulation"]["max_episode_steps"] == 8
    assert preserved_ui_schema["form"]["defaults"]["simulation"]["observation_mode"] == "sensor_only"


def test_http_service_can_resolve_remote_template_via_storage(job_client, tmp_workspace: Path):
    del job_client
    client = ServiceHttpClient()
    with _run_file_server(tmp_workspace / "template_query_file_server") as (base_url, server_root):
        remote_template = server_root / "templates" / "remote_storage_env.yaml"
        remote_template.parent.mkdir(parents=True, exist_ok=True)
        remote_template.write_text(
            "\n".join(
                [
                    "name: remote_storage_env",
                    "slot: environment",
                    "config_fragment:",
                    "  module: src.testing.dummy_env",
                    "  class: TinyCounterEnv",
                    "  max_episode_steps: 11",
                ]
            ),
            encoding="utf-8",
        )

        response = client.post(
            "/config/templates/resolve",
            json={
                "template_source": "templates/remote_storage_env.yaml",
                "storage": {
                    "backend": "http_file_server",
                    "root_dir": ".",
                    "file_server": {"base_url": base_url},
                },
            },
        )

    assert response.status_code == 200
    detail = response.json()["data"]
    assert detail["name"] == "remote_storage_env"
    assert detail["default_config"]["max_episode_steps"] == 11


def test_http_service_submit_returns_redis_warning_when_missing(job_client, tmp_workspace: Path):
    del job_client
    client = ServiceHttpClient()
    config = build_tiny_training_config(tmp_workspace / "redis_warning")

    response = client.train_async(config)

    assert response.status_code == 200
    warnings = response.json().get("warnings") or []
    assert any(item["type"] == "redis_config_missing" for item in warnings)


def test_train_sync_returns_submitted_and_effective_experiment_configs(job_client, tmp_workspace: Path):
    del job_client
    client = ServiceHttpClient()
    config = build_tiny_training_config(tmp_workspace / "sync_effective_config")
    config["training"].pop("framework", None)
    config["training"]["rllib"].pop("train_batch_size", None)
    config["training"]["rllib"].pop("minibatch_size", None)

    response = client.train_sync(config)

    assert response.status_code == 200
    data = response.json()["data"]
    assert "framework" not in data["submitted_config"]["training"]
    assert data["effective_config"]["training"]["framework"] == "torch"
    assert data["effective_config"]["training"]["rllib"]["train_batch_size"] > 0
    assert data["resolved_runtime"]["training"]["training_kwargs"]["train_batch_size"] == data["effective_config"]["training"]["rllib"]["train_batch_size"]
    assert data["resolved_runtime"]["ray"]["requested_num_gpus"] == 0.0
    assert data["resolved_runtime"]["ray"]["effective_num_gpus"] == 0.0
    assert data["result"]["effective_config"]["training"]["framework"] == "torch"


def test_async_job_exposes_effective_experiment_config_in_snapshot_and_result(job_client, tmp_workspace: Path):
    client = ServiceHttpClient()
    config = build_tiny_training_config(tmp_workspace / "async_effective_config")
    config["training"].pop("framework", None)
    config["training"]["rllib"].pop("train_batch_size", None)
    config["training"]["rllib"].pop("minibatch_size", None)

    submit_response = client.train_async(config)

    assert submit_response.status_code == 200
    submit_data = submit_response.json()["data"]
    job_id = submit_data["job_id"]
    assert "framework" not in submit_data["submitted_config"]["training"]
    assert submit_data["effective_config"]["training"]["framework"] == "torch"

    status_response = client.get(f"/jobs/{job_id}", params={"include_config": "true"})
    assert status_response.status_code == 200
    snapshot = status_response.json()["data"]
    assert snapshot["metadata"]["effective_config"]["training"]["framework"] == "torch"
    assert snapshot["metadata"]["resolved_runtime"]["training"]["training_kwargs"]["train_batch_size"] > 0
    assert snapshot["metadata"]["resolved_runtime"]["ray"]["requested_num_gpus"] == 0.0
    assert snapshot["metadata"]["resolved_runtime"]["ray"]["effective_num_gpus"] == 0.0

    finished = wait_for_job_status(job_client, job_id, {"succeeded"})
    assert finished.result is not None

    result_response = client.get(f"/jobs/{job_id}/result", params={"include_config": "true"})
    assert result_response.status_code == 200
    result_data = result_response.json()["data"]
    assert result_data["effective_config"]["training"]["framework"] == "torch"
    assert result_data["resolved_runtime"]["ray"]["requested_num_gpus"] == 0.0
    assert result_data["resolved_runtime"]["ray"]["effective_num_gpus"] == 0.0
    assert result_data["result"]["effective_config"]["training"]["framework"] == "torch"


def test_job_endpoints_omit_large_config_fields_by_default_and_can_include_them(job_client, tmp_workspace: Path):
    client = ServiceHttpClient()
    config = build_tiny_training_config(tmp_workspace / "job_config_toggle")
    config["training"].pop("framework", None)

    submit_response = client.train_async(config)
    assert submit_response.status_code == 200
    job_id = submit_response.json()["data"]["job_id"]

    default_status = client.get(f"/jobs/{job_id}")
    assert default_status.status_code == 200
    default_status_data = default_status.json()["data"]
    assert "effective_config" not in default_status_data.get("metadata", {})
    assert "submitted_config" not in default_status_data.get("metadata", {})
    assert "resolved_runtime" not in default_status_data.get("metadata", {})

    verbose_status = client.get(f"/jobs/{job_id}", params={"include_config": "true"})
    assert verbose_status.status_code == 200
    verbose_status_data = verbose_status.json()["data"]
    assert verbose_status_data["metadata"]["effective_config"]["training"]["framework"] == "torch"

    finished = wait_for_job_status(job_client, job_id, {"succeeded"})
    assert finished.result is not None

    default_result = client.get(f"/jobs/{job_id}/result")
    assert default_result.status_code == 200
    default_result_data = default_result.json()["data"]
    assert "submitted_config" not in default_result_data
    assert "effective_config" not in default_result_data
    assert "resolved_runtime" not in default_result_data
    assert "effective_config" not in default_result_data["result"]

    verbose_result = client.get(f"/jobs/{job_id}/result", params={"include_config": "true"})
    assert verbose_result.status_code == 200
    verbose_result_data = verbose_result.json()["data"]
    assert verbose_result_data["effective_config"]["training"]["framework"] == "torch"
    assert verbose_result_data["result"]["effective_config"]["training"]["framework"] == "torch"


def test_actor_resource_policy_keeps_outer_gpu_for_local_rllib_gpu(tmp_workspace: Path):
    config = build_tiny_training_config(tmp_workspace / "gpu_policy")
    config["ray"]["remote"]["num_gpus_per_task"] = 1
    config["training"]["rllib"]["num_gpus"] = 1

    policy = ray_manager.describe_actor_resource_policy(config)
    record = build_experiment_config_record(config)

    assert policy["requested_num_gpus"] == 1.0
    assert policy["effective_num_gpus"] == 1.0
    assert policy["duplicate_gpu_avoided"] is False
    assert policy["inner_uses_gpu"] is True
    assert policy["inner_uses_local_algorithm_gpu"] is True
    assert policy["inner_uses_distributed_gpu"] is False
    assert policy["pinned_to_gpu_node"] is False
    assert policy["placement_resources"] == {}
    assert policy["policy_reason"] == "outer_actor_gpu_retained_for_local_rllib_gpu"
    assert record["resolved_runtime"]["ray"]["requested_num_gpus"] == 1.0
    assert record["resolved_runtime"]["ray"]["effective_num_gpus"] == 1.0
    assert record["resolved_runtime"]["ray"]["duplicate_gpu_avoided"] is False
    assert record["resolved_runtime"]["ray"]["pinned_to_gpu_node"] is False


def test_actor_resource_policy_disables_outer_gpu_for_distributed_rllib_gpu(tmp_workspace: Path):
    config = build_tiny_training_config(tmp_workspace / "gpu_policy_distributed")
    config["ray"]["remote"]["num_gpus_per_task"] = 1
    config["training"]["rllib"]["num_gpus_per_env_runner"] = 1

    policy = ray_manager.describe_actor_resource_policy(config)

    assert policy["requested_num_gpus"] == 1.0
    assert policy["effective_num_gpus"] == 0.0
    assert policy["duplicate_gpu_avoided"] is True
    assert policy["inner_uses_gpu"] is True
    assert policy["inner_uses_local_algorithm_gpu"] is False
    assert policy["inner_uses_distributed_gpu"] is True
    assert policy["pinned_to_gpu_node"] is True
    assert policy["placement_resources"] == {"accelerator_type:G": 0.001}
    assert policy["policy_reason"] == "outer_actor_gpu_disabled_and_pinned_to_gpu_node_due_to_inner_rllib_gpu_request"


def test_job_snapshot_sync_falls_back_to_cache_when_actor_is_busy(job_client):
    del job_client

    @ray_job_manager.ray.remote
    class _SlowSnapshotActor:
        def snapshot(self):
            time.sleep(0.5)
            return {
                "job_id": "job-1",
                "jobId": "job-1",
                "task": "train",
                "status": "running",
                "message": "job running",
                "created_at": "now",
                "updated_at": "now",
                "createdAt": "now",
                "updatedAt": "now",
                "metadata": {},
            }

    manager = ray_job_manager.RayJobManagerActor()
    actor = _SlowSnapshotActor.remote()
    record = {
        "job_id": "job-1",
        "task": "train",
        "config": {},
        "actor": actor,
        "logs": [],
        "start_thread": None,
        "job_status_seq": 0,
        "snapshot": {
            "job_id": "job-1",
            "jobId": "job-1",
            "task": "train",
            "status": "submitted",
            "message": "cached snapshot",
            "created_at": "now",
            "updated_at": "now",
            "createdAt": "now",
            "updatedAt": "now",
            "metadata": {},
        },
    }

    started_at = time.perf_counter()
    snapshot = manager._sync_snapshot_from_actor(record)
    elapsed = time.perf_counter() - started_at

    assert elapsed < 0.3
    assert snapshot["status"] == "submitted"
    assert snapshot["metadata"]["snapshot_source"] == "cache"
    assert snapshot["metadata"]["snapshot_stale"] is True
    assert "status_hint" in snapshot["metadata"]


def test_job_snapshot_sync_falls_back_to_cache_while_actor_start_is_pending(job_client):
    del job_client

    class _SlowStartManagedJobActor:
        def __init__(self, job_id, config):
            self.job_id = job_id
            self.task = str((config or {}).get("task", "train"))

        def start(self):
            time.sleep(0.5)
            return {
                "job_id": self.job_id,
                "jobId": self.job_id,
                "task": self.task,
                "status": "running",
                "message": "job running",
                "created_at": "now",
                "updated_at": "now",
                "createdAt": "now",
                "updatedAt": "now",
                "metadata": {},
            }

        def snapshot(self):
            return {
                "job_id": self.job_id,
                "jobId": self.job_id,
                "task": self.task,
                "status": "running",
                "message": "job running",
                "created_at": "now",
                "updated_at": "now",
                "createdAt": "now",
                "updatedAt": "now",
                "metadata": {},
            }

    manager = ray_job_manager.RayJobManagerActor()
    actor = ray_job_manager.ray.remote(_SlowStartManagedJobActor).remote("job-pending", {"task": "train"})
    start_ref = actor.start.remote()
    record = {
        "job_id": "job-pending",
        "task": "train",
        "config": {},
        "actor": actor,
        "actor_start_ref": start_ref,
        "logs": [],
        "start_thread": None,
        "job_status_seq": 0,
        "snapshot": {
            "job_id": "job-pending",
            "jobId": "job-pending",
            "task": "train",
            "status": "submitted",
            "message": "cached snapshot",
            "created_at": "now",
            "updated_at": "now",
            "createdAt": "now",
            "updatedAt": "now",
            "metadata": {},
        },
    }

    started_at = time.perf_counter()
    snapshot = manager._sync_snapshot_from_actor(record)
    elapsed = time.perf_counter() - started_at

    assert elapsed < 0.3
    assert snapshot["status"] == "submitted"
    assert snapshot["metadata"]["snapshot_source"] == "cache"
    assert snapshot["metadata"]["snapshot_stale"] is True


def test_cancel_job_does_not_block_while_actor_start_is_pending(job_client):
    del job_client

    class _SlowStartManagedJobActor:
        def __init__(self, job_id, config):
            self.job_id = job_id
            self.task = str((config or {}).get("task", "train"))

        def start(self):
            time.sleep(2.0)
            return {
                "job_id": self.job_id,
                "jobId": self.job_id,
                "task": self.task,
                "status": "running",
                "message": "job running",
                "created_at": "now",
                "updated_at": "now",
                "createdAt": "now",
                "updatedAt": "now",
                "metadata": {},
            }

    manager = ray_job_manager.RayJobManagerActor()
    actor = ray_job_manager.ray.remote(_SlowStartManagedJobActor).remote("job-pending-cancel", {"task": "train"})
    start_ref = actor.start.remote()
    manager.jobs["job-pending-cancel"] = {
        "job_id": "job-pending-cancel",
        "task": "train",
        "config": {},
        "prepared_config": {},
        "actor": actor,
        "actor_start_ref": start_ref,
        "logs": [],
        "start_thread": None,
        "job_status_seq": 0,
        "snapshot": {
            "job_id": "job-pending-cancel",
            "jobId": "job-pending-cancel",
            "task": "train",
            "status": "submitted",
            "message": "cached snapshot",
            "created_at": "now",
            "updated_at": "now",
            "createdAt": "now",
            "updatedAt": "now",
            "metadata": {},
        },
    }

    started_at = time.perf_counter()
    snapshot = manager.cancel_job("job-pending-cancel")
    elapsed = time.perf_counter() - started_at

    assert elapsed < 0.5
    assert snapshot["status"] == "canceled"
    assert snapshot["message"] == "job canceled before execution started"
    assert manager.jobs["job-pending-cancel"]["actor"] is None
    assert manager.jobs["job-pending-cancel"]["actor_start_ref"] is None


def test_job_start_timeout_marks_job_failed(job_client, monkeypatch, tmp_workspace: Path):
    del job_client

    class _SlowStartManagedJobActor:
        def __init__(self, job_id, config):
            self.job_id = job_id
            self.task = str((config or {}).get("task", "train"))

        def start(self):
            time.sleep(2.0)
            return {
                "job_id": self.job_id,
                "jobId": self.job_id,
                "task": self.task,
                "status": "running",
                "message": "job running",
                "created_at": "now",
                "updated_at": "now",
                "createdAt": "now",
                "updatedAt": "now",
                "metadata": {},
            }

    monkeypatch.setattr(ray_job_manager, "ManagedJobActor", _SlowStartManagedJobActor)
    manager = ray_job_manager.RayJobManagerActor()
    config = build_tiny_training_config(tmp_workspace / "actor_start_timeout")
    config.setdefault("service", {})
    config["service"]["actor_start_timeout_seconds"] = 0.2

    submit = manager.submit_job(config)
    job_id = submit["job_id"]

    deadline = time.time() + 5.0
    snapshot = None
    while time.time() < deadline:
        snapshot = manager.get_job(job_id)
        if snapshot["status"] == "failed":
            break
        time.sleep(0.05)

    assert snapshot is not None
    assert snapshot["status"] == "failed"
    assert snapshot["message"] == "timed out waiting for resources to start managed job actor"
    assert snapshot["error"]["type"] == "resource_timeout"
    assert snapshot["error"]["timeout_seconds"] == pytest.approx(0.2)
    assert snapshot["metadata"]["actor_start_timeout_seconds"] == pytest.approx(0.2)


def test_http_service_submit_get_result_logs_list_and_delete(job_client, tmp_workspace: Path):
    client = ServiceHttpClient()
    config = build_tiny_training_config(tmp_workspace)

    submit_response = client.submit_job(config, as_string=True)
    assert submit_response.status_code == 200
    job_id = submit_response.json()["data"]["job_id"]

    status_response = client.get(f"/jobs/{job_id}")
    assert status_response.status_code == 200
    assert status_response.json()["data"]["job_id"] == job_id

    logs_response = client.get(f"/jobs/{job_id}/logs")
    assert logs_response.status_code == 200
    assert logs_response.json()["data"]["job_id"] == job_id

    list_response = client.list_jobs()
    assert list_response.status_code == 200
    assert any(item["job_id"] == job_id for item in list_response.json()["data"]["items"])

    finished = wait_for_job_status(job_client, job_id, {"succeeded"})
    assert finished.result is not None

    result_response = client.get(f"/jobs/{job_id}/result")
    assert result_response.status_code == 200
    assert result_response.json()["data"]["status"] == "succeeded"
    assert result_response.json()["data"]["result"]["train_success"] is True

    delete_response = client.delete(f"/jobs/{job_id}")
    assert delete_response.status_code == 200
    assert delete_response.json()["data"]["deleted"] is True

    missing_response = client.get(f"/jobs/{job_id}")
    assert missing_response.status_code == 404


def test_http_service_job_status_and_list_include_progress_percent(job_client, tmp_workspace: Path):
    client = ServiceHttpClient()
    config = build_tiny_training_config(tmp_workspace / "progress_http")
    config["training"]["total_timesteps"] = 256
    config = with_iteration_sleep(config, 0.1)

    submit_response = client.train_async(config)
    assert submit_response.status_code == 200
    job_id = submit_response.json()["data"]["job_id"]

    running = wait_for_job_status(job_client, job_id, {"running", "succeeded"})
    status_response = client.get(f"/jobs/{job_id}")
    assert status_response.status_code == 200
    status_data = status_response.json()["data"]
    assert status_data["job_id"] == job_id
    assert "progress_percent" in status_data
    assert 0.0 <= float(status_data["progress_percent"]) <= 100.0
    assert "completed_iterations" in status_data
    assert "total_iterations" in status_data

    list_response = client.list_jobs()
    assert list_response.status_code == 200
    list_item = next(item for item in list_response.json()["data"]["items"] if item["job_id"] == job_id)
    assert "progress_percent" in list_item
    assert 0.0 <= float(list_item["progress_percent"]) <= 100.0

    finished = wait_for_job_status(job_client, job_id, {"succeeded"})
    assert finished.progress_percent == 100.0


def test_http_service_job_query_endpoints_support_filters_ids_summary_and_batch(job_client, tmp_workspace: Path):
    client = ServiceHttpClient()

    queued_config = build_tiny_training_config(tmp_workspace / "queued")
    queued_config.setdefault("service", {})
    queued_config["service"]["test_actor_start_delay_seconds"] = 3.0
    queued_response = client.train_async(queued_config)
    assert queued_response.status_code == 200
    queued_job_id = queued_response.json()["data"]["job_id"]

    queued_list_response = client.get("/jobs", params={"statuses": "submitted", "limit": 10, "offset": 0})
    assert queued_list_response.status_code == 200
    queued_list_body = queued_list_response.json()["data"]
    queued_returned_ids = {item["job_id"] for item in queued_list_body["items"]}
    assert queued_job_id in queued_returned_ids
    assert queued_list_body["filters"]["statuses"] == ["submitted"]
    assert queued_list_body["include_config"] is False
    queued_item = next(item for item in queued_list_body["items"] if item["job_id"] == queued_job_id)
    assert "effective_config" not in queued_item.get("metadata", {})

    ids_response = client.get("/jobs/ids", params={"status": "submitted"})
    assert ids_response.status_code == 200
    ids_body = ids_response.json()["data"]
    assert queued_job_id in ids_body["ids"]
    assert any(item["job_id"] == queued_job_id for item in ids_body["items"])

    cancel_config = build_tiny_training_config(tmp_workspace / "cancel_query")
    cancel_config["training"]["total_timesteps"] = 256
    cancel_config = with_iteration_sleep(cancel_config, 0.2)
    cancel_response = client.train_async(cancel_config)
    assert cancel_response.status_code == 200
    cancel_job_id = cancel_response.json()["data"]["job_id"]
    wait_for_job_status(job_client, cancel_job_id, {"submitted", "running", "succeeded"})
    cancel_request = client.post(f"/jobs/{cancel_job_id}/cancel")
    assert cancel_request.status_code == 200
    canceled = wait_for_job_status(job_client, cancel_job_id, {"canceled", "succeeded"})
    assert canceled.status in {"canceled", "succeeded"}

    finished_config = build_tiny_training_config(tmp_workspace / "finished", task="train_and_evaluate")
    finished_response = client.train_and_evaluate(finished_config)
    assert finished_response.status_code == 200
    finished_job_id = finished_response.json()["data"]["job_id"]
    finished = wait_for_job_status(job_client, finished_job_id, {"succeeded"})
    assert finished.status == "succeeded"

    list_response = client.get("/jobs", params={"statuses": "canceled,succeeded", "limit": 10, "offset": 0})
    assert list_response.status_code == 200
    list_body = list_response.json()["data"]
    returned_ids = {item["job_id"] for item in list_body["items"]}
    assert cancel_job_id in returned_ids
    assert finished_job_id in returned_ids
    assert list_body["filters"]["statuses"] == ["canceled", "succeeded"]

    task_filtered = client.get("/jobs", params={"task": "train_and_evaluate"})
    assert task_filtered.status_code == 200
    task_items = task_filtered.json()["data"]["items"]
    assert any(item["job_id"] == finished_job_id for item in task_items)
    assert all(item["task"] == "train_and_evaluate" for item in task_items)

    summary_response = client.get("/jobs/summary")
    assert summary_response.status_code == 200
    summary = summary_response.json()["data"]
    assert summary["count"] >= 3
    assert summary["active"] + summary["final"] == summary["count"]
    assert summary["by_status"].get("succeeded", 0) >= 1
    assert summary["by_status"].get("canceled", 0) >= 1 or summary["by_status"].get("succeeded", 0) >= 2
    assert summary["by_task"].get("train", 0) >= 2
    assert summary["by_task"].get("train_and_evaluate", 0) >= 1

    batch_response = client.post("/jobs/query", json={"job_ids": [queued_job_id, finished_job_id, "missing-job-id"]})
    assert batch_response.status_code == 200
    batch_body = batch_response.json()["data"]
    batch_ids = {item["job_id"] for item in batch_body["items"]}
    assert queued_job_id in batch_ids
    assert finished_job_id in batch_ids
    assert batch_body["missing_ids"] == ["missing-job-id"]
    assert batch_body["include_config"] is False
    assert all("effective_config" not in item.get("metadata", {}) for item in batch_body["items"])

    verbose_batch_response = client.post(
        "/jobs/query",
        json={"job_ids": [finished_job_id], "include_config": True},
    )
    assert verbose_batch_response.status_code == 200
    verbose_batch_item = verbose_batch_response.json()["data"]["items"][0]
    assert verbose_batch_item["metadata"]["effective_config"]["training"]["framework"] == "torch"

    invalid_status_response = client.get("/jobs", params={"status": "unknown_status"})
    assert invalid_status_response.status_code == 400


def test_http_service_train_sync_endpoint(job_client, tmp_workspace: Path):
    del job_client
    client = ServiceHttpClient()
    config = build_tiny_training_config(tmp_workspace)

    response = client.train_sync(config)
    assert response.status_code == 200
    body = response.json()
    assert body["data"]["result"]["train_success"] is True
    model_path = Path(config["training"]["checkpoint_dir"]) / "model.zip"
    assert model_path.exists()


def test_http_service_train_async_interrupt_resume_and_cancel(job_client, tmp_workspace: Path):
    client = ServiceHttpClient()

    interrupt_config = build_tiny_training_config(tmp_workspace / "interrupt")
    interrupt_config["training"]["total_timesteps"] = 256
    interrupt_config = with_iteration_sleep(interrupt_config, 0.2)

    interrupt_response = client.train_async(interrupt_config)
    assert interrupt_response.status_code == 200
    interrupt_job_id = interrupt_response.json()["data"]["job_id"]

    running = wait_for_job_status(job_client, interrupt_job_id, {"running", "succeeded"})
    assert running.status in {"running", "succeeded"}

    if running.status == "running":
        pause_response = client.post(f"/jobs/{interrupt_job_id}/interrupt")
        assert pause_response.status_code == 200
        paused = wait_for_job_status(job_client, interrupt_job_id, {"paused"})
        assert paused.supports_resume is True

        resume_response = client.post(f"/jobs/{interrupt_job_id}/resume")
        assert resume_response.status_code == 200
        finished = wait_for_job_status(job_client, interrupt_job_id, {"succeeded"})
        assert finished.result is not None

    cancel_config = build_tiny_training_config(tmp_workspace / "cancel")
    cancel_config["training"]["total_timesteps"] = 256
    cancel_config = with_iteration_sleep(cancel_config, 0.2)

    cancel_response = client.train_async(cancel_config)
    assert cancel_response.status_code == 200
    cancel_job_id = cancel_response.json()["data"]["job_id"]

    wait_for_job_status(job_client, cancel_job_id, {"running", "succeeded"})
    cancel_request = client.post(f"/jobs/{cancel_job_id}/cancel")
    assert cancel_request.status_code == 200
    canceled = wait_for_job_status(job_client, cancel_job_id, {"canceled", "succeeded"})
    assert canceled.status in {"canceled", "succeeded"}


def test_http_service_async_submit_returns_before_worker_start(job_client, tmp_workspace: Path):
    client = ServiceHttpClient()
    config = build_tiny_training_config(tmp_workspace / "fast_submit")
    config["service"]["test_actor_start_delay_seconds"] = 1.0

    started_at = time.perf_counter()
    response = client.train_async(config)
    elapsed = time.perf_counter() - started_at

    assert response.status_code == 200
    body = response.json()
    job_id = body["data"]["job_id"]
    assert body["data"]["status"] == "submitted"
    assert elapsed < 0.5

    initial_status = client.get(f"/jobs/{job_id}")
    assert initial_status.status_code == 200
    initial_status_body = initial_status.json()["data"]
    assert initial_status_body["status"] == "submitted"
    assert initial_status_body["metadata"]["pending_reason"] == "waiting_for_actor_start"
    assert "waiting for Ray" in initial_status_body["metadata"]["status_hint"]

    finished = wait_for_job_status(job_client, job_id, {"running", "succeeded"}, timeout=30.0)
    assert finished.status in {"running", "succeeded"}
    finished = wait_for_job_status(job_client, job_id, {"succeeded"}, timeout=120.0)
    assert finished.result is not None


def test_http_service_result_returns_pending_response_without_blocking(job_client, tmp_workspace: Path):
    client = ServiceHttpClient()
    config = build_tiny_training_config(tmp_workspace / "result_pending")
    config["service"]["test_actor_start_delay_seconds"] = 1.5

    submit_response = client.train_async(config)
    assert submit_response.status_code == 200
    job_id = submit_response.json()["data"]["job_id"]

    started_at = time.perf_counter()
    result_response = client.get(f"/jobs/{job_id}/result")
    elapsed = time.perf_counter() - started_at

    assert elapsed < 0.5
    assert result_response.status_code == 200
    body = result_response.json()
    assert body["message"] == "result not ready"
    assert body["data"]["status"] == "submitted"
    assert body["data"]["result"] is None


def test_http_service_rejects_duplicate_job_id(job_client, tmp_workspace: Path):
    client = ServiceHttpClient()
    config = build_tiny_training_config(tmp_workspace / "dup_job")
    config["job_id"] = "duplicate-job-id"

    first = client.train_async(config)
    assert first.status_code == 200

    second = client.train_async(config)
    assert second.status_code == 409
    detail = second.json()["detail"]
    assert detail["type"] == "job_conflict"
    assert "job_id already exists" in detail["message"]


def test_http_service_only_one_duplicate_job_id_submit_succeeds_concurrently(job_client, tmp_workspace: Path):
    del job_client

    def _submit_once(index: int) -> int:
        client = ServiceHttpClient()
        try:
            config = build_tiny_training_config(tmp_workspace / f"dup_job_concurrent_{index}")
            config["job_id"] = "duplicate-job-id-concurrent"
            response = client.train_async(config)
            return response.status_code
        finally:
            client.close()

    with ThreadPoolExecutor(max_workers=2) as executor:
        statuses = list(executor.map(_submit_once, range(2)))

    assert statuses.count(200) == 1
    assert statuses.count(409) == 1


def test_http_service_warns_on_unknown_config_fields(job_client, tmp_workspace: Path):
    client = ServiceHttpClient()
    config = build_tiny_training_config(tmp_workspace / "unknown_fields")
    config["extra_top_level"] = {"foo": "bar"}
    config["environment"]["extra_env_flag"] = True

    response = client.train_async(config)

    assert response.status_code == 200
    warnings = response.json().get("warnings") or []
    unknown = next(item for item in warnings if item["type"] == "unknown_config_fields")
    assert "extra_top_level" in unknown["fields"]
    assert "environment.extra_env_flag" in unknown["fields"]


def test_http_service_rejects_non_object_config_string(job_client):
    del job_client
    client = ServiceHttpClient()

    response = client.post("/train/async", json={"config": "[]"})

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["type"] == "validation_error"
    assert "must decode to a JSON object" in detail["message"]


def test_http_service_query_jobs_rejects_empty_job_ids(job_client):
    del job_client
    client = ServiceHttpClient()

    response = client.post("/jobs/query", json={"job_ids": []})

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["type"] == "validation_error"
    assert "'job_ids' must be a non-empty array" in detail["message"]


def test_http_service_can_cancel_job_immediately_after_submit(job_client, tmp_workspace: Path):
    client = ServiceHttpClient()
    config = build_tiny_training_config(tmp_workspace / "cancel_immediately")
    config.setdefault("service", {})
    config["service"]["test_actor_start_delay_seconds"] = 2.0

    submit = client.train_async(config)
    assert submit.status_code == 200
    job_id = submit.json()["data"]["job_id"]

    cancel = client.post(f"/jobs/{job_id}/cancel")
    assert cancel.status_code == 200
    canceled = wait_for_job_status(job_client, job_id, {"canceled"})
    assert canceled.status == "canceled"


def test_http_service_cancel_finished_job_is_idempotent(job_client, tmp_workspace: Path):
    client = ServiceHttpClient()
    config = build_tiny_training_config(tmp_workspace / "cancel_finished")

    submit = client.train_async(config)
    assert submit.status_code == 200
    job_id = submit.json()["data"]["job_id"]
    finished = wait_for_job_status(job_client, job_id, {"succeeded"})
    assert finished.status == "succeeded"

    cancel = client.post(f"/jobs/{job_id}/cancel")
    assert cancel.status_code == 200
    canceled_snapshot = cancel.json()["data"]
    assert canceled_snapshot["status"] == "succeeded"


def test_http_service_multiple_clients_can_submit_and_query_jobs_concurrently(job_client, tmp_workspace: Path):
    del job_client

    def _submit_and_query(index: int) -> tuple[str, int]:
        client = ServiceHttpClient()
        try:
            config = build_tiny_training_config(tmp_workspace / f"concurrent_client_{index}")
            response = client.train_async(config)
            assert response.status_code == 200
            job_id = response.json()["data"]["job_id"]
            status = client.get(f"/jobs/{job_id}")
            assert status.status_code == 200
            return job_id, status.status_code
        finally:
            client.close()

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(_submit_and_query, range(4)))

    assert len({job_id for job_id, _ in results}) == 4
    assert all(status_code == 200 for _, status_code in results)


def test_http_service_multiple_server_processes_can_run_simultaneously(tmp_workspace: Path):
    server_a = tmp_workspace / "server_a"
    server_b = tmp_workspace / "server_b"
    server_a.mkdir(parents=True, exist_ok=True)
    server_b.mkdir(parents=True, exist_ok=True)

    with _run_http_service(server_a) as base_a, _run_http_service(server_b) as base_b:
        health_a = _curl_json(f"{base_a}/health")
        health_b = _curl_json(f"{base_b}/health")

    assert health_a["data"]["status"] in {"up", "degraded"}
    assert health_b["data"]["status"] in {"up", "degraded"}


def test_http_service_train_and_evaluate_endpoint(job_client, tmp_workspace: Path):
    client = ServiceHttpClient()
    config = build_tiny_training_config(tmp_workspace, task="train_and_evaluate")

    response = client.train_and_evaluate(config)
    assert response.status_code == 200
    job_id = response.json()["data"]["job_id"]

    finished = wait_for_job_status(job_client, job_id, {"succeeded"})
    assert finished.result is not None
    assert finished.result["evaluation_results"] is not None


def test_http_service_evaluate_endpoint(job_client, tmp_workspace: Path):
    client = ServiceHttpClient()
    config = build_tiny_training_config(tmp_workspace / "eval_train")

    train_response = client.train_sync(config)
    assert train_response.status_code == 200

    model_path = str(Path(config["training"]["checkpoint_dir"]) / "model.zip")
    eval_config = build_tiny_training_config(tmp_workspace / "eval_job", task="evaluate")
    eval_config["model_path"] = model_path

    response = client.evaluate(eval_config)
    assert response.status_code == 200
    job_id = response.json()["data"]["job_id"]

    finished = wait_for_job_status(job_client, job_id, {"succeeded"})
    assert finished.result is not None
    assert finished.result["mean_reward"] is not None


def test_http_service_step_trace_endpoint_returns_filtered_records(job_client, tmp_workspace: Path):
    client = ServiceHttpClient()
    train_config = build_tiny_training_config(tmp_workspace / "trace_train")

    train_response = client.train_sync(train_config)
    assert train_response.status_code == 200

    model_path = str(Path(train_config["training"]["checkpoint_dir"]) / "model.zip")
    eval_config = build_tiny_training_config(tmp_workspace / "trace_eval", task="evaluate")
    eval_config["model_path"] = model_path
    eval_config.setdefault("evaluation", {})
    eval_config["evaluation"]["num_episodes"] = 2
    eval_config["evaluation"]["step_trace"] = {
        "enabled": True,
        "include_action": True,
        "include_info": True,
    }

    response = client.evaluate(eval_config)
    assert response.status_code == 200
    job_id = response.json()["data"]["job_id"]

    finished = wait_for_job_status(job_client, job_id, {"succeeded"})
    assert finished.result is not None
    assert finished.result["step_trace_path"] is not None

    trace_response = client.get_job_step_trace(job_id, episode=1, start_step=1, end_step=2, limit=10)
    assert trace_response.status_code == 200
    trace_payload = trace_response.json()["data"]
    assert trace_payload["job_id"] == job_id
    assert trace_payload["returned_records"] >= 1
    assert all(item["episode"] == 1 for item in trace_payload["items"])
    assert all(1 <= int(item["step"]) <= 2 for item in trace_payload["items"])

    invalid_response = client.get_job_step_trace(job_id, start_step=3, end_step=1)
    assert invalid_response.status_code == 400
    assert invalid_response.json()["detail"]["type"] == "validation_error"


def test_http_service_run_and_frame_endpoints(job_client, tmp_workspace: Path):
    client = ServiceHttpClient()
    config = build_tiny_training_config(tmp_workspace / "run_train")

    train_response = client.train_sync(config)
    assert train_response.status_code == 200

    model_path = str(Path(config["training"]["checkpoint_dir"]) / "model.zip")
    run_config = build_tiny_training_config(tmp_workspace / "run_job", task="run")
    run_config["model_path"] = model_path
    run_config["run"] = {"max_steps": 3, "frame_buffer_size": 32, "deterministic": True}

    response = client.run(run_config)
    assert response.status_code == 200
    job_id = response.json()["data"]["job_id"]

    finished = wait_for_job_status(job_client, job_id, {"succeeded"})
    assert finished.result is not None
    assert finished.result["frame_count"] > 0

    latest_frame_response = client.get(f"/jobs/{job_id}/latest-frame")
    assert latest_frame_response.status_code == 200
    assert latest_frame_response.json()["data"]["jobId"] == job_id

    frames_response = client.get(f"/jobs/{job_id}/frames")
    assert frames_response.status_code == 200
    assert frames_response.json()["data"]["frameCount"] > 0


def test_http_service_rejects_invalid_payload(job_client):
    del job_client
    client = ServiceHttpClient()

    response = client.post("/jobs/submit", json={"config": ""})
    assert response.status_code == 400


def test_http_service_returns_detailed_route_not_found(job_client):
    del job_client
    client = ServiceHttpClient()

    response = client.get("/files/does-not-exist")
    assert response.status_code == 404
    detail = response.json()["detail"]
    assert detail["type"] == "route_not_found"
    assert "/files/does-not-exist" in detail["message"]
    assert "restart the HTTP service" in detail["hint"]


def test_http_service_can_list_local_directory_contents(job_client, tmp_workspace: Path):
    del job_client
    client = ServiceHttpClient()

    root = tmp_workspace / "browse_root"
    subdir = root / "subdir"
    hidden = root / ".hidden"
    file_path = root / "example.txt"
    subdir.mkdir(parents=True)
    hidden.write_text("secret", encoding="utf-8")
    file_path.write_text("hello", encoding="utf-8")

    response = client.post(
        "/files/list",
        json={
            "path": root.as_posix(),
            "include_hidden": False,
        },
    )
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["resolvedPath"] == root.as_posix()
    assert data["pathKind"] == "local_path"
    assert data["isDirectory"] is True

    item_names = [item["name"] for item in data["items"]]
    assert "subdir" in item_names
    assert "example.txt" in item_names
    assert ".hidden" not in item_names


def test_http_service_can_list_file_url_and_mounted_network_style_paths(job_client, tmp_workspace: Path):
    del job_client
    client = ServiceHttpClient()

    nfs_mount = tmp_workspace / "nfs_mount"
    nested = nfs_mount / "nested"
    nested.mkdir(parents=True)
    (nfs_mount / "from_nfs.txt").write_text("nfs-data", encoding="utf-8")

    file_url = nfs_mount.resolve().as_uri()
    file_url_response = client.post("/files/list", json={"path": file_url})
    assert file_url_response.status_code == 200
    file_url_data = file_url_response.json()["data"]
    assert file_url_data["pathKind"] == "file_url"
    assert any(item["name"] == "from_nfs.txt" for item in file_url_data["items"])

    network_style_path = f"//{nfs_mount.resolve().as_posix().lstrip('/')}"
    network_response = client.post("/files/list", json={"path": network_style_path})
    assert network_response.status_code == 200
    network_data = network_response.json()["data"]
    assert network_data["pathKind"] == "network_path"
    assert any(item["name"] == "nested" for item in network_data["items"])


def test_http_service_can_query_existing_evaluation_data(job_client, tmp_workspace: Path):
    del job_client
    client = ServiceHttpClient()

    root = tmp_workspace / "artifacts" / "exported" / "jobs"
    bundle_a = _write_evaluation_artifact_bundle(
        root / "job-a" / "evaluate",
        job_id="job-a",
        task="evaluate",
        created_at="2026-04-07T10:00:00Z",
        win_rate=0.75,
        success_rate=0.75,
        mean_reward=0.9,
        mean_episode_length=12.0,
        num_episodes=8,
        include_step_trace=True,
    )
    _write_evaluation_artifact_bundle(
        root / "job-b" / "train_and_evaluate",
        job_id="job-b",
        task="train_and_evaluate",
        created_at="2026-04-07T09:00:00Z",
        win_rate=0.25,
        success_rate=0.25,
        mean_reward=0.2,
        mean_episode_length=24.0,
        num_episodes=4,
        include_step_trace=False,
    )

    response = client.query_evaluation_data(
        {
            "roots": [root.as_posix()],
            "filters": {
                "tasks": ["evaluate"],
                "min_win_rate": 0.5,
                "has_step_trace": True,
            },
            "sort_by": "win_rate",
            "sort_order": "desc",
        }
    )

    assert response.status_code == 200
    data = response.json()["data"]
    assert data["total"] == 1
    assert data["discovered_sources"] == 2
    item = data["items"][0]
    assert item["job_id"] == "job-a"
    assert item["task"] == "evaluate"
    assert item["metrics"]["win_rate"] == pytest.approx(0.75)
    assert item["paths"]["artifact_index_path"] == bundle_a["artifact_index_path"].as_posix()
    assert item["paths"]["task_root_path"] == bundle_a["task_root_path"].as_posix()
    assert item["paths"]["evaluation_dir_path"] == bundle_a["evaluation_dir_path"].as_posix()
    assert item["paths"]["service_log_path"] == bundle_a["service_log_path"].as_posix()
    assert item["paths"]["coordinator_log_path"] == bundle_a["coordinator_log_path"].as_posix()
    assert item["step_trace"]["enabled"] is True
    assert item["step_trace"]["path"] == bundle_a["step_trace_path"].as_posix()


def test_http_service_query_evaluation_data_can_group_records_by_job_id(job_client, tmp_workspace: Path):
    del job_client
    client = ServiceHttpClient()

    root = tmp_workspace / "artifacts" / "exported" / "jobs"
    eval_bundle = _write_evaluation_artifact_bundle(
        root / "job-group-1" / "evaluate",
        job_id="job-group-1",
        task="evaluate",
        created_at="2026-04-07T10:00:00Z",
        win_rate=0.75,
        success_rate=0.75,
        mean_reward=0.9,
        mean_episode_length=12.0,
        num_episodes=8,
        include_step_trace=True,
    )
    train_eval_bundle = _write_evaluation_artifact_bundle(
        root / "job-group-1" / "train_and_evaluate",
        job_id="job-group-1",
        task="train_and_evaluate",
        created_at="2026-04-07T10:05:00Z",
        win_rate=0.25,
        success_rate=0.25,
        mean_reward=0.2,
        mean_episode_length=24.0,
        num_episodes=4,
        include_step_trace=False,
    )
    _write_evaluation_artifact_bundle(
        root / "job-group-2" / "evaluate",
        job_id="job-group-2",
        task="evaluate",
        created_at="2026-04-07T11:00:00Z",
        win_rate=0.5,
        success_rate=0.5,
        mean_reward=0.6,
        mean_episode_length=14.0,
        num_episodes=6,
        include_step_trace=True,
    )

    response = client.query_evaluation_data(
        {
            "roots": [root.as_posix()],
            "group_by": "job_id",
            "filters": {
                "job_ids": ["job-group-1"],
                "has_service_log": True,
                "has_evaluation_dir": True,
            },
            "sort_by": "created_at",
            "sort_order": "desc",
        }
    )

    assert response.status_code == 200
    data = response.json()["data"]
    assert data["total"] == 2
    assert data["group_by"] == "job_id"
    assert data["groups_total"] == 1
    assert len(data["groups"]) == 1
    group = data["groups"][0]
    assert group["job_id"] == "job-group-1"
    assert group["count"] == 2
    assert sorted(group["tasks"]) == ["evaluate", "train_and_evaluate"]
    assert eval_bundle["evaluation_dir_path"].as_posix() in group["paths"]["evaluation_dir_paths"]
    assert train_eval_bundle["evaluation_dir_path"].as_posix() in group["paths"]["evaluation_dir_paths"]
    assert eval_bundle["service_log_path"].as_posix() in group["paths"]["service_log_paths"]
    assert train_eval_bundle["service_log_path"].as_posix() in group["paths"]["service_log_paths"]


def test_http_service_query_evaluation_data_skips_incomplete_bundles(job_client, tmp_workspace: Path):
    del job_client
    client = ServiceHttpClient()

    root = tmp_workspace / "artifacts" / "exported" / "jobs"
    healthy_bundle = _write_evaluation_artifact_bundle(
        root / "job-healthy" / "evaluate",
        job_id="job-healthy",
        task="evaluate",
        created_at="2026-04-07T12:00:00Z",
        win_rate=0.8,
        success_rate=0.8,
        mean_reward=1.0,
        mean_episode_length=10.0,
        num_episodes=6,
        include_step_trace=False,
    )

    broken_task_root = root / "job-broken" / "evaluate"
    broken_task_root.mkdir(parents=True, exist_ok=True)
    (broken_task_root / "artifact_index.json").write_text(
        json.dumps(
            {
                "jobId": "job-broken",
                "task": "evaluate",
                "createdAt": "2026-04-07T11:00:00Z",
                "storage": {
                    "backend": "filesystem",
                    "taskRoot": broken_task_root.as_posix(),
                },
                "artifacts": {
                    "evaluationResultsPath": (broken_task_root / "evaluation" / "evaluation_results.json").as_posix(),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    response = client.query_evaluation_data(
        {
            "roots": [root.as_posix()],
            "sort_by": "created_at",
            "sort_order": "desc",
        }
    )

    assert response.status_code == 200
    data = response.json()["data"]
    assert data["discovered_sources"] == 2
    assert data["total"] == 1
    assert [item["job_id"] for item in data["items"]] == ["job-healthy"]
    assert data["items"][0]["paths"]["artifact_index_path"] == healthy_bundle["artifact_index_path"].as_posix()


def test_http_service_can_get_evaluation_data_detail_and_step_trace_preview(job_client, tmp_workspace: Path):
    del job_client
    client = ServiceHttpClient()

    task_root = tmp_workspace / "artifacts" / "exported" / "jobs" / "job-c" / "evaluate"
    bundle = _write_evaluation_artifact_bundle(
        task_root,
        job_id="job-c",
        task="evaluate",
        created_at="2026-04-07T11:00:00Z",
        win_rate=1.0,
        success_rate=1.0,
        mean_reward=1.5,
        mean_episode_length=6.0,
        num_episodes=3,
        include_step_trace=True,
    )

    response = client.get_evaluation_data_detail(
        {
            "path": task_root.as_posix(),
            "step_trace": {
                "episode": 1,
                "start_step": 1,
                "end_step": 2,
                "limit": 10,
            },
        }
    )

    assert response.status_code == 200
    data = response.json()["data"]
    record = data["record"]
    assert record["job_id"] == "job-c"
    assert record["artifact_index"]["jobId"] == "job-c"
    assert record["evaluation_results"]["win_rate"] == pytest.approx(1.0)
    assert record["paths"]["evaluation_results_path"] == bundle["evaluation_results_path"].as_posix()
    step_trace = data["step_trace"]
    assert step_trace["returned_records"] == 2
    assert step_trace["step_range"] == {"min": 1, "max": 2}
    assert [item["step"] for item in step_trace["items"]] == [1, 2]


def test_http_service_query_evaluation_data_supports_gzip_transport(tmp_workspace: Path):
    root = tmp_workspace / "artifacts" / "exported" / "jobs"
    for index in range(4):
        _write_evaluation_artifact_bundle(
            root / f"job-gzip-{index}" / "evaluate",
            job_id=f"job-gzip-{index}",
            task="evaluate",
            created_at=f"2026-04-07T13:0{index}:00Z",
            win_rate=0.7,
            success_rate=0.7,
            mean_reward=0.8,
            mean_episode_length=11.0,
            num_episodes=5,
            include_step_trace=True,
        )

    with _run_http_service(tmp_workspace) as base_url:
        headers, payload = _post_json_bytes(
            base_url,
            "/data/evaluations/query",
            {
                "roots": [root.as_posix()],
                "limit": 10,
                "include_artifact_index": True,
                "include_evaluation_results": True,
            },
            headers={"Accept-Encoding": "gzip"},
        )

    assert headers.get("content-encoding") == "gzip"
    body = json.loads(gzip.decompress(payload).decode("utf-8"))
    assert body["success"] is True
    assert body["data"]["total"] == 4
    assert body["data"]["items"][0]["job_id"].startswith("job-gzip-")


def test_http_service_can_download_evaluation_step_trace_as_jsonl(job_client, tmp_workspace: Path):
    del job_client
    client = ServiceHttpClient()

    task_root = tmp_workspace / "artifacts" / "exported" / "jobs" / "job-download" / "evaluate"
    _write_evaluation_artifact_bundle(
        task_root,
        job_id="job-download",
        task="evaluate",
        created_at="2026-04-07T14:00:00Z",
        win_rate=0.5,
        success_rate=0.5,
        mean_reward=0.5,
        mean_episode_length=8.0,
        num_episodes=2,
        include_step_trace=True,
    )

    response = client.post(
        "/data/evaluations/step-trace/download",
        json={
            "path": task_root.as_posix(),
            "format": "jsonl",
            "episode": 1,
            "start_step": 1,
            "end_step": 2,
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    body_lines = [json.loads(line) for line in response.text.strip().splitlines()]
    assert [item["step"] for item in body_lines] == [1, 2]


def test_http_service_can_export_evaluation_query_as_csv(job_client, tmp_workspace: Path):
    del job_client
    client = ServiceHttpClient()

    root = tmp_workspace / "artifacts" / "exported" / "jobs"
    _write_evaluation_artifact_bundle(
        root / "job-export-a" / "evaluate",
        job_id="job-export-a",
        task="evaluate",
        created_at="2026-04-07T10:00:00Z",
        win_rate=0.75,
        success_rate=0.75,
        mean_reward=0.9,
        mean_episode_length=12.0,
        num_episodes=8,
        include_step_trace=True,
    )
    _write_evaluation_artifact_bundle(
        root / "job-export-b" / "evaluate",
        job_id="job-export-b",
        task="evaluate",
        created_at="2026-04-07T11:00:00Z",
        win_rate=0.25,
        success_rate=0.25,
        mean_reward=0.2,
        mean_episode_length=24.0,
        num_episodes=4,
        include_step_trace=False,
    )

    output_path = tmp_workspace / "exports" / "evaluation-summary.csv"
    response = client.export_evaluation_csv(
        {
            "roots": [root.as_posix()],
            "query": {
                "from": "evaluation_records",
                "select": [
                    {"expr": "task"},
                    {"agg": "count", "expr": "*", "alias": "n"},
                    {"agg": "avg", "expr": "metrics.win_rate", "alias": "avg_win_rate"},
                ],
                "group_by": ["task"],
            },
            "output": {
                "path": output_path.as_posix(),
            },
        }
    )

    assert response.status_code == 200
    data = response.json()["data"]
    assert data["row_count"] == 1
    assert data["output"]["path"] == output_path.as_posix()
    lines = [line.strip() for line in output_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines[0] == "task,n,avg_win_rate"
    assert "evaluate,2,0.5" in lines[1]


def test_http_service_can_download_evaluation_step_trace_as_gzip(tmp_workspace: Path):
    task_root = tmp_workspace / "artifacts" / "exported" / "jobs" / "job-download-gzip" / "evaluate"
    _write_evaluation_artifact_bundle(
        task_root,
        job_id="job-download-gzip",
        task="evaluate",
        created_at="2026-04-07T15:00:00Z",
        win_rate=0.9,
        success_rate=0.9,
        mean_reward=1.2,
        mean_episode_length=7.0,
        num_episodes=4,
        include_step_trace=True,
    )

    with _run_http_service(tmp_workspace) as base_url:
        headers, payload = _post_json_bytes(
            base_url,
            "/data/evaluations/step-trace/download",
            {
                "path": task_root.as_posix(),
                "format": "jsonl.gz",
                "episode": 1,
                "start_step": 1,
                "end_step": 2,
                "filename": "trace.jsonl.gz",
            },
        )

    assert headers.get("content-type", "").startswith("application/gzip")
    assert headers.get("content-encoding") == "gzip"
    assert "trace.jsonl.gz" in headers.get("content-disposition", "")
    lines = gzip.decompress(payload).decode("utf-8").strip().splitlines()
    items = [json.loads(line) for line in lines]
    assert [item["step"] for item in items] == [1, 2]


def test_parse_mounts_text_can_extract_nfs_entries():
    mounts_text = """server-a:/exports/rayrl /mnt/rayrl_nfs nfs4 rw,relatime,vers=4.1 0 0
tmpfs /tmp tmpfs rw,nosuid,nodev 0 0
192.168.99.242:/shared/jobs /mnt/jobs nfs rw,relatime,vers=3 0 0
"""
    items = parse_mounts_text(mounts_text)

    assert len(items) == 2
    assert items[0]["mountPoint"] == "/mnt/jobs"
    assert items[0]["server"] == "192.168.99.242"
    assert items[0]["exportPath"] == "/shared/jobs"
    assert items[1]["mountPoint"] == "/mnt/rayrl_nfs"
    assert items[1]["fsType"] == "nfs4"


def test_http_service_can_list_current_nfs_mounts(job_client, monkeypatch):
    del job_client
    client = ServiceHttpClient()

    monkeypatch.setattr(
        http_service,
        "list_nfs_mounts",
        lambda: {
            "count": 1,
            "items": [
                {
                    "source": "192.168.99.242:/shared/jobs",
                    "mountPoint": "/mnt/rayrl_nfs",
                    "fsType": "nfs4",
                    "server": "192.168.99.242",
                    "exportPath": "/shared/jobs",
                    "options": ["rw", "relatime", "vers=4.1"],
                }
            ],
        },
    )

    response = client.get("/files/nfs-mounts")
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["count"] == 1
    assert data["items"][0]["mountPoint"] == "/mnt/rayrl_nfs"
    assert data["items"][0]["server"] == "192.168.99.242"


def test_mount_nfs_share_builds_expected_mount_command(monkeypatch, tmp_workspace: Path):
    commands = []

    class Completed:
        stdout = "mounted"
        stderr = ""

    def fake_run(command, check, capture_output, text):
        commands.append(command)
        assert check is True
        assert capture_output is True
        assert text is True
        return Completed()

    monkeypatch.setattr(file_browser.subprocess, "run", fake_run)
    monkeypatch.setattr(
        file_browser,
        "list_nfs_mounts",
        lambda: {
            "count": 1,
            "items": [
                {
                    "source": "192.168.99.242:/shared/jobs",
                    "mountPoint": (tmp_workspace / "mnt" / "jobs").as_posix(),
                    "fsType": "nfs",
                    "server": "192.168.99.242",
                    "exportPath": "/shared/jobs",
                    "options": ["rw", "port=2050", "mountport=2050"],
                }
            ],
        },
    )

    result = mount_nfs_share(
        server="192.168.99.242",
        export_path="/shared/jobs",
        mount_point=tmp_workspace / "mnt" / "jobs",
        port=2050,
        options=["rw"],
    )

    assert commands
    assert commands[0][:4] == ["mount", "-t", "nfs", "-o"]
    assert "port=2050" in commands[0][4]
    assert "mountport=2050" in commands[0][4]
    assert commands[0][5] == "192.168.99.242:/shared/jobs"
    assert result["mounted"] is True
    assert result["mounts"]["count"] == 1


def test_http_service_can_mount_nfs(job_client, monkeypatch):
    del job_client
    client = ServiceHttpClient()

    monkeypatch.setattr(
        http_service,
        "mount_nfs_share",
        lambda **kwargs: {
            "mounted": True,
            "source": "192.168.99.242:/shared/jobs",
            "mountPoint": "/mnt/rayrl_nfs",
            "fsType": "nfs",
            "options": ["rw", "port=2050", "mountport=2050"],
            "command": [
                "mount",
                "-t",
                "nfs",
                "-o",
                "rw,port=2050,mountport=2050",
                "192.168.99.242:/shared/jobs",
                "/mnt/rayrl_nfs",
            ],
            "stdout": "mounted",
            "stderr": "",
            "mounts": {
                "count": 1,
                "items": [
                    {
                        "source": "192.168.99.242:/shared/jobs",
                        "mountPoint": "/mnt/rayrl_nfs",
                        "fsType": "nfs",
                        "server": "192.168.99.242",
                        "exportPath": "/shared/jobs",
                        "options": ["rw", "port=2050", "mountport=2050"],
                    }
                ],
            },
        },
    )

    response = client.post(
        "/files/mount-nfs",
        json={
            "server": "192.168.99.242",
            "export_path": "/shared/jobs",
            "mount_point": "/mnt/rayrl_nfs",
            "port": 2050,
            "options": ["rw"],
        },
    )
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["mounted"] is True
    assert data["mountPoint"] == "/mnt/rayrl_nfs"
    assert data["mounts"]["count"] == 1


def test_http_service_mount_nfs_returns_detailed_subprocess_error(job_client, monkeypatch):
    del job_client
    client = ServiceHttpClient()

    monkeypatch.setattr(
        http_service,
        "mount_nfs_share",
        lambda **kwargs: (_ for _ in ()).throw(
            subprocess.CalledProcessError(
                returncode=32,
                cmd=["mount", "-t", "nfs", "192.168.99.242:/HT", "/mnt/ht_nfs"],
                output="",
                stderr="mount: /mnt/ht_nfs: permission denied.",
            )
        ),
    )

    response = client.post(
        "/files/mount-nfs",
        json={
            "server": "192.168.99.242",
            "export_path": "/HT",
            "mount_point": "/mnt/ht_nfs",
            "port": 2050,
        },
    )
    assert response.status_code == 500
    detail = response.json()["detail"]
    assert detail["type"] == "nfs_mount_error"
    assert detail["returncode"] == 32
    assert "permission denied" in detail["stderr"]
    assert "Check mount permissions" in detail["hint"]


def test_unmount_nfs_share_builds_expected_umount_command(monkeypatch, tmp_workspace: Path):
    commands = []

    class Completed:
        stdout = "unmounted"
        stderr = ""

    def fake_run(command, check, capture_output, text):
        commands.append(command)
        assert check is True
        assert capture_output is True
        assert text is True
        return Completed()

    monkeypatch.setattr(file_browser.subprocess, "run", fake_run)
    monkeypatch.setattr(file_browser, "list_nfs_mounts", lambda: {"count": 0, "items": []})

    mount_point = tmp_workspace / "mnt" / "jobs"
    mount_point.mkdir(parents=True)

    result = unmount_nfs_share(mount_point=mount_point, lazy=True, force=True)

    assert commands == [["umount", "-f", "-l", mount_point.resolve().as_posix()]]
    assert result["unmounted"] is True
    assert result["mounts"]["count"] == 0


def test_http_service_can_unmount_nfs(job_client, monkeypatch):
    del job_client
    client = ServiceHttpClient()

    monkeypatch.setattr(
        http_service,
        "unmount_nfs_share",
        lambda **kwargs: {
            "unmounted": True,
            "mountPoint": "/mnt/rayrl_nfs",
            "command": ["umount", "-l", "/mnt/rayrl_nfs"],
            "stdout": "unmounted",
            "stderr": "",
            "mounts": {"count": 0, "items": []},
        },
    )

    response = client.post(
        "/files/unmount-nfs",
        json={
            "mount_point": "/mnt/rayrl_nfs",
            "lazy": True,
            "force": False,
        },
    )
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["unmounted"] is True
    assert data["mountPoint"] == "/mnt/rayrl_nfs"
    assert data["mounts"]["count"] == 0


@pytest.mark.integration
def test_http_service_health_and_train_sync_via_curl(tmp_workspace: Path):
    config = build_tiny_training_config(tmp_workspace / "curl_sync")

    with _run_http_service(tmp_workspace) as base_url:
        health_body = _curl_json(f"{base_url}/health")
        assert health_body["success"] is True
        assert health_body["data"]["status"] == "up"

        train_body = _curl_json(
            "-X",
            "POST",
            f"{base_url}/train",
            "-H",
            "Content-Type: application/json",
            "-d",
            json.dumps(config),
        )
        assert train_body["success"] is True
        assert train_body["data"]["result"]["train_success"] is True

    model_path = Path(config["training"]["checkpoint_dir"]) / "model.zip"
    assert model_path.exists()
