from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass
class _FakeSnapshot:
    job_id: str
    status: str
    message: str
    task: str = "train"
    metadata: dict = field(default_factory=dict)
    result: dict | None = None
    error: dict | None = None
    completed_iterations: int | None = None
    total_iterations: int | None = None
    progress_percent: float | None = None


class _FakeClient:
    def __init__(self):
        self.calls = []

    def submit_job(self, config):
        self.calls.append(("submit_job", config))
        return {"job_id": "job-adapter-1", "status": "submitted"}

    def get_job(self, job_id):
        self.calls.append(("get_job", job_id))
        return _FakeSnapshot(
            job_id=job_id,
            status="succeeded",
            message="finished",
            metadata={
                "worker": "local",
                "submitted_config": {"task": "train"},
                "effective_config": {"task": "train", "training": {"algorithm": "PPO"}},
                "resolved_runtime": {"execution": {"mode": "service"}},
            },
            result={"artifacts": [{"kind": "model", "path": "/tmp/model.zip"}]},
            completed_iterations=10,
            total_iterations=10,
            progress_percent=100.0,
        )

    def list_jobs(self, status=None, *, statuses=None, task=None, tasks=None, limit=100, offset=0):
        self.calls.append(("list_jobs", status, statuses, task, tasks, limit, offset))
        return [
            _FakeSnapshot(job_id="job-adapter-1", status="submitted", message="queued", progress_percent=0.0),
            _FakeSnapshot(
                job_id="job-adapter-2",
                status="succeeded",
                message="done",
                completed_iterations=10,
                total_iterations=10,
                progress_percent=100.0,
            ),
        ]

    def get_logs(self, job_id, tail=200):
        self.calls.append(("get_logs", job_id, tail))
        return {"job_id": job_id, "lines": ["log-1", "log-2"]}

    def cancel_job(self, job_id):
        self.calls.append(("cancel_job", job_id))
        return _FakeSnapshot(
            job_id=job_id,
            status="canceling",
            message="cancel requested",
            metadata={"worker": "local"},
            completed_iterations=3,
            total_iterations=10,
            progress_percent=30.0,
        )


def test_job_backend_adapter_uses_existing_job_service_client(monkeypatch):
    from src.application.services.execution_service import JobBackendAdapter

    fake_client = _FakeClient()
    captured = {}

    def _fake_get_job_service_client(ray_address=None, config=None):
        captured["ray_address"] = ray_address
        captured["config"] = config
        return fake_client

    monkeypatch.setattr(
        "src.application.services.execution_service.get_job_service_client",
        _fake_get_job_service_client,
    )

    adapter = JobBackendAdapter()
    query_config = {"ray": {"address": "ray://127.0.0.1:10001"}, "job_store": {"enabled": True}}
    submit_result = adapter.submit_job(ray_address="ray://127.0.0.1:10001", config={"task": "train"})
    list_result = adapter.list_jobs(
        ray_address="ray://127.0.0.1:10001",
        filters={"status": "submitted"},
        config=query_config,
    )
    status_result = adapter.get_job_status(
        ray_address="ray://127.0.0.1:10001",
        job_id="job-adapter-1",
        config=query_config,
    )
    logs_result = adapter.get_job_logs(
        ray_address="ray://127.0.0.1:10001",
        job_id="job-adapter-1",
        tail=20,
        config=query_config,
    )
    result_result = adapter.get_job_result(
        ray_address="ray://127.0.0.1:10001",
        job_id="job-adapter-1",
        config=query_config,
    )
    cancel_result = adapter.cancel_job(ray_address="ray://127.0.0.1:10001", job_id="job-adapter-1")
    artifacts_result = adapter.fetch_artifacts(
        ray_address="ray://127.0.0.1:10001",
        job_id="job-adapter-1",
        config=query_config,
    )

    assert submit_result["job_id"] == "job-adapter-1"
    assert list_result["total"] == 2
    assert list_result["items"][0]["progress_percent"] == 0.0
    assert list_result["items"][1]["progress_percent"] == 100.0
    assert status_result == {
        "job_id": "job-adapter-1",
        "status": "succeeded",
        "message": "finished",
        "metadata": {
            "worker": "local",
            "submitted_config": {"task": "train"},
            "effective_config": {"task": "train", "training": {"algorithm": "PPO"}},
            "resolved_runtime": {"execution": {"mode": "service"}},
        },
        "completed_iterations": 10,
        "total_iterations": 10,
        "progress_percent": 100.0,
    }
    assert logs_result == {"job_id": "job-adapter-1", "lines": ["log-1", "log-2"]}
    assert result_result == {
        "job_id": "job-adapter-1",
        "task": "train",
        "status": "succeeded",
        "message": "finished",
        "completed_iterations": 10,
        "total_iterations": 10,
        "progress_percent": 100.0,
        "error": None,
        "submitted_config": {"task": "train"},
        "effective_config": {"task": "train", "training": {"algorithm": "PPO"}},
        "resolved_runtime": {"execution": {"mode": "service"}},
        "result": {"artifacts": [{"kind": "model", "path": "/tmp/model.zip"}]},
        "artifacts": [{"kind": "model", "path": "/tmp/model.zip"}],
    }
    assert cancel_result == {
        "job_id": "job-adapter-1",
        "status": "canceling",
        "message": "cancel requested",
        "metadata": {"worker": "local"},
        "completed_iterations": 3,
        "total_iterations": 10,
        "progress_percent": 30.0,
    }
    assert artifacts_result == {
        "job_id": "job-adapter-1",
        "artifacts": [{"kind": "model", "path": "/tmp/model.zip"}],
    }
    assert captured["ray_address"] == "ray://127.0.0.1:10001"
    assert captured["config"] == query_config
    assert fake_client.calls == [
        ("submit_job", {"task": "train"}),
        ("list_jobs", "submitted", None, None, None, 100, 0),
        ("get_job", "job-adapter-1"),
        ("get_logs", "job-adapter-1", 20),
        ("get_job", "job-adapter-1"),
        ("cancel_job", "job-adapter-1"),
        ("get_job", "job-adapter-1"),
    ]


def test_job_backend_adapter_recomputes_stale_zero_progress_from_training_history(tmp_path):
    from src.application.services.execution_service import JobBackendAdapter

    workspace_dir = tmp_path / "workspace"
    workspace_dir.mkdir()
    history_path = workspace_dir / "artifacts" / "training_history.json"
    history_path.parent.mkdir(parents=True)
    history_path.write_text(
        json.dumps(
            [
                {"iteration": 1},
                {"iteration": 2},
                {"iteration": 3},
                {"iteration": 4},
                {"iteration": 5},
            ]
        ),
        encoding="utf-8",
    )
    snapshot = _FakeSnapshot(
        job_id="job-running-1",
        status="running",
        message="training",
        metadata={
            "effective_config": {
                "training": {
                    "total_timesteps": 1000,
                    "rllib": {"train_batch_size": 100},
                },
                "storage": {
                    "resolved": {
                        "training_history_path": "artifacts/training_history.json",
                    }
                },
                "runtime_extensions": {
                    "workspaces": [{"uri": workspace_dir.as_uri()}],
                },
            }
        },
        progress_percent=0.0,
    )

    payload = JobBackendAdapter._enrich_progress(
        {
            "job_id": snapshot.job_id,
            "status": snapshot.status,
            "message": snapshot.message,
            "progress_percent": snapshot.progress_percent,
        },
        snapshot,
    )

    assert payload["completed_iterations"] == 5
    assert payload["total_iterations"] == 10
    assert payload["progress_percent"] == 50.0


def test_job_service_client_refreshes_for_stale_remote_workspace_errors():
    from src.service.ray_job_manager import JobServiceClient

    client = JobServiceClient(manager=None, ray_address="ray://127.0.0.1:10001", config=None)

    assert client._should_refresh_manager(
        FileNotFoundError("python path 'src' not found in remote workspace /tmp/workspace")
    )
    assert client._should_refresh_manager(ModuleNotFoundError("No module named 'src.demo_ext'"))
    assert client._should_refresh_manager(RuntimeError("manager code version mismatch: local=new remote=old"))
