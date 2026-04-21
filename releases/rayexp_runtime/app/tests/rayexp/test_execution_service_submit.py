from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import textwrap


class _FakeJobBackend:
    def __init__(self):
        self.calls = []
        self._submit_counter = 0
        self.jobs = {
            "job-001": {
                "job_id": "job-001",
                "status": "submitted",
                "message": "waiting for scheduling",
                "metadata": {"queue": "default"},
                "completed_iterations": 0,
                "total_iterations": 8,
                "progress_percent": 0.0,
                "result": {"train_success": True},
                "artifacts": [{"kind": "model", "path": "/tmp/model.zip"}],
            }
        }

    def submit_job(self, *, ray_address, config):
        self.calls.append(("submit_job", ray_address, config))
        self._submit_counter += 1
        return {"job_id": f"job-{self._submit_counter:03d}", "status": "submitted"}

    def get_job_status(self, *, ray_address, job_id, config=None):
        self.calls.append(("get_job_status", ray_address, job_id, config))
        item = self.jobs[job_id]
        return {
            "job_id": item["job_id"],
            "status": item["status"],
            "message": item["message"],
            "metadata": item["metadata"],
            "completed_iterations": item["completed_iterations"],
            "total_iterations": item["total_iterations"],
            "progress_percent": item["progress_percent"],
        }

    def cancel_job(self, *, ray_address, job_id):
        self.calls.append(("cancel_job", ray_address, job_id))
        return {"job_id": job_id, "status": "canceling"}

    def fetch_artifacts(self, *, ray_address, job_id, config=None):
        self.calls.append(("fetch_artifacts", ray_address, job_id, config))
        item = self.jobs[job_id]
        return {"job_id": job_id, "artifacts": item["artifacts"]}

    def get_job_result(self, *, ray_address, job_id, config=None):
        self.calls.append(("get_job_result", ray_address, job_id, config))
        item = self.jobs[job_id]
        return {
            "job_id": job_id,
            "task": "train",
            "status": item["status"],
            "message": item["message"],
            "completed_iterations": item["completed_iterations"],
            "total_iterations": item["total_iterations"],
            "progress_percent": item["progress_percent"],
            "result": item["result"],
            "artifacts": item["artifacts"],
        }

    def list_jobs(self, *, ray_address, filters=None, config=None):
        self.calls.append(("list_jobs", ray_address, filters, config))
        return {
            "items": [
                {"job_id": "job-001", "status": "submitted", "progress_percent": 0.0},
                {"job_id": "job-002", "status": "succeeded", "progress_percent": 100.0},
            ],
            "total": 2,
        }

    def get_job_logs(self, *, ray_address, job_id, tail=200, config=None):
        self.calls.append(("get_job_logs", ray_address, job_id, tail, config))
        return {
            "job_id": job_id,
            "lines": ["line-1", "line-2"],
        }


class _MissingJobBackend(_FakeJobBackend):
    def list_jobs(self, *, ray_address, filters=None, config=None):
        self.calls.append(("list_jobs", ray_address, filters, config))
        return {"items": [], "total": 0}

    def get_job_status(self, *, ray_address, job_id, config=None):
        self.calls.append(("get_job_status", ray_address, job_id, config))
        raise KeyError(job_id)


class _MissingRemoteJobClient:
    def get_job(self, job_id):
        raise KeyError(job_id)

    def get_logs(self, job_id, tail=200):
        raise KeyError(job_id)


class _ActivePressureBackend(_FakeJobBackend):
    def __init__(self, items):
        super().__init__()
        self._items = items

    def list_jobs(self, *, ray_address, filters=None, config=None):
        self.calls.append(("list_jobs", ray_address, filters, config))
        return {"items": list(self._items), "total": len(self._items)}


def test_execution_service_submit_uses_rendered_config_and_backend(rayexp_project: Path):
    from src.application.services.execution_service import ExecutionService

    backend = _FakeJobBackend()
    service = ExecutionService(job_backend=backend)
    experiment_ref = rayexp_project / "experiments" / "train_demo.yaml"

    submission = service.submit_experiment(rayexp_project, experiment_ref)
    listing = service.list_jobs(project_dir=rayexp_project, filters={"status": "submitted"})
    status = service.query_job("job-001", project_dir=rayexp_project)
    logs = service.get_job_logs("job-001", project_dir=rayexp_project, tail=20)
    result = service.get_job_result("job-001", project_dir=rayexp_project)
    cancel = service.cancel_job("job-001", project_dir=rayexp_project)
    artifacts = service.fetch_artifacts("job-001", project_dir=rayexp_project)

    assert submission["job_id"] == "job-001"
    assert submission["task"] == "train"
    assert submission["status"] == "submitted"
    assert submission["warnings"] == []
    assert submission["resolved_runtime"]["ray"]["address"] == "ray://127.0.0.1:10001"
    assert submission["artifact_plan"]["policy"] == "local_cache_and_remote_persist"
    assert listing["total"] == 2

    submitted_to_backend = backend.calls[0][2]
    assert submitted_to_backend["task"] == "train"
    assert submitted_to_backend["training"]["algorithm"] == "PPO"
    assert submitted_to_backend["environment"]["task"]["type"] == "multi_agent_chase"
    assert isinstance(submitted_to_backend["__prepared_job_config__"], dict)
    assert submitted_to_backend["__prepared_job_config__"]["task"] == "train"
    assert submitted_to_backend["__prepared_job_config__"]["environment"]["module"] == "src.envs.ob_gym_multi_satellite"

    assert status["job_id"] == "job-001"
    assert status["status"] == "submitted"
    assert status["message"] == "waiting for scheduling"
    assert status["progress_percent"] == 0.0
    assert status["completed_iterations"] == 0
    assert status["total_iterations"] == 8
    assert logs["lines"] == ["line-1", "line-2"]
    assert result["job_id"] == "job-001"
    assert result["task"] == "train"
    assert result["progress_percent"] == 0.0
    assert result["result"]["train_success"] is True
    assert result["artifacts"][0]["kind"] == "model"
    assert cancel["status"] == "canceling"
    assert artifacts["artifacts"][0]["kind"] == "model"

    assert backend.calls[0][0] == "submit_job"
    assert backend.calls[0][1] == "ray://127.0.0.1:10001"
    expected_backend_config = {
        "ray": {"mode": "remote", "address": "ray://127.0.0.1:10001"},
        "artifact_storage": {
            "enabled": True,
            "backend": "filesystem",
            "root_dir": "./artifacts/persisted",
        },
        "job_store": {
            "enabled": True,
            "backend": "filesystem",
            "root_dir": (rayexp_project / "artifacts" / "job_store").resolve().as_posix(),
            "jobs_dir": (rayexp_project / "artifacts" / "job_store" / "jobs").resolve().as_posix(),
            "index": {
                "enabled": True,
                "mode": "sharded",
                "root_dir": (rayexp_project / "artifacts" / "job_store" / "index").resolve().as_posix(),
                "shard_count": 16,
                "authoritative": True,
            },
        },
    }
    assert backend.calls[1] == ("list_jobs", "ray://127.0.0.1:10001", {"status": "submitted"}, expected_backend_config)
    assert backend.calls[2] == ("get_job_status", "ray://127.0.0.1:10001", "job-001", expected_backend_config)
    assert backend.calls[3] == ("get_job_logs", "ray://127.0.0.1:10001", "job-001", 20, expected_backend_config)
    assert backend.calls[4] == ("get_job_result", "ray://127.0.0.1:10001", "job-001", expected_backend_config)
    assert backend.calls[5] == ("cancel_job", "ray://127.0.0.1:10001", "job-001")
    assert backend.calls[6] == ("fetch_artifacts", "ray://127.0.0.1:10001", "job-001", expected_backend_config)


def test_execution_service_submit_blocks_when_project_active_job_guard_exceeds_limit(rayexp_project: Path):
    from src.application.services.execution_service import ExecutionService

    (rayexp_project / ".rayexp" / "project.yaml").write_text(
        textwrap.dedent(
            """
            project:
              name: rayexp-demo

            system:
              execution:
                mode: direct
              ray:
                mode: remote
                address: ray://127.0.0.1:10001
              job_store:
                enabled: true
                backend: filesystem
                root_dir: ./artifacts/job_store
                index:
                  root_dir: ./artifacts/job_store/index
                  shard_count: 16
                  authoritative: true
              artifact_storage:
                enabled: true
                backend: filesystem
                root_dir: ./artifacts/persisted
              artifact_policy:
                mode: local_cache_and_remote_persist
              runtime_guards:
                active_jobs:
                  enabled: true
                  mode: strict
                  max_active_jobs: 2
                  max_running_jobs: 1
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    backend = _ActivePressureBackend(
        [
            {"job_id": "job-running", "status": "running", "updated_at": datetime.now(timezone.utc).isoformat()},
            {"job_id": "job-submitted", "status": "submitted", "updated_at": datetime.now(timezone.utc).isoformat()},
        ]
    )
    service = ExecutionService(job_backend=backend)
    experiment_ref = rayexp_project / "experiments" / "train_demo.yaml"

    with pytest.raises(ValueError, match="active job pressure would exceed limit"):
        service.submit_experiment(rayexp_project, experiment_ref)

    assert [call[0] for call in backend.calls] == ["list_jobs"]


def test_execution_service_submit_ignores_stale_active_jobs_and_injects_progress_watchdog(rayexp_project: Path):
    from src.application.services.execution_service import ExecutionService

    (rayexp_project / ".rayexp" / "project.yaml").write_text(
        textwrap.dedent(
            """
            project:
              name: rayexp-demo

            system:
              execution:
                mode: direct
              ray:
                mode: remote
                address: ray://127.0.0.1:10001
              job_store:
                enabled: true
                backend: filesystem
                root_dir: ./artifacts/job_store
                index:
                  root_dir: ./artifacts/job_store/index
                  shard_count: 16
                  authoritative: true
              artifact_storage:
                enabled: true
                backend: filesystem
                root_dir: ./artifacts/persisted
              artifact_policy:
                mode: local_cache_and_remote_persist
              runtime_guards:
                active_jobs:
                  enabled: true
                  mode: strict
                  max_active_jobs: 1
                  stale_after_seconds: 60
                progress_watchdog:
                  enabled: true
                  timeout_seconds: 900
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    stale_time = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    backend = _ActivePressureBackend(
        [
            {"job_id": "job-stale", "status": "running", "updated_at": stale_time},
        ]
    )
    service = ExecutionService(job_backend=backend)
    experiment_ref = rayexp_project / "experiments" / "train_demo.yaml"

    submission = service.submit_experiment(rayexp_project, experiment_ref)

    assert submission["job_id"] == "job-001"
    assert any("ignored stale active jobs older than 60s" in warning for warning in submission["warnings"])
    submit_payload = next(call[2] for call in backend.calls if call[0] == "submit_job")
    assert submit_payload["service"]["progress_watchdog"] == {"enabled": True, "timeout_seconds": 900}


def test_job_backend_adapter_falls_back_to_job_store_snapshot(monkeypatch):
    from src.application.services.execution_service import JobBackendAdapter

    adapter = JobBackendAdapter()
    snapshot_payload = {
        "job_id": "job-store-001",
        "jobId": "job-store-001",
        "task": "train",
        "status": "running",
        "message": "job running",
        "metadata": {},
        "completed_iterations": 5,
        "total_iterations": 10,
        "progress_percent": 50.0,
        "result": {},
        "artifacts": [],
        "created_at": "now",
        "updated_at": "now",
        "createdAt": "now",
        "updatedAt": "now",
    }

    class _Store:
        def get_snapshot(self, job_id):
            assert job_id == "job-store-001"
            return snapshot_payload

        def get_logs(self, job_id, tail=200):
            assert job_id == "job-store-001"
            return {"job_id": job_id, "items": [{"message": "persisted"}], "tail": tail, "total": 1, "status": "running"}

    monkeypatch.setattr(
        "src.application.services.execution_service.get_job_service_client",
        lambda ray_address=None, config=None: _MissingRemoteJobClient(),
    )
    monkeypatch.setattr(
        "src.application.services.execution_service.build_job_state_store",
        lambda config: _Store(),
    )

    config = {"job_store": {"enabled": True, "backend": "filesystem", "root_dir": "/tmp/demo"}}

    status = adapter.get_job_status(ray_address=None, job_id="job-store-001", config=config)
    result = adapter.get_job_result(ray_address=None, job_id="job-store-001", config=config)
    logs = adapter.get_job_logs(ray_address=None, job_id="job-store-001", tail=20, config=config)

    assert status["job_id"] == "job-store-001"
    assert status["completed_iterations"] == 5
    assert result["job_id"] == "job-store-001"
    assert result["progress_percent"] == 50.0
    assert logs["items"][0]["message"] == "persisted"
    assert logs["tail"] == 20


def test_job_backend_adapter_prefers_job_store_before_remote_client(monkeypatch):
    from src.application.services.execution_service import JobBackendAdapter

    adapter = JobBackendAdapter()
    calls = {"remote_client": 0}
    snapshot_payload = {
        "job_id": "job-store-002",
        "jobId": "job-store-002",
        "task": "train",
        "status": "running",
        "message": "job running",
        "metadata": {},
        "completed_iterations": 7,
        "total_iterations": 10,
        "progress_percent": 70.0,
        "result": {},
        "artifacts": [],
        "created_at": "now",
        "updated_at": "now",
        "createdAt": "now",
        "updatedAt": "now",
    }

    class _Store:
        def get_snapshot(self, job_id):
            assert job_id == "job-store-002"
            return snapshot_payload

        def get_logs(self, job_id, tail=200):
            return {"job_id": job_id, "items": [{"message": "persisted"}], "tail": tail, "total": 1, "status": "running"}

    def _unexpected_remote_client(ray_address=None, config=None):
        calls["remote_client"] += 1
        raise AssertionError("remote client should not be used when job_store already has the snapshot")

    monkeypatch.setattr(
        "src.application.services.execution_service.get_job_service_client",
        _unexpected_remote_client,
    )
    monkeypatch.setattr(
        "src.application.services.execution_service.build_job_state_store",
        lambda config: _Store(),
    )

    config = {"job_store": {"enabled": True, "backend": "filesystem", "root_dir": "/tmp/demo"}}
    result = adapter.get_job_result(ray_address=None, job_id="job-store-002", config=config)

    assert result["job_id"] == "job-store-002"
    assert result["completed_iterations"] == 7
    assert calls["remote_client"] == 0


def test_execution_service_submit_expands_sweep_into_multiple_jobs(rayexp_project: Path):
    from src.application.services.execution_service import ExecutionService

    experiment_ref = rayexp_project / "experiments" / "train_sweep_submit.yaml"
    experiment_ref.write_text(
        (
            "name: train_sweep_submit\n\n"
            "experiment:\n"
            "  task: train\n"
            "  environment: orbital_satellite_base\n"
            "  task_definition: chase_capture\n"
            "  algorithm: rllib_ppo\n"
            "  storage: local_default\n"
            "  sweep:\n"
            "    training.total_timesteps:\n"
            "      kind: values\n"
            "      values: [2048, 4096]\n"
            "    training.extra.seed:\n"
            "      kind: values\n"
            "      values: [1, 2]\n"
        ),
        encoding="utf-8",
    )

    backend = _FakeJobBackend()
    service = ExecutionService(job_backend=backend)

    submission = service.submit_experiment(rayexp_project, experiment_ref)

    assert submission["mode"] == "batch"
    assert submission["count"] == 4
    assert submission["status"] == "submitted"
    assert [item["job_id"] for item in submission["items"]] == [
        "job-001",
        "job-002",
        "job-003",
        "job-004",
    ]
    assert submission["items"][0]["variant_index"] == 0
    assert submission["items"][0]["sweep_values"] == {
        "training.total_timesteps": 2048,
        "training.extra.seed": 1,
    }
    assert len([call for call in backend.calls if call[0] == "submit_job"]) == 4
    submitted_configs = [call[2] for call in backend.calls if call[0] == "submit_job"]
    assert [cfg["training"]["total_timesteps"] for cfg in submitted_configs] == [2048, 2048, 4096, 4096]
    assert [cfg["training"]["extra"]["seed"] for cfg in submitted_configs] == [1, 2, 1, 2]
    assert all(isinstance(cfg.get("__prepared_job_config__"), dict) for cfg in submitted_configs)


def test_execution_service_submit_blocks_when_project_parallelism_guard_is_strict(rayexp_project: Path):
    from src.application.services.execution_service import ExecutionService

    project_file = rayexp_project / ".rayexp" / "project.yaml"
    project_file.write_text(
        (
            "project:\n"
            "  name: rayexp-demo\n\n"
            "system:\n"
            "  execution:\n"
            "    mode: direct\n"
            "  ray:\n"
            "    mode: remote\n"
            "    address: ray://127.0.0.1:10001\n"
            "  job_store:\n"
            "    enabled: true\n"
            "    backend: filesystem\n"
            "    root_dir: ./artifacts/job_store\n"
            "    index:\n"
            "      root_dir: ./artifacts/job_store/index\n"
            "      shard_count: 16\n"
            "      authoritative: true\n"
            "  artifact_storage:\n"
            "    enabled: true\n"
            "    backend: filesystem\n"
            "    root_dir: ./artifacts/persisted\n"
            "  artifact_policy:\n"
            "    mode: local_cache_and_remote_persist\n"
            "  runtime_guards:\n"
            "    parallelism:\n"
            "      enabled: true\n"
            "      mode: strict\n"
            "      max_estimated_inner_workers: 16\n"
            "      max_estimated_total_workers: 24\n"
        ),
        encoding="utf-8",
    )

    (rayexp_project / "configs" / "environments" / "heavy_parallel_env.yaml").write_text(
        (
            "name: heavy_parallel_env\n\n"
            "environment:\n"
            "  module: src.envs.ob_gym_multi_satellite\n"
            "  class: MultiAgentOrbitalSatelliteGraphEnv\n"
            "  use_compute_graph_proxy: true\n"
            "  propagation_backend: ray_actors\n"
            "  propagation_workers: 4\n"
            "  num_red: 1\n"
            "  num_blue: 1\n"
        ),
        encoding="utf-8",
    )

    experiment_ref = rayexp_project / "experiments" / "train_parallel_guard_strict.yaml"
    experiment_ref.write_text(
        (
            "name: train_parallel_guard_strict\n\n"
            "experiment:\n"
            "  task: train\n"
            "  environment: heavy_parallel_env\n"
            "  task_definition: chase_capture\n"
            "  algorithm: rllib_ppo\n"
            "  storage: local_default\n"
            "  training:\n"
            "    rllib:\n"
            "      num_env_runners: 8\n"
            "      num_envs_per_env_runner: 2\n"
        ),
        encoding="utf-8",
    )

    backend = _FakeJobBackend()
    service = ExecutionService(job_backend=backend)

    with pytest.raises(ValueError) as exc_info:
        service.submit_experiment(rayexp_project, experiment_ref)

    assert "estimated inner Ray workers 32 exceeds limit 16" in str(exc_info.value)
    assert backend.calls == []


def test_execution_service_ephemeral_local_ray_records_placeholder_status(rayexp_project: Path):
    from src.application.services.execution_service import ExecutionService

    project_file = rayexp_project / ".rayexp" / "project.yaml"
    project_file.write_text(
        (
            "project:\n"
            "  name: rayexp-demo\n\n"
            "system:\n"
            "  execution:\n"
            "    mode: direct\n"
            "  ray:\n"
            "    mode: remote\n"
            "    address: \n"
            "  artifact_storage:\n"
            "    enabled: true\n"
            "    backend: filesystem\n"
            "    root_dir: ./artifacts/persisted\n"
            "  artifact_policy:\n"
            "    mode: local_cache_and_remote_persist\n"
        ),
        encoding="utf-8",
    )

    submit_backend = _FakeJobBackend()
    submit_service = ExecutionService(job_backend=submit_backend)
    experiment_ref = rayexp_project / "experiments" / "train_demo.yaml"

    submission = submit_service.submit_experiment(rayexp_project, experiment_ref)
    query_service = ExecutionService(job_backend=_MissingJobBackend())
    listing = query_service.list_jobs(project_dir=rayexp_project)
    status = query_service.query_job("job-001", project_dir=rayexp_project)

    assert submission["warnings"]
    assert "ephemeral local Ray instance" in submission["warnings"][0]
    assert listing["total"] == 1
    assert listing["items"][0]["job_id"] == "job-001"
    assert listing["items"][0]["status"] == "submitted"
    assert "process-scoped ephemeral local Ray fallback" in listing["items"][0]["message"]
    assert listing["warnings"]
    assert status["job_id"] == "job-001"
    assert status["status"] == "submitted"
    assert status["warnings"]


def test_execution_service_ephemeral_lookup_error_is_explained(rayexp_project: Path):
    from src.application.services.execution_service import ExecutionService

    project_file = rayexp_project / ".rayexp" / "project.yaml"
    project_file.write_text(
        (
            "project:\n"
            "  name: rayexp-demo\n\n"
            "system:\n"
            "  execution:\n"
            "    mode: direct\n"
            "  ray:\n"
            "    mode: remote\n"
            "    address: \n"
            "  artifact_storage:\n"
            "    enabled: true\n"
            "    backend: filesystem\n"
            "    root_dir: ./artifacts/persisted\n"
            "  artifact_policy:\n"
            "    mode: local_cache_and_remote_persist\n"
        ),
        encoding="utf-8",
    )

    service = ExecutionService(job_backend=_MissingJobBackend())

    with pytest.raises(KeyError) as exc_info:
        service.query_job("missing-job", project_dir=rayexp_project)

    assert "process-scoped ephemeral local Ray" in str(exc_info.value)
    assert "rayexp ray start-local" in str(exc_info.value)
