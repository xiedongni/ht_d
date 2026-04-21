from __future__ import annotations

import copy
import json

import src.service.ray_jobs_api as ray_jobs_api


class _DummyStore:
    def __init__(self):
        self.snapshots = {}
        self.logs = {}

    def signature(self):
        return {"backend": "filesystem"}

    def persist_snapshot(self, snapshot):
        self.snapshots[snapshot["job_id"]] = copy.deepcopy(snapshot)
        return snapshot

    def append_log(self, job_id, item):
        self.logs.setdefault(job_id, []).append(copy.deepcopy(item))
        return item

    def get_snapshot(self, job_id):
        if job_id not in self.snapshots:
            raise KeyError(job_id)
        return copy.deepcopy(self.snapshots[job_id])

    def get_logs(self, job_id, tail=200):
        items = copy.deepcopy(self.logs.get(job_id, [])[-tail:])
        return {
            "job_id": job_id,
            "status": self.snapshots.get(job_id, {}).get("status", "submitted"),
            "total": len(self.logs.get(job_id, [])),
            "tail": tail,
            "items": items,
        }

    def list_jobs(self, *, status=None, statuses=None, task=None, tasks=None, limit=100, offset=0):
        items = list(self.snapshots.values())
        return copy.deepcopy(items[offset : offset + limit])

    def delete_job(self, job_id):
        self.snapshots.pop(job_id, None)
        self.logs.pop(job_id, None)
        return {"job_id": job_id, "deleted": True}


class _DummySubmissionClient:
    def __init__(self, address):
        self.address = address
        self.submit_calls = []
        self.statuses = {}
        self.infos = {}
        self.logs = {}

    def get_version(self):
        return "test-version"

    def submit_job(self, **kwargs):
        self.submit_calls.append(copy.deepcopy(kwargs))
        job_id = kwargs["job_id"]
        self.statuses[job_id] = "PENDING"
        self.infos[job_id] = {
            "job_id": job_id,
            "status": "PENDING",
            "metadata": kwargs.get("metadata", {}),
        }
        return job_id

    def get_job_status(self, job_id):
        return self.statuses[job_id]

    def get_job_info(self, job_id):
        return self.infos[job_id]

    def get_job_logs(self, job_id):
        return self.logs.get(job_id, "")

    def list_jobs(self):
        return self.infos

    def stop_job(self, job_id):
        self.statuses[job_id] = "STOPPED"
        self.infos[job_id]["status"] = "STOPPED"
        return True

    def delete_job(self, job_id):
        self.statuses.pop(job_id, None)
        self.infos.pop(job_id, None)
        self.logs.pop(job_id, None)
        return True


def _patch_client(monkeypatch, tmp_path):
    submission_clients = []
    store = _DummyStore()
    materialized_workspace = tmp_path / "workspace"
    materialized_workspace.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(ray_jobs_api, "build_job_state_store", lambda config: store)
    monkeypatch.setattr(
        ray_jobs_api.rm,
        "build_packaged_actor_runtime_env",
        lambda config, include_pip=False: {"working_dir": "gcs://workspace_bundle.zip"},
    )
    monkeypatch.setattr(ray_jobs_api.rm, "_actor_runtime_env_should_include_pip", lambda config: False)
    monkeypatch.setattr(
        ray_jobs_api.rm,
        "_package_runtime_env_local_paths",
        lambda runtime_env: {"py_modules": ["gcs://repo_src_bundle.zip"]},
    )
    monkeypatch.setattr(
        ray_jobs_api,
        "JobSubmissionClient",
        lambda address: submission_clients.append(_DummySubmissionClient(address)) or submission_clients[-1],
    )
    monkeypatch.setattr(
        ray_jobs_api,
        "_prepare_job_config",
        lambda config, job_id, prepared_config=None: {
            **copy.deepcopy(config),
            "job_id": job_id,
            "ray": {"address": "ray://192.0.2.1:10001"},
            "training": {
                "module": "src.impl.rllib_rl",
                "name": "RLlibRL",
                "rllib": {"num_gpus": 1, "num_env_runners": 2},
            },
            "__experiment_config_record__": {
                "submitted_config": copy.deepcopy(config),
                "effective_config": {"job_id": job_id},
                "resolved_runtime": {},
            },
            "runtime_extensions": {
                "resolved_workspaces": [
                    {
                        "local_path": materialized_workspace.as_posix(),
                        "runtime_env": {"working_dir": True, "py_modules": False},
                    }
                ]
            },
        },
    )
    return store, submission_clients, materialized_workspace


def test_ray_jobs_api_client_submit_job_persists_pending_snapshot_and_submits(monkeypatch, tmp_path):
    store, submission_clients, materialized_workspace = _patch_client(monkeypatch, tmp_path)
    client = ray_jobs_api.RayJobsAPIClient(
        ray_address="ray://192.0.2.1:10001",
        config={
            "ray": {
                "address": "ray://192.0.2.1:10001",
                "jobs_api_py_executable": "/opt/python31019/bin/python3.10",
            },
            "python": {"conda_env": "marl_ray_310"},
        },
    )

    result = client.submit_job({"task": "train", "job_id": "job-001", "ray": {"address": "ray://192.0.2.1:10001"}})

    assert result["job_id"] == "job-001"
    assert store.snapshots["job-001"]["status"] == "submitted"
    assert submission_clients[0].submit_calls[0]["job_id"] == "job-001"
    assert submission_clients[0].submit_calls[0]["entrypoint"].startswith(
        "/opt/python31019/bin/python3.10 -m src.service.ray_jobs_entrypoint"
    )
    assert submission_clients[0].submit_calls[0]["metadata"]["rayrl_backend"] == "jobs_api"
    assert ".rayexp/runtime/ray_jobs_api_submit/job-001.json" in submission_clients[0].submit_calls[0]["entrypoint"]
    assert submission_clients[0].submit_calls[0]["runtime_env"]["py_modules"] == ["gcs://repo_src_bundle.zip"]
    assert submission_clients[0].submit_calls[0]["entrypoint_num_cpus"] == 1.0
    assert submission_clients[0].submit_calls[0]["entrypoint_num_gpus"] == 1.0
    assert (materialized_workspace / ".rayexp" / "runtime" / "ray_jobs_api_submit" / "job-001.json").is_file()


def test_ray_jobs_api_client_get_job_reconciles_terminal_status_from_jobs_api(monkeypatch, tmp_path):
    store, submission_clients, _materialized_workspace = _patch_client(monkeypatch, tmp_path)
    client = ray_jobs_api.RayJobsAPIClient(
        ray_address="ray://192.0.2.1:10001",
        config={"ray": {"address": "ray://192.0.2.1:10001"}},
    )
    store.persist_snapshot(
        {
            "job_id": "job-002",
            "task": "train",
            "status": "running",
            "message": "job running",
            "created_at": "2026-04-12T00:00:00+00:00",
            "updated_at": "2026-04-12T00:00:00+00:00",
            "metadata": {},
        }
    )
    submission_clients[0].statuses["job-002"] = "SUCCEEDED"
    submission_clients[0].infos["job-002"] = {
        "job_id": "job-002",
        "status": "SUCCEEDED",
        "metadata": {"rayrl_backend": "jobs_api", "rayrl_task": "train"},
        "message": "job finished",
    }

    snapshot = client.get_job("job-002")

    assert snapshot.status == "succeeded"
    assert snapshot.message == "job finished"


def test_ray_jobs_api_client_get_job_uses_final_snapshot_marker_when_store_is_unavailable(monkeypatch, tmp_path):
    _store, submission_clients, _materialized_workspace = _patch_client(monkeypatch, tmp_path)
    client = ray_jobs_api.RayJobsAPIClient(
        ray_address="ray://192.0.2.1:10001",
        config={"ray": {"address": "ray://192.0.2.1:10001"}},
    )
    submission_clients[0].statuses["job-003"] = "SUCCEEDED"
    submission_clients[0].infos["job-003"] = {
        "job_id": "job-003",
        "status": "SUCCEEDED",
        "metadata": {"rayrl_backend": "jobs_api", "rayrl_task": "evaluate"},
    }
    submission_clients[0].logs["job-003"] = "\n".join(
        [
            "hello",
            (
                f"{ray_jobs_api.JOB_FINAL_SNAPSHOT_MARKER}"
                f"{json.dumps({'job_id': 'job-003', 'task': 'evaluate', 'status': 'succeeded', 'message': 'job completed', 'created_at': '2026-04-12T00:00:00+00:00', 'updated_at': '2026-04-12T00:00:01+00:00', 'finished_at': '2026-04-12T00:00:01+00:00', 'result': {'ok': True}, 'metadata': {}})}"
            ),
        ]
    )
    monkeypatch.setattr(client, "job_store", None)

    snapshot = client.get_job("job-003")

    assert snapshot.status == "succeeded"
    assert snapshot.result == {"ok": True}


def test_ray_jobs_api_client_get_job_prefers_final_snapshot_over_failed_jobs_api_status(monkeypatch, tmp_path):
    store, submission_clients, _materialized_workspace = _patch_client(monkeypatch, tmp_path)
    client = ray_jobs_api.RayJobsAPIClient(
        ray_address="ray://192.0.2.1:10001",
        config={"ray": {"address": "ray://192.0.2.1:10001"}},
    )
    store.persist_snapshot(
        {
            "job_id": "job-003b",
            "task": "evaluate",
            "status": "submitted",
            "message": "job accepted",
            "created_at": "2026-04-12T00:00:00+00:00",
            "updated_at": "2026-04-12T00:00:00+00:00",
            "metadata": {},
        }
    )
    submission_clients[0].statuses["job-003b"] = "FAILED"
    submission_clients[0].infos["job-003b"] = {
        "job_id": "job-003b",
        "status": "FAILED",
        "metadata": {"rayrl_backend": "jobs_api", "rayrl_task": "evaluate"},
        "message": "Job entrypoint command failed with exit code 1",
        "error_type": "JOB_ENTRYPOINT_COMMAND_ERROR",
    }
    submission_clients[0].logs["job-003b"] = "\n".join(
        [
            "driver output",
            (
                f"{ray_jobs_api.JOB_FINAL_SNAPSHOT_MARKER}"
                f"{json.dumps({'job_id': 'job-003b', 'task': 'evaluate', 'status': 'succeeded', 'message': 'job completed', 'created_at': '2026-04-12T00:00:00+00:00', 'updated_at': '2026-04-12T00:00:01+00:00', 'finished_at': '2026-04-12T00:00:01+00:00', 'result': {'success': True, 'mean_reward': 1.0}, 'metadata': {}})}"
            ),
        ]
    )

    snapshot = client.get_job("job-003b")

    assert snapshot.status == "succeeded"
    assert snapshot.message == "job completed"
    assert snapshot.result == {"success": True, "mean_reward": 1.0}


def test_ray_jobs_api_client_submit_job_fallback_payload_path_avoids_gitignored_cache(monkeypatch, tmp_path):
    submission_clients = []
    store = _DummyStore()

    monkeypatch.setattr(ray_jobs_api, "build_job_state_store", lambda config: store)
    monkeypatch.setattr(ray_jobs_api.rm, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        ray_jobs_api.rm,
        "build_packaged_actor_runtime_env",
        lambda config, include_pip=False: {"working_dir": "gcs://project_bundle.zip"},
    )
    monkeypatch.setattr(ray_jobs_api.rm, "_actor_runtime_env_should_include_pip", lambda config: False)
    monkeypatch.setattr(
        ray_jobs_api.rm,
        "_package_runtime_env_local_paths",
        lambda runtime_env: {"py_modules": ["gcs://repo_src_bundle.zip"]},
    )
    monkeypatch.setattr(
        ray_jobs_api,
        "JobSubmissionClient",
        lambda address: submission_clients.append(_DummySubmissionClient(address)) or submission_clients[-1],
    )
    monkeypatch.setattr(
        ray_jobs_api,
        "_prepare_job_config",
        lambda config, job_id, prepared_config=None: {
            **copy.deepcopy(config),
            "job_id": job_id,
            "ray": {"address": "ray://192.0.2.1:10001"},
            "training": {"module": "src.impl.rllib_rl", "name": "RLlibRL"},
            "__experiment_config_record__": {
                "submitted_config": copy.deepcopy(config),
                "effective_config": {"job_id": job_id},
                "resolved_runtime": {},
            },
            "runtime_extensions": {"resolved_workspaces": []},
        },
    )
    client = ray_jobs_api.RayJobsAPIClient(
        ray_address="ray://192.0.2.1:10001",
        config={"ray": {"address": "ray://192.0.2.1:10001"}},
    )

    result = client.submit_job({"task": "train", "job_id": "job-004", "ray": {"address": "ray://192.0.2.1:10001"}})

    assert result["job_id"] == "job-004"
    entrypoint = submission_clients[0].submit_calls[0]["entrypoint"]
    assert ".rayexp/ray_jobs_api_submit/job-004.json" in entrypoint
    assert ".cache/ray_jobs_api_submit/job-004.json" not in entrypoint
    assert (tmp_path / ".rayexp" / "ray_jobs_api_submit" / "job-004.json").is_file()
