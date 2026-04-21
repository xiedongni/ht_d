from __future__ import annotations

import copy
import json
import threading
import time
import weakref
from pathlib import Path
from typing import Iterable

from fastapi.testclient import TestClient

import src.http_service as http_service
from src.service.interfaces import JobSnapshot


app = http_service.app
_ACTIVE_SERVICE_HTTP_CLIENTS: "weakref.WeakSet[ServiceHttpClient]" = weakref.WeakSet()
_ACTIVE_SERVICE_HTTP_CLIENTS_LOCK = threading.Lock()


def build_tiny_training_config(tmp_path: Path, *, task: str = "train") -> dict:
    checkpoint_dir = tmp_path / "checkpoints"
    evaluation_dir = tmp_path / "evaluation"
    return {
        "task": task,
        "ray": {
            "address": None,
            "remote": {
                "num_cpus_per_task": 1,
                "num_gpus_per_task": 0,
            },
        },
        "environment": {
            "module": "src.testing.dummy_env",
            "class": "TinyCounterEnv",
            "max_episode_steps": 4,
            "multi_agent_env": False,
        },
        "training": {
            "module": "src.impl.rllib_rl",
            "name": "RLlibRL",
            "algorithm": "PPO",
            "framework": "torch",
            "total_timesteps": 64,
            "n_envs": 2,
            "n_steps": 8,
            "batch_size": 16,
            "n_epochs": 1,
            "checkpoint_dir": checkpoint_dir.as_posix(),
            "tensorboard_log": None,
            "n_eval_episodes": 2,
            "rllib": {
                "disable_env_checking": True,
                "num_env_runners": 2,
                "num_envs_per_env_runner": 1,
                "num_cpus_per_env_runner": 1,
                "num_gpus_per_env_runner": 0,
                "num_learners": 0,
                "num_gpus_per_learner": 0,
                "train_batch_size": 16,
                "minibatch_size": 16,
                "rollout_fragment_length": 8,
            },
        },
        "evaluation": {
            "num_episodes": 2,
            "output_dir": evaluation_dir.as_posix(),
        },
        "service": {
            "disable_train_runtime_env": True,
            "iteration_sleep_seconds": 0.0,
        },
    }


def wait_for_job_status(
    client,
    job_id: str,
    expected_statuses: Iterable[str],
    *,
    timeout: float = 240.0,
    poll_interval: float = 0.2,
) -> JobSnapshot:
    expected = {status.lower() for status in expected_statuses}
    deadline = time.time() + timeout
    last_snapshot = None
    while time.time() < deadline:
        last_snapshot = client.get_job(job_id)
        if last_snapshot.status.lower() in expected:
            return last_snapshot
        time.sleep(poll_interval)
    raise TimeoutError(f"job {job_id} did not reach statuses {sorted(expected)}; last={last_snapshot}")


def with_iteration_sleep(config: dict, seconds: float) -> dict:
    config_copy = copy.deepcopy(config)
    config_copy.setdefault("service", {})
    config_copy["service"]["iteration_sleep_seconds"] = seconds
    return config_copy


class ServiceHttpClient:
    def __init__(self):
        self._test_client = TestClient(app)
        self.client = self._test_client.__enter__()
        with _ACTIVE_SERVICE_HTTP_CLIENTS_LOCK:
            _ACTIVE_SERVICE_HTTP_CLIENTS.add(self)
        try:
            http_service._job_client().warmup()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def close(self):
        test_client = getattr(self, "_test_client", None)
        if test_client is None:
            return
        with _ACTIVE_SERVICE_HTTP_CLIENTS_LOCK:
            _ACTIVE_SERVICE_HTTP_CLIENTS.discard(self)
        self._test_client = None
        self.client = None
        test_client.__exit__(None, None, None)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def get(self, path: str, **kwargs):
        return self.client.get(path, **kwargs)

    def post(self, path: str, **kwargs):
        return self.client.post(path, **kwargs)

    def delete(self, path: str, **kwargs):
        return self.client.delete(path, **kwargs)

    def health(self):
        return self.get("/health")

    def list_jobs(self, **params):
        return self.get("/jobs", params=params)

    def submit_job(self, config: dict, *, as_string: bool = False):
        payload = {"config": json.dumps(config)} if as_string else config
        return self.post("/jobs/submit", json=payload)

    def train_sync(self, config: dict):
        return self.post("/train", json=config)

    def train_async(self, config: dict):
        return self.post("/train/async", json=config)

    def train_and_evaluate(self, config: dict):
        return self.post("/train-and-evaluate", json=config)

    def evaluate(self, config: dict):
        return self.post("/evaluate", json=config)

    def run(self, config: dict):
        return self.post("/run", json=config)

    def get_job_step_trace(self, job_id: str, **params):
        return self.get(f"/jobs/{job_id}/step-trace", params=params)

    def query_evaluation_data(self, payload: dict):
        return self.post("/data/evaluations/query", json=payload)

    def get_evaluation_data_detail(self, payload: dict):
        return self.post("/data/evaluations/detail", json=payload)

    def export_evaluation_csv(self, payload: dict):
        return self.post("/data/evaluations/export/csv", json=payload)


def close_all_service_http_clients() -> None:
    with _ACTIVE_SERVICE_HTTP_CLIENTS_LOCK:
        clients = list(_ACTIVE_SERVICE_HTTP_CLIENTS)
        _ACTIVE_SERVICE_HTTP_CLIENTS.clear()
    for client in clients:
        try:
            client.close()
        except Exception:
            pass
