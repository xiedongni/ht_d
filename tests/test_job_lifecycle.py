from __future__ import annotations

import copy
import logging
import time
from pathlib import Path

import pytest

import src.service.ray_job_manager as ray_job_manager
from tests.framework import build_tiny_training_config, wait_for_job_status, with_iteration_sleep


def test_train_job_can_interrupt_resume_and_finish(job_client, tmp_workspace: Path):
    config = build_tiny_training_config(tmp_workspace)
    config = with_iteration_sleep(config, 0.2)

    submission = job_client.submit_job(config)
    job_id = submission["job_id"]

    running = wait_for_job_status(job_client, job_id, {"running", "succeeded"})
    assert running.status in {"running", "succeeded"}

    if running.status == "running":
        paused = job_client.interrupt_job(job_id)
        assert paused.status in {"pausing", "paused"}
        paused = wait_for_job_status(job_client, job_id, {"paused"})
        assert paused.supports_resume is True

        resumed = job_client.resume_job(job_id)
        assert resumed.status == "running"

    finished = wait_for_job_status(job_client, job_id, {"succeeded"})
    assert finished.result is not None
    checkpoint_path = finished.result["checkpoint_path"]
    assert checkpoint_path is not None
    assert Path(checkpoint_path).exists()


def test_train_and_evaluate_returns_evaluation_results(job_client, tmp_workspace: Path):
    config = build_tiny_training_config(tmp_workspace, task="train_and_evaluate")
    submission = job_client.submit_job(config)

    finished = wait_for_job_status(job_client, submission["job_id"], {"succeeded"})
    assert finished.result is not None
    assert finished.result["train_success"] is True
    assert finished.result["evaluation_results"] is not None


def test_train_job_exposes_progress_percent_while_running_and_on_completion(job_client, tmp_workspace: Path):
    config = build_tiny_training_config(tmp_workspace / "progress")
    config["training"]["total_timesteps"] = 256
    config = with_iteration_sleep(config, 0.1)

    submission = job_client.submit_job(config)
    job_id = submission["job_id"]

    running = wait_for_job_status(job_client, job_id, {"running", "succeeded"})
    assert running.progress_percent is not None
    assert running.total_iterations is None or running.total_iterations >= 1
    assert 0.0 <= float(running.progress_percent) <= 100.0
    if running.completed_iterations is not None and running.total_iterations:
        assert running.completed_iterations <= running.total_iterations

    finished = wait_for_job_status(job_client, job_id, {"succeeded"})
    assert finished.completed_iterations == finished.total_iterations
    assert finished.progress_percent == 100.0


def test_progress_watchdog_marks_stalled_train_job_failed_and_unblocks_following_job(
    job_client,
    tmp_workspace: Path,
    monkeypatch,
):
    original_run_training_task = ray_job_manager.ManagedJobActor._run_training_task
    call_counter = {"count": 0}

    def _patched_run_training_task(self, run_evaluation: bool):
        call_counter["count"] += 1
        if call_counter["count"] == 1:
            self.total_iterations = 4
            self._update_progress_state(completed_iterations=0, total_iterations=4)
            time.sleep(1.6)
            return {
                "train_success": True,
                "completed_iterations": 4,
                "total_iterations": 4,
            }
        return original_run_training_task(self, run_evaluation)

    monkeypatch.setattr(ray_job_manager.ManagedJobActor, "_run_training_task", _patched_run_training_task)
    monkeypatch.setattr(ray_job_manager, "_maybe_export_tensorboard", lambda config, result, logger=None: result)
    monkeypatch.setattr(ray_job_manager, "_persist_artifact_index", lambda config, result: result)

    first_config = build_tiny_training_config(tmp_workspace / "watchdog-failed-first")
    first_config.setdefault("service", {})
    first_config["service"]["progress_watchdog"] = {"enabled": True, "timeout_seconds": 0.2}

    second_config = build_tiny_training_config(tmp_workspace / "watchdog-second")
    second_config.setdefault("service", {})
    second_config["service"]["progress_watchdog"] = {"enabled": True, "timeout_seconds": 30.0}

    first_submission = job_client.submit_job(first_config)
    first_finished = wait_for_job_status(job_client, first_submission["job_id"], {"failed"}, timeout=30.0)
    assert first_finished.error is not None
    assert first_finished.error.get("type") == "progress_timeout"

    second_submission = job_client.submit_job(second_config)
    second_finished = wait_for_job_status(job_client, second_submission["job_id"], {"succeeded"}, timeout=120.0)
    assert second_finished.result is not None


def test_failed_train_job_does_not_block_following_train_job(job_client, tmp_workspace: Path, monkeypatch):
    original_run_training_task = ray_job_manager.ManagedJobActor._run_training_task

    def _patched_run_training_task(self, run_evaluation: bool):
        result = original_run_training_task(self, run_evaluation)
        checkpoint_dir = str(self.config.get("training", {}).get("checkpoint_dir", ""))
        if "failed-first" in checkpoint_dir:
            raise RuntimeError("forced artifact persist failure")
        return result

    monkeypatch.setattr(ray_job_manager.ManagedJobActor, "_run_training_task", _patched_run_training_task)
    monkeypatch.setattr(ray_job_manager, "_maybe_export_tensorboard", lambda config, result, logger=None: result)

    first_config = build_tiny_training_config(tmp_workspace / "failed-first")
    second_config = build_tiny_training_config(tmp_workspace / "succeeds-after-failure")

    first_submission = job_client.submit_job(first_config)
    first_finished = wait_for_job_status(job_client, first_submission["job_id"], {"failed"})

    assert first_finished.error is not None
    assert "forced artifact persist failure" in str(first_finished.error.get("message"))

    second_submission = job_client.submit_job(second_config)
    second_finished = wait_for_job_status(job_client, second_submission["job_id"], {"succeeded"})

    assert second_finished.result is not None
    assert second_finished.status == "succeeded"


def test_successful_train_job_does_not_block_following_train_job(job_client, tmp_workspace: Path, monkeypatch):
    monkeypatch.setattr(ray_job_manager, "_maybe_export_tensorboard", lambda config, result, logger=None: result)

    first_config = build_tiny_training_config(tmp_workspace / "success-first")
    second_config = build_tiny_training_config(tmp_workspace / "success-second")

    first_submission = job_client.submit_job(first_config)
    first_finished = wait_for_job_status(job_client, first_submission["job_id"], {"succeeded"})
    assert first_finished.result is not None

    second_submission = job_client.submit_job(second_config)
    second_finished = wait_for_job_status(job_client, second_submission["job_id"], {"succeeded"})
    assert second_finished.result is not None


def test_concurrent_train_jobs_can_finish_independently(job_client, tmp_workspace: Path, monkeypatch):
    monkeypatch.setattr(ray_job_manager, "_maybe_export_tensorboard", lambda config, result, logger=None: result)

    first_config = with_iteration_sleep(build_tiny_training_config(tmp_workspace / "concurrent-one"), 0.05)
    second_config = with_iteration_sleep(build_tiny_training_config(tmp_workspace / "concurrent-two"), 0.05)

    first_submission = job_client.submit_job(first_config)
    second_submission = job_client.submit_job(second_config)

    first_finished = wait_for_job_status(job_client, first_submission["job_id"], {"succeeded"})
    second_finished = wait_for_job_status(job_client, second_submission["job_id"], {"succeeded"})

    assert first_submission["job_id"] != second_submission["job_id"]
    assert first_finished.result is not None
    assert second_finished.result is not None


def test_persisted_job_state_survives_local_manager_reset(tmp_workspace: Path):
    import src.ray_manager as rm
    from src.service import get_job_service_client
    from src.service.ray_job_manager import delete_manager_actor

    config = build_tiny_training_config(tmp_workspace / "persistent")
    config["job_store"] = {
        "enabled": True,
        "backend": "filesystem",
        "root_dir": str((tmp_workspace / "persistent" / "job_store").resolve()),
        "index": {
            "root_dir": str((tmp_workspace / "persistent" / "job_store" / "index").resolve()),
            "shard_count": 16,
            "authoritative": True,
        },
    }

    rm.close_ray()
    client = get_job_service_client(ray_address=None, config=config)
    try:
        client.reset()
    except Exception:
        pass

    submission = client.submit_job(config)
    job_id = submission["job_id"]
    finished = wait_for_job_status(client, job_id, {"succeeded"})
    assert finished.result is not None

    delete_manager_actor(ray_address=None, config=None)

    restored_client = get_job_service_client(ray_address=None, config=config)
    restored_snapshot = restored_client.get_job(job_id)
    restored_logs = restored_client.get_logs(job_id, tail=50)

    assert restored_snapshot.job_id == job_id
    assert restored_snapshot.status == "succeeded"
    assert restored_snapshot.result is not None
    assert restored_logs["items"]
    assert any(item["message"] == "job accepted" for item in restored_logs["items"])


def test_managed_job_actor_applies_best_checkpoint_policy(monkeypatch, tmp_workspace: Path):
    class DummyAlgorithm:
        def __init__(self):
            self.iteration = 0

        def get_training_iterations(self, training_config):
            del training_config
            return 3

        def train_iteration(self):
            self.iteration += 1
            return {"env_runners": {"episode_return_mean": float(self.iteration)}}

    class DummyCoordinator:
        def __init__(self, config):
            self.config = config
            self.algorithm = DummyAlgorithm()
            self._training_history = []
            self.saved_paths = []
            self.loaded_paths = []

        def build_env(self, env_config):
            del env_config
            return object()

        def build_algorithm(self):
            return self.algorithm

        def record_training_iteration(self, result, iteration):
            row = {"iteration": iteration, "train_reward_mean": result["env_runners"]["episode_return_mean"]}
            self._training_history.append(row)
            return row

        def _write_training_history(self, history):
            self.last_written_history = list(history)

        def _best_checkpoint_settings(self):
            return {
                "metric": "mean_reward",
                "mode": "max",
                "eval_interval": 2,
                "num_episodes": 1,
                "restore_best": True,
                "path": str(tmp_workspace / "best" / "model.zip"),
            }

        def _metric_is_better(self, candidate, best_value, mode):
            if best_value is None:
                return True
            return candidate < best_value if mode == "min" else candidate > best_value

        def evaluate(self, n_episodes, episode_callback=None):
            del n_episodes, episode_callback
            score = {2: 5.0, 3: 1.0}[len(self._training_history)]
            return {"mean_reward": score, "mean_length": 4.0, "win_rate": 1.0 if score > 1.0 else 0.0}

        def log_evaluation_metrics(self, evaluation, step=None, prefix="eval", as_series=True):
            del evaluation, step, prefix, as_series

        def save_model(self, path=None):
            self.saved_paths.append(path)

        def load_model(self, path):
            self.loaded_paths.append(path)

        def tensorboard_path(self):
            return None

        def training_history_path(self):
            return str(tmp_workspace / "training_history.json")

        def close(self):
            return None

    config = build_tiny_training_config(tmp_workspace, task="train")
    config["training"].update(
        {
            "best_checkpoint_metric": "mean_reward",
            "best_checkpoint_eval_interval": 2,
            "best_checkpoint_num_episodes": 1,
            "restore_best_checkpoint_after_training": True,
            "checkpoint_dir": str(tmp_workspace / "final"),
        }
    )

    monkeypatch.setattr(ray_job_manager, "_prepare_job_config", lambda config, job_id, prepared_config=None: config)
    monkeypatch.setattr(
        ray_job_manager,
        "_entry_service_api",
        lambda: {
            "setup_service_logger": lambda config: logging.getLogger(f"test.{id(config)}"),
            "build_experiment_config_record": lambda submitted_config, prepared_config=None: {
                "submitted_config": submitted_config,
                "effective_config": prepared_config or submitted_config,
                "resolved_runtime": {},
            },
            "to_jsonable": lambda data: data,
            "normalize_evaluation_result": lambda raw_result, config_dict: raw_result,
            "attach_experiment_config_record": lambda result, config_dict: result,
            "prepare_runtime_config": lambda config_dict: config_dict,
            "resolve_runtime_model_path": lambda config_dict, model_path: model_path,
            "run_inference_service": lambda **kwargs: {},
            "EvaluateRedisReporter": lambda *args, **kwargs: None,
            "StepTraceRecorder": lambda *args, **kwargs: None,
            "_compose_episode_callbacks": lambda *callbacks: None,
        },
    )
    monkeypatch.setattr(ray_job_manager, "_training_coordinator_cls", lambda: DummyCoordinator)
    monkeypatch.setattr(ray_job_manager, "_persist_artifact_index", lambda config, result: result)
    monkeypatch.setattr(ray_job_manager, "_maybe_export_tensorboard", lambda config, result, logger=None: result)
    monkeypatch.setattr(ray_job_manager, "_create_job_status_publisher_from_config", lambda config: None)

    actor = ray_job_manager.ManagedJobActor("best-checkpoint-job", config)
    result = actor._run_training_task(run_evaluation=False)

    best_path = str(tmp_workspace / "best" / "model.zip")
    final_path = str(tmp_workspace / "final" / "model.zip")

    assert actor.coordinator.saved_paths[0] == best_path
    assert actor.coordinator.loaded_paths == [best_path]
    assert actor.coordinator.saved_paths[-1] == final_path
    assert result["train_success"] is True


def test_managed_job_actor_uses_prepared_config_override(monkeypatch):
    captured = {}

    def _fake_prepare_job_config(config, job_id, prepared_config=None):
        captured["config"] = config
        captured["job_id"] = job_id
        captured["prepared_config"] = prepared_config
        return {
            "task": "train",
            "ray": {"address": "ray://127.0.0.1:10001", "remote": {}},
            "service": {"task_options": {"train": {"supports_resume": True}}},
            "__experiment_config_record__": {},
        }

    monkeypatch.setattr(ray_job_manager, "_prepare_job_config", _fake_prepare_job_config)

    actor = ray_job_manager.ManagedJobActor(
        "prepared-job-1",
        {
            "task": "train",
            "__prepared_job_config__": {"task": "train", "storage": {"enabled": True}},
        },
    )

    assert actor.job_id == "prepared-job-1"
    assert captured["job_id"] == "prepared-job-1"
    assert captured["config"] == {"task": "train"}
    assert captured["prepared_config"] == {"task": "train", "storage": {"enabled": True}}


def test_managed_job_actor_emits_algorithm_progress_heartbeats(monkeypatch, tmp_workspace: Path):
    class HeartbeatAlgorithm:
        def __init__(self):
            self.progress_callback = None

        def get_training_iterations(self, training_config):
            del training_config
            return 1

        def set_progress_callback(self, callback):
            self.progress_callback = callback

        def train_iteration(self):
            assert callable(self.progress_callback)
            self.progress_callback(
                {
                    "stage": "collect_progress",
                    "message": "trajectory collection heartbeat",
                    "extra": {"completed_episodes": 50, "total_episodes": 200, "progress_percent": 25.0},
                }
            )
            self.progress_callback(
                {
                    "stage": "collect_progress",
                    "message": "trajectory collection heartbeat",
                    "extra": {"completed_episodes": 100, "total_episodes": 200, "progress_percent": 50.0},
                }
            )
            return {"episodes_this_iter": 200}

    class DummyCoordinator:
        def __init__(self, config):
            self.config = config
            self.algorithm = HeartbeatAlgorithm()

        def build_env(self, env_config):
            del env_config
            return object()

        def build_algorithm(self):
            return self.algorithm

        def record_training_iteration(self, result, iteration):
            return {"iteration": iteration, "episodes_this_iter": result["episodes_this_iter"]}

        def save_model(self, path=None):
            self.saved_path = path

        def tensorboard_path(self):
            return None

        def training_history_path(self):
            return str(tmp_workspace / "training_history.json")

        def close(self):
            return None

    config = build_tiny_training_config(tmp_workspace / "heartbeat", task="train")
    monkeypatch.setattr(ray_job_manager, "_prepare_job_config", lambda config, job_id, prepared_config=None: config)
    monkeypatch.setattr(
        ray_job_manager,
        "_entry_service_api",
        lambda: {
            "setup_service_logger": lambda config: logging.getLogger(f"test.{id(config)}"),
            "build_experiment_config_record": lambda submitted_config, prepared_config=None: {
                "submitted_config": submitted_config,
                "effective_config": prepared_config or submitted_config,
                "resolved_runtime": {},
            },
            "to_jsonable": lambda data: data,
            "normalize_evaluation_result": lambda raw_result, config_dict: raw_result,
            "attach_experiment_config_record": lambda result, config_dict: result,
            "prepare_runtime_config": lambda config_dict: config_dict,
            "resolve_runtime_model_path": lambda config_dict, model_path: model_path,
            "run_inference_service": lambda **kwargs: {},
            "EvaluateRedisReporter": lambda *args, **kwargs: None,
            "StepTraceRecorder": lambda *args, **kwargs: None,
            "_compose_episode_callbacks": lambda *callbacks: None,
        },
    )
    monkeypatch.setattr(ray_job_manager, "_training_coordinator_cls", lambda: DummyCoordinator)
    monkeypatch.setattr(ray_job_manager, "_persist_artifact_index", lambda config, result: result)
    monkeypatch.setattr(ray_job_manager, "_maybe_export_tensorboard", lambda config, result, logger=None: result)
    monkeypatch.setattr(ray_job_manager, "_create_job_status_publisher_from_config", lambda config: None)

    actor = ray_job_manager.ManagedJobActor("heartbeat-job", config)
    result = actor._run_training_task(run_evaluation=False)

    heartbeat_logs = [item for item in actor.logs if item.get("stage") == "collect_progress"]
    assert result["train_success"] is True
    assert [item["extra"]["completed_episodes"] for item in heartbeat_logs] == [50, 100]
    assert actor.snapshot_state.latest_metrics["algorithm_progress"]["completed_episodes"] == 100


def test_job_manager_supports_unique_job_id_prefix_lookup():
    manager = ray_job_manager.RayJobManagerActor()
    manager.jobs = {
        "38ebbeb4e5884f56a94257465a4774a7": {
            "snapshot": {"job_id": "38ebbeb4e5884f56a94257465a4774a7", "status": "running"},
            "actor": None,
            "actor_start_ref": None,
            "logs": [],
        }
    }

    snapshot = manager.get_job("38ebbeb4e5884f56a94257465a4774a")

    assert snapshot["job_id"] == "38ebbeb4e5884f56a94257465a4774a7"
    assert snapshot["status"] == "running"


def test_job_manager_rejects_ambiguous_job_id_prefix():
    manager = ray_job_manager.RayJobManagerActor()
    manager.jobs = {
        "abc12300000000000000000000000001": {
            "snapshot": {"job_id": "abc12300000000000000000000000001", "status": "submitted"},
            "actor": None,
            "actor_start_ref": None,
            "logs": [],
        },
        "abc12300000000000000000000000002": {
            "snapshot": {"job_id": "abc12300000000000000000000000002", "status": "submitted"},
            "actor": None,
            "actor_start_ref": None,
            "logs": [],
        },
    }

    with pytest.raises(KeyError) as exc_info:
        manager.get_job("abc123")

    assert "job_id prefix is ambiguous" in str(exc_info.value)


def test_sync_snapshot_from_actor_releases_final_actor(monkeypatch):
    manager = ray_job_manager.RayJobManagerActor()

    class _FakeActor:
        class snapshot:
            @staticmethod
            def remote():
                return "snapshot-ref"

    actor = _FakeActor()
    killed = []
    monkeypatch.setattr(ray_job_manager.ray, "wait", lambda refs, timeout=None: (refs, []))
    monkeypatch.setattr(
        ray_job_manager.ray,
        "get",
        lambda ref: {
            "job_id": "job-final",
            "jobId": "job-final",
            "task": "train",
            "status": "failed",
            "message": "job failed",
            "created_at": "now",
            "updated_at": "now",
            "createdAt": "now",
            "updatedAt": "now",
            "metadata": {},
        },
    )
    monkeypatch.setattr(ray_job_manager.ray, "kill", lambda actor_ref, no_restart=True: killed.append(actor_ref))

    record = {
        "job_id": "job-final",
        "task": "train",
        "config": {},
        "actor": actor,
        "actor_start_ref": None,
        "logs": [],
        "job_status_seq": 0,
        "snapshot": {
            "job_id": "job-final",
            "jobId": "job-final",
            "task": "train",
            "status": "running",
            "message": "job running",
            "created_at": "now",
            "updated_at": "now",
            "createdAt": "now",
            "updatedAt": "now",
            "metadata": {},
        },
    }

    snapshot = manager._sync_snapshot_from_actor(record)

    assert snapshot["status"] == "failed"
    assert record["actor"] is None
    assert record["actor_start_ref"] is None
    assert killed == [actor]


def test_sync_snapshot_from_actor_uses_configured_timeout(monkeypatch):
    manager = ray_job_manager.RayJobManagerActor()

    class _FakeActor:
        class snapshot:
            @staticmethod
            def remote():
                return "snapshot-ref"

    captured = {}

    def _fake_wait(refs, timeout=None):
        captured["refs"] = refs
        captured["timeout"] = timeout
        return (refs, [])

    monkeypatch.setattr(ray_job_manager.ray, "wait", _fake_wait)
    monkeypatch.setattr(
        ray_job_manager.ray,
        "get",
        lambda ref: {
            "job_id": "job-timeout",
            "jobId": "job-timeout",
            "task": "train",
            "status": "running",
            "message": "job running",
            "created_at": "now",
            "updated_at": "now",
            "createdAt": "now",
            "updatedAt": "now",
            "metadata": {},
        },
    )

    record = {
        "job_id": "job-timeout",
        "task": "train",
        "config": {"service": {"snapshot_sync_timeout_seconds": 1.5}},
        "actor": _FakeActor(),
        "actor_start_ref": None,
        "logs": [],
        "job_status_seq": 0,
        "snapshot": {
            "job_id": "job-timeout",
            "jobId": "job-timeout",
            "task": "train",
            "status": "running",
            "message": "job running",
            "created_at": "now",
            "updated_at": "now",
            "createdAt": "now",
            "updatedAt": "now",
            "metadata": {},
        },
    }

    manager._sync_snapshot_from_actor(record)

    assert captured["refs"] == ["snapshot-ref"]
    assert captured["timeout"] == 1.5


def test_job_watch_thread_reclaims_only_completed_target_job(monkeypatch):
    manager = ray_job_manager.RayJobManagerActor()
    actor_target = object()
    actor_other = object()
    manager.jobs = {
        "job-target": {
            "job_id": "job-target",
            "task": "train",
            "config": {},
            "actor": actor_target,
            "actor_start_ref": None,
            "logs": [],
            "watch_thread": None,
            "snapshot": {
                "job_id": "job-target",
                "jobId": "job-target",
                "task": "train",
                "status": "running",
                "message": "job running",
                "created_at": "now",
                "updated_at": "now",
                "createdAt": "now",
                "updatedAt": "now",
                "metadata": {},
            },
        },
        "job-other": {
            "job_id": "job-other",
            "task": "train",
            "config": {},
            "actor": actor_other,
            "actor_start_ref": None,
            "logs": [],
            "watch_thread": None,
            "snapshot": {
                "job_id": "job-other",
                "jobId": "job-other",
                "task": "train",
                "status": "running",
                "message": "job running",
                "created_at": "now",
                "updated_at": "now",
                "createdAt": "now",
                "updatedAt": "now",
                "metadata": {},
            },
        },
    }

    sync_calls = []

    def _fake_sync(record):
        sync_calls.append(record["job_id"])
        if record["job_id"] == "job-target":
            record["snapshot"]["status"] = "failed"
            record["actor"] = None
        return copy.deepcopy(record["snapshot"])

    monkeypatch.setattr(manager, "_sync_snapshot_from_actor", _fake_sync)
    monkeypatch.setattr(ray_job_manager, "ACTOR_MONITOR_POLL_INTERVAL_SECONDS", 0.01)

    manager._ensure_job_watch_thread("job-target")
    watch_thread = manager.jobs["job-target"]["watch_thread"]
    assert watch_thread is not None
    watch_thread.join(timeout=1.0)

    assert watch_thread.is_alive() is False
    assert manager.jobs["job-target"]["actor"] is None
    assert manager.jobs["job-other"]["actor"] is actor_other
    assert sync_calls == ["job-target"]


def test_delete_job_uses_cached_snapshot_when_actor_is_already_dead(monkeypatch):
    manager = ray_job_manager.RayJobManagerActor()

    class _FakeActor:
        class snapshot:
            @staticmethod
            def remote():
                return "snapshot-ref"

    actor = _FakeActor()
    cached_snapshot = {
        "job_id": "job-dead",
        "jobId": "job-dead",
        "task": "train",
        "status": "failed",
        "message": "job failed",
        "created_at": "now",
        "updated_at": "now",
        "createdAt": "now",
        "updatedAt": "now",
        "metadata": {},
    }
    manager.jobs = {
        "job-dead": {
            "job_id": "job-dead",
            "task": "train",
            "config": {},
            "actor": actor,
            "actor_start_ref": None,
            "logs": [],
            "snapshot": copy.deepcopy(cached_snapshot),
        }
    }

    def _fake_get(ref):
        raise RuntimeError("actor already dead")

    killed = []
    monkeypatch.setattr(ray_job_manager.ray, "get", _fake_get)
    monkeypatch.setattr(ray_job_manager.ray, "kill", lambda actor_ref, no_restart=True: killed.append(actor_ref))

    result = manager.delete_job("job-dead")

    assert result["deleted"] is True
    assert result["snapshot"] == cached_snapshot
    assert killed == [actor]
