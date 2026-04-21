from __future__ import annotations

from pathlib import Path

import src.entry_service as entry_service
import src.ray_manager as rm
import src.service.ray_job_manager as ray_job_manager
from src.entry_service import run_config
from src.service.ray_job_manager import ManagedJobActor
from tests.framework import build_tiny_training_config


class FakeRedisPublisher:
    def __init__(self, sink):
        self.sink = sink

    def publish(self, event):
        self.sink.append(event)
        return str(len(self.sink))


def test_managed_evaluate_publishes_structured_redis_step_events(monkeypatch, tmp_workspace: Path):
    published_events = []

    monkeypatch.setattr(
        entry_service,
        "create_redis_publisher_from_config",
        lambda config_dict: FakeRedisPublisher(published_events),
    )

    try:
        train_config = build_tiny_training_config(tmp_workspace / "redis_eval_train")
        train_result = run_config(train_config)
        assert train_result["result"]["train_success"] is True

        model_path = str(Path(train_config["training"]["checkpoint_dir"]) / "model.zip")
        assert Path(model_path).exists()

        eval_config = build_tiny_training_config(tmp_workspace / "redis_eval_job", task="evaluate")
        eval_config["model_path"] = model_path
        eval_config["redis"] = {
            "enabled": True,
            "stream_key": "rayrl:test:evaluate:events",
        }

        actor = ManagedJobActor("eval-job-123", eval_config)
        result = actor._run_evaluate_task()
    finally:
        rm.close_ray()

    assert result["mean_reward"] is not None
    assert result["output_path"] is not None

    event_types = [item["eventType"] for item in published_events]
    assert event_types[0] == "evaluate_started"
    assert event_types[-1] == "evaluate_completed"
    assert "evaluate_step" in event_types
    assert event_types.count("evaluate_episode_completed") == eval_config["evaluation"]["num_episodes"]

    step_events = [item for item in published_events if item["eventType"] == "evaluate_step"]
    assert step_events

    first_step = step_events[0]
    assert first_step["jobId"] == "eval-job-123"
    assert first_step["task"] == "evaluate"
    assert first_step["payload"]["frame"]["jobId"] == "eval-job-123"
    assert first_step["payload"]["frame"]["episode"] == 1
    assert first_step["payload"]["frame"]["step"] == 1
    assert "agents" in first_step["payload"]["frame"]

    completed = published_events[-1]
    assert completed["payload"]["result"]["output_path"] == result["output_path"]


def test_managed_train_publishes_job_status_events(monkeypatch, tmp_workspace: Path):
    published_events = []

    monkeypatch.setattr(
        ray_job_manager,
        "_create_job_status_publisher_from_config",
        lambda config_dict: FakeRedisPublisher(published_events),
    )

    config = build_tiny_training_config(tmp_workspace / "redis_job_status")
    config["redis"] = {
        "enabled": True,
        "url": "redis://127.0.0.1:6379/0",
        "job_stream_key": "rayrl:test:job:events",
    }

    try:
        actor = ManagedJobActor("train-job-123", config)
        snapshot = actor.start()
        assert snapshot["status"] == "running"
        assert actor.worker_thread is not None
        actor.worker_thread.join(timeout=60.0)
        assert actor.worker_thread.is_alive() is False
    finally:
        rm.close_ray()

    event_types = [item["eventType"] for item in published_events]
    assert "job_status" in event_types
    statuses = [item["payload"]["status"] for item in published_events if item["eventType"] == "job_status"]
    assert "running" in statuses
    assert "succeeded" in statuses


def test_managed_evaluate_task_exports_tensorboard_result(monkeypatch, tmp_workspace: Path):
    tensorboard_dir = tmp_workspace / "tensorboard"
    tensorboard_dir.mkdir(parents=True, exist_ok=True)

    export_calls = []

    def _fake_export(config, result, logger=None):
        del config, logger
        export_calls.append(result.copy())
        updated = dict(result)
        updated["tensorboard_path"] = tensorboard_dir.as_posix()
        return updated

    monkeypatch.setattr(ray_job_manager, "_maybe_export_tensorboard", _fake_export)
    monkeypatch.setattr(ray_job_manager, "_persist_artifact_index", lambda config, result: result)

    try:
        train_config = build_tiny_training_config(tmp_workspace / "managed_eval_tensorboard_train")
        train_result = run_config(train_config)
        assert train_result["result"]["train_success"] is True

        model_path = Path(train_config["training"]["checkpoint_dir"]) / "model.zip"
        assert model_path.exists()

        eval_config = build_tiny_training_config(tmp_workspace / "managed_eval_tensorboard_eval", task="evaluate")
        eval_config["model_path"] = model_path.as_posix()
        actor = ManagedJobActor("eval-job-tensorboard", eval_config)
        result = actor._run_evaluate_task()
    finally:
        rm.close_ray()

    assert export_calls
    assert result["tensorboard_path"] == tensorboard_dir.as_posix()
