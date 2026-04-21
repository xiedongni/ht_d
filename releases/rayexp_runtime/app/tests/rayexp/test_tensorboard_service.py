from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest


def test_resolve_tensorboard_event_dir_prefers_export_then_result_then_training(tmp_path: Path):
    from src.application.services.tensorboard_service import resolve_tensorboard_event_dir

    export_dir = tmp_path / "export"
    result_dir = tmp_path / "result"
    training_dir = tmp_path / "training"

    config = {
        "logging": {"tensorboard_export": {"event_dir": export_dir.as_posix()}},
        "training": {"tensorboard_log": training_dir.as_posix(), "log_dir": (tmp_path / "logs").as_posix()},
    }
    result = {"tensorboard_path": result_dir.as_posix()}

    assert resolve_tensorboard_event_dir(config, result=result) == export_dir.resolve()

    config["logging"]["tensorboard_export"].pop("event_dir")
    assert resolve_tensorboard_event_dir(config, result=result) == result_dir.resolve()

    assert resolve_tensorboard_event_dir(config, result={}) == training_dir.resolve()


def test_tensorboard_export_can_write_events_from_result_bundle(tmp_path: Path):
    from src.application.services.tensorboard_service import maybe_export_job_data_to_tensorboard

    service_log = tmp_path / "logs" / "service" / "train.log"
    coordinator_log = tmp_path / "logs" / "coordinator" / "training.log"
    training_history = tmp_path / "logs" / "coordinator" / "training_history.json"
    service_log.parent.mkdir(parents=True, exist_ok=True)
    coordinator_log.parent.mkdir(parents=True, exist_ok=True)
    service_log.write_text("service log line\n", encoding="utf-8")
    coordinator_log.write_text("coordinator log line\n", encoding="utf-8")
    training_history.write_text(
        json.dumps(
            [
                {
                    "iteration": 1,
                    "train_reward_mean": 0.5,
                    "train_length_mean": 8.0,
                },
                {
                    "iteration": 2,
                    "train_reward_mean": 1.0,
                    "train_length_mean": 6.0,
                },
            ]
        ),
        encoding="utf-8",
    )

    tensorboard_dir = tmp_path / "logs" / "tensorboard"
    config = {
        "logging": {
            "tensorboard_export": {
                "enabled": True,
                "include_training_history": True,
                "include_evaluation_results": True,
                "include_text_logs": True,
            }
        },
        "storage": {
            "resolved": {
                "tensorboard_dir": tensorboard_dir.as_posix(),
                "service_log_path": service_log.as_posix(),
                "coordinator_log_path": coordinator_log.as_posix(),
            }
        },
    }
    result = {
        "training_history_path": training_history.as_posix(),
        "evaluation_results": {
            "mean_reward": 1.25,
            "mean_episode_length": 12.0,
            "success_rate": 0.5,
            "win_rate": 0.25,
            "num_episodes": 4,
        },
        "duration_seconds": 5.5,
        "completed_iterations": 2,
    }

    exported = maybe_export_job_data_to_tensorboard(config, result)

    assert exported["tensorboard_path"] == tensorboard_dir.as_posix()
    assert list(tensorboard_dir.glob("events.out.tfevents.*"))


def test_tensorboard_export_writes_single_evaluation_summary_as_text_not_scalar(monkeypatch, tmp_path: Path):
    from src.application.services.tensorboard_service import maybe_export_job_data_to_tensorboard

    calls = {"scalar": [], "text": []}

    class FakeWriter:
        def __init__(self, log_dir):
            self.log_dir = log_dir
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            (Path(log_dir) / "events.out.tfevents.fake").write_text("", encoding="utf-8")

        def add_scalar(self, tag, value, step):
            calls["scalar"].append((tag, value, step))

        def add_text(self, tag, value, step):
            calls["text"].append((tag, value, step))

        def flush(self):
            return None

        def close(self):
            return None

    monkeypatch.setattr("src.application.services.tensorboard_service._resolve_summary_writer", lambda: FakeWriter)

    tensorboard_dir = tmp_path / "logs" / "tensorboard"
    config = {
        "logging": {"tensorboard_export": {"enabled": True, "include_evaluation_results": True}},
        "storage": {"resolved": {"tensorboard_dir": tensorboard_dir.as_posix()}},
    }
    result = {
        "evaluation_results": {
            "mean_reward": 1.25,
            "mean_episode_length": 12.0,
            "episode_rewards": [1.0, 1.5, 1.25],
            "episode_lengths": [10, 12, 14],
            "episode_successes": [True, False, True],
            "success_rate": 0.5,
            "win_rate": 0.25,
            "num_episodes": 4,
            "metrics": {
                "std_reward": 0.2,
                "std_episode_length": 1.5,
                "max_reward": 1.5,
                "min_reward": 1.0,
                "success_count": 2,
                "win_count": 1,
            },
        },
        "step_trace": {"enabled": True, "records": 48, "path": "/tmp/evaluation_steps.jsonl"},
        "completed_iterations": 2,
    }

    exported = maybe_export_job_data_to_tensorboard(config, result)

    assert exported["tensorboard_path"] == tensorboard_dir.as_posix()
    assert any(tag == "import/eval/summary" for tag, _, _ in calls["text"])
    assert ("import/eval/mean_reward", 1.25, 2) in calls["scalar"]
    assert ("import/eval/std_reward", 0.2, 2) in calls["scalar"]
    assert ("import/eval/episode_reward", 1.0, 1) in calls["scalar"]
    assert ("import/eval/episode_reward", 1.5, 2) in calls["scalar"]
    assert ("import/eval/episode_length", 10, 1) in calls["scalar"]
    assert ("import/eval/episode_success", 1.0, 1) in calls["scalar"]
    assert ("import/eval/episode_success", 0.0, 2) in calls["scalar"]


def test_tensorboard_export_can_limit_episode_metric_points(monkeypatch, tmp_path: Path):
    from src.application.services.tensorboard_service import maybe_export_job_data_to_tensorboard

    calls = {"scalar": []}

    class FakeWriter:
        def __init__(self, log_dir):
            self.log_dir = log_dir
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            (Path(log_dir) / "events.out.tfevents.fake").write_text("", encoding="utf-8")

        def add_scalar(self, tag, value, step):
            calls["scalar"].append((tag, value, step))

        def add_text(self, tag, value, step):
            return None

        def flush(self):
            return None

        def close(self):
            return None

    monkeypatch.setattr("src.application.services.tensorboard_service._resolve_summary_writer", lambda: FakeWriter)

    tensorboard_dir = tmp_path / "logs" / "tensorboard"
    config = {
        "logging": {
            "tensorboard_export": {
                "enabled": True,
                "include_evaluation_results": True,
                "max_episode_points": 2,
            }
        },
        "storage": {"resolved": {"tensorboard_dir": tensorboard_dir.as_posix()}},
    }
    result = {
        "evaluation_results": {
            "episode_rewards": [1.0, 2.0, 3.0],
            "episode_lengths": [10, 11, 12],
            "episode_successes": [True, False, True],
            "num_episodes": 3,
        }
    }

    maybe_export_job_data_to_tensorboard(config, result)

    reward_points = [item for item in calls["scalar"] if item[0] == "import/eval/episode_reward"]
    length_points = [item for item in calls["scalar"] if item[0] == "import/eval/episode_length"]
    success_points = [item for item in calls["scalar"] if item[0] == "import/eval/episode_success"]

    assert reward_points == [
        ("import/eval/episode_reward", 1.0, 1),
        ("import/eval/episode_reward", 2.0, 2),
    ]
    assert length_points == [
        ("import/eval/episode_length", 10, 1),
        ("import/eval/episode_length", 11, 2),
    ]
    assert success_points == [
        ("import/eval/episode_success", 1.0, 1),
        ("import/eval/episode_success", 0.0, 2),
    ]


def test_tensorboard_start_restarts_when_logdir_changes(monkeypatch, tmp_path: Path):
    from src.application.services.tensorboard_service import save_tensorboard_state, start_tensorboard

    project_dir = tmp_path / "project"
    (project_dir / ".rayexp" / "runtime").mkdir(parents=True, exist_ok=True)
    old_dir = tmp_path / "tb-old"
    new_dir = tmp_path / "tb-new"
    old_dir.mkdir()
    new_dir.mkdir()

    save_tensorboard_state(
        project_dir,
        {
            "pid": 111,
            "logdir": old_dir.as_posix(),
            "host": "127.0.0.1",
            "port": 6006,
            "url": "http://127.0.0.1:6006",
            "log_path": (project_dir / ".rayexp" / "runtime" / "tensorboard.log").as_posix(),
        },
    )

    monkeypatch.setattr("src.application.services.tensorboard_service._is_pid_running", lambda pid: pid == 111)
    stopped = {}

    def _fake_stop_pid(pid, timeout_s=5.0):
        stopped["pid"] = pid
        return True

    class _FakeProcess:
        pid = 222

        def poll(self):
            return None

    monkeypatch.setattr("src.application.services.tensorboard_service._stop_pid", _fake_stop_pid)
    monkeypatch.setattr("src.application.services.tensorboard_service.subprocess.Popen", lambda *args, **kwargs: _FakeProcess())

    payload = start_tensorboard(logdir=new_dir, project_dir=project_dir, host="127.0.0.1", port=6006)

    assert stopped["pid"] == 111
    assert payload["pid"] == 222
    assert payload["reused_existing"] is False
    assert payload["logdir"] == new_dir.resolve().as_posix()


def test_materialize_http_artifact_uses_url_scoped_cache_keys(monkeypatch, tmp_path: Path):
    from src.http_file_storage import materialize_http_artifact

    payloads = {
        "http://example.invalid/files/tensorboard.bundle.zip?job=a": b"bundle-a",
        "http://example.invalid/files/tensorboard.bundle.zip?job=b": b"bundle-b",
    }

    class _FakeResponse:
        def __init__(self, body: bytes):
            self._body = body

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=1024 * 1024):
            yield self._body

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(
        "src.http_file_storage.requests.get",
        lambda url, timeout, stream: _FakeResponse(payloads[str(url)]),
    )

    path_a = Path(materialize_http_artifact("http://example.invalid/files/tensorboard.bundle.zip?job=a", cache_dir=tmp_path))
    path_b = Path(materialize_http_artifact("http://example.invalid/files/tensorboard.bundle.zip?job=b", cache_dir=tmp_path))

    assert path_a != path_b
    assert path_a.read_bytes() == b"bundle-a"
    assert path_b.read_bytes() == b"bundle-b"


def test_resolve_tensorboard_logdir_keeps_bundles_from_different_jobs_isolated(monkeypatch, tmp_path: Path):
    from src.application.services.tensorboard_service import resolve_tensorboard_logdir

    def _bundle_bytes(filename: str, content: str) -> bytes:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(".rayrl_directory_bundle", "1")
            archive.writestr(filename, content)
        return buffer.getvalue()

    payloads = {
        "http://example.invalid/files/tensorboard.bundle.zip?job=a": _bundle_bytes("events.out.tfevents.a", "A"),
        "http://example.invalid/files/tensorboard.bundle.zip?job=b": _bundle_bytes("events.out.tfevents.b", "B"),
    }

    class _FakeResponse:
        def __init__(self, body: bytes):
            self._body = body

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=1024 * 1024):
            yield self._body

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(
        "src.http_file_storage.requests.get",
        lambda url, timeout, stream: _FakeResponse(payloads[str(url)]),
    )

    project_dir = tmp_path / "project"
    (project_dir / ".rayexp" / "runtime").mkdir(parents=True, exist_ok=True)

    logdir_a = resolve_tensorboard_logdir(
        "http://example.invalid/files/tensorboard.bundle.zip?job=a",
        project_dir=project_dir,
    )
    logdir_b = resolve_tensorboard_logdir(
        "http://example.invalid/files/tensorboard.bundle.zip?job=b",
        project_dir=project_dir,
    )

    assert logdir_a != logdir_b
    assert sorted(path.name for path in Path(logdir_a).glob("events.out.tfevents.*")) == ["events.out.tfevents.a"]
    assert sorted(path.name for path in Path(logdir_b).glob("events.out.tfevents.*")) == ["events.out.tfevents.b"]


def test_tensorboard_start_fails_fast_when_process_exits_immediately(monkeypatch, tmp_path: Path):
    from src.application.services.tensorboard_service import start_tensorboard

    project_dir = tmp_path / "project"
    (project_dir / ".rayexp" / "runtime").mkdir(parents=True, exist_ok=True)
    tb_dir = tmp_path / "tb"
    tb_dir.mkdir()

    class _FakeProcess:
        pid = 333

        def poll(self):
            return 1

    monkeypatch.setattr("src.application.services.tensorboard_service.subprocess.Popen", lambda *args, **kwargs: _FakeProcess())

    with pytest.raises(RuntimeError, match="TensorBoard failed to start"):
        start_tensorboard(logdir=tb_dir, project_dir=project_dir, host="127.0.0.1", port=6006)
