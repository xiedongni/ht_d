from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from src.impl.rllib_rl import build_rllib_effective_training_view


def test_training_coordinator_writes_tensorboard_event_files(tmp_path: Path, monkeypatch):
    from src.engine.training_coordinator import TrainingCoordinator

    monkeypatch.setattr(TrainingCoordinator, "_init_ray", lambda self: None)

    tensorboard_dir = tmp_path / "tensorboard"
    log_dir = tmp_path / "logs"
    config = {
        "ray": {},
        "training": {
            "log_dir": log_dir.as_posix(),
            "tensorboard_log": tensorboard_dir.as_posix(),
            "total_timesteps": 16,
            "training_iterations": 2,
        },
    }

    class DummyAlgorithm:
        def __init__(self):
            self.iteration = 0

        def train_iteration(self):
            self.iteration += 1
            return {
                "env_runners": {
                    "episode_return_mean": float(self.iteration),
                    "episode_return_min": -1.0,
                    "episode_return_max": 2.0,
                    "episode_len_mean": 4.0 + self.iteration,
                    "episodes_this_iter": 2,
                },
                "num_env_steps_sampled_lifetime": self.iteration * 8,
                "info": {
                    "learner": {
                        "default_policy": {
                            "learner_stats": {
                                "entropy": 0.5,
                                "entropy_coeff": 0.01,
                                "kl": 0.02,
                                "grad_gnorm": 1.5,
                                "policy_loss": -0.3,
                                "vf_loss": 0.4,
                                "vf_explained_var": 0.8,
                                "cur_lr": 3e-4,
                            }
                        }
                    }
                },
            }

        def get_training_iterations(self, training_config):
            return int(training_config.get("training_iterations", 2))

    coordinator = TrainingCoordinator(config)
    coordinator.env = object()
    coordinator.algorithm = DummyAlgorithm()
    try:
        assert coordinator.train() is True
    finally:
        coordinator.close()

    assert (log_dir / "training_history.json").is_file()
    assert list(tensorboard_dir.glob("events.out.tfevents.*")), "expected TensorBoard event files"


def test_build_rllib_effective_training_view_exposes_seed_defaults():
    view = build_rllib_effective_training_view(
        {
            "module": "src.impl.rllib_rl",
            "name": "RLlibRL",
            "algorithm": "PPO",
            "framework": "torch",
            "rllib": {},
        },
        env_config={"module": "demo.env", "class": "DemoEnv"},
    )

    assert "seed" not in view["effective_training_config"]
    assert "evaluation_seed" not in view["effective_training_config"]

    seeded = build_rllib_effective_training_view(
        {
            "module": "src.impl.rllib_rl",
            "name": "RLlibRL",
            "algorithm": "PPO",
            "framework": "torch",
            "seed": 123,
            "rllib": {},
        },
        env_config={"module": "demo.env", "class": "DemoEnv"},
    )

    assert seeded["effective_training_config"]["seed"] == 123
    assert seeded["effective_training_config"]["evaluation_seed"] == 123
    assert seeded["resolved_runtime"]["training"]["seed"] == 123
    assert seeded["resolved_runtime"]["training"]["evaluation_seed"] == 123


def test_build_rllib_effective_training_view_exposes_exploration_settings():
    view = build_rllib_effective_training_view(
        {
            "module": "src.impl.rllib_rl",
            "name": "RLlibRL",
            "algorithm": "PPO",
            "framework": "torch",
            "rllib": {
                "explore": True,
                "exploration_config": {
                    "type": "Curiosity",
                    "eta": 0.1,
                    "beta": 0.2,
                    "lr": 0.0005,
                },
            },
        },
        env_config={"module": "demo.env", "class": "DemoEnv"},
    )

    runtime_training = view["resolved_runtime"]["training"]
    assert runtime_training["explore"] is True
    assert runtime_training["exploration_config"]["type"] == "Curiosity"
    assert runtime_training["exploration_config"]["eta"] == 0.1


def test_numpy_json_encoders_stringify_unknown_objects_without_dict():
    import src.entry as entry
    import src.entry_service as entry_service

    class OpaqueValue:
        __slots__ = ()

        def __str__(self) -> str:
            return "opaque-value"

    payload = {"value": OpaqueValue()}

    entry_json = json.loads(json.dumps(payload, cls=entry.NumpyJSONEncoder))
    service_json = json.loads(json.dumps(payload, cls=entry_service.NumpyJSONEncoder))

    assert entry_json["value"] == "opaque-value"
    assert service_json["value"] == "opaque-value"


def test_run_evaluate_service_persists_step_trace(tmp_path: Path, monkeypatch):
    import src.entry_service as entry_service
    import src.application.services.tensorboard_service as tensorboard_service

    model_path = tmp_path / "model.zip"
    model_path.write_text("model", encoding="utf-8")
    output_dir = tmp_path / "evaluation"
    tensorboard_dir = tmp_path / "tensorboard"

    class FakeWriter:
        def __init__(self, log_dir):
            self.log_dir = log_dir
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            (Path(log_dir) / "events.out.tfevents.fake").write_text("", encoding="utf-8")

        def add_scalar(self, tag, value, step):
            return None

        def add_text(self, tag, value, step):
            return None

        def flush(self):
            return None

        def close(self):
            return None

    class DummyCoordinator:
        def __init__(self, config):
            self.config = config
            self.env = object()
            self.algorithm = None

        def build_env(self, env_config):
            self.env_config = env_config
            return self.env

        def load_model(self, path):
            self.loaded_path = path

        def evaluate(self, n_episodes=None, episode_callback=None):
            del n_episodes
            if episode_callback is not None:
                episode_callback(
                    {
                        "episode": 1,
                        "step": 1,
                        "observation": np.array([1.0, 2.0, 3.0]),
                        "reward": 0.25,
                        "done": False,
                        "info": {"tag": "first"},
                        "action": np.array([0.1, 0.2]),
                    }
                )
                episode_callback(
                    {
                        "episode": 1,
                        "step": 2,
                        "observation": np.array([4.0, 5.0, 6.0]),
                        "reward": 1.0,
                        "done": True,
                        "info": {"tag": "last"},
                        "action": np.array([0.3, 0.4]),
                    }
                )
            return {
                "mean_reward": 1.25,
                "episode_rewards": [1.25],
                "mean_length": 2.0,
                "episode_lengths": [2],
                "success_rate": 1.0,
                "win_rate": 1.0,
            }

        def close(self):
            return None

        def tensorboard_path(self):
            return tensorboard_dir.as_posix()

    monkeypatch.setattr(entry_service, "TrainingCoordinator", DummyCoordinator)
    monkeypatch.setattr(entry_service, "build_algorithm", lambda training_config, env: object())
    monkeypatch.setattr(tensorboard_service, "_resolve_summary_writer", lambda: FakeWriter)
    monkeypatch.setattr(entry_service, "persist_artifact_index", lambda config_dict, result: result)

    config = {
        "task": "evaluate",
        "ray": {},
        "environment": {
            "module": "demo.env",
            "class": "DemoEnv",
            "training_agent_key": "red_0",
            "dt": 2.0,
        },
        "training": {
            "module": "demo.algo",
            "name": "DemoAlgo",
            "checkpoint_dir": (tmp_path / "checkpoints").as_posix(),
        },
        "evaluation": {
            "num_episodes": 1,
            "output_dir": output_dir.as_posix(),
            "step_trace": {
                "enabled": True,
                "include_observation": True,
                "include_action": True,
                "include_info": True,
            },
        },
        "logging": {
            "tensorboard_export": {
                "enabled": True,
                "include_evaluation_results": True,
            }
        },
        "storage": {
            "resolved": {
                "tensorboard_dir": tensorboard_dir.as_posix(),
            }
        },
        "model_path": model_path.as_posix(),
    }

    logger = logging.getLogger("test_run_evaluate_service_persists_step_trace")
    result = entry_service.run_evaluate_service(config, logger)

    assert Path(result["output_path"]).is_file()
    assert Path(result["step_trace_path"]).is_file()
    assert result["tensorboard_path"] == tensorboard_dir.as_posix()
    assert result["step_trace"]["enabled"] is True
    assert result["step_trace"]["records"] == 2
    assert result["step_trace"]["path"] == Path(result["step_trace_path"]).resolve().as_posix()
    assert list(tensorboard_dir.glob("events.out.tfevents.*"))
    persisted = json.loads(Path(result["output_path"]).read_text(encoding="utf-8"))
    assert persisted["step_trace"]["records"] == 2

    lines = [
        json.loads(line)
        for line in Path(result["step_trace_path"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 2
    assert lines[0]["episode"] == 1
    assert lines[0]["step"] == 1
    assert lines[0]["simTime"] == 2.0
    assert lines[0]["observation"] == [1.0, 2.0, 3.0]
    assert lines[1]["done"] is True


def test_run_evaluate_service_step_trace_hooks_can_enrich_payload(tmp_path: Path, monkeypatch):
    import src.entry_service as entry_service

    model_path = tmp_path / "model.zip"
    model_path.write_text("model", encoding="utf-8")
    output_dir = tmp_path / "evaluation"

    class DummyCoordinator:
        def __init__(self, config):
            self.config = config
            self.env = object()
            self.algorithm = None

        def build_env(self, env_config):
            self.env_config = env_config
            return self.env

        def load_model(self, path):
            self.loaded_path = path

        def evaluate(self, n_episodes=None, episode_callback=None):
            del n_episodes
            if episode_callback is not None:
                episode_callback(
                    {
                        "episode": 1,
                        "step": 1,
                        "observation": np.array([1.0, 2.0, 3.0]),
                        "reward": 0.25,
                        "done": True,
                        "info": {"tag": "first"},
                        "action": np.array([0.1, 0.2]),
                    }
                )
            return {
                "mean_reward": 0.25,
                "episode_rewards": [0.25],
                "mean_length": 1.0,
                "episode_lengths": [1],
                "success_rate": 1.0,
                "win_rate": 1.0,
            }

        def close(self):
            return None

    monkeypatch.setattr(entry_service, "TrainingCoordinator", DummyCoordinator)
    monkeypatch.setattr(entry_service, "build_algorithm", lambda training_config, env: object())

    config = {
        "task": "evaluate",
        "ray": {},
        "environment": {
            "module": "demo.env",
            "class": "DemoEnv",
            "training_agent_key": "red_0",
            "dt": 2.0,
            "red_satellite": {
                "body_quaternion": [1.0, 0.0, 0.0, 0.0],
            },
            "satellite_configs": {},
        },
        "training": {
            "module": "demo.algo",
            "name": "DemoAlgo",
            "checkpoint_dir": (tmp_path / "checkpoints").as_posix(),
        },
        "evaluation": {
            "num_episodes": 1,
            "output_dir": output_dir.as_posix(),
            "step_trace": {
                "enabled": True,
                "include_info": True,
                "hooks": [
                    {
                        "name": "quat_to_axes",
                        "executor": {
                            "module": "src.hooks.step_trace_hooks",
                            "name": "quaternion_body_axes_hook",
                        },
                    }
                ],
            },
        },
        "model_path": model_path.as_posix(),
    }

    logger = logging.getLogger("test_run_evaluate_service_step_trace_hooks_can_enrich_payload")
    result = entry_service.run_evaluate_service(config, logger)

    lines = [
        json.loads(line)
        for line in Path(result["step_trace_path"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    attitude = lines[0]["info"]["hook_data"]["attitude"]
    assert attitude["body_quaternion"] == [1.0, 0.0, 0.0, 0.0]
    assert attitude["body_axes_ref"]["z"] == [0.0, 0.0, 1.0]


def test_run_evaluate_service_step_trace_preserves_agent_observations_in_info(tmp_path: Path, monkeypatch):
    import src.entry_service as entry_service

    model_path = tmp_path / "model.zip"
    model_path.write_text("model", encoding="utf-8")
    output_dir = tmp_path / "evaluation"

    class DummyCoordinator:
        def __init__(self, config):
            self.config = config
            self.env = object()
            self.algorithm = None

        def build_env(self, env_config):
            self.env_config = env_config
            return self.env

        def load_model(self, path):
            self.loaded_path = path

        def evaluate(self, n_episodes=None, episode_callback=None):
            del n_episodes
            if episode_callback is not None:
                episode_callback(
                    {
                        "episode": 1,
                        "step": 1,
                        "observation": np.array([1.0, 2.0, 3.0]),
                        "reward": 0.5,
                        "done": True,
                        "info": {
                            "step": 1,
                            "agent_observations": {
                                "red_0": np.array([1.0, 2.0, 3.0]),
                                "blue_0": np.array([4.0, 5.0, 6.0]),
                            },
                        },
                        "action": np.array([0.1, 0.2]),
                    }
                )
            return {
                "mean_reward": 0.5,
                "episode_rewards": [0.5],
                "mean_length": 1.0,
                "episode_lengths": [1],
                "success_rate": 1.0,
                "win_rate": 1.0,
            }

        def close(self):
            return None

    monkeypatch.setattr(entry_service, "TrainingCoordinator", DummyCoordinator)
    monkeypatch.setattr(entry_service, "build_algorithm", lambda training_config, env: object())

    config = {
        "task": "evaluate",
        "ray": {},
        "environment": {
            "module": "demo.env",
            "class": "DemoEnv",
            "training_agent_key": "red_0",
            "dt": 2.0,
        },
        "training": {
            "module": "demo.algo",
            "name": "DemoAlgo",
            "checkpoint_dir": (tmp_path / "checkpoints").as_posix(),
        },
        "evaluation": {
            "num_episodes": 1,
            "output_dir": output_dir.as_posix(),
            "step_trace": {
                "enabled": True,
                "include_info": True,
            },
        },
        "model_path": model_path.as_posix(),
    }

    logger = logging.getLogger("test_run_evaluate_service_step_trace_preserves_agent_observations_in_info")
    result = entry_service.run_evaluate_service(config, logger)

    lines = [
        json.loads(line)
        for line in Path(result["step_trace_path"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert lines[0]["info"]["agent_observations"]["red_0"] == [1.0, 2.0, 3.0]
    assert lines[0]["info"]["agent_observations"]["blue_0"] == [4.0, 5.0, 6.0]


def test_training_coordinator_logs_single_evaluation_summary_as_text(monkeypatch, tmp_path: Path):
    from src.engine.training_coordinator import TrainingCoordinator

    monkeypatch.setattr(TrainingCoordinator, "_init_ray", lambda self: None)
    coordinator = TrainingCoordinator({"ray": {}, "training": {"log_dir": (tmp_path / "logs").as_posix()}})
    calls = {"scalar": [], "text": []}

    class FakeWriter:
        def add_scalar(self, tag, value, step):
            calls["scalar"].append((tag, value, step))

        def add_text(self, tag, value, step):
            calls["text"].append((tag, value, step))

        def flush(self):
            return None

    monkeypatch.setattr(coordinator, "_get_tensorboard_writer", lambda: FakeWriter())

    coordinator.log_evaluation_metrics(
        {
            "mean_reward": 2.0,
            "mean_episode_length": 5.0,
            "success_rate": 1.0,
            "win_rate": 0.75,
            "num_episodes": 8,
            "step_trace": {"enabled": True, "records": 40},
        },
        step=0,
        prefix="eval",
        as_series=False,
    )

    assert calls["scalar"] == []
    assert any(tag == "eval/summary" for tag, _, _ in calls["text"])
