from __future__ import annotations

import json
from pathlib import Path

import src.ray_manager as rm
from src.entry_service import prepare_runtime_config, run_config
from src.engine.training_coordinator import TrainingCoordinator
from tests.framework import build_tiny_training_config, wait_for_job_status


def test_config_processor_can_apply_wrapper_template(tmp_workspace: Path):
    template_path = tmp_workspace / "wrapper_template.yaml"
    template_path.write_text(
        json.dumps(
            {
                "environment": {
                    "wrappers": [
                        {
                            "module": "src.envs.wrappers",
                            "name": "ObservationBiasWrapper",
                            "bias": 5.0,
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    config = build_tiny_training_config(tmp_workspace / "wrapped")
    config["config_processors"] = [
        {
            "module": "src.config_processors",
            "name": "merge_template_processor",
            "template_path": template_path.as_posix(),
        }
    ]

    prepared = prepare_runtime_config(config)
    coordinator = TrainingCoordinator(prepared)
    env = coordinator.build_env(prepared["environment"])
    obs, _ = env.reset()

    assert float(obs[0]) == 5.0
    assert float(obs[1]) == 5.0
    coordinator.close()


def test_custom_task_handlers_are_configurable_without_code_changes(job_client, tmp_workspace: Path, monkeypatch):
    config = build_tiny_training_config(tmp_workspace / "custom", task="echo")
    config["payload"] = {"message": "hello"}
    config["service"]["task_handlers"] = {
        "echo": {"module": "src.testing.task_handlers", "name": "echo_service_task_handler"}
    }
    config["service"]["managed_job_handlers"] = {
        "echo": {"module": "src.testing.task_handlers", "name": "echo_managed_job_handler"}
    }
    config["service"]["task_options"] = {"echo": {"supports_resume": False}}

    sync_result = run_config(config)
    assert sync_result["result"]["echo"] is True
    assert sync_result["result"]["payload"]["message"] == "hello"

    # This test validates handler configurability, not runtime_env packaging.
    monkeypatch.setattr(rm, "build_packaged_actor_runtime_env", lambda config, include_pip=False: {})
    submission = job_client.submit_job(config)
    finished = wait_for_job_status(job_client, submission["job_id"], {"succeeded"})
    assert finished.result is not None
    assert finished.result["echo"] is True
    assert finished.result["payload"]["message"] == "hello"


def test_prepare_runtime_config_supports_top_level_simulation_split(tmp_workspace: Path):
    config = build_tiny_training_config(tmp_workspace / "split_http")
    config["environment"] = {
        "module": "src.testing.dummy_env",
        "class": "TinyCounterEnv",
        "multi_agent_env": False,
    }
    config["simulation"] = {
        "max_episode_steps": 6,
        "reward_scale": 2.5,
    }

    prepared = prepare_runtime_config(config)
    env_cfg = prepared["environment"]

    assert env_cfg["module"] == "src.testing.dummy_env"
    assert env_cfg["class"] == "TinyCounterEnv"
    assert env_cfg["max_episode_steps"] == 6
    assert env_cfg["reward_scale"] == 2.5
    assert env_cfg["simulation"]["max_episode_steps"] == 6
    assert env_cfg["simulation"]["reward_scale"] == 2.5

    coordinator = TrainingCoordinator(prepared)
    env = coordinator.build_env(env_cfg)
    try:
        assert env.base_env.max_steps == 6
        assert env.base_env.reward_scale == 2.5
    finally:
        coordinator.close()


def test_environment_flat_keys_override_top_level_simulation_values(tmp_workspace: Path):
    config = build_tiny_training_config(tmp_workspace / "split_http_override")
    config["environment"] = {
        "module": "src.testing.dummy_env",
        "class": "TinyCounterEnv",
        "multi_agent_env": False,
        "max_episode_steps": 3,
    }
    config["simulation"] = {
        "max_episode_steps": 6,
        "reward_scale": 2.5,
    }

    prepared = prepare_runtime_config(config)

    assert prepared["environment"]["max_episode_steps"] == 3
    assert prepared["environment"]["reward_scale"] == 2.5
