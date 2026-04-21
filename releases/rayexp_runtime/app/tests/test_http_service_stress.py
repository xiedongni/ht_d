from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tests.framework import ServiceHttpClient, wait_for_job_status


def _build_tiny_graph_training_config(tmp_path: Path) -> dict:
    checkpoint_dir = tmp_path / "checkpoints"
    evaluation_dir = tmp_path / "evaluation"
    return {
        "task": "train",
        "ray": {
            "address": None,
            "remote": {
                "num_cpus_per_task": 1,
                "num_gpus_per_task": 0,
            },
        },
        "environment": {
            "module": "src.envs.ob_gym_multi_satellite",
            "class": "MultiAgentOrbitalSatelliteGraphEnv",
            "training_agent_key": "red_0",
            "multi_agent_env": True,
            "use_compute_graph_proxy": True,
            "initial_state_mode": "fixed",
            "max_episode_steps": 4,
            "dt": 30.0,
            "have_sun": False,
            "reference_orbit_radius": 6771.0,
            "propagation_backend": "ray_tasks",
            "propagation_workers": 2,
            "num_red": 1,
            "num_blue": 1,
            "red_satellite": {
                "spacecraft": {"name": "Red", "dry_mass": 12.5, "center_of_mass": [0.0, 0.0, 0.0]},
                "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.12}],
            },
            "blue_satellite": {
                "spacecraft": {"name": "Blue", "dry_mass": 13.0, "center_of_mass": [0.0, 0.0, 0.0]},
                "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.09}],
            },
            "orbital_config": {
                "orbit_type": "rv",
                "time": "2026-01-01 12:00:00",
                "time_unit": "s",
                "J2": {"enabled": False},
                "J3": {"enabled": False},
                "drag": {"enabled": False, "C_D": 2.2, "A_over_m": 0.01, "rho0": 1e-12},
                "radiation": {"enabled": False, "C_R": 1.3, "A_over_m": 0.02, "Wdivc_s": 4.56e-6},
                "third_body": [],
            },
        },
        "training": {
            "module": "src.impl.rllib_rl",
            "name": "RLlibRL",
            "algorithm": "PPO",
            "framework": "torch",
            "total_timesteps": 16,
            "checkpoint_dir": checkpoint_dir.as_posix(),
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
                "rollout_fragment_length": 4,
            },
        },
        "evaluation": {
            "num_episodes": 1,
            "output_dir": evaluation_dir.as_posix(),
        },
        "service": {
            "disable_train_runtime_env": True,
            "iteration_sleep_seconds": 0.0,
        },
    }


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        str(os.environ.get("RAYRL_RUN_STRESS", "")).strip().lower() not in {"1", "true", "yes"},
        reason="set RAYRL_RUN_STRESS=1 to run HTTP stress tests",
    ),
]


def test_http_service_can_handle_many_concurrent_graph_submissions(tmp_workspace: Path):
    def _submit(index: int) -> str:
        client = ServiceHttpClient()
        try:
            config = _build_tiny_graph_training_config(tmp_workspace / f"graph_stress_{index}")
            response = client.train_async(config)
            assert response.status_code == 200
            return response.json()["data"]["job_id"]
        finally:
            client.close()

    with ThreadPoolExecutor(max_workers=6) as executor:
        job_ids = list(executor.map(_submit, range(6)))

    assert len(set(job_ids)) == 6


def test_http_service_can_finish_concurrent_graph_jobs(job_client, tmp_workspace: Path):
    client = ServiceHttpClient()
    job_ids = []
    for index in range(3):
        config = _build_tiny_graph_training_config(tmp_workspace / f"graph_finish_{index}")
        response = client.train_async(config)
        assert response.status_code == 200
        job_ids.append(response.json()["data"]["job_id"])

    finished = [wait_for_job_status(job_client, job_id, {"succeeded"}) for job_id in job_ids]
    assert all(item.status == "succeeded" for item in finished)
