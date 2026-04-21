from __future__ import annotations

import importlib
from pathlib import Path

import pytest
import ray

import src.ray_manager as rm
from src.entry_service import run_config
from tests.resource_helpers import require_min_resources


def _require_local_satellite_resources() -> None:
    require_min_resources(
        min_memory_gib=2.5,
        min_cpus=2,
        reason="satellite local smoke test needs enough local resources to start RLlib workers reliably",
    )


def _require_remote_satellite_cluster(config: dict) -> None:
    address = str(config.get("ray", {}).get("address") or "")
    try:
        ray.init(address=address, ignore_reinit_error=True, log_to_driver=True)
    except Exception as exc:
        pytest.skip(f"remote Ray cluster unavailable at {address}: {exc}")

    probe_runtime_env = rm.build_task_runtime_env(config)

    @ray.remote(runtime_env=probe_runtime_env)
    def probe_remote_modules():
        required_modules = [
            "ray.tune",
            "ray.rllib",
            "gymnasium",
            "torch",
            "astropy",
            "poliastro",
            "numba",
            "sgp4",
        ]
        missing = []
        for module_name in required_modules:
            try:
                importlib.import_module(module_name)
            except Exception as exc:  # pragma: no cover - depends on external cluster state
                missing.append(f"{module_name}: {exc}")
        return missing

    try:
        missing = ray.get(probe_remote_modules.remote())
    except Exception as exc:
        pytest.skip(f"remote Ray cluster probe failed at {address}: {exc}")
    finally:
        ray.shutdown()

    if missing:
        details = "; ".join(missing[:3])
        if len(missing) > 3:
            details += f"; ... ({len(missing)} missing imports total)"
        pytest.skip(f"remote Ray cluster at {address} is missing required packages: {details}")


@pytest.mark.integration
@pytest.mark.smoke
def test_satellite_graph_env_minimal_ppo_smoke(tmp_path: Path):
    _require_local_satellite_resources()
    checkpoint_dir = tmp_path / "satellite_smoke"
    config = {
        "task": "train",
        "ray": {"address": None},
        "environment": {
            "module": "src.envs.ob_gym_multi_satellite",
            "class": "MultiAgentOrbitalSatelliteGraphEnv",
            "training_agent_key": "red_0",
            "multi_agent_env": True,
            "agents": {},
            "initial_state_mode": "fixed",
            "max_episode_steps": 4,
            "dt": 120.0,
            "num_red": 2,
            "num_blue": 2,
            "have_sun": False,
            "red_satellite": {
                "dry_mass_kg": 10.0,
                "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}],
            },
            "blue_satellite": {
                "dry_mass_kg": 10.0,
                "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}],
            },
            "orbital_config": {
                "orbit_type": "rv",
                "time": "2026-01-01 12:00:00",
                "time_unit": "s",
                "J2": {"enabled": False},
                "J3": {"enabled": False},
                "drag": {"enabled": False, "C_D": 2.2, "A_over_m": 0.01, "rho0": 1.225},
                "radiation": {
                    "enabled": False,
                    "C_R": 1.5,
                    "A_over_m": 0.01,
                    "Wdivc_s": 4.56e-6,
                    "star_position_function": "sun_position",
                },
                "thrust": {"enabled": False, "ax": 0.0, "ay": 0.0, "az": 0.0},
                "third_body": [],
            },
            "simulation_backend": {
                "module": "src.envs.satellite_backends",
                "class": "OrbitalMechanicsSimulationBackend",
            },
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
                "multi_agent": {
                    "enabled": True,
                    "shared_policy": True,
                    "count_steps_by": "env_steps",
                },
            },
        },
        "evaluate_after_training": False,
        "service": {"disable_train_runtime_env": True},
    }

    result = run_config(config)
    assert result["result"]["train_success"] is True
    assert (checkpoint_dir / "model.zip").exists()

@pytest.mark.integration
@pytest.mark.smoke
@pytest.mark.remote_cluster
def test_satellite_graph_env_minimal_ppo_smoke_remote(tmp_path: Path, remote_ray_address: str):
    remote_address = remote_ray_address
    checkpoint_dir = tmp_path / "satellite_smoke"
    config = {
        "task": "train",
        "ray": {
            "address": remote_address,
        },
        "environment": {
            "module": "src.envs.ob_gym_multi_satellite",
            "class": "MultiAgentOrbitalSatelliteGraphEnv",
            "training_agent_key": "red_0",
            "multi_agent_env": True,
            "agents": {},
            "initial_state_mode": "fixed",
            "max_episode_steps": 4,
            "dt": 120.0,
            "num_red": 2,
            "num_blue": 2,
            "have_sun": False,
            "red_satellite": {
                "dry_mass_kg": 10.0,
                "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}],
            },
            "blue_satellite": {
                "dry_mass_kg": 10.0,
                "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}],
            },
            "orbital_config": {
                "orbit_type": "rv",
                "time": "2026-01-01 12:00:00",
                "time_unit": "s",
                "J2": {"enabled": False},
                "J3": {"enabled": False},
                "drag": {"enabled": False, "C_D": 2.2, "A_over_m": 0.01, "rho0": 1.225},
                "radiation": {
                    "enabled": False,
                    "C_R": 1.5,
                    "A_over_m": 0.01,
                    "Wdivc_s": 4.56e-6,
                    "star_position_function": "sun_position",
                },
                "thrust": {"enabled": False, "ax": 0.0, "ay": 0.0, "az": 0.0},
                "third_body": [],
            },
            "simulation_backend": {
                "module": "src.envs.satellite_backends",
                "class": "OrbitalMechanicsSimulationBackend",
            },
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
                "multi_agent": {
                    "enabled": True,
                    "shared_policy": True,
                    "count_steps_by": "env_steps",
                },
            },
        },
        "evaluate_after_training": False,
        "service": {"disable_train_runtime_env": True},
    }

    _require_remote_satellite_cluster(config)
    result = run_config(config)
    assert result["result"]["train_success"] is True
    checkpoint_path = result["result"].get("checkpoint_path")
    assert isinstance(checkpoint_path, str)
    assert checkpoint_path.endswith("/model.zip")
