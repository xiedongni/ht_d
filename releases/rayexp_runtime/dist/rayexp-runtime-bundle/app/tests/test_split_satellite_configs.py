from __future__ import annotations

from pathlib import Path

from src.util.yaml_util import load_config_to_dict


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load(relative_path: str) -> dict:
    return load_config_to_dict((PROJECT_ROOT / relative_path).as_posix()) or {}


def test_split_satellite_config_files_exist_and_link_correctly():
    environment = _load("configs/environments/mul_env_satellite.yaml")
    simulation = _load("configs/simulations/mul_env_satellite.yaml")
    task = _load("configs/tasks/mul_env_satellite_chase.yaml")

    assert environment["simulation_ref"] == "mul_env_satellite"
    assert environment["environment"]["module"] == "src.envs.ob_gym_multi_satellite"
    assert environment["environment"]["class"] == "MultiAgentOrbitalSatelliteEnv"

    assert simulation["simulation"]["time"]["dt"] == 120.0
    assert simulation["simulation"]["time"]["max_episode_steps"] == 50
    assert simulation["simulation"]["teams"]["num_red"] == 2
    assert simulation["simulation"]["orbit"]["reference_orbit_radius"] == 6771.0

    assert task["task"]["type"] == "multi_agent_chase"
    assert task["task"]["success"]["capture_distance_m"] == 3000.0


def test_split_satellite_graph_config_preserves_graph_specific_fields():
    environment = _load("configs/environments/mul_env_satellite_graph.yaml")
    simulation = _load("configs/simulations/mul_env_satellite_graph.yaml")

    assert environment["simulation_ref"] == "mul_env_satellite_graph"
    assert environment["environment"]["class"] == "MultiAgentOrbitalSatelliteGraphEnv"
    assert environment["environment"]["use_compute_graph_proxy"] is True

    assert simulation["simulation"]["runtime"]["initial_state_mode"] == "fixed"
    assert simulation["simulation"]["runtime"]["propagation_backend"] == "ray_tasks"
    assert simulation["simulation"]["runtime"]["propagation_workers"] == 4


def test_split_satellite_rho_orbit_config_preserves_density_and_agents():
    environment = _load("configs/environments/mul_env_satellite_rho_orbit.yaml")
    simulation = _load("configs/simulations/mul_env_satellite_rho_orbit.yaml")

    assert environment["simulation_ref"] == "mul_env_satellite_rho_orbit"
    assert sorted(environment["environment"]["agents"].keys()) == ["blue_0", "blue_1", "red_1"]
    assert simulation["simulation"]["orbit"]["orbital_config"]["drag"]["rho0"] == 3.0e-11
