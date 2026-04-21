import numpy as np

from src.baselines.satellite_mpc_solver import (
    SatelliteMPCSolver,
    SatelliteSolverConfig,
    _extract_step_max_from_observation,
    evaluate_solver,
)
from src.envs.ob_gym_multi_satellite import MultiAgentOrbitalSatelliteEnv
from src.modules.simulator.satellite import Satellite


class IdentitySatelliteBackend:
    def build_satellite(self, satellite_config):
        return Satellite(dict(satellite_config))

    def propagate_relative_state(
        self,
        relative_state,
        satellite,
        dt,
        *,
        orbital_config,
        reference_orbit_radius,
        reference_velocity,
    ):
        state = np.asarray(relative_state, dtype=np.float64).copy()
        state[:3] = state[:3] + state[3:] * float(dt)
        return state


def _build_easy_env():
    return MultiAgentOrbitalSatelliteEnv(
        simulation_backend=IdentitySatelliteBackend(),
        training_agent_key="red_0",
        action_mode="direct_dv",
        observation_mode="state",
        initial_state_mode="fixed",
        max_episode_steps=6,
        dt=10.0,
        R_cap=150.0,
        capture_requires_visibility=False,
        capture_relative_speed_threshold=float("inf"),
        num_red=1,
        num_blue=1,
        have_sun=False,
        have_fuel_constraint=False,
        fixed_initial_states={
            "red_0": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "blue_0": [300.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        agents={
            "blue_0": {
                "policy_module": "src.envs.ob_gym_multi_satellite",
                "policy": "greedy_B_impulse",
            }
        },
        red_satellite={
            "spacecraft": {"name": "red", "dry_mass": 10.0, "center_of_mass": [0.0, 0.0, 0.0]},
            "main_engines": [
                {
                    "engine_type": "main",
                    "thruster_type": "CHEMICAL",
                    "name": "red-main",
                    "max_thrust": 2.0,
                    "isp": 220.0,
                    "current_fuel": 1.0,
                    "max_fuel": 1.0,
                }
            ],
        },
        blue_satellite={
            "spacecraft": {"name": "blue", "dry_mass": 10.0, "center_of_mass": [0.0, 0.0, 0.0]},
            "main_engines": [
                {
                    "engine_type": "main",
                    "thruster_type": "CHEMICAL",
                    "name": "blue-main",
                    "max_thrust": 0.2,
                    "isp": 220.0,
                    "current_fuel": 1.0,
                    "max_fuel": 1.0,
                }
            ],
        },
    )


def test_satellite_mpc_solver_finds_capture_action_in_easy_case():
    env = _build_easy_env()
    env.reset(seed=0)
    solver = SatelliteMPCSolver(
        env,
        config=SatelliteSolverConfig(
            horizon=4,
            population_size=48,
            elite_size=8,
            iterations=3,
            seed=7,
        ),
    )

    obs = env._get_obs()
    action_xyz = solver.solve_action()
    env_action = solver._build_env_action(obs, action_xyz)

    captured = False
    for _ in range(6):
        obs, _, terminated, truncated, info = env.step(env_action if _ == 0 else solver._build_env_action(obs, solver.solve_action()))
        captured = bool(info["red_0"]["captured_blues"].get("blue_0", False))
        if terminated["red_0"] or terminated["blue_0"] or truncated["red_0"] or truncated["blue_0"]:
            break

    assert captured


def test_evaluate_solver_reports_high_win_rate_in_easy_case():
    result = evaluate_solver(
        _build_easy_env,
        episodes=5,
        reset_seed_base=100,
        solver_config=SatelliteSolverConfig(
            horizon=4,
            population_size=48,
            elite_size=8,
            iterations=3,
            seed=11,
        ),
    )

    assert result["win_rate"] >= 0.8


def test_extract_step_max_from_sensor_only_observation():
    sensor_only_obs = np.array(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.75, 1.0, 1000.0, 0.0, 0.0],
        dtype=np.float32,
    )
    assert _extract_step_max_from_observation(sensor_only_obs) == 0.75
