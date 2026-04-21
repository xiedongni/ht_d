import numpy as np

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
        return np.asarray(relative_state, dtype=np.float64)


def test_thruster_control_consumes_explicit_fuel_budget_dv():
    env = MultiAgentOrbitalSatelliteEnv(
        simulation_backend=IdentitySatelliteBackend(),
        training_agent_key="red_0",
        action_mode="thruster_control",
        initial_state_mode="fixed",
        max_episode_steps=4,
        dt=30.0,
        num_red=1,
        num_blue=1,
        have_sun=False,
        have_fuel_constraint=True,
        fixed_initial_states={
            "red_0": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "blue_0": [5000.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        red_satellite={
            "spacecraft": {"name": "red", "dry_mass": 10.0, "center_of_mass": [0.0, 0.0, 0.0]},
            "fuel_budget_dv": 0.5,
            "main_engines": [
                {
                    "engine_type": "main",
                    "thruster_type": "CHEMICAL",
                    "name": "red-main",
                    "max_thrust": 1.0,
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
                    "max_thrust": 1.0,
                    "isp": 220.0,
                    "current_fuel": 1.0,
                    "max_fuel": 1.0,
                }
            ],
        },
    )

    _, _, _, _, info_step_1 = env.step(
        {
            "red_0": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "blue_0": np.zeros(3, dtype=np.float32),
        }
    )

    np.testing.assert_allclose(env.current_trajectory["red_states"]["red_0"][3:], np.array([0.5, 0.0, 0.0]))
    assert info_step_1["red_0"]["fuel_remaining_dv_map"]["red_0"] == 0.0

    red_velocity_after_first_step = env.current_trajectory["red_states"]["red_0"][3:].copy()
    _, _, _, _, info_step_2 = env.step(
        {
            "red_0": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "blue_0": np.zeros(3, dtype=np.float32),
        }
    )

    np.testing.assert_allclose(
        env.current_trajectory["red_states"]["red_0"][3:],
        red_velocity_after_first_step,
    )
    assert info_step_2["red_0"]["fuel_remaining_dv_map"]["red_0"] == 0.0
    assert info_step_2["red_0"]["thruster_execution_map"]["red_0"]["actual_delta_v_m_s"] == [0.0, 0.0, 0.0]
