from __future__ import annotations

import numpy as np
import pytest

from src.envs.ob_gym_multi_satellite import MultiAgentOrbitalSatelliteEnv, greedy_B_impulse, random_B_impulse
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


class MinimalSatelliteHandle:
    def __init__(self, config):
        self.config = dict(config)
        self.dry_mass_kg = float(self.config.get("dry_mass_kg", self.config.get("spacecraft", {}).get("dry_mass", 10.0)))
        self.actuators = list(self.config.get("actuators", []))

    def get_total_max_thrust_n(self) -> float:
        return 0.1

    def get_max_delta_v_per_step(self, dt_s: float, fallback=None) -> float:
        return 0.1

    def get_total_delta_v_budget_m_s(self, fallback=None) -> float:
        return 1.0

    def can_use_sun_sensor(self) -> bool:
        return False

    def get_drag_config(self, enabled: bool, defaults=None):
        return {"enabled": False, "C_D": 0.0, "A_over_m": 0.0, "rho0": 0.0}

    def get_radiation_config(self, enabled: bool, defaults=None):
        return {"enabled": False, "C_R": 0.0, "A_over_m": 0.0, "Wdivc_s": 0.0, "star_position_function": "sun_position"}


class MinimalSatelliteBackend:
    def build_satellite(self, satellite_config):
        return MinimalSatelliteHandle(satellite_config)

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


def test_satellite_builds_runtime_sensor_and_thruster_models():
    sat = Satellite(
        {
            "spacecraft": {
                "name": "Runtime Satellite",
                "dry_mass": 100.0,
                "center_of_mass": [0.0, 0.0, 0.0],
            },
            "sunlit_area_m2": 1.0,
            "main_engines": [
                {
                    "engine_type": "main",
                    "thruster_type": "CHEMICAL",
                    "name": "main-a",
                    "max_thrust": 2.0,
                    "isp": 200.0,
                    "current_fuel": 5.0,
                    "max_fuel": 5.0,
                    "direction": [1.0, 0.0, 0.0],
                }
            ],
            "attitude_engines": [
                {
                    "engine_type": "attitude",
                    "thruster_type": "MONOPROPELLANT",
                    "name": "att-a",
                    "rated_thrust": 0.2,
                    "ips": 150.0,
                    "current_fuel": 1.0,
                    "max_fuel": 1.0,
                    "direction": [0.0, 1.0, 0.0],
                }
            ],
            "sensors": [
                "sun_sensor",
                {
                    "id": "tracker",
                    "type": "tracking_sensor",
                    "fov_deg": 30.0,
                    "cam_axis_body": [1.0, 0.0, 0.0],
                },
            ],
        }
    )

    assert len(sat.main_thruster_models) == 1
    assert len(sat.attitude_thruster_models) == 1
    assert len(sat.sensor_models) == 2
    assert sat.get_total_max_thrust_n() == pytest.approx(2.0)
    assert sat.get_total_current_mass_kg() == pytest.approx(106.0)


def test_satellite_tracking_sensor_observes_target_in_fov():
    sat = Satellite(
        {
            "spacecraft": {
                "name": "Observer",
                "dry_mass": 10.0,
                "center_of_mass": [0.0, 0.0, 0.0],
            },
            "sunlit_area_m2": 1.0,
            "sensors": [
                {
                    "id": "tracker",
                    "type": "tracking_sensor",
                    "fov_deg": 45.0,
                    "cam_axis_body": [1.0, 0.0, 0.0],
                    "cam_position_body": [0.0, 0.0, 0.0],
                }
            ],
        }
    )

    result = sat.observe_targets(
        "tracker",
        own_position=[0.0, 0.0, 0.0],
        own_quaternion=[1.0, 0.0, 0.0, 0.0],
        target_positions={"blue_0": [100.0, 0.0, 0.0]},
    )

    assert result["targets"]["blue_0"]["in_fov"] is True
    assert result["targets"]["blue_0"]["valid"] is True
    assert result["closest_visible_target"]["target"] == "blue_0"
    assert result["targets"]["blue_0"]["range_m"] == pytest.approx(100.0)


def test_satellite_execute_thruster_commands_updates_fuel_and_returns_force_torque():
    sat = Satellite(
        {
            "spacecraft": {
                "name": "Propulsion Test",
                "dry_mass": 50.0,
                "center_of_mass": [0.0, 0.0, 0.0],
            },
            "main_engines": [
                {
                    "engine_type": "main",
                    "thruster_type": "CHEMICAL",
                    "name": "main-a",
                    "max_thrust": 10.0,
                    "isp": 100.0,
                    "current_fuel": 2.0,
                    "max_fuel": 2.0,
                    "position": [0.0, 0.0, 0.0],
                    "direction": [1.0, 0.0, 0.0],
                }
            ],
            "attitude_engines": [
                {
                    "engine_type": "attitude",
                    "thruster_type": "MONOPROPELLANT",
                    "name": "att-a",
                    "rated_thrust": 2.0,
                    "ips": 100.0,
                    "current_fuel": 1.0,
                    "max_fuel": 1.0,
                    "position": [0.0, 1.0, 0.0],
                    "direction": [1.0, 0.0, 0.0],
                    "min_impulse_bit": 0.0,
                    "min_impulse_duration": 0.01,
                    "max_impulse_duration": 1.0,
                }
            ],
        }
    )

    before_main_fuel = sat.main_thruster_models[0].current_fuel_kg
    before_att_fuel = sat.attitude_thruster_models[0].current_fuel_kg

    result = sat.execute_thruster_commands(
        main_commands=[{"engine_id": 0, "duration": 2.0, "thrust": 5.0}],
        attitude_commands=[{"engine_id": 0, "is_pulse_mode": True, "pulse_width": 0.5}],
    )

    total_force = np.asarray(result["total_force_n"], dtype=np.float64)
    total_torque = np.asarray(result["total_torque_n_m"], dtype=np.float64)

    assert total_force[0] == pytest.approx(7.0)
    assert total_force[1] == pytest.approx(0.0)
    assert total_force[2] == pytest.approx(0.0)
    assert total_torque[2] == pytest.approx(-2.0)
    assert sat.main_thruster_models[0].current_fuel_kg < before_main_fuel
    assert sat.attitude_thruster_models[0].current_fuel_kg < before_att_fuel
    assert sat.main_engines[0]["current_fuel"] == pytest.approx(sat.main_thruster_models[0].current_fuel_kg)


def test_env_thruster_control_action_backend_applies_thruster_delta_v():
    env = MultiAgentOrbitalSatelliteEnv(
        simulation_backend=IdentitySatelliteBackend(),
        training_agent_key="red_0",
        action_mode="thruster_control",
        initial_state_mode="fixed",
        max_episode_steps=2,
        dt=1.0,
        num_red=1,
        num_blue=1,
        have_sun=False,
        have_fuel_constraint=True,
        fixed_initial_states={
            "red_0": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "blue_0": [1000.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        red_satellite={
            "spacecraft": {"name": "red", "dry_mass": 10.0, "center_of_mass": [0.0, 0.0, 0.0]},
            "main_engines": [
                {
                    "engine_type": "main",
                    "thruster_type": "CHEMICAL",
                    "name": "red-main",
                    "max_thrust": 10.0,
                    "isp": 220.0,
                    "current_fuel": 1.0,
                    "max_fuel": 1.0,
                    "direction": [1.0, 0.0, 0.0],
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
                    "max_thrust": 10.0,
                    "isp": 220.0,
                    "current_fuel": 1.0,
                    "max_fuel": 1.0,
                    "direction": [1.0, 0.0, 0.0],
                }
            ],
        },
    )

    _, _, _, _, info = env.step(
        {
            "red_0": np.array([0.5, 0.0, 0.0], dtype=np.float32),
            "blue_0": np.zeros(3, dtype=np.float32),
        }
    )

    assert env.current_trajectory["red_states"]["red_0"][3] == pytest.approx(0.5)
    assert info["red_0"]["action_mode"] == "thruster_control"
    assert "red_0" in info["red_0"]["thruster_execution_map"]
    assert info["red_0"]["thruster_execution_map"]["red_0"]["actual_delta_v_m_s"][0] == pytest.approx(0.5)
    assert env.satellites["red_0"].get_total_current_mass_kg() < 11.0


def test_env_hybrid_observation_appends_tracking_features():
    env = MultiAgentOrbitalSatelliteEnv(
        simulation_backend=IdentitySatelliteBackend(),
        training_agent_key="red_0",
        observation_mode="hybrid",
        initial_state_mode="fixed",
        max_episode_steps=2,
        dt=1.0,
        num_red=1,
        num_blue=1,
        have_sun=False,
        fixed_initial_states={
            "red_0": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "blue_0": [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        red_satellite={
            "spacecraft": {"name": "red", "dry_mass": 10.0, "center_of_mass": [0.0, 0.0, 0.0]},
            "sunlit_area_m2": 1.0,
            "main_engines": [
                {
                    "engine_type": "main",
                    "thruster_type": "CHEMICAL",
                    "name": "red-main",
                    "max_thrust": 0.1,
                    "isp": 220.0,
                    "current_fuel": 1.0,
                    "max_fuel": 1.0,
                }
            ],
            "sensors": [
                {
                    "id": "tracking_sensor",
                    "type": "tracking_sensor",
                    "fov_deg": 45.0,
                    "cam_axis_body": [1.0, 0.0, 0.0],
                    "cam_position_body": [0.0, 0.0, 0.0],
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
                    "max_thrust": 0.1,
                    "isp": 220.0,
                    "current_fuel": 1.0,
                    "max_fuel": 1.0,
                }
            ],
        },
    )

    obs = env.reset()
    red_obs = obs["red_0"]

    assert red_obs.shape == (23,)
    assert red_obs[19] == pytest.approx(1.0)
    assert red_obs[20] == pytest.approx(100.0)
    assert red_obs[21] == pytest.approx(0.0)
    assert red_obs[22] == pytest.approx(0.0)


def test_env_sensor_only_observation_hides_opponent_state_truth():
    env = MultiAgentOrbitalSatelliteEnv(
        simulation_backend=IdentitySatelliteBackend(),
        training_agent_key="red_0",
        observation_mode="sensor_only",
        initial_state_mode="fixed",
        max_episode_steps=2,
        dt=1.0,
        num_red=1,
        num_blue=1,
        have_sun=False,
        fixed_initial_states={
            "red_0": [1.0, 2.0, 3.0, 0.1, 0.2, 0.3],
            "blue_0": [100.0, 0.0, 0.0, 9.0, 8.0, 7.0],
        },
        red_satellite={
            "spacecraft": {"name": "red", "dry_mass": 10.0, "center_of_mass": [0.0, 0.0, 0.0]},
            "sunlit_area_m2": 1.0,
            "main_engines": [
                {
                    "engine_type": "main",
                    "thruster_type": "CHEMICAL",
                    "name": "red-main",
                    "max_thrust": 0.1,
                    "isp": 220.0,
                    "current_fuel": 1.0,
                    "max_fuel": 1.0,
                }
            ],
            "sensors": [
                {
                    "id": "tracking_sensor",
                    "type": "tracking_sensor",
                    "fov_deg": 45.0,
                    "cam_axis_body": [1.0, 0.0, 0.0],
                    "cam_position_body": [0.0, 0.0, 0.0],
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
                    "max_thrust": 0.1,
                    "isp": 220.0,
                    "current_fuel": 1.0,
                    "max_fuel": 1.0,
                }
            ],
        },
    )

    obs = env.reset()
    red_obs = obs["red_0"]
    relative_vector = np.array([100.0, 0.0, 0.0]) - np.array([1.0, 2.0, 3.0])
    expected_range = float(np.linalg.norm(relative_vector))
    expected_azimuth = float(np.arctan2(relative_vector[1], relative_vector[0]))
    expected_elevation = float(
        np.arctan2(relative_vector[2], np.linalg.norm(relative_vector[:2]))
    )

    assert red_obs.shape == (13,)
    np.testing.assert_allclose(red_obs[:6], np.array([1.0, 2.0, 3.0, 0.1, 0.2, 0.3], dtype=np.float32))
    assert red_obs[9] == pytest.approx(1.0)
    assert red_obs[10] == pytest.approx(expected_range)
    assert red_obs[11] == pytest.approx(expected_azimuth)
    assert red_obs[12] == pytest.approx(expected_elevation)
    assert 9.0 not in red_obs
    assert 8.0 not in red_obs
    assert 7.0 not in red_obs


def test_env_legacy_sensor_augmented_alias_maps_to_hybrid():
    env = MultiAgentOrbitalSatelliteEnv(
        simulation_backend=IdentitySatelliteBackend(),
        training_agent_key="red_0",
        observation_mode="sensor_augmented",
        initial_state_mode="fixed",
        max_episode_steps=2,
        dt=1.0,
        num_red=1,
        num_blue=1,
        have_sun=False,
        fixed_initial_states={
            "red_0": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "blue_0": [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        red_satellite={"spacecraft": {"name": "red", "dry_mass": 10.0, "center_of_mass": [0.0, 0.0, 0.0]}},
        blue_satellite={"spacecraft": {"name": "blue", "dry_mass": 10.0, "center_of_mass": [0.0, 0.0, 0.0]}},
    )

    assert env.observation_mode == "hybrid"
    assert env.obs_dim == 23


def test_env_falls_back_to_base_modes_with_minimal_backend_for_lsp():
    env = MultiAgentOrbitalSatelliteEnv(
        simulation_backend=MinimalSatelliteBackend(),
        training_agent_key="red_0",
        action_mode="thruster_control",
        observation_mode="sensor_only",
        initial_state_mode="fixed",
        max_episode_steps=2,
        dt=1.0,
        num_red=1,
        num_blue=1,
        have_sun=False,
        fixed_initial_states={
            "red_0": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "blue_0": [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
    )

    assert env.action_mode == "direct_dv"
    assert env.observation_mode == "state"
    obs = env.reset()
    assert obs["red_0"].shape == (19,)


def test_blue_greedy_policy_supports_sensor_only_observation():
    obs = np.array(
        [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0,
            0.0,
            0.25,
            1.0,
            1000.0,
            0.0,
            0.0,
        ],
        dtype=np.float32,
    )

    action = greedy_B_impulse(obs)
    assert action[0] == pytest.approx(0.25)


def test_blue_random_policy_supports_sensor_only_observation():
    obs = np.array(
        [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0,
            0.0,
            0.4,
            1.0,
            1000.0,
            0.0,
            0.0,
        ],
        dtype=np.float32,
    )

    action = random_B_impulse(obs)
    assert action[0] == pytest.approx(0.4)
