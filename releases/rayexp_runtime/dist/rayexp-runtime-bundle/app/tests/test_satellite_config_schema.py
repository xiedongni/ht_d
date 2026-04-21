from __future__ import annotations

import numpy as np
import pytest

from src.envs.ob_gym_multi_satellite import (
    SIMPLIFIED_SOLAR_ANGULAR_RATE_RAD_S,
    MultiAgentOrbitalSatelliteEnv,
)
from src.envs.satellite_backends import OrbitalMechanicsSimulationBackend
import src.modules.simulator.orbitalMechanics as orbital_mechanics_module
from src.modules.simulator.orbitalMechanics import OrbitalMechanics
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
        return relative_state


class LinearKinematicsBackend:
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
        state[:3] += state[3:] * float(dt)
        return state


def _minimal_orbital_config():
    return {
        "orbit_type": "rv",
        "time": "2026-01-01 12:00:00",
        "r": [7000.0, 0.0, 0.0],
        "v": [0.0, 7.5, 0.0],
        "propagate_type": "one",
        "propagation_time": 1.0,
        "time_unit": "s",
        "J2": {"enabled": False},
        "J3": {"enabled": False},
        "drag": {"enabled": False, "C_D": 2.2, "A_over_m": 0.01, "rho0": 1e-12},
        "radiation": {"enabled": False, "C_R": 1.5, "A_over_m": 0.01, "Wdivc_s": 4.56e-6},
        "thrust": {"enabled": False, "ax": 0.0, "ay": 0.0, "az": 0.0},
        "third_body": [],
    }


def test_satellite_accepts_nested_spacecraft_and_engine_schema():
    sat = Satellite(
        {
            "spacecraft": {
                "name": "测试航天器",
                "dry_mass": 12.5,
                "center_of_mass": [0.1, -0.2, 0.3],
            },
            "A_over_m": 0.02,
            "C_R": 1.3,
            "C_D": 2.2,
            "frontal_area_m2": 0.5,
            "sunlit_area_m2": 0.8,
            "main_engines": [
                {
                    "engine_type": "main",
                    "thruster_type": "CHEMICAL",
                    "name": "主推进器",
                    "max_thrust": 0.12,
                    "isp": 320.0,
                }
            ],
            "attitude_engines": [
                {
                    "engine_type": "attitude",
                    "thruster_type": "MONOPROPELLANT",
                    "name": "姿控推进器",
                    "rated_thrust": 0.02,
                    "ips": 220.0,
                }
            ],
            "actuators": [{"id": "rw1", "type": "reaction_wheel", "max_torque_nm": 0.02}],
            "sensors": ["gyro", "sun_sensor"],
        }
    )

    assert list(sat.com_body) == [0.1, -0.2, 0.3]
    assert sat.dry_mass_kg == pytest.approx(12.5)
    assert sat.can_use_sun_sensor() is True
    assert sat.get_total_max_thrust_n() == pytest.approx(0.12)
    assert sat.get_max_delta_v_per_step(120.0) == pytest.approx((0.12 / 12.5) * 120.0)
    assert any(act["type"] == "chemical_thruster" for act in sat.actuators)
    assert any(act["type"] == "attitude_thruster" for act in sat.actuators)


def test_orbital_mechanics_resolves_fixed_body_position_source_by_default():
    om = OrbitalMechanics(_minimal_orbital_config())

    sun_fn = om._resolve_named_position_function("sun_position")
    moon_fn = om._resolve_named_position_function("moon_position")

    np.testing.assert_allclose(sun_fn(0.0), orbital_mechanics_module.sun_position(0.0))
    np.testing.assert_allclose(moon_fn(0.0), orbital_mechanics_module.moon_position(0.0))


def test_orbital_mechanics_can_switch_to_ephemeris_body_positions(monkeypatch):
    om = OrbitalMechanics({**_minimal_orbital_config(), "body_position_source": "ephemeris"})
    calls = []

    class _FakeXYZ:
        def to_value(self, unit):
            return np.array([1.0, 2.0, 3.0], dtype=np.float64)

    class _FakeCartesian:
        xyz = _FakeXYZ()

    class _FakeBody:
        cartesian = _FakeCartesian()

    def _fake_get_body(name, time):
        calls.append((name, str(time.scale)))
        return _FakeBody()

    monkeypatch.setattr(orbital_mechanics_module, "get_body", _fake_get_body)

    sun_fn = om._resolve_named_position_function("sun_position", source="ephemeris")
    moon_fn = om._resolve_named_position_function("moon_position", source="ephemeris")

    np.testing.assert_allclose(sun_fn(10.0), [1.0, 2.0, 3.0])
    np.testing.assert_allclose(moon_fn(20.0), [1.0, 2.0, 3.0])
    assert [name for name, _ in calls] == ["sun", "moon"]


def test_env_uses_simplified_solar_rate_default_and_supports_sun_vector_source():
    env = MultiAgentOrbitalSatelliteEnv(
        simulation_backend=IdentitySatelliteBackend(),
        training_agent_key="red_0",
        initial_state_mode="fixed",
        fixed_initial_states={"red_0": [0, 0, 0, 0, 0, 0], "blue_0": [10, 0, 0, 0, 0, 0]},
        num_red=1,
        num_blue=1,
        max_episode_steps=1,
        dt=10.0,
    )
    assert env.n == pytest.approx(SIMPLIFIED_SOLAR_ANGULAR_RATE_RAD_S, rel=1e-12)
    assert env.sun_vector_source == "simplified"


def test_env_deep_merges_nested_satellite_overrides():
    env = MultiAgentOrbitalSatelliteEnv(
        simulation_backend=IdentitySatelliteBackend(),
        training_agent_key="red_0",
        initial_state_mode="fixed",
        max_episode_steps=2,
        dt=120.0,
        num_red=2,
        num_blue=1,
        have_sun=False,
        red_satellite={
            "spacecraft": {
                "name": "红方默认航天器",
                "dry_mass": 12.5,
                "center_of_mass": [0.1, -0.2, 0.3],
            },
            "main_engines": [
                {
                    "engine_type": "main",
                    "thruster_type": "CHEMICAL",
                    "name": "红方主推进器",
                    "max_thrust": 0.12,
                    "isp": 320.0,
                }
            ],
        },
        blue_satellite={
            "spacecraft": {
                "name": "蓝方默认航天器",
                "dry_mass": 13.0,
                "center_of_mass": [0.0, 0.0, 0.0],
            },
            "main_engines": [
                {
                    "engine_type": "main",
                    "thruster_type": "CHEMICAL",
                    "name": "蓝方主推进器",
                    "max_thrust": 0.09,
                    "isp": 300.0,
                }
            ],
        },
        satellite_configs={
            "red_0": {
                "spacecraft": {"name": "红方0号航天器"},
                "main_engines": [
                    {
                        "engine_type": "main",
                        "thruster_type": "CHEMICAL",
                        "name": "红方0号增强主推进器",
                        "max_thrust": 0.15,
                        "isp": 450.0,
                    }
                ],
            }
        },
    )

    red_0 = env.satellites["red_0"]
    red_1 = env.satellites["red_1"]

    assert red_0.dry_mass_kg == pytest.approx(12.5)
    assert list(red_0.com_body) == [0.1, -0.2, 0.3]
    assert red_0.get_total_max_thrust_n() == pytest.approx(0.15)
    assert red_1.get_total_max_thrust_n() == pytest.approx(0.12)
    assert env.dv_step_max_map["red_0"] > env.dv_step_max_map["red_1"]


def test_orbital_mechanics_six_elements_uses_km_by_default():
    orbital = OrbitalMechanics(
        {
            "orbit_type": "six_elements",
            "a": 7000.0,
            "ecc": 0.0,
            "inc": 0.0,
            "raan": 0.0,
            "argp": 0.0,
            "nu": 0.0,
            "time": "2026-01-01 12:00:00",
        }
    )

    position_km, velocity_km_s = orbital.state_vectors()

    assert np.linalg.norm(position_km) == pytest.approx(7000.0, rel=1e-6)
    assert np.linalg.norm(velocity_km_s) < 20.0


def test_satellite_env_supports_six_element_orbital_config_without_state_collapse():
    env = MultiAgentOrbitalSatelliteEnv(
        simulation_backend=OrbitalMechanicsSimulationBackend(),
        training_agent_key="red_0",
        initial_state_mode="fixed",
        max_episode_steps=4,
        dt=60.0,
        num_red=1,
        num_blue=1,
        have_sun=False,
        red_satellite={
            "dry_mass_kg": 10.0,
            "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}],
        },
        blue_satellite={
            "dry_mass_kg": 10.0,
            "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}],
        },
        orbital_config={
            "orbit_type": "six_elements",
            "a": 7000.0,
            "a_unit": "km",
            "ecc": 0.0,
            "inc": 28.5,
            "raan": 15.0,
            "argp": 20.0,
            "nu": 30.0,
            "time": "2026-01-01 12:00:00",
            "time_unit": "s",
            "J2": {"enabled": False},
            "J3": {"enabled": False},
            "drag": {"enabled": False, "C_D": 2.2, "A_over_m": 0.01, "rho0": 1e-9},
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
    )

    initial_distance = float(
        np.linalg.norm(
            env.current_trajectory["red_states"]["red_0"][:3] - env.current_trajectory["blue_states"]["blue_0"][:3]
        )
    )
    _, rewards, terminated, truncated, info = env.step(
        {
            "red_0": np.zeros(3, dtype=np.float32),
            "blue_0": np.zeros(3, dtype=np.float32),
        }
    )
    post_distance = float(
        np.linalg.norm(
            env.current_trajectory["red_states"]["red_0"][:3] - env.current_trajectory["blue_states"]["blue_0"][:3]
        )
    )

    assert env.reference_orbit_radius == pytest.approx(7000.0, rel=1e-6)
    assert initial_distance > env.R_cap
    assert post_distance > env.R_cap
    assert terminated["red_0"] is False
    assert terminated["blue_0"] is False
    assert truncated["red_0"] is False
    assert info["red_0"]["captured_blues"] == {"blue_0": False}
    assert rewards["red_0"] != pytest.approx(0.45)


def test_satellite_env_supports_fixed_initial_state_overrides():
    env = MultiAgentOrbitalSatelliteEnv(
        simulation_backend=IdentitySatelliteBackend(),
        training_agent_key="red_0",
        initial_state_mode="fixed",
        max_episode_steps=4,
        dt=30.0,
        num_red=1,
        num_blue=1,
        have_sun=False,
        fixed_initial_states={
            "red_0": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "blue_0": [4500.0, 0.0, 0.0, 0.0, -0.2, 0.0],
        },
        red_satellite={
            "dry_mass_kg": 10.0,
            "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.2}],
        },
        blue_satellite={
            "dry_mass_kg": 10.0,
            "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}],
        },
    )

    np.testing.assert_allclose(env.current_trajectory["red_states"]["red_0"], np.zeros(6))
    np.testing.assert_allclose(
        env.current_trajectory["blue_states"]["blue_0"],
        np.array([4500.0, 0.0, 0.0, 0.0, -0.2, 0.0]),
    )
    assert env.initial_distance == pytest.approx(4500.0)


def test_satellite_env_enforces_fuel_budget_in_current_environment():
    env = MultiAgentOrbitalSatelliteEnv(
        simulation_backend=IdentitySatelliteBackend(),
        training_agent_key="red_0",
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
                }
            ],
            "sensors": ["sun_sensor"],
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
                }
            ],
            "sensors": ["sun_sensor"],
        },
    )

    _, _, _, _, info = env.step(
        {
            "red_0": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "blue_0": np.zeros(3, dtype=np.float32),
        }
    )

    np.testing.assert_allclose(env.current_trajectory["red_states"]["red_0"][3:], np.array([0.5, 0.0, 0.0]))
    assert info["red_0"]["fuel_remaining_dv_map"]["red_0"] == pytest.approx(0.0)


def test_satellite_env_requires_visibility_for_capture_when_enabled():
    env = MultiAgentOrbitalSatelliteEnv(
        simulation_backend=IdentitySatelliteBackend(),
        training_agent_key="red_0",
        initial_state_mode="fixed",
        max_episode_steps=2,
        dt=30.0,
        num_red=1,
        num_blue=1,
        have_sun=True,
        sun_phase=0.0,
        sun_visibility_angle=np.pi / 6.0,
        capture_requires_visibility=True,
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
                    "max_thrust": 0.1,
                    "isp": 220.0,
                }
            ],
            "sunlit_area_m2": 0.3,
            "sensors": ["sun_sensor"],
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
                }
            ],
            "sunlit_area_m2": 0.3,
            "sensors": ["sun_sensor"],
        },
    )

    _, rewards, terminated, truncated, info = env.step(
        {
            "red_0": np.zeros(3, dtype=np.float32),
            "blue_0": np.zeros(3, dtype=np.float32),
        }
    )

    assert info["red_0"]["capture_visibility"]["blue_0"]["red_0"] is False
    assert info["red_0"]["captured_blues"]["blue_0"] is False
    assert terminated["red_0"] is False
    assert truncated["red_0"] is False
    assert rewards["red_0"] == pytest.approx(0.2)


def test_satellite_env_requires_low_relative_speed_for_capture_when_configured():
    env = MultiAgentOrbitalSatelliteEnv(
        simulation_backend=IdentitySatelliteBackend(),
        training_agent_key="red_0",
        initial_state_mode="fixed",
        max_episode_steps=2,
        dt=30.0,
        num_red=1,
        num_blue=1,
        have_sun=False,
        capture_relative_speed_threshold=0.5,
        fixed_initial_states={
            "red_0": [0.0, 0.0, 0.0, 1.2, 0.0, 0.0],
            "blue_0": [1000.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        red_satellite={
            "spacecraft": {"name": "red", "dry_mass": 10.0, "center_of_mass": [0.0, 0.0, 0.0]},
            "main_engines": [
                {
                    "engine_type": "main",
                    "thruster_type": "CHEMICAL",
                    "name": "red-main",
                    "max_thrust": 0.1,
                    "isp": 220.0,
                }
            ],
            "sunlit_area_m2": 0.3,
            "sensors": ["sun_sensor"],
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
                }
            ],
            "sunlit_area_m2": 0.3,
            "sensors": ["sun_sensor"],
        },
    )

    _, _, terminated, truncated, info = env.step(
        {
            "red_0": np.zeros(3, dtype=np.float32),
            "blue_0": np.zeros(3, dtype=np.float32),
        }
    )

    assert info["red_0"]["capture_relative_speed"]["blue_0"]["red_0"] == pytest.approx(1.2)
    assert info["red_0"]["captured_blues"]["blue_0"] is False
    assert terminated["red_0"] is False
    assert truncated["red_0"] is False


def test_satellite_env_adds_capture_bonus_for_red_team():
    env = MultiAgentOrbitalSatelliteEnv(
        simulation_backend=IdentitySatelliteBackend(),
        training_agent_key="red_0",
        initial_state_mode="fixed",
        max_episode_steps=2,
        dt=30.0,
        num_red=1,
        num_blue=1,
        have_sun=False,
        R_cap=1500.0,
        capture_bonus=7.5,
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
                    "max_thrust": 0.1,
                    "isp": 220.0,
                }
            ],
            "sensors": ["sun_sensor"],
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
                }
            ],
            "sensors": ["sun_sensor"],
        },
    )

    _, rewards, terminated, truncated, info = env.step(
        {
            "red_0": np.zeros(3, dtype=np.float32),
            "blue_0": np.zeros(3, dtype=np.float32),
        }
    )

    assert info["red_0"]["captured_blues"]["blue_0"] is True
    assert info["red_0"]["capture_bonus"] == pytest.approx(7.5)
    assert rewards["red_0"] >= 7.5
    assert terminated["red_0"] is True
    assert truncated["red_0"] is False


def test_satellite_env_random_initial_ranges_are_configurable():
    env = MultiAgentOrbitalSatelliteEnv(
        simulation_backend=IdentitySatelliteBackend(),
        training_agent_key="red_0",
        initial_state_mode="random",
        random_seed=123,
        max_episode_steps=2,
        dt=30.0,
        num_red=1,
        num_blue=1,
        have_sun=False,
        random_red_distance_range=[0.0, 100.0],
        random_blue_distance_range=[1600.0, 2200.0],
        random_red_speed_range=[0.0, 0.02],
        random_blue_speed_range=[0.01, 0.03],
        random_pair_distance_range=[1700.0, 2100.0],
        red_satellite={
            "dry_mass_kg": 10.0,
            "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.2}],
        },
        blue_satellite={
            "dry_mass_kg": 10.0,
            "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}],
        },
    )

    red_state = env.current_trajectory["red_states"]["red_0"]
    blue_state = env.current_trajectory["blue_states"]["blue_0"]
    pair_distance = float(np.linalg.norm(red_state[:3] - blue_state[:3]))
    red_radius = float(np.linalg.norm(red_state[:3]))
    blue_radius = float(np.linalg.norm(blue_state[:3]))
    red_speed = float(np.linalg.norm(red_state[3:]))
    blue_speed = float(np.linalg.norm(blue_state[3:]))

    assert 0.0 <= red_radius <= 100.0
    assert 1600.0 <= blue_radius <= 2200.0
    assert 1700.0 <= pair_distance <= 2100.0
    assert 0.0 <= red_speed <= 0.02
    assert 0.01 <= blue_speed <= 0.03


def test_satellite_env_progress_reward_tracks_distance_improvement():
    env = MultiAgentOrbitalSatelliteEnv(
        simulation_backend=LinearKinematicsBackend(),
        training_agent_key="red_0",
        initial_state_mode="fixed",
        max_episode_steps=4,
        dt=1.0,
        num_red=1,
        num_blue=1,
        have_sun=False,
        red_reward_mode="progress",
        reward_scale=1.0,
        red_team_weight=1.0,
        red_personal_weight=0.0,
        step_penalty=0.0,
        R_cap=100.0,
        fixed_initial_states={
            "red_0": [0.0, 0.0, 0.0, 10.0, 0.0, 0.0],
            "blue_0": [1000.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        red_satellite={
            "dry_mass_kg": 10.0,
            "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.2}],
        },
        blue_satellite={
            "dry_mass_kg": 10.0,
            "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}],
        },
    )

    _, rewards, terminated, truncated, info = env.step(
        {
            "red_0": np.zeros(3, dtype=np.float32),
            "blue_0": np.zeros(3, dtype=np.float32),
        }
    )

    assert terminated["red_0"] is False
    assert truncated["red_0"] is False
    assert info["red_0"]["red_reward_mode"] == "progress"
    assert info["red_0"]["progress_red_team_score"] == pytest.approx(10.0)
    assert rewards["red_0"] == pytest.approx(10.0)


def test_satellite_env_applies_timeout_penalty_on_terminal_failure():
    env = MultiAgentOrbitalSatelliteEnv(
        simulation_backend=IdentitySatelliteBackend(),
        training_agent_key="red_0",
        initial_state_mode="fixed",
        max_episode_steps=1,
        dt=1.0,
        num_red=1,
        num_blue=1,
        have_sun=False,
        reward_scale=0.0,
        timeout_penalty=3.5,
        R_cap=100.0,
        fixed_initial_states={
            "red_0": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "blue_0": [1000.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        red_satellite={
            "dry_mass_kg": 10.0,
            "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.2}],
        },
        blue_satellite={
            "dry_mass_kg": 10.0,
            "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}],
        },
    )

    _, rewards, terminated, truncated, info = env.step(
        {
            "red_0": np.zeros(3, dtype=np.float32),
            "blue_0": np.zeros(3, dtype=np.float32),
        }
    )

    assert terminated["red_0"] is True
    assert truncated["red_0"] is False
    assert info["red_0"]["captured_blues"]["blue_0"] is False
    assert info["red_0"]["timeout_penalty"] == pytest.approx(3.5)
    assert rewards["red_0"] == pytest.approx(-3.5)


def test_satellite_env_guidance_reward_encourages_pursuit_direction():
    env = MultiAgentOrbitalSatelliteEnv(
        simulation_backend=IdentitySatelliteBackend(),
        training_agent_key="red_0",
        initial_state_mode="fixed",
        max_episode_steps=2,
        dt=1.0,
        num_red=1,
        num_blue=1,
        have_sun=False,
        reward_scale=0.0,
        red_guidance_reward_weight=2.0,
        fixed_initial_states={
            "red_0": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "blue_0": [1000.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        red_satellite={
            "dry_mass_kg": 10.0,
            "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 10.0}],
        },
        blue_satellite={
            "dry_mass_kg": 10.0,
            "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}],
        },
    )

    _, rewards, _, _, info = env.step(
        {
            "red_0": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "blue_0": np.zeros(3, dtype=np.float32),
        }
    )

    assert info["red_0"]["guidance_rewards"]["red_0"] > 0.0
    assert rewards["red_0"] > 0.0


def test_satellite_env_applies_timeout_distance_penalty_on_terminal_failure():
    env = MultiAgentOrbitalSatelliteEnv(
        simulation_backend=IdentitySatelliteBackend(),
        training_agent_key="red_0",
        initial_state_mode="fixed",
        max_episode_steps=1,
        dt=1.0,
        num_red=1,
        num_blue=1,
        have_sun=False,
        reward_scale=0.0,
        timeout_distance_penalty_weight=4.0,
        timeout_distance_penalty_normalizer=100.0,
        R_cap=100.0,
        fixed_initial_states={
            "red_0": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "blue_0": [350.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        red_satellite={
            "dry_mass_kg": 10.0,
            "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.2}],
        },
        blue_satellite={
            "dry_mass_kg": 10.0,
            "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}],
        },
    )

    _, rewards, terminated, truncated, info = env.step(
        {
            "red_0": np.zeros(3, dtype=np.float32),
            "blue_0": np.zeros(3, dtype=np.float32),
        }
    )

    assert terminated["red_0"] is True
    assert truncated["red_0"] is False
    assert info["red_0"]["timeout_distance_penalties"]["red_0"] == pytest.approx(4.0 * 2.5)
    assert rewards["red_0"] == pytest.approx(-(4.0 * 2.5))


def test_satellite_env_applies_timeout_speed_penalty_on_terminal_failure():
    env = MultiAgentOrbitalSatelliteEnv(
        simulation_backend=IdentitySatelliteBackend(),
        training_agent_key="red_0",
        initial_state_mode="fixed",
        max_episode_steps=1,
        dt=1.0,
        num_red=1,
        num_blue=1,
        have_sun=False,
        reward_scale=0.0,
        capture_relative_speed_threshold=1.0,
        timeout_speed_penalty_weight=3.0,
        timeout_speed_penalty_normalizer=1.0,
        R_cap=100.0,
        fixed_initial_states={
            "red_0": [0.0, 0.0, 0.0, 4.0, 0.0, 0.0],
            "blue_0": [250.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        red_satellite={
            "dry_mass_kg": 10.0,
            "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.2}],
        },
        blue_satellite={
            "dry_mass_kg": 10.0,
            "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}],
        },
    )

    _, rewards, terminated, truncated, info = env.step(
        {
            "red_0": np.zeros(3, dtype=np.float32),
            "blue_0": np.zeros(3, dtype=np.float32),
        }
    )

    assert terminated["red_0"] is True
    assert truncated["red_0"] is False
    assert info["red_0"]["timeout_speed_penalties"]["red_0"] == pytest.approx(3.0 * 3.0)
    assert rewards["red_0"] == pytest.approx(-(3.0 * 3.0))


def test_satellite_env_capture_aligned_reward_prefers_close_slow_capture_state():
    env = MultiAgentOrbitalSatelliteEnv(
        simulation_backend=IdentitySatelliteBackend(),
        training_agent_key="red_0",
        initial_state_mode="fixed",
        max_episode_steps=2,
        dt=1.0,
        num_red=1,
        num_blue=1,
        have_sun=False,
        reward_scale=1.0,
        red_team_weight=1.0,
        red_personal_weight=0.0,
        red_reward_mode="capture_aligned",
        capture_relative_speed_threshold=2.0,
        capture_aligned_progress_weight=0.0,
        capture_aligned_proximity_weight=0.0,
        capture_aligned_ready_weight=2.0,
        capture_aligned_overspeed_penalty_weight=3.0,
        capture_aligned_shaping_radius=1500.0,
        fixed_initial_states={
            "red_0": [0.0, 0.0, 0.0, 0.1, 0.0, 0.0],
            "blue_0": [1200.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        red_satellite={
            "dry_mass_kg": 10.0,
            "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.2}],
        },
        blue_satellite={
            "dry_mass_kg": 10.0,
            "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}],
        },
    )

    _, rewards, _, _, info = env.step(
        {
            "red_0": np.zeros(3, dtype=np.float32),
            "blue_0": np.zeros(3, dtype=np.float32),
        }
    )

    alignment = info["red_0"]["red_capture_alignment"]["red_0"]
    assert info["red_0"]["red_reward_mode"] == "capture_aligned"
    assert alignment["ready"] > 0.0
    assert alignment["overspeed"] == pytest.approx(0.0)
    assert rewards["red_0"] > 0.0


def test_satellite_env_capture_aligned_reward_penalizes_close_overspeed_state():
    env = MultiAgentOrbitalSatelliteEnv(
        simulation_backend=IdentitySatelliteBackend(),
        training_agent_key="red_0",
        initial_state_mode="fixed",
        max_episode_steps=2,
        dt=1.0,
        num_red=1,
        num_blue=1,
        have_sun=False,
        reward_scale=1.0,
        red_team_weight=1.0,
        red_personal_weight=0.0,
        red_reward_mode="capture_aligned",
        capture_relative_speed_threshold=0.5,
        capture_aligned_progress_weight=0.0,
        capture_aligned_proximity_weight=0.0,
        capture_aligned_ready_weight=2.0,
        capture_aligned_overspeed_penalty_weight=3.0,
        capture_aligned_shaping_radius=1500.0,
        fixed_initial_states={
            "red_0": [0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
            "blue_0": [1200.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        red_satellite={
            "dry_mass_kg": 10.0,
            "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.2}],
        },
        blue_satellite={
            "dry_mass_kg": 10.0,
            "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}],
        },
    )

    _, rewards, _, _, info = env.step(
        {
            "red_0": np.zeros(3, dtype=np.float32),
            "blue_0": np.zeros(3, dtype=np.float32),
        }
    )

    alignment = info["red_0"]["red_capture_alignment"]["red_0"]
    assert alignment["ready"] == pytest.approx(0.0)
    assert alignment["overspeed"] > 0.0
    assert rewards["red_0"] < 0.0
