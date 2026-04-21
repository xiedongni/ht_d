from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np

from src.application.services.config_service import ConfigService
from src.application.services.runtime_service import RuntimeService


PROJECT_DIR = Path(__file__).resolve().parents[2] / "examples" / "stable_v2_demo"


def _clear_demo_ext_modules() -> None:
    for module_name in list(sys.modules):
        if module_name == "demo_ext" or module_name.startswith("demo_ext."):
            sys.modules.pop(module_name, None)


def _load_blue_policies_module():
    _clear_demo_ext_modules()
    RuntimeService().activate_project_sources(PROJECT_DIR)
    return importlib.import_module("demo_ext.blue_policies")


def _hybrid_observation(
    *,
    relative_position=(600.0, 800.0, 0.0),
    relative_velocity=(0.2, -0.1, 0.05),
    step_max=0.6,
    visible=True,
) -> np.ndarray:
    obs = np.zeros(18, dtype=np.float32)
    obs[6:9] = np.asarray(relative_position, dtype=np.float32)
    obs[9:12] = np.asarray(relative_velocity, dtype=np.float32)
    obs[16] = 1.0 if visible else 0.0
    obs[17] = float(step_max)
    return obs


def _sensor_observation(
    *,
    self_state=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    time_norm=0.0,
    range_m=2500.0,
    azimuth=0.2,
    elevation=-0.1,
    step_max=0.6,
    valid=True,
) -> np.ndarray:
    obs = np.zeros(13, dtype=np.float32)
    obs[:6] = np.asarray(self_state, dtype=np.float32)
    obs[6] = float(time_norm)
    obs[8] = float(step_max)
    obs[9] = 1.0 if valid else 0.0
    obs[10] = float(range_m)
    obs[11] = float(azimuth)
    obs[12] = float(elevation)
    return obs


def _spherical_to_cartesian(action: np.ndarray) -> np.ndarray:
    magnitude = float(action[0])
    theta = float(action[1])
    phi = float(action[2])
    return np.array(
        [
            magnitude * np.cos(theta) * np.cos(phi),
            magnitude * np.cos(theta) * np.sin(phi),
            magnitude * np.sin(theta),
        ],
        dtype=np.float64,
    )


def test_hold_policy_returns_zero_action():
    blue_policies = _load_blue_policies_module()
    policy = blue_policies.SatelliteHoldImpulsePolicy()

    action = policy(_hybrid_observation())

    np.testing.assert_allclose(action, np.zeros(3, dtype=np.float32))


def test_tangential_policy_moves_laterally_when_radial_mix_is_zero():
    blue_policies = _load_blue_policies_module()
    policy = blue_policies.SatelliteTangentialEscapePolicy(
        action_gain=1.0,
        reference_axis="z",
        radial_mix=0.0,
        direction="positive",
    )
    observation = _hybrid_observation(relative_position=(500.0, 0.0, 0.0), step_max=0.4)

    action = policy(observation)
    action_xyz = _spherical_to_cartesian(action)
    rel = np.array([500.0, 0.0, 0.0], dtype=np.float64)

    assert np.isclose(float(action[0]), 0.4)
    assert abs(float(np.dot(action_xyz, rel))) <= 1e-5


def test_zigzag_policy_alternates_direction_between_calls():
    blue_policies = _load_blue_policies_module()
    policy = blue_policies.SatelliteZigZagEscapePolicy(action_gain=1.0, reference_axis="z", radial_mix=0.0)
    observation = _hybrid_observation(relative_position=(500.0, 0.0, 0.0), step_max=0.4)

    first = _spherical_to_cartesian(policy(observation))
    second = _spherical_to_cartesian(policy(observation))

    assert np.linalg.norm(first) > 0.0
    assert np.linalg.norm(second) > 0.0
    assert float(np.dot(first, second)) < 0.0


def test_distance_switch_policy_changes_behavior_with_distance():
    blue_policies = _load_blue_policies_module()
    policy = blue_policies.SatelliteDistanceSwitchPolicy(
        action_gain=1.0,
        distance_threshold=1000.0,
        near_policy="hold",
        far_policy="greedy",
    )

    near_action = policy(_sensor_observation(range_m=600.0, step_max=0.5))
    far_action = policy(_sensor_observation(range_m=2600.0, step_max=0.5))

    np.testing.assert_allclose(near_action, np.zeros(3, dtype=np.float32))
    assert float(far_action[0]) > 0.0


def test_weighted_mixture_policy_returns_bounded_action():
    blue_policies = _load_blue_policies_module()
    policy = blue_policies.SatelliteWeightedMixturePolicy(
        action_gain=1.0,
        components=[
            {"policy": "greedy", "weight": 0.6},
            {"policy": "tangential", "weight": 0.4, "reference_axis": "z", "radial_mix": 0.0},
        ],
    )

    action = policy(_hybrid_observation(relative_position=(400.0, 300.0, 0.0), step_max=0.5))

    assert action.shape == (3,)
    assert 0.0 <= float(action[0]) <= 1.0


def test_velocity_aware_policy_prefers_nonzero_action_and_render_materializes_new_config():
    blue_policies = _load_blue_policies_module()
    policy = blue_policies.SatelliteVelocityAwareEscapePolicy(
        action_gain=1.0,
        position_weight=0.7,
        velocity_weight=0.3,
    )

    action = policy(_hybrid_observation(relative_velocity=(0.3, 0.0, 0.0), step_max=0.5))
    assert float(action[0]) > 0.0

    rendered = ConfigService().render_experiment(
        PROJECT_DIR,
        PROJECT_DIR / "experiments" / "eval_sensor_only_sparse_lstm_velocity_aware_blue.yaml",
    )
    agent = rendered["submitted_config"]["environment"]["agents"]["blue_0"]

    assert agent["policy_module"] == "demo_ext.blue_policies"
    assert agent["policy_class"] == "SatelliteVelocityAwareEscapePolicy"


def test_sensor_only_policies_produce_distinct_nonzero_fallback_actions_without_target_lock():
    blue_policies = _load_blue_policies_module()
    observation = _sensor_observation(
        self_state=(7000.0, 200.0, -50.0, 0.2, 7.4, 0.1),
        time_norm=0.1,
        step_max=0.4,
        valid=False,
    )

    greedy = blue_policies.SatelliteGreedyImpulsePolicy(action_gain=1.0)(observation)
    tangential = blue_policies.SatelliteTangentialEscapePolicy(
        action_gain=1.0,
        reference_axis="z",
        radial_mix=0.0,
        direction="positive",
    )(observation)
    velocity_aware = blue_policies.SatelliteVelocityAwareEscapePolicy(
        action_gain=1.0,
        position_weight=0.7,
        velocity_weight=0.3,
    )(observation)

    assert float(greedy[0]) > 0.0
    assert float(tangential[0]) > 0.0
    assert float(velocity_aware[0]) > 0.0
    assert not np.allclose(greedy, tangential)
    assert not np.allclose(greedy, velocity_aware)


def test_greedy_sensor_only_policy_reuses_recent_track_after_visibility_loss():
    blue_policies = _load_blue_policies_module()
    policy = blue_policies.SatelliteGreedyImpulsePolicy(action_gain=1.0)
    self_state = (7000.0, 0.0, 0.0, 0.0, 7.5, 0.0)

    visible = _sensor_observation(
        self_state=self_state,
        time_norm=0.0,
        range_m=1200.0,
        azimuth=0.0,
        elevation=0.0,
        step_max=0.5,
        valid=True,
    )
    lost_lock = _sensor_observation(
        self_state=self_state,
        time_norm=0.05,
        step_max=0.5,
        valid=False,
    )

    visible_action = _spherical_to_cartesian(policy(visible))
    cached_action = _spherical_to_cartesian(policy(lost_lock))
    fresh_policy_action = _spherical_to_cartesian(
        blue_policies.SatelliteGreedyImpulsePolicy(action_gain=1.0)(lost_lock)
    )

    assert visible_action[0] < -0.45
    assert cached_action[0] < -0.45
    assert fresh_policy_action[1] < -0.45


def test_eval_default_blue_policy_sweep_renders_all_variants():
    rendered = ConfigService().render_experiment(
        PROJECT_DIR,
        PROJECT_DIR / "experiments" / "eval_default_blue_policy_sweep.yaml",
    )

    variants = rendered["variants"]
    refs = [variant["effective_config"]["blue_policy_ref"] for variant in variants]

    assert len(variants) == 6
    assert refs == [
        "satellite_greedy_impulse_v1",
        "satellite_distance_switch_v1",
        "satellite_greedy_tangential_mixture_v1",
        "satellite_random_impulse_v1",
        "satellite_tangential_escape_v1",
        "satellite_velocity_aware_escape_v1",
    ]
