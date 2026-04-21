from __future__ import annotations

import importlib


def test_env_modules_live_under_envs_package():
    module = importlib.import_module("src.envs.ob_gym_multi_satellite")
    assert hasattr(module, "MultiAgentOrbitalSatelliteEnv")
    assert hasattr(module, "MultiAgentOrbitalSatelliteGraphEnv")


def test_legacy_env_module_path_remains_compatible():
    legacy_module = importlib.import_module("src.ob_gym_multi_satellite")
    assert hasattr(legacy_module, "MultiAgentOrbitalSatelliteEnv")
