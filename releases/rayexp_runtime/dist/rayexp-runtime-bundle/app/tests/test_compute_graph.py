from __future__ import annotations

import copy
from typing import Any, Dict

import numpy as np
import pytest

from tests.resource_helpers import require_min_resources
from src.compute_graph import ComputeGraph, ProxyEnv, compute_node, input_node, map_node, output_node
from src.engine.rllib_env import SingleAgentRLlibAdapter
from src.envs.ob_gym_multi_satellite import (
    MultiAgentOrbitalSatelliteEnv,
    MultiAgentOrbitalSatelliteGraphEnv,
)


def _require_local_ray_resources() -> None:
    require_min_resources(
        min_memory_gib=2.5,
        min_cpus=2,
        reason="compute graph Ray integration tests need enough local resources to start isolated Ray runtimes reliably",
    )


class ToyGraphEnv:
    @input_node(outputs=["items"])
    def _start(self, action):
        return {"items": list(action)}

    @map_node(collection="items", outputs=["squares"], parallel_degree=4)
    def _square(self, items):
        return {"squares": items * items}

    @output_node(inputs=["squares"], outputs=["total"])
    def _finish(self, squares):
        return {"total": sum(squares)}


class DictMapEnv:
    @input_node(outputs=["agent_values"])
    def _start(self, action):
        return {"agent_values": dict(action)}

    @map_node(collection="agent_values", outputs=["doubled"], parallel_degree=3, merge_mode="dict")
    def _double(self, agent_values, agent_values_key):
        return {"doubled": agent_values * 2 + len(agent_values_key)}

    @output_node(inputs=["doubled"], outputs=["done"])
    def _finish(self, doubled):
        return {"done": doubled}


class RayMapEnv:
    def __init__(self):
        self.remote_options = {"num_cpus": 0}

    @input_node(outputs=["items"])
    def _start(self, action):
        return {"items": list(action)}

    @map_node(
        collection="items",
        outputs=["tripled"],
        parallel_degree=4,
        merge_mode="list",
        ray_remote_args_attr="remote_options",
    )
    def _triple(self, items):
        return {"tripled": items * 3}

    @output_node(inputs=["tripled"], outputs=["total"])
    def _finish(self, tripled):
        return {"total": sum(tripled)}


class RayActorMapEnv:
    def __init__(self):
        self.remote_options = {"num_cpus": 0, "_mode": "actors"}

    @input_node(outputs=["items"])
    def _start(self, action):
        return {"items": list(action)}

    @map_node(
        collection="items",
        outputs=["tripled"],
        parallel_degree=2,
        merge_mode="list",
        ray_remote_args_attr="remote_options",
    )
    def _triple(self, items):
        return {"tripled": items * 3}

    @output_node(inputs=["tripled"], outputs=["total"])
    def _finish(self, tripled):
        return {"total": sum(tripled)}


def test_compute_graph_executes_parallel_map_node():
    graph = ComputeGraph()
    env = ToyGraphEnv()
    graph.build_from_env(env)

    result = graph.execute({"action": [1, 2, 3, 4]})

    assert result["squares"] == [1, 4, 9, 16]
    assert result["total"] == 30


def test_compute_graph_map_node_supports_dynamic_dict_collections():
    graph = ComputeGraph()
    env = DictMapEnv()
    graph.build_from_env(env)

    result = graph.execute({"action": {"red_0": 1, "red_10": 2, "blue_3": 5}})

    assert result["doubled"]["red_0"] == 7
    assert result["doubled"]["red_10"] == 10
    assert result["doubled"]["blue_3"] == 16


def test_compute_graph_chunks_remote_map_items_by_parallel_degree():
    graph = ComputeGraph()

    indexed_items = [(i, i * 10) for i in range(7)]
    chunks = graph._chunk_indexed_items(indexed_items, 3)

    assert len(chunks) == 3
    assert [item for chunk in chunks for item in chunk] == indexed_items
    assert [len(chunk) for chunk in chunks] == [3, 2, 2]


def test_compute_graph_map_node_supports_ray_remote_execution():
    ray = pytest.importorskip("ray")
    _require_local_ray_resources()

    graph = ComputeGraph()
    env = RayMapEnv()
    graph.build_from_env(env)

    if ray.is_initialized():
        ray.shutdown()

    ray.init(address="local", num_cpus=2, include_dashboard=False, ignore_reinit_error=True)
    try:
        result = graph.execute({"action": [1, 2, 3, 4]})
    finally:
        ray.shutdown()

    assert graph.nodes["_triple"].ray_remote_args == {"num_cpus": 0}
    assert result["tripled"] == [3, 6, 9, 12]
    assert result["total"] == 30


def test_compute_graph_map_node_supports_persistent_ray_actors():
    ray = pytest.importorskip("ray")
    _require_local_ray_resources()

    graph = ComputeGraph()
    env = RayActorMapEnv()
    graph.build_from_env(env)

    if ray.is_initialized():
        ray.shutdown()

    ray.init(address="local", num_cpus=2, include_dashboard=False, ignore_reinit_error=True)
    try:
        first = graph.execute({"action": [1, 2, 3, 4]})
        actor_handles_before = list(graph._ray_actor_cache["_triple"])
        second = graph.execute({"action": [5, 6, 7, 8]})
        actor_handles_after = list(graph._ray_actor_cache["_triple"])
    finally:
        graph.close()
        ray.shutdown()

    assert graph.nodes["_triple"].ray_remote_args == {"num_cpus": 0, "_mode": "actors"}
    assert len(actor_handles_before) == 2
    assert actor_handles_before == actor_handles_after
    assert first["tripled"] == [3, 6, 9, 12]
    assert first["total"] == 30
    assert second["tripled"] == [15, 18, 21, 24]
    assert second["total"] == 78


def test_satellite_graph_env_defaults_to_ray_tasks_backend():
    graph_env = MultiAgentOrbitalSatelliteGraphEnv(
        initial_state_mode="fixed",
        num_red=1,
        num_blue=1,
        have_sun=False,
        red_satellite={"dry_mass_kg": 10.0, "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}]},
        blue_satellite={"dry_mass_kg": 10.0, "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}]},
    )

    assert graph_env.propagation_backend == "ray_tasks"
    assert graph_env.propagation_ray_remote_args == {"_enabled": True}


def test_satellite_graph_env_supports_actor_backend_alias():
    graph_env = MultiAgentOrbitalSatelliteGraphEnv(
        initial_state_mode="fixed",
        num_red=1,
        num_blue=1,
        have_sun=False,
        propagation_backend="ray_actors",
        propagation_ray_remote_args={"num_cpus": 1},
        red_satellite={"dry_mass_kg": 10.0, "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}]},
        blue_satellite={"dry_mass_kg": 10.0, "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}]},
    )

    assert graph_env.propagation_ray_remote_args == {
        "_enabled": True,
        "_mode": "actors",
        "num_cpus": 1,
    }


def test_satellite_graph_env_matches_sequential_step():
    config = {
        "max_episode_steps": 4,
        "initial_state_mode": "fixed",
        "num_red": 2,
        "num_blue": 2,
        "dt": 120.0,
        "have_sun": False,
        "red_satellite": {"dry_mass_kg": 10.0, "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}]},
        "blue_satellite": {"dry_mass_kg": 10.0, "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}]},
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
    }
    env_seq = MultiAgentOrbitalSatelliteEnv(**copy.deepcopy(config))
    proxy_config = copy.deepcopy(config)
    proxy_config.update(
        {
            "module": "src.envs.ob_gym_multi_satellite",
            "class": "MultiAgentOrbitalSatelliteGraphEnv",
            "propagation_backend": "thread",
        }
    )
    env_graph = ProxyEnv(**proxy_config)
    env_seq._propagate_with_orbital_mechanics = lambda state, sat, dt: state
    env_graph.base_env._propagate_with_orbital_mechanics = lambda state, sat, dt: state

    obs_seq = env_seq.reset(seed=7)
    obs_graph, _ = env_graph.reset(seed=7)
    assert obs_seq.keys() == obs_graph.keys()

    action = {
        "red_0": np.zeros(3, dtype=np.float32),
        "red_1": np.zeros(3, dtype=np.float32),
        "blue_0": np.zeros(3, dtype=np.float32),
        "blue_1": np.zeros(3, dtype=np.float32),
    }

    seq_result = env_seq.step(action)
    graph_result = env_graph.step(action)

    seq_obs, seq_reward, seq_terminated, seq_truncated, _ = seq_result
    graph_obs, graph_reward, graph_terminated, graph_truncated, _ = graph_result

    assert seq_reward == graph_reward
    assert seq_terminated == graph_terminated
    assert seq_truncated == graph_truncated
    for agent_name in seq_obs:
        np.testing.assert_allclose(seq_obs[agent_name], graph_obs[agent_name], rtol=1e-6, atol=1e-6)


def test_rllib_adapter_auto_wraps_annotated_env():
    adapter = SingleAgentRLlibAdapter(
        {
            "module": "src.envs.ob_gym_multi_satellite",
            "class": "MultiAgentOrbitalSatelliteGraphEnv",
            "training_agent_key": "red_0",
            "multi_agent_env": True,
            "agents": {},
            "propagation_backend": "thread",
            "initial_state_mode": "fixed",
            "num_red": 1,
            "num_blue": 1,
            "have_sun": False,
            "red_satellite": {
                "dry_mass_kg": 10.0,
                "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}],
            },
            "blue_satellite": {
                "dry_mass_kg": 10.0,
                "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}],
            },
        }
    )

    assert isinstance(adapter.base_env, ProxyEnv)
    assert adapter.base_env.proxy_mode == "single_agent"


def test_rllib_adapter_keeps_single_agent_proxy_mode_through_wrappers():
    adapter = SingleAgentRLlibAdapter(
        {
            "module": "src.envs.ob_gym_multi_satellite",
            "class": "MultiAgentOrbitalSatelliteGraphEnv",
            "training_agent_key": "red_0",
            "multi_agent_env": True,
            "use_compute_graph_proxy": True,
            "wrappers": [
                {
                    "module": "src.envs.wrappers",
                    "name": "ObservationNoiseWrapper",
                    "distribution": "gaussian",
                    "mode": "additive",
                    "scale": 0.01,
                    "seed": 7,
                }
            ],
            "agents": {},
            "propagation_backend": "thread",
            "initial_state_mode": "fixed",
            "num_red": 1,
            "num_blue": 1,
            "have_sun": False,
            "red_satellite": {
                "dry_mass_kg": 10.0,
                "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}],
            },
            "blue_satellite": {
                "dry_mass_kg": 10.0,
                "actuators": [{"id": "thruster_main", "type": "thruster", "max_thrust_n": 0.1}],
            },
        }
    )

    assert adapter.proxy_single_agent is True
    assert adapter.is_multi_agent_env is False
    obs, info = adapter.reset(seed=7)
    assert isinstance(obs, np.ndarray)
    assert isinstance(info, dict)


class FakeSatellite:
    def __init__(self, config: Dict[str, Any]):
        self.dry_mass_kg = float(config.get("dry_mass_kg", 10.0))
        self.actuators = list(config.get("actuators", []))

    def get_total_max_thrust_n(self) -> float:
        return 0.2

    def get_max_delta_v_per_step(self, dt_s: float, fallback=None) -> float:
        return 0.5

    def can_use_sun_sensor(self) -> bool:
        return True

    def get_drag_config(self, enabled: bool, defaults=None) -> Dict[str, Any]:
        return {"enabled": bool(enabled)}

    def get_radiation_config(self, enabled: bool, defaults=None) -> Dict[str, Any]:
        return {"enabled": bool(enabled)}


class FakeSimulationBackend:
    def __init__(self):
        self.calls = []

    def build_satellite(self, satellite_config: Dict[str, Any]) -> FakeSatellite:
        return FakeSatellite(satellite_config)

    def propagate_relative_state(
        self,
        relative_state: np.ndarray,
        satellite: FakeSatellite,
        dt: float,
        *,
        orbital_config: Dict[str, Any],
        reference_orbit_radius: float,
        reference_velocity: float,
    ) -> np.ndarray:
        self.calls.append(
            {
                "dt": dt,
                "dry_mass_kg": satellite.dry_mass_kg,
                "reference_orbit_radius": reference_orbit_radius,
                "reference_velocity": reference_velocity,
                "orbit_type": orbital_config.get("orbit_type"),
            }
        )
        return np.asarray(relative_state, dtype=np.float64)


def test_satellite_env_depends_on_simulation_interface():
    backend = FakeSimulationBackend()
    env = MultiAgentOrbitalSatelliteEnv(
        initial_state_mode="fixed",
        num_red=1,
        num_blue=1,
        dt=30.0,
        have_sun=False,
        red_satellite={"dry_mass_kg": 10.0, "actuators": [{"id": "thruster_main", "type": "thruster"}]},
        blue_satellite={"dry_mass_kg": 10.0, "actuators": [{"id": "thruster_main", "type": "thruster"}]},
        simulation_backend=backend,
    )
    action = {
        "red_0": np.zeros(3, dtype=np.float32),
        "blue_0": np.zeros(3, dtype=np.float32),
    }

    env.step(action)

    assert len(backend.calls) == 2
    assert {call["orbit_type"] for call in backend.calls} == {"rv"}
    assert {call["dt"] for call in backend.calls} == {30.0}
