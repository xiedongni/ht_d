from __future__ import annotations

import copy
import importlib
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, MutableMapping, Optional, Sequence

import numpy as np

from src.envs.ob_gym_multi_satellite import _spherical_from_cartesian


BluePolicyFn = Callable[[np.ndarray], np.ndarray]


@dataclass
class SatelliteSolverConfig:
    horizon: int = 6
    population_size: int = 96
    elite_size: int = 12
    iterations: int = 4
    seed: int = 0
    reuse_best_tail: bool = True
    score_capture_bonus: float = 1.0e6
    score_distance_weight: float = 1.0
    score_speed_weight: float = 40.0
    score_fuel_weight: float = 5.0
    score_step_weight: float = 25.0
    init_std: float = 0.9
    min_std: float = 0.05
    smoothing: float = 0.65


def _resolve_policy_function(module_name: str, policy_name: str) -> BluePolicyFn:
    module = importlib.import_module(module_name)
    policy = getattr(module, policy_name, None)
    if policy is None or not callable(policy):
        raise AttributeError(f"failed to resolve policy '{policy_name}' from module '{module_name}'")
    return policy


def _normalize_team_agents(agent_names: Sequence[str], prefix: str) -> List[str]:
    return [name for name in agent_names if str(name).startswith(prefix)]


def _snapshot_env(env: Any) -> Dict[str, Any]:
    return {
        "current_trajectory": {
            "red_states": {k: np.asarray(v, dtype=np.float64).copy() for k, v in env.current_trajectory["red_states"].items()},
            "blue_states": {k: np.asarray(v, dtype=np.float64).copy() for k, v in env.current_trajectory["blue_states"].items()},
            "time": float(env.current_trajectory["time"]),
        },
        "current_fuel_remaining_dv": {k: float(v) for k, v in env.current_fuel_remaining_dv.items()},
        "current_distance_metrics": copy.deepcopy(env.current_distance_metrics),
        "current_milestones": copy.deepcopy(env.current_milestones),
        "_local_step": int(getattr(env, "_local_step", 0)),
        "satellites": copy.deepcopy(env.satellites),
    }


def _restore_env(env: Any, snapshot: Mapping[str, Any]) -> None:
    env.current_trajectory = {
        "red_states": {k: np.asarray(v, dtype=np.float64).copy() for k, v in snapshot["current_trajectory"]["red_states"].items()},
        "blue_states": {k: np.asarray(v, dtype=np.float64).copy() for k, v in snapshot["current_trajectory"]["blue_states"].items()},
        "time": float(snapshot["current_trajectory"]["time"]),
    }
    env.current_fuel_remaining_dv = {k: float(v) for k, v in snapshot["current_fuel_remaining_dv"].items()}
    env.current_distance_metrics = copy.deepcopy(snapshot["current_distance_metrics"])
    env.current_milestones = copy.deepcopy(snapshot["current_milestones"])
    env._local_step = int(snapshot["_local_step"])
    env.satellites = copy.deepcopy(snapshot["satellites"])


def _cartesian_action_to_spherical(action_xyz: np.ndarray, max_step: float) -> np.ndarray:
    vec = np.asarray(action_xyz, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12 or max_step <= 1e-12:
        return np.zeros(3, dtype=np.float32)
    clipped = vec * min(1.0, 1.0 / norm)
    return _spherical_from_cartesian(clipped * max_step)


def _extract_step_max_from_observation(obs: np.ndarray) -> float:
    arr = np.asarray(obs, dtype=np.float64).reshape(-1)
    if arr.size >= 18:
        return max(0.0, float(arr[17]))
    if arr.size >= 9:
        return max(0.0, float(arr[8]))
    return 0.0


class SatelliteMPCSolver:
    """Finite-horizon shooting baseline for 1v1 satellite pursuit."""

    def __init__(
        self,
        env: Any,
        *,
        training_agent_key: str = "red_0",
        blue_policy: Optional[BluePolicyFn] = None,
        config: Optional[SatelliteSolverConfig] = None,
    ) -> None:
        self.env = env
        self.training_agent_key = str(training_agent_key)
        self.config = config or SatelliteSolverConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self.red_agents = _normalize_team_agents(getattr(env, "agent_names", []), "red_")
        self.blue_agents = _normalize_team_agents(getattr(env, "agent_names", []), "blue_")
        if self.training_agent_key not in self.red_agents:
            raise ValueError(f"training_agent_key '{self.training_agent_key}' is not a red agent")
        if len(self.red_agents) != 1 or len(self.blue_agents) != 1:
            raise ValueError("SatelliteMPCSolver currently supports 1v1 environments only")

        self.blue_agent_key = self.blue_agents[0]
        self.blue_policy = blue_policy or self._resolve_blue_policy()
        self._warm_start_mean: Optional[np.ndarray] = None

    def _resolve_blue_policy(self) -> BluePolicyFn:
        agents_cfg = getattr(self.env, "__dict__", {}).get("agents") or getattr(self.env, "agents", None)
        if isinstance(agents_cfg, dict):
            blue_cfg = agents_cfg.get(self.blue_agent_key)
            if isinstance(blue_cfg, dict):
                module_name = str(
                    blue_cfg.get("policy_module")
                    or blue_cfg.get("module")
                    or "src.envs.ob_gym_multi_satellite"
                )
                policy_name = str(blue_cfg.get("policy") or "greedy_B_impulse")
                return _resolve_policy_function(module_name, policy_name)
        return _resolve_policy_function("src.envs.ob_gym_multi_satellite", "greedy_B_impulse")

    def _initial_action_sequence(self) -> np.ndarray:
        horizon = int(self.config.horizon)
        sequence = np.zeros((horizon, 3), dtype=np.float64)
        red_state = self.env.current_trajectory["red_states"][self.training_agent_key]
        blue_state = self.env.current_trajectory["blue_states"][self.blue_agent_key]
        rel = np.asarray(blue_state[:3] - red_state[:3], dtype=np.float64)
        rel_norm = float(np.linalg.norm(rel))
        if rel_norm > 1e-12:
            base = rel / rel_norm
            sequence[:] = base
        return sequence

    def _build_env_action(self, obs: Mapping[str, np.ndarray], action_xyz: np.ndarray) -> Dict[str, np.ndarray]:
        env_action: Dict[str, np.ndarray] = {}
        max_step = _extract_step_max_from_observation(obs[self.training_agent_key])
        env_action[self.training_agent_key] = _cartesian_action_to_spherical(action_xyz, max_step)
        env_action[self.blue_agent_key] = np.asarray(self.blue_policy(obs[self.blue_agent_key]), dtype=np.float32)
        return env_action

    def _score_rollout(
        self,
        info: Mapping[str, Any],
        steps_used: int,
        initial_fuel_remaining: float,
        final_fuel_remaining: float,
    ) -> float:
        red_info = info[self.training_agent_key]
        captured = bool(red_info.get("captured_blues", {}).get(self.blue_agent_key, False))
        distance = float(self.env.current_distance_metrics["red_distances"][self.training_agent_key])
        relative_speed = float(
            red_info.get("capture_relative_speed", {})
            .get(self.blue_agent_key, {})
            .get(self.training_agent_key, 0.0)
        )
        fuel_used = max(0.0, initial_fuel_remaining - final_fuel_remaining)
        score = 0.0
        if captured:
            score += self.config.score_capture_bonus
        score -= self.config.score_distance_weight * distance
        score -= self.config.score_speed_weight * relative_speed
        score -= self.config.score_fuel_weight * fuel_used
        score -= self.config.score_step_weight * max(0, steps_used - 1)
        return float(score)

    def _evaluate_sequence(self, sequence: np.ndarray) -> float:
        snapshot = _snapshot_env(self.env)
        initial_fuel = float(self.env.current_fuel_remaining_dv.get(self.training_agent_key, math.inf))
        obs = self.env._get_obs()
        info: Optional[Mapping[str, Any]] = None
        steps_used = 0

        for step_idx, action_xyz in enumerate(sequence, start=1):
            env_action = self._build_env_action(obs, action_xyz)
            obs, _, terminated, truncated, info = self.env.step(env_action)
            steps_used = step_idx
            if terminated.get(self.training_agent_key) or terminated.get(self.blue_agent_key):
                break
            if truncated.get(self.training_agent_key) or truncated.get(self.blue_agent_key):
                break

        if info is None:
            info = {self.training_agent_key: {}, self.blue_agent_key: {}}
        final_fuel = float(self.env.current_fuel_remaining_dv.get(self.training_agent_key, initial_fuel))
        score = self._score_rollout(info, steps_used, initial_fuel, final_fuel)
        _restore_env(self.env, snapshot)
        return score

    def _sample_population(self, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
        population = self.rng.normal(loc=mean, scale=std, size=(self.config.population_size,) + mean.shape)
        population = np.clip(population, -1.0, 1.0)
        return population

    def _elite_update(self, elites: np.ndarray, mean: np.ndarray, std: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        elite_mean = np.mean(elites, axis=0)
        elite_std = np.std(elites, axis=0)
        smoothing = float(self.config.smoothing)
        next_mean = smoothing * mean + (1.0 - smoothing) * elite_mean
        next_std = smoothing * std + (1.0 - smoothing) * np.maximum(elite_std, self.config.min_std)
        return next_mean, next_std

    def solve_action(self) -> np.ndarray:
        horizon = int(self.config.horizon)
        mean = self._warm_start_mean.copy() if self._warm_start_mean is not None else self._initial_action_sequence()
        std = np.full((horizon, 3), float(self.config.init_std), dtype=np.float64)

        best_sequence = mean.copy()
        best_score = -float("inf")
        seed_population = [
            mean.copy(),
            np.zeros_like(mean),
            self._initial_action_sequence(),
        ]

        for _ in range(int(self.config.iterations)):
            population = self._sample_population(mean, std)
            if seed_population:
                for idx, seeded in enumerate(seed_population):
                    if idx < len(population):
                        population[idx] = np.clip(seeded, -1.0, 1.0)
                seed_population = []

            scores = np.array([self._evaluate_sequence(candidate) for candidate in population], dtype=np.float64)
            elite_indices = np.argsort(scores)[-int(self.config.elite_size) :]
            elites = population[elite_indices]
            mean, std = self._elite_update(elites, mean, std)

            iteration_best_index = int(elite_indices[-1])
            iteration_best_score = float(scores[iteration_best_index])
            if iteration_best_score > best_score:
                best_score = iteration_best_score
                best_sequence = population[iteration_best_index].copy()

        if self.config.reuse_best_tail:
            shifted = np.zeros_like(best_sequence)
            shifted[:-1] = best_sequence[1:]
            self._warm_start_mean = shifted
        else:
            self._warm_start_mean = None
        return best_sequence[0]


def evaluate_solver(
    env_factory: Callable[[], Any],
    *,
    episodes: int,
    reset_seed_base: int = 0,
    solver_config: Optional[SatelliteSolverConfig] = None,
    training_agent_key: str = "red_0",
) -> Dict[str, Any]:
    results: List[Dict[str, Any]] = []
    wins = 0

    for episode_idx in range(int(episodes)):
        env = env_factory()
        env.reset(seed=reset_seed_base + episode_idx)
        solver = SatelliteMPCSolver(
            env,
            training_agent_key=training_agent_key,
            config=solver_config,
        )

        obs = env._get_obs()
        step_count = 0
        final_info: Optional[Mapping[str, Any]] = None
        while True:
            red_action_xyz = solver.solve_action()
            env_action = solver._build_env_action(obs, red_action_xyz)
            obs, _, terminated, truncated, info = env.step(env_action)
            step_count += 1
            final_info = info
            if terminated.get(training_agent_key) or terminated.get(solver.blue_agent_key):
                break
            if truncated.get(training_agent_key) or truncated.get(solver.blue_agent_key):
                break

        captured = bool(final_info[training_agent_key].get("captured_blues", {}).get(solver.blue_agent_key, False))
        wins += int(captured)
        results.append(
            {
                "episode": episode_idx,
                "captured": captured,
                "steps": step_count,
                "final_distance": float(env.current_distance_metrics["red_distances"][training_agent_key]),
                "fuel_remaining": float(env.current_fuel_remaining_dv.get(training_agent_key, math.inf)),
            }
        )

    return {
        "episodes": int(episodes),
        "wins": int(wins),
        "win_rate": float(wins / max(1, int(episodes))),
        "mean_steps": float(np.mean([item["steps"] for item in results])) if results else 0.0,
        "mean_final_distance": float(np.mean([item["final_distance"] for item in results])) if results else 0.0,
        "results": results,
    }
