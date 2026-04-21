from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from demo_ext.reward_shaping.dataset import EPISODES_DIRNAME, MANIFEST_FILENAME
from demo_ext.reward_shaping.interfaces import StateAdapter, TrajectoryCollector

try:
    import gymnasium as gym
except Exception:  # pragma: no cover - optional for offline-only workflows.
    gym = None


@dataclass
class _EpisodeBuffer:
    observations: list[np.ndarray] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    terminated: list[bool] = field(default_factory=list)
    truncated: list[bool] = field(default_factory=list)

    def has_steps(self) -> bool:
        return bool(self.actions)


class DirectoryTrajectoryCollector(TrajectoryCollector):
    """Write trajectories as per-episode `.npz` files plus a compact manifest."""

    def __init__(
        self,
        *,
        output_dir: str,
        state_adapter: StateAdapter,
        overwrite: bool = False,
        dataset_name: str | None = None,
    ):
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.state_adapter = state_adapter
        self.dataset_name = str(dataset_name or self.output_dir.name)
        self.episodes_dir = self.output_dir / EPISODES_DIRNAME
        if overwrite and self.output_dir.exists():
            for path in sorted(self.output_dir.rglob("*"), reverse=True):
                if path.is_file() or path.is_symlink():
                    path.unlink()
                elif path.is_dir():
                    path.rmdir()
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        self.current = _EpisodeBuffer()
        self.episode_index = 0
        self.manifest = {
            "dataset_name": self.dataset_name,
            "format_version": 1,
            "episodes": [],
            "num_episodes": 0,
            "num_steps": 0,
            "state_dim": None,
            "action_dim": None,
        }
        self._write_manifest()

    def on_reset(self, observation: Any, info: Mapping[str, Any] | None = None) -> None:
        if self.current.has_steps():
            self._flush_episode()
        state = self.state_adapter.transform_observation(observation, info=info)
        self.current = _EpisodeBuffer(observations=[state])

    def on_step(
        self,
        *,
        action: Any,
        next_observation: Any,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: Mapping[str, Any] | None = None,
    ) -> None:
        if not self.current.observations:
            raise RuntimeError("collector received step before reset")
        next_state = self.state_adapter.transform_observation(next_observation, info=info)
        action_array = self.state_adapter.transform_action(action)
        self.current.actions.append(action_array)
        self.current.rewards.append(float(reward))
        self.current.terminated.append(bool(terminated))
        self.current.truncated.append(bool(truncated))
        self.current.observations.append(next_state)
        if terminated or truncated:
            self._flush_episode()
            self.current = _EpisodeBuffer()

    def close(self) -> None:
        if self.current.has_steps():
            self._flush_episode()
        self._write_manifest()

    def _flush_episode(self) -> None:
        observations = np.stack(self.current.observations, axis=0).astype(np.float32)
        actions = np.stack(self.current.actions, axis=0).astype(np.float32)
        rewards = np.asarray(self.current.rewards, dtype=np.float32)
        terminated = np.asarray(self.current.terminated, dtype=np.bool_)
        truncated = np.asarray(self.current.truncated, dtype=np.bool_)
        if self.manifest["state_dim"] is None:
            self.manifest["state_dim"] = int(observations.shape[-1])
        if self.manifest["action_dim"] is None:
            self.manifest["action_dim"] = int(actions.shape[-1])
        episode_rel_path = f"{EPISODES_DIRNAME}/episode_{self.episode_index:06d}.npz"
        episode_path = self.output_dir / episode_rel_path
        np.savez_compressed(
            episode_path.as_posix(),
            observations=observations,
            actions=actions,
            rewards=rewards,
            terminated=terminated,
            truncated=truncated,
        )
        self.manifest["episodes"].append(
            {
                "index": int(self.episode_index),
                "path": episode_rel_path,
                "num_steps": int(actions.shape[0]),
            }
        )
        self.manifest["num_episodes"] = int(len(self.manifest["episodes"]))
        self.manifest["num_steps"] = int(self.manifest["num_steps"]) + int(actions.shape[0])
        self.episode_index += 1
        self._write_manifest()

    def _write_manifest(self) -> None:
        manifest_path = self.output_dir / MANIFEST_FILENAME
        manifest_path.write_text(json.dumps(self.manifest, ensure_ascii=True, indent=2), encoding="utf-8")


if gym is not None:
    class TrajectoryCollectionWrapper(gym.Wrapper):
        def __init__(self, env: gym.Env, collector: TrajectoryCollector):
            super().__init__(env)
            self.collector = collector

        def reset(self, **kwargs):
            observation, info = self.env.reset(**kwargs)
            self.collector.on_reset(observation, info=info if isinstance(info, dict) else None)
            return observation, info

        def step(self, action):
            next_observation, reward, terminated, truncated, info = self.env.step(action)
            self.collector.on_step(
                action=action,
                next_observation=next_observation,
                reward=float(reward),
                terminated=bool(terminated),
                truncated=bool(truncated),
                info=info if isinstance(info, dict) else None,
            )
            return next_observation, reward, terminated, truncated, info

        def close(self):
            try:
                self.collector.close()
            finally:
                return self.env.close()
else:
    class TrajectoryCollectionWrapper:  # pragma: no cover - only hit in incomplete environments.
        def __init__(self, *args, **kwargs):
            del args, kwargs
            raise RuntimeError("gymnasium is required to use TrajectoryCollectionWrapper")
