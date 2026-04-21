from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from torch.utils.data import Dataset


MANIFEST_FILENAME = "manifest.json"
EPISODES_DIRNAME = "episodes"


@dataclass(frozen=True)
class DatasetDims:
    state_dim: int
    action_dim: int


@dataclass(frozen=True)
class EpisodeRecord:
    path: Path
    num_steps: int


def load_manifest(dataset_dir: str | Path) -> dict[str, Any]:
    manifest_path = Path(dataset_dir).expanduser().resolve() / MANIFEST_FILENAME
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def iter_episode_records(dataset_dir: str | Path) -> list[EpisodeRecord]:
    manifest = load_manifest(dataset_dir)
    root = Path(dataset_dir).expanduser().resolve()
    episodes = []
    for item in list(manifest.get("episodes", []) or []):
        rel_path = str(item.get("path") or "").strip()
        if not rel_path:
            continue
        episodes.append(
            EpisodeRecord(
                path=(root / rel_path).resolve(),
                num_steps=int(item.get("num_steps", 0)),
            )
        )
    return episodes


def infer_dataset_dimensions(dataset_dir: str | Path) -> DatasetDims:
    manifest = load_manifest(dataset_dir)
    state_dim = manifest.get("state_dim")
    action_dim = manifest.get("action_dim")
    if state_dim not in (None, "") and action_dim not in (None, ""):
        return DatasetDims(
            state_dim=int(state_dim),
            action_dim=int(action_dim),
        )

    candidate_paths = [record.path for record in iter_episode_records(dataset_dir)]
    if not candidate_paths:
        episodes_dir = Path(dataset_dir).expanduser().resolve() / EPISODES_DIRNAME
        candidate_paths = sorted(episodes_dir.glob("*.npz"))
    if not candidate_paths:
        raise RuntimeError(f"unable to infer dataset dimensions from empty dataset: {dataset_dir}")

    sample = _load_episode_npz(candidate_paths[0])
    observations = np.asarray(sample["observations"], dtype=np.float32)
    actions = np.asarray(sample["actions"], dtype=np.float32)
    return DatasetDims(
        state_dim=int(observations.shape[-1] if observations.ndim > 1 else 1),
        action_dim=int(actions.shape[-1] if actions.ndim > 1 else 1),
    )


def _load_episode_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path.as_posix(), allow_pickle=False) as payload:
        return {key: np.asarray(value) for key, value in payload.items()}


def _load_episodes(dataset_dir: str | Path) -> list[dict[str, np.ndarray]]:
    return [_load_episode_npz(record.path) for record in iter_episode_records(dataset_dir)]


class TrajectoryTransitionDataset(Dataset):
    def __init__(self, dataset_dir: str | Path):
        observations: list[np.ndarray] = []
        actions: list[np.ndarray] = []
        next_observations: list[np.ndarray] = []
        for episode in _load_episodes(dataset_dir):
            states = np.asarray(episode["observations"], dtype=np.float32)
            episode_actions = np.asarray(episode["actions"], dtype=np.float32)
            if states.shape[0] != episode_actions.shape[0] + 1:
                raise ValueError(
                    f"episode state/action length mismatch: observations={states.shape[0]} actions={episode_actions.shape[0]}"
                )
            observations.append(states[:-1])
            actions.append(episode_actions)
            next_observations.append(states[1:])
        if not observations:
            raise RuntimeError(f"no trajectory episodes found in {dataset_dir}")
        self.observations = np.concatenate(observations, axis=0).astype(np.float32)
        self.actions = np.concatenate(actions, axis=0).astype(np.float32)
        self.next_observations = np.concatenate(next_observations, axis=0).astype(np.float32)

    def __len__(self) -> int:
        return int(self.observations.shape[0])

    def __getitem__(self, index: int):
        return self.observations[index], self.actions[index], self.next_observations[index]


class TrajectorySubgoalDataset(Dataset):
    def __init__(
        self,
        dataset_dir: str | Path,
        *,
        task_type: str = "goal_conditioned",
        n: int = -1,
        reward_threshold: float = 1.0,
        mc_window: int = 50,
        mc_gamma: float = 0.99,
        mc_search_horizon: int = 25,
    ):
        self.states: list[np.ndarray] = []
        self.subgoals: list[np.ndarray] = []
        self.weights: list[float] = []
        for episode in _load_episodes(dataset_dir):
            states = np.asarray(episode["observations"], dtype=np.float32)
            rewards = np.asarray(episode["rewards"], dtype=np.float32)
            if task_type == "goal_conditioned":
                self._collect_goal_pairs(states, rewards, n=n, reward_threshold=reward_threshold)
            elif task_type == "max_reward":
                self._collect_return_pairs(
                    states,
                    rewards,
                    window=mc_window,
                    gamma=mc_gamma,
                    search_horizon=mc_search_horizon,
                )
            else:
                raise ValueError(f"unsupported task_type={task_type}")
        if not self.states:
            raise RuntimeError(f"no valid subgoal samples found in {dataset_dir}")
        self.states_array = np.stack(self.states, axis=0).astype(np.float32)
        self.subgoals_array = np.stack(self.subgoals, axis=0).astype(np.float32)
        self.weights_array = np.asarray(self.weights, dtype=np.float32)

    def _collect_goal_pairs(self, states: np.ndarray, rewards: np.ndarray, *, n: int, reward_threshold: float) -> None:
        if rewards.size == 0 or float(np.max(rewards)) < float(reward_threshold):
            return
        horizon = int(states.shape[0])
        for index in range(horizon - 1):
            target_index = horizon - 1 if int(n) < 0 else min(index + int(n), horizon - 1)
            if target_index <= index:
                continue
            self.states.append(states[index])
            self.subgoals.append(states[target_index])
            self.weights.append(float(target_index - index))

    @staticmethod
    def _window_returns(rewards: np.ndarray, *, gamma: float, window: int) -> np.ndarray:
        result = np.zeros(rewards.shape[0], dtype=np.float32)
        for start in range(rewards.shape[0]):
            acc = 0.0
            weight = 1.0
            for offset in range(window):
                index = start + offset
                if index >= rewards.shape[0]:
                    break
                acc += weight * float(rewards[index])
                weight *= float(gamma)
            result[start] = float(acc)
        return result

    def _collect_return_pairs(
        self,
        states: np.ndarray,
        rewards: np.ndarray,
        *,
        window: int,
        gamma: float,
        search_horizon: int,
    ) -> None:
        if rewards.size == 0:
            return
        returns = self._window_returns(rewards, gamma=gamma, window=window)
        for start in range(rewards.shape[0]):
            best_advantage = -np.inf
            best_offset = -1
            for offset in range(1, int(search_horizon) + 1):
                target = start + offset
                if target >= rewards.shape[0]:
                    break
                advantage = (float(gamma) ** offset) * float(returns[target]) - float(returns[start])
                if advantage > best_advantage:
                    best_advantage = advantage
                    best_offset = offset
            if best_offset > 0 and best_advantage > 0.0:
                self.states.append(states[start])
                self.subgoals.append(states[start + best_offset])
                self.weights.append(float(best_advantage))

    def __len__(self) -> int:
        return int(self.states_array.shape[0])

    def __getitem__(self, index: int):
        return self.states_array[index], self.subgoals_array[index], self.weights_array[index]


def train_val_split_indices(length: int, train_ratio: float) -> tuple[np.ndarray, np.ndarray]:
    if length <= 1:
        indices = np.arange(length, dtype=np.int64)
        return indices, indices
    train_size = max(1, min(length - 1, int(length * float(train_ratio))))
    indices = np.arange(length, dtype=np.int64)
    return indices[:train_size], indices[train_size:]


class IndexedDataset(Dataset):
    def __init__(self, base_dataset: Dataset, indices: Iterable[int]):
        self.base_dataset = base_dataset
        self.indices = [int(value) for value in indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        return self.base_dataset[self.indices[index]]
