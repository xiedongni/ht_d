from __future__ import annotations

import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np


PROJECT_SRC = Path(__file__).resolve().parents[1] / "examples" / "stable_v2_reward_shaping_exp" / "src"
if PROJECT_SRC.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_SRC.as_posix())

from demo_ext.reward_shaping.collector import DirectoryTrajectoryCollector, TrajectoryCollectionWrapper
from demo_ext.reward_shaping.job_algorithms import PolicyTrajectoryCollectorAlgorithm
from demo_ext.reward_shaping.state_adapters import FlattenStateAdapter


def test_policy_trajectory_collector_emits_progress_heartbeats(tmp_path: Path, monkeypatch):
    class _FakePolicy:
        def load(self, config: dict):
            self.loaded_path = config["path"]

        def predict(self, **kwargs):
            del kwargs
            return 0

        def reset_inference_state(self):
            return None

    class _FakeEnv:
        def reset(self, **kwargs):
            del kwargs
            self._steps = 0
            return np.zeros(4, dtype=np.float32), {}

        def step(self, action):
            del action
            self._steps += 1
            done = self._steps >= 2
            reward = 1.0 if done else 0.0
            return np.zeros(4, dtype=np.float32), reward, done, False, {}

    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    (dataset_dir / "manifest.json").write_text(json.dumps({"num_episodes": 5}, indent=2), encoding="utf-8")

    import demo_ext.reward_shaping.job_algorithms as job_algorithms

    monkeypatch.setattr(job_algorithms, "instantiate_component", lambda config: _FakePolicy())
    monkeypatch.setattr(job_algorithms, "resolve_runtime_model_path", lambda config, model_path: model_path)

    algorithm = PolicyTrajectoryCollectorAlgorithm(
        env=_FakeEnv(),
        policy={"module": "fake.module", "name": "FakePolicy"},
        dataset_dir=dataset_dir.as_posix(),
        model_path="checkpoint.zip",
        num_episodes=5,
        progress_interval_episodes=2,
    )
    heartbeats = []
    algorithm.set_progress_callback(heartbeats.append)

    result = algorithm.train_iteration()

    assert result["episodes_this_iter"] == 5
    assert [item["extra"]["completed_episodes"] for item in heartbeats] == [2, 4, 5]
    assert heartbeats[-1]["extra"]["progress_percent"] == 100.0


def test_policy_trajectory_collector_syncs_dataset_dir_into_env_collector(tmp_path: Path, monkeypatch):
    class _FakePolicy:
        def load(self, config: dict):
            self.loaded_path = config["path"]

        def predict(self, **kwargs):
            del kwargs
            return np.array([0.0], dtype=np.float32)

        def reset_inference_state(self):
            return None

    class _BaseEnv(gym.Env):
        metadata = {"render_modes": []}

        def __init__(self):
            super().__init__()
            self.observation_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
            self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        def reset(self, **kwargs):
            del kwargs
            self._steps = 0
            return np.zeros(4, dtype=np.float32), {}

        def step(self, action):
            del action
            self._steps += 1
            done = self._steps >= 2
            reward = 1.0 if done else 0.0
            return np.zeros(4, dtype=np.float32), reward, done, False, {}

        def close(self):
            return None

    import demo_ext.reward_shaping.job_algorithms as job_algorithms

    monkeypatch.setattr(job_algorithms, "instantiate_component", lambda config: _FakePolicy())
    monkeypatch.setattr(job_algorithms, "resolve_runtime_model_path", lambda config, model_path: model_path)

    old_dataset_dir = tmp_path / "old_dataset"
    collector = DirectoryTrajectoryCollector(
        output_dir=old_dataset_dir.as_posix(),
        state_adapter=FlattenStateAdapter(),
        overwrite=True,
    )
    env = TrajectoryCollectionWrapper(_BaseEnv(), collector=collector)

    dataset_dir = tmp_path / "bound_dataset"
    algorithm = PolicyTrajectoryCollectorAlgorithm(
        env=env,
        policy={"module": "fake.module", "name": "FakePolicy"},
        dataset_dir=dataset_dir.as_posix(),
        model_path="checkpoint.zip",
        num_episodes=2,
        progress_interval_episodes=1,
    )

    result = algorithm.train_iteration()

    assert result["episodes_this_iter"] == 2
    assert env.collector.output_dir == dataset_dir.resolve()
    assert (dataset_dir / "manifest.json").is_file()
    assert not (old_dataset_dir / "episodes" / "episode_000000.npz").exists()


def test_policy_trajectory_collector_syncs_inner_wrapper_when_env_proxies_attributes(tmp_path: Path, monkeypatch):
    class _FakePolicy:
        def load(self, config: dict):
            self.loaded_path = config["path"]

        def predict(self, **kwargs):
            del kwargs
            return np.array([0.0], dtype=np.float32)

        def reset_inference_state(self):
            return None

    class _BaseEnv(gym.Env):
        metadata = {"render_modes": []}

        def __init__(self):
            super().__init__()
            self.observation_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
            self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        def reset(self, **kwargs):
            del kwargs
            self._steps = 0
            return np.zeros(4, dtype=np.float32), {}

        def step(self, action):
            del action
            self._steps += 1
            done = self._steps >= 2
            reward = 1.0 if done else 0.0
            return np.zeros(4, dtype=np.float32), reward, done, False, {}

        def close(self):
            return None

    class _ProxyEnv:
        def __init__(self, inner_env):
            self.env = inner_env
            self.base_env = inner_env.env

        def reset(self, **kwargs):
            return self.env.reset(**kwargs)

        def step(self, action):
            return self.env.step(action)

        def close(self):
            return self.env.close()

        def __getattr__(self, name: str):
            return getattr(self.env, name)

    import demo_ext.reward_shaping.job_algorithms as job_algorithms

    monkeypatch.setattr(job_algorithms, "instantiate_component", lambda config: _FakePolicy())
    monkeypatch.setattr(job_algorithms, "resolve_runtime_model_path", lambda config, model_path: model_path)

    old_dataset_dir = tmp_path / "old_dataset"
    collector = DirectoryTrajectoryCollector(
        output_dir=old_dataset_dir.as_posix(),
        state_adapter=FlattenStateAdapter(),
        overwrite=True,
    )
    wrapped_env = TrajectoryCollectionWrapper(_BaseEnv(), collector=collector)
    env = _ProxyEnv(wrapped_env)

    dataset_dir = tmp_path / "bound_dataset"
    algorithm = PolicyTrajectoryCollectorAlgorithm(
        env=env,
        policy={"module": "fake.module", "name": "FakePolicy"},
        dataset_dir=dataset_dir.as_posix(),
        model_path="checkpoint.zip",
        num_episodes=2,
        progress_interval_episodes=1,
    )

    result = algorithm.train_iteration()

    assert result["episodes_this_iter"] == 2
    assert wrapped_env.collector.output_dir == dataset_dir.resolve()
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["num_episodes"] == 2
    assert manifest["state_dim"] == 4
    assert manifest["action_dim"] == 1
    assert not (old_dataset_dir / "episodes" / "episode_000000.npz").exists()
