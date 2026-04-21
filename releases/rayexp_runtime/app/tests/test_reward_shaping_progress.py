from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


PROJECT_SRC = Path(__file__).resolve().parents[1] / "examples" / "stable_v2_reward_shaping_exp" / "src"
if PROJECT_SRC.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_SRC.as_posix())

from demo_ext.reward_shaping.job_algorithms import PolicyTrajectoryCollectorAlgorithm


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
