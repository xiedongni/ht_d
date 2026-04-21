from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


PROJECT_SRC = Path(__file__).resolve().parents[1] / "examples" / "stable_v2_reward_shaping_exp" / "src"
if PROJECT_SRC.as_posix() not in sys.path:
    sys.path.insert(0, PROJECT_SRC.as_posix())

from demo_ext.reward_shaping.algorithms.top import TopRewardShapingRuntime, TopRewardShapingTrainer
from demo_ext.reward_shaping.dataset import TrajectorySubgoalDataset, TrajectoryTransitionDataset, infer_dataset_dimensions
from demo_ext.reward_shaping.state_adapters import FlattenStateAdapter


def _write_test_dataset(root: Path) -> Path:
    dataset_dir = root / "dataset"
    episodes_dir = dataset_dir / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset_name": "unit_test_reward_shaping",
        "format_version": 1,
        "episodes": [],
        "num_episodes": 2,
        "num_steps": 6,
        "state_dim": 4,
        "action_dim": 2,
    }
    for index in range(2):
        observations = np.array(
            [
                [0.0 + index, 0.0, 0.0, 0.0],
                [0.5 + index, 0.1, 0.0, 0.0],
                [1.0 + index, 0.2, 0.0, 0.0],
                [1.5 + index, 0.3, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        actions = np.array(
            [
                [0.1, 0.0],
                [0.1, 0.1],
                [0.0, 0.1],
            ],
            dtype=np.float32,
        )
        rewards = np.array([0.0, 0.0, 2.0], dtype=np.float32)
        terminated = np.array([False, False, True], dtype=np.bool_)
        truncated = np.array([False, False, False], dtype=np.bool_)
        rel_path = f"episodes/episode_{index:06d}.npz"
        np.savez_compressed(
            (dataset_dir / rel_path).as_posix(),
            observations=observations,
            actions=actions,
            rewards=rewards,
            terminated=terminated,
            truncated=truncated,
        )
        manifest["episodes"].append({"index": index, "path": rel_path, "num_steps": 3})
    (dataset_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return dataset_dir


def test_top_reward_shaping_smoke(tmp_path: Path):
    dataset_dir = _write_test_dataset(tmp_path)

    dims = infer_dataset_dimensions(dataset_dir)
    assert dims.state_dim == 4
    assert dims.action_dim == 2
    assert len(TrajectoryTransitionDataset(dataset_dir)) == 6
    assert len(TrajectorySubgoalDataset(dataset_dir, task_type="goal_conditioned")) > 0

    trainer = TopRewardShapingTrainer(
        device="cpu",
        representation_epochs=2,
        subgoal_epochs=2,
        batch_size=2,
        latent_dim=8,
        hidden_dims=[16, 16],
        train_ratio=0.5,
    )
    artifact_dir = tmp_path / "artifact"
    artifact = trainer.fit(dataset_dir, artifact_dir)

    assert (artifact_dir / artifact["representation_checkpoint"]).is_file()
    assert (artifact_dir / artifact["subgoal_checkpoint"]).is_file()
    assert Path(artifact["artifact_manifest_path"]).is_file()

    runtime = TopRewardShapingRuntime(
        state_adapter=FlattenStateAdapter(),
        artifact_path=artifact["artifact_manifest_path"],
        device="cpu",
        gamma=0.99,
        beta=0.25,
        phi_cap=0.01,
    )
    runtime.reset([0.0, 0.0, 0.0, 0.0])
    result = runtime.step(
        action=[0.1, 0.0],
        next_observation=[0.5, 0.1, 0.0, 0.0],
        reward=0.0,
        terminated=False,
        truncated=False,
        info={},
    )

    assert result.raw_reward == 0.0
    assert isinstance(result.shaped_reward, float)
    assert "shaping_value" in result.diagnostics
    assert "phi" in result.diagnostics


def test_infer_dataset_dimensions_falls_back_to_episode_payload(tmp_path: Path):
    dataset_dir = tmp_path / "dataset"
    episodes_dir = dataset_dir / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=True)
    (dataset_dir / "manifest.json").write_text(
        json.dumps(
            {
                "dataset_name": "debug",
                "format_version": 1,
                "episodes": [{"index": 0, "path": "episodes/episode_000000.npz", "num_steps": 2}],
                "num_episodes": 1,
                "num_steps": 2,
                "state_dim": None,
                "action_dim": None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    np.savez_compressed(
        (episodes_dir / "episode_000000.npz").as_posix(),
        observations=np.zeros((3, 4), dtype=np.float32),
        actions=np.zeros((2, 1), dtype=np.float32),
        rewards=np.zeros((2,), dtype=np.float32),
        terminated=np.zeros((2,), dtype=np.bool_),
        truncated=np.zeros((2,), dtype=np.bool_),
    )

    dims = infer_dataset_dimensions(dataset_dir)

    assert dims.state_dim == 4
    assert dims.action_dim == 1
