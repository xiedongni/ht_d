from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, Optional

from src.config_runtime import instantiate_component
from src.define.rl_alg import RLAlgorithm
from src.entry_service import resolve_runtime_model_path

from demo_ext.reward_shaping.bundle import create_directory_bundle, resolve_directory_bundle
from demo_ext.reward_shaping.collector import DirectoryTrajectoryCollector
from demo_ext.reward_shaping.factory import build_reward_shaping_trainer


class PolicyTrajectoryCollectorAlgorithm(RLAlgorithm):
    def __init__(self, **kwargs):
        self.config = dict(kwargs)
        self.env = self.config.get("env")
        if self.env is None:
            raise ValueError("PolicyTrajectoryCollectorAlgorithm requires env")
        self.policy_config = copy.deepcopy(self.config.get("policy") or {})
        if not isinstance(self.policy_config, dict) or not self.policy_config.get("module") or not self.policy_config.get("name"):
            raise ValueError("policy collector requires nested `policy` component config")
        self.dataset_dir = Path(str(self.config.get("dataset_dir") or "")).expanduser().resolve()
        if not str(self.dataset_dir):
            raise ValueError("dataset_dir is required")
        self.num_episodes = int(self.config.get("num_episodes", 128))
        self.deterministic = bool(self.config.get("deterministic", True))
        self.evaluation_seed = self.config.get("evaluation_seed")
        self.model_path = self.config.get("model_path")
        self.progress_interval_episodes = max(1, int(self.config.get("progress_interval_episodes", 50) or 50))
        self.progress_callback = None
        self._policy = None
        self.collection_summary: Dict[str, Any] = {}
        self._completed = False
        self._sync_dataset_dir_with_env_collector()

    @staticmethod
    def _get_own_attr(obj: Any, name: str) -> Any:
        try:
            return vars(obj).get(name)
        except TypeError:
            return None

    def _find_collection_wrapper(self):
        current = self.env
        visited: set[int] = set()
        while current is not None:
            marker = id(current)
            if marker in visited:
                break
            visited.add(marker)
            collector = self._get_own_attr(current, "collector")
            if collector is not None:
                return current
            current = self._get_own_attr(current, "env")
        return None

    def _sync_dataset_dir_with_env_collector(self) -> None:
        wrapper = self._find_collection_wrapper()
        if wrapper is None:
            return
        collector = self._get_own_attr(wrapper, "collector")
        collector_output_dir = getattr(collector, "output_dir", None)
        state_adapter = getattr(collector, "state_adapter", None)
        if collector_output_dir is None or state_adapter is None:
            return

        resolved_output_dir = Path(str(collector_output_dir)).expanduser().resolve()
        if resolved_output_dir == self.dataset_dir:
            return

        dataset_name = str(getattr(collector, "dataset_name", "") or self.dataset_dir.name)
        wrapper.collector = DirectoryTrajectoryCollector(
            output_dir=self.dataset_dir.as_posix(),
            state_adapter=state_adapter,
            overwrite=True,
            dataset_name=dataset_name,
        )

    def _ensure_policy(self):
        if self._policy is None:
            policy_kwargs = copy.deepcopy(self.policy_config)
            # Keep nested RLlib policy initialization off the collector-wrapped env.
            # Otherwise internal worker setup can emit extra trajectories into the
            # offline dataset before the explicit collection loop starts.
            policy_env = getattr(self.env, "base_env", None) or self.env
            policy_kwargs["env"] = policy_env
            self._policy = instantiate_component(policy_kwargs)
        return self._policy

    def _run_collection(self, config: dict) -> Dict[str, Any]:
        policy = self._ensure_policy()
        model_path = config.get("model_path") or self.model_path
        if not model_path:
            raise ValueError("model_path is required for trajectory collection")
        resolved_model_path = resolve_runtime_model_path({"storage": self.config.get("storage", {})}, model_path)
        policy.load({"path": resolved_model_path})

        episode_rewards: list[float] = []
        episode_lengths: list[int] = []
        for episode_index in range(self.num_episodes):
            reset_kwargs = {}
            if self.evaluation_seed is not None:
                reset_kwargs["seed"] = int(self.evaluation_seed) + int(episode_index)
            observation, _info = self.env.reset(**reset_kwargs)
            if hasattr(policy, "reset_inference_state"):
                policy.reset_inference_state()
            terminated = False
            truncated = False
            total_reward = 0.0
            steps = 0
            while not (terminated or truncated):
                action = policy.predict(observations=observation, deterministic=self.deterministic)
                observation, reward, terminated, truncated, _info = self.env.step(action)
                total_reward += float(reward)
                steps += 1
            episode_rewards.append(float(total_reward))
            episode_lengths.append(int(steps))
            self._emit_progress(
                completed_episodes=episode_index + 1,
                episode_rewards=episode_rewards,
                episode_lengths=episode_lengths,
            )

        manifest_path = self.dataset_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"trajectory collector did not produce manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.collection_summary = {
            "dataset_dir": self.dataset_dir.as_posix(),
            "num_episodes": int(len(episode_rewards)),
            "mean_reward": float(sum(episode_rewards) / max(len(episode_rewards), 1)),
            "mean_length": float(sum(episode_lengths) / max(len(episode_lengths), 1)),
            "dataset_manifest": manifest,
        }
        self._completed = True
        return {
            "collection": copy.deepcopy(self.collection_summary),
            "episodes_this_iter": int(len(episode_rewards)),
        }

    def set_progress_callback(self, callback) -> None:
        self.progress_callback = callback

    def _emit_progress(self, *, completed_episodes: int, episode_rewards: list[float], episode_lengths: list[int]) -> None:
        if not callable(self.progress_callback):
            return
        if completed_episodes < self.num_episodes and completed_episodes % self.progress_interval_episodes != 0:
            return
        mean_reward = float(sum(episode_rewards) / max(len(episode_rewards), 1))
        mean_length = float(sum(episode_lengths) / max(len(episode_lengths), 1))
        self.progress_callback(
            {
                "stage": "collect_progress",
                "message": "trajectory collection heartbeat",
                "extra": {
                    "completed_episodes": int(completed_episodes),
                    "total_episodes": int(self.num_episodes),
                    "progress_percent": round((float(completed_episodes) / max(float(self.num_episodes), 1.0)) * 100.0, 2),
                    "mean_reward": mean_reward,
                    "mean_length": mean_length,
                    "last_reward": float(episode_rewards[-1]),
                    "last_length": int(episode_lengths[-1]),
                },
            }
        )

    def train_iteration(self):
        if self._completed:
            return {"collection": copy.deepcopy(self.collection_summary), "episodes_this_iter": 0}
        return self._run_collection(self.config)

    def get_training_iterations(self, config: dict) -> int:
        del config
        return 1

    def train(self, config: dict):
        self._run_collection(config)
        return True

    def save(self, config: dict):
        path = Path(str(config.get("path", "model.zip"))).expanduser().resolve()
        create_directory_bundle(
            self.dataset_dir,
            path,
            bundle_type="trajectory_dataset",
            metadata=self.collection_summary,
        )

    def load(self, config: dict):
        del config
        return self

    def predict(self, **kwargs):
        del kwargs
        return None

    def close(self):
        if self._policy is not None:
            close_method = getattr(self._policy, "close", None)
            if callable(close_method):
                close_method()
            self._policy = None


class RewardShapingArtifactTrainerAlgorithm(RLAlgorithm):
    def __init__(self, **kwargs):
        self.config = dict(kwargs)
        self.env = self.config.get("env")
        self.dataset_path = self.config.get("dataset_path")
        self.artifact_output_dir = Path(str(self.config.get("artifact_output_dir") or "")).expanduser().resolve()
        self.trainer_config = copy.deepcopy(self.config.get("trainer") or {})
        self.trainer_config.setdefault("algorithm", str(self.config.get("artifact_algorithm", "top")))
        self.artifact_manifest: Optional[Dict[str, Any]] = None
        self._completed = False

    def _run_training(self, config: dict) -> Dict[str, Any]:
        dataset_source = config.get("dataset_path") or self.dataset_path
        if not dataset_source:
            raise ValueError("dataset_path is required")
        dataset_dir, _meta = resolve_directory_bundle(
            dataset_source,
            cache_dir=(self.artifact_output_dir / ".bundle_cache").as_posix(),
            storage_cfg=self.config.get("storage", {}),
            expected_type="trajectory_dataset",
        )
        trainer = build_reward_shaping_trainer(self.trainer_config)
        self.artifact_output_dir.mkdir(parents=True, exist_ok=True)
        self.artifact_manifest = trainer.fit(dataset_dir, self.artifact_output_dir)
        self._completed = True
        return {"artifact_manifest": copy.deepcopy(self.artifact_manifest)}

    def train_iteration(self):
        if self._completed:
            return {"artifact_manifest": copy.deepcopy(self.artifact_manifest or {})}
        return self._run_training(self.config)

    def get_training_iterations(self, config: dict) -> int:
        del config
        return 1

    def train(self, config: dict):
        self._run_training(config)
        return True

    def save(self, config: dict):
        if self.artifact_manifest is None:
            raise RuntimeError("artifact trainer has not run")
        path = Path(str(config.get("path", "model.zip"))).expanduser().resolve()
        create_directory_bundle(
            self.artifact_output_dir,
            path,
            bundle_type="reward_shaping_artifact",
            metadata={"artifact_manifest": self.artifact_manifest},
        )

    def load(self, config: dict):
        del config
        return self

    def predict(self, **kwargs):
        del kwargs
        return None
