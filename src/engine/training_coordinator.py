import copy
import json
import logging
import math
import queue
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import ray

from src.config_runtime import instantiate_component
import src.ray_manager as rm
from src.engine.rllib_env import SingleAgentRLlibAdapter, make_rllib_env_name


_PARALLEL_CALLBACK_STOP = object()


def _normalize_reset_result(result: Any) -> Tuple[Any, Dict[str, Any]]:
    if isinstance(result, tuple) and len(result) == 2:
        obs, info = result
        return obs, info if isinstance(info, dict) else {}
    return result, {}


def _normalize_step_result(result: Any) -> Tuple[Any, float, bool, bool, Dict[str, Any]]:
    if not isinstance(result, tuple):
        raise TypeError(f"Unsupported step result type: {type(result)!r}")
    if len(result) == 5:
        obs, reward, terminated, truncated, info = result
        return obs, float(reward), bool(terminated), bool(truncated), info if isinstance(info, dict) else {}
    if len(result) == 4:
        obs, reward, done, info = result
        return obs, float(reward), bool(done), False, info if isinstance(info, dict) else {}
    raise ValueError(f"Unsupported step result length: {len(result)}")


def build_algorithm(config: Dict[str, Any], env):
    algorithm_kwargs = copy.deepcopy(dict(config))
    algorithm_kwargs["env"] = env
    return instantiate_component(algorithm_kwargs)


def _instantiate_evaluation_env(base_config: Dict[str, Any], env_config: Dict[str, Any]):
    resolved_env_config = copy.deepcopy(env_config)
    if "runtime_extensions" not in resolved_env_config and isinstance(base_config.get("runtime_extensions"), dict):
        resolved_env_config["runtime_extensions"] = copy.deepcopy(base_config.get("runtime_extensions", {}))
    resolved_env_config.setdefault("emit_rllib_info", True)

    adapter_config = copy.deepcopy(resolved_env_config.get("adapter", {})) or {
        "module": "src.engine.rllib_env",
        "name": "SingleAgentRLlibAdapter",
    }
    return instantiate_component(adapter_config, env_config=resolved_env_config)


def _evaluate_episode_batch(
    env,
    algorithm,
    *,
    n_episodes: int,
    deterministic: bool,
    evaluation_seed: Optional[int],
    episode_offset: int = 0,
    episode_callback=None,
) -> Dict[str, Any]:
    episode_rewards = []
    episode_lengths = []
    episode_successes = []

    for episode_idx in range(n_episodes):
        reset_kwargs = {}
        if evaluation_seed is not None:
            reset_kwargs["seed"] = int(evaluation_seed) + int(episode_offset) + int(episode_idx)
        obs, _ = _normalize_reset_result(env.reset(**reset_kwargs))
        if hasattr(algorithm, "reset_inference_state"):
            algorithm.reset_inference_state()
        terminated = False
        truncated = False
        total_reward = 0.0
        steps = 0
        episode_success = False

        while not (terminated or truncated):
            action = algorithm.predict(observations=obs, deterministic=deterministic)
            next_result = env.step(action)
            next_obs, reward, terminated, truncated, info = _normalize_step_result(next_result)
            steps += 1
            total_reward += float(reward)
            if isinstance(info, dict):
                captured_blues = info.get("captured_blues")
                if isinstance(captured_blues, dict) and any(bool(v) for v in captured_blues.values()):
                    episode_success = True
                if bool(info.get("success")) or bool(info.get("win")):
                    episode_success = True

            if episode_callback is not None:
                episode_callback(
                    {
                        "episode": episode_offset + episode_idx + 1,
                        "step": steps,
                        "observation": next_obs,
                        "reward": reward,
                        "done": bool(terminated or truncated),
                        "info": info,
                        "action": action,
                    }
                )

            if hasattr(algorithm, "record_inference_reward"):
                algorithm.record_inference_reward(float(reward))
            obs = next_obs

        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        episode_successes.append(bool(episode_success))

    return {
        "episode_offset": int(episode_offset),
        "episode_rewards": episode_rewards,
        "episode_lengths": episode_lengths,
        "episode_successes": episode_successes,
    }


def _collect_emit_rllib_info_nodes(env: Any, seen: set[int] | None = None) -> list[Any]:
    if seen is None:
        seen = set()
    if env is None:
        return []
    identity = id(env)
    if identity in seen:
        return []
    seen.add(identity)

    nodes: list[Any] = []
    if hasattr(env, "emit_rllib_info"):
        nodes.append(env)
    for attr_name in ("env", "base_env", "_inner_adapter"):
        child = getattr(env, attr_name, None)
        if child is not None:
            nodes.extend(_collect_emit_rllib_info_nodes(child, seen))
    return nodes


def _build_parallel_evaluation_training_config(config: Dict[str, Any]) -> Dict[str, Any]:
    training_config = copy.deepcopy(config.get("training", {})) if isinstance(config, dict) else {}
    rllib_cfg = copy.deepcopy(training_config.get("rllib", {})) if isinstance(training_config.get("rllib"), dict) else {}

    # Parallel evaluation workers only need local inference. Avoid spawning extra
    # RLlib rollout workers or requesting GPUs per worker unless a future config
    # layer adds explicit support for that.
    rllib_cfg["num_env_runners"] = 0
    rllib_cfg["num_envs_per_env_runner"] = 1
    rllib_cfg["num_cpus_per_env_runner"] = 0
    rllib_cfg["num_gpus"] = 0
    rllib_cfg["num_gpus_per_env_runner"] = 0
    rllib_cfg["num_learners"] = 0
    rllib_cfg["num_gpus_per_learner"] = 0
    training_config["rllib"] = rllib_cfg
    return training_config


def _close_parallel_evaluation_worker(env, algorithm) -> None:
    algo_impl = getattr(algorithm, "algo", None)
    if algo_impl is not None and hasattr(algo_impl, "stop"):
        try:
            algo_impl.stop()
        except Exception:
            pass
    if env is not None and hasattr(env, "close"):
        try:
            env.close()
        except Exception:
            pass


def _run_parallel_evaluation_chunk(
    config: Dict[str, Any],
    env_config: Dict[str, Any],
    checkpoint_path: str,
    *,
    episode_offset: int,
    episode_count: int,
    deterministic: bool,
    evaluation_seed: Optional[int],
    callback_queue: Optional["queue.SimpleQueue[Any]"] = None,
) -> Dict[str, Any]:
    env = _instantiate_evaluation_env(config, env_config)
    algorithm = build_algorithm(_build_parallel_evaluation_training_config(config), env)
    algorithm.load({"path": checkpoint_path})

    def _capture_step_event(payload: Dict[str, Any]) -> None:
        assert callback_queue is not None
        callback_queue.put(copy.deepcopy(payload))

    try:
        return _evaluate_episode_batch(
            env,
            algorithm,
            n_episodes=episode_count,
            deterministic=deterministic,
            evaluation_seed=evaluation_seed,
            episode_offset=episode_offset,
            episode_callback=_capture_step_event if callback_queue is not None else None,
        )
    finally:
        _close_parallel_evaluation_worker(env, algorithm)


class TrainingCoordinator:
    """Coordinator that keeps the existing public API but trains via RLlib."""

    runtime_env = {}

    def __init__(self, config: Dict[str, Any]):
        self.config = copy.deepcopy(config)
        self.training_config = self.config.get("training", {})
        self.env = None
        self.algorithm = None
        self.callbacks = []
        self.logger = self._setup_logger()
        self._training_history: list[Dict[str, Any]] = []
        self._last_training_iteration = 0
        self._tensorboard_writer = None
        self._tensorboard_log_dir: Optional[Path] = None
        self._init_ray()

    def _setup_logger(self) -> logging.Logger:
        log_dir = Path(self.training_config.get("log_dir", "./logs"))
        log_dir.mkdir(parents=True, exist_ok=True)
        logger_name = f"TrainingCoordinator.{(log_dir / 'training.log').as_posix()}"
        logger = logging.getLogger(logger_name)
        logger.setLevel(logging.INFO)
        logger.propagate = False

        if not logger.handlers:
            formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

            file_handler = logging.FileHandler(log_dir / "training.log")
            file_handler.setFormatter(formatter)
            file_handler.setLevel(logging.INFO)

            console_handler = logging.StreamHandler()
            console_handler.setFormatter(formatter)
            console_handler.setLevel(logging.INFO)

            logger.addHandler(file_handler)
            logger.addHandler(console_handler)

        return logger

    def _init_ray(self):
        address = self.config.get("ray", {}).get("address")
        if not ray.is_initialized():
            rm.init_ray_connect(ray_address=address, config=self.config)

    def _legacy_env_to_config(self, env_class, env_configs):
        env_configs = env_configs or [{}]
        env_config = copy.deepcopy(env_configs[0])
        env_config["module"] = env_class.__module__
        env_config["class"] = env_class.__name__
        return env_config

    def _attach_rllib_metadata(self, env, env_config: Dict[str, Any]):
        rllib_cfg = self.training_config.get("rllib", {})
        multi_agent_training = bool(rllib_cfg.get("multi_agent", {}).get("enabled", False))

        env_name = make_rllib_env_name(env_config, multi_agent_training)
        observation_spaces = {}
        action_spaces = {}
        if hasattr(env.base_env, "observation_space_dict"):
            observation_spaces = {
                agent_id: env.base_env.observation_space_dict[agent_id]
                for agent_id in getattr(env.base_env, "agent_names", [])
            }
        if hasattr(env.base_env, "action_space_dict"):
            action_spaces = {
                agent_id: env.base_env.action_space_dict[agent_id]
                for agent_id in getattr(env.base_env, "agent_names", [])
            }

        env._rayrl_metadata = {
            "rllib_env_name": env_name,
            "rllib_env_config": copy.deepcopy(env_config),
            "rllib_multi_agent": multi_agent_training and bool(env_config.get("multi_agent_env", False)),
            "training_agent_key": env_config.get("training_agent_key"),
            "agent_ids": list(getattr(env.base_env, "agent_names", [])),
            "observation_spaces": observation_spaces,
            "action_spaces": action_spaces,
            "default_policy_id": "default_policy",
        }

    def build_env(self, env_or_config, env_configs=None):
        if isinstance(env_or_config, dict):
            env_config = copy.deepcopy(env_or_config)
        else:
            env_config = self._legacy_env_to_config(env_or_config, env_configs)

        if "runtime_extensions" not in env_config and isinstance(self.config.get("runtime_extensions"), dict):
            env_config["runtime_extensions"] = copy.deepcopy(self.config.get("runtime_extensions", {}))

        adapter_config = copy.deepcopy(env_config.get("adapter", {})) or {
            "module": "src.engine.rllib_env",
            "name": "SingleAgentRLlibAdapter",
        }
        self.env = instantiate_component(adapter_config, env_config=env_config)
        self._attach_rllib_metadata(self.env, env_config)
        return self.env

    def build_algorithm(self, algorithm_class=None, **kwargs):
        del algorithm_class
        algorithm_config = copy.deepcopy(self.training_config)
        algorithm_config.update(kwargs)
        self.algorithm = build_algorithm(algorithm_config, self.env)
        self.logger.info("Built algorithm: %s", algorithm_config.get("algorithm", "PPO"))
        return self.algorithm

    def add_callback(self, callback):
        self.callbacks.append(callback)

    def _configured_tensorboard_log_dir(self) -> Optional[Path]:
        for callback in self.callbacks:
            if isinstance(callback, TensorboardCallback) and callback.log_dir is not None:
                return Path(str(callback.log_dir)).expanduser()

        configured = self.training_config.get("tensorboard_log")
        if configured in {None, False, ""}:
            return None
        if configured is True:
            return Path(self.training_config.get("log_dir", "./logs")) / "tensorboard"
        return Path(str(configured)).expanduser()

    def _get_tensorboard_writer(self):
        if self._tensorboard_writer is not None:
            return self._tensorboard_writer

        log_dir = self._configured_tensorboard_log_dir()
        if log_dir is None:
            return None

        try:
            from torch.utils.tensorboard import SummaryWriter
        except Exception as exc:
            self.logger.warning("TensorBoard logging disabled because SummaryWriter is unavailable: %s", exc)
            return None

        log_dir.mkdir(parents=True, exist_ok=True)
        self._tensorboard_log_dir = log_dir.resolve()
        self._tensorboard_writer = SummaryWriter(log_dir=self._tensorboard_log_dir.as_posix())
        return self._tensorboard_writer

    @staticmethod
    def _write_scalar(writer, tag: str, value: Any, step: int) -> None:
        if writer is None or value is None:
            return
        try:
            writer.add_scalar(tag, float(value), int(step))
        except Exception:
            return

    @staticmethod
    def _write_text(writer, tag: str, value: Any, step: int) -> None:
        if writer is None or value is None or value == "":
            return
        try:
            if not isinstance(value, str):
                value = json.dumps(value, ensure_ascii=False, indent=2)
            writer.add_text(tag, value, int(step))
        except Exception:
            return

    def _write_training_metrics_to_tensorboard(self, metrics_row: Dict[str, Any], iteration: int) -> None:
        writer = self._get_tensorboard_writer()
        if writer is None:
            return

        scalar_map = {
            "train/reward_mean": metrics_row.get("train_reward_mean"),
            "train/reward_min": metrics_row.get("train_reward_min"),
            "train/reward_max": metrics_row.get("train_reward_max"),
            "train/episode_length_mean": metrics_row.get("train_length_mean"),
            "train/episodes_this_iter": metrics_row.get("episodes_this_iter"),
            "train/num_env_steps_sampled_lifetime": metrics_row.get("num_env_steps_sampled_lifetime"),
            "learner/entropy": metrics_row.get("entropy"),
            "learner/entropy_coeff": metrics_row.get("entropy_coeff"),
            "learner/kl": metrics_row.get("kl"),
            "learner/grad_gnorm": metrics_row.get("grad_gnorm"),
            "learner/policy_loss": metrics_row.get("policy_loss"),
            "learner/vf_loss": metrics_row.get("vf_loss"),
            "learner/vf_explained_var": metrics_row.get("vf_explained_var"),
            "learner/lr": metrics_row.get("lr"),
        }
        for tag, value in scalar_map.items():
            self._write_scalar(writer, tag, value, iteration)
        writer.flush()

    def log_evaluation_metrics(
        self,
        evaluation_result: Optional[Dict[str, Any]],
        *,
        step: Optional[int] = None,
        prefix: str = "eval",
        as_series: bool = True,
    ) -> None:
        writer = self._get_tensorboard_writer()
        if writer is None or not isinstance(evaluation_result, dict):
            return

        scalar_step = int(step or self._last_training_iteration or 0)
        if not as_series:
            summary_payload = {
                "mean_reward": evaluation_result.get("mean_reward"),
                "mean_episode_length": evaluation_result.get("mean_episode_length", evaluation_result.get("mean_length")),
                "success_rate": evaluation_result.get("success_rate"),
                "win_rate": evaluation_result.get("win_rate"),
                "num_episodes": evaluation_result.get("num_episodes"),
                "step_trace": evaluation_result.get("step_trace"),
            }
            self._write_text(writer, f"{prefix}/summary", summary_payload, scalar_step)
            writer.flush()
            return

        scalar_map = {
            f"{prefix}/mean_reward": evaluation_result.get("mean_reward"),
            f"{prefix}/mean_episode_length": evaluation_result.get("mean_episode_length", evaluation_result.get("mean_length")),
            f"{prefix}/success_rate": evaluation_result.get("success_rate"),
            f"{prefix}/win_rate": evaluation_result.get("win_rate"),
        }
        for tag, value in scalar_map.items():
            self._write_scalar(writer, tag, value, scalar_step)
        writer.flush()

    def record_training_iteration(self, result: Dict[str, Any], iteration: int) -> Dict[str, Any]:
        metrics_row = self._extract_iteration_metrics(result, iteration)
        self._last_training_iteration = int(iteration)
        self._training_history.append(metrics_row)
        self._write_training_history(self._training_history)
        self._write_training_metrics_to_tensorboard(metrics_row, iteration)
        return metrics_row

    def tensorboard_path(self) -> Optional[str]:
        if self._tensorboard_log_dir is not None:
            return self._tensorboard_log_dir.as_posix()
        log_dir = self._configured_tensorboard_log_dir()
        if log_dir is None:
            return None
        return log_dir.expanduser().resolve().as_posix()

    def training_history_path(self) -> str:
        return self._training_history_path().resolve().as_posix()

    def _training_history_path(self) -> Path:
        log_dir = Path(self.training_config.get("log_dir", "./logs"))
        log_dir.mkdir(parents=True, exist_ok=True)
        return log_dir / "training_history.json"

    @staticmethod
    def _extract_iteration_metrics(result: Dict[str, Any], iteration: int) -> Dict[str, Any]:
        env_runners = result.get("env_runners", {}) if isinstance(result, dict) else {}
        learner_stats = (
            result.get("info", {})
            .get("learner", {})
            .get("default_policy", {})
            .get("learner_stats", {})
            if isinstance(result, dict)
            else {}
        )
        return {
            "iteration": int(iteration),
            "train_reward_mean": env_runners.get("episode_return_mean"),
            "train_reward_min": env_runners.get("episode_return_min"),
            "train_reward_max": env_runners.get("episode_return_max"),
            "train_length_mean": env_runners.get("episode_len_mean"),
            "episodes_this_iter": env_runners.get("episodes_this_iter"),
            "num_env_steps_sampled_lifetime": result.get("num_env_steps_sampled_lifetime")
            if isinstance(result, dict)
            else None,
            "entropy": learner_stats.get("entropy"),
            "entropy_coeff": learner_stats.get("entropy_coeff"),
            "kl": learner_stats.get("kl"),
            "grad_gnorm": learner_stats.get("grad_gnorm"),
            "policy_loss": learner_stats.get("policy_loss"),
            "vf_loss": learner_stats.get("vf_loss"),
            "vf_explained_var": learner_stats.get("vf_explained_var"),
            "lr": learner_stats.get("cur_lr"),
        }

    def _write_training_history(self, history: list[Dict[str, Any]]) -> None:
        path = self._training_history_path()
        path.write_text(json.dumps(history, indent=2))

    def _best_checkpoint_settings(self) -> Optional[Dict[str, Any]]:
        metric = self.training_config.get("best_checkpoint_metric")
        if not metric:
            return None

        try:
            eval_interval = int(self.training_config.get("best_checkpoint_eval_interval", 0) or 0)
        except (TypeError, ValueError):
            eval_interval = 0
        if eval_interval <= 0:
            return None

        mode = str(self.training_config.get("best_checkpoint_mode", "max")).lower()
        if mode not in {"max", "min"}:
            mode = "max"

        checkpoint_dir = Path(self.training_config.get("checkpoint_dir", "./checkpoints"))
        best_path = Path(
            str(self.training_config.get("best_checkpoint_path", checkpoint_dir / "_best_eval" / "model.zip"))
        )
        num_episodes = int(
            self.training_config.get(
                "best_checkpoint_num_episodes",
                self.training_config.get("n_eval_episodes", 10),
            )
        )
        return {
            "metric": str(metric),
            "mode": mode,
            "eval_interval": eval_interval,
            "num_episodes": max(1, num_episodes),
            "restore_best": bool(self.training_config.get("restore_best_checkpoint_after_training", True)),
            "path": best_path,
        }

    def _evaluation_parallelism_settings(self) -> Dict[str, Any]:
        parallelism = self.config.get("parallelism", {}) if isinstance(self.config.get("parallelism"), dict) else {}
        raw = parallelism.get("evaluation_parallelism")
        if raw is None:
            return {"mode": "serial", "num_workers": 1}
        if isinstance(raw, dict):
            mode = str(raw.get("mode", "threads")).strip().lower() or "threads"
            num_workers = int(raw.get("num_workers", raw.get("workers", 1)) or 1)
            return {"mode": mode, "num_workers": max(1, num_workers)}
        return {"mode": "threads", "num_workers": max(1, int(raw))}

    def _can_parallel_evaluate(self, episode_callback=None) -> bool:
        settings = self._evaluation_parallelism_settings()
        if settings["num_workers"] <= 1:
            return False
        if settings["mode"] in {"serial", "off", "disabled", "none"}:
            return False
        env_metadata = getattr(self.env, "_rayrl_metadata", {}) if self.env is not None else {}
        if not isinstance(env_metadata.get("rllib_env_config"), dict):
            self.logger.info("evaluation_parallelism disabled because environment metadata is unavailable")
            return False
        if not isinstance(self.training_config, dict) or not (
            self.training_config.get("module") and (self.training_config.get("name") or self.training_config.get("class"))
        ):
            self.logger.info("evaluation_parallelism disabled because training component config is incomplete")
            return False
        if not hasattr(self.algorithm, "save"):
            self.logger.info("evaluation_parallelism disabled because algorithm does not support save/load")
            return False
        return True

    @staticmethod
    def _aggregate_evaluation_batches(batch_results: list[Dict[str, Any]]) -> Dict[str, Any]:
        ordered = sorted(batch_results, key=lambda item: int(item.get("episode_offset", 0)))
        episode_rewards = []
        episode_lengths = []
        episode_successes = []
        for batch in ordered:
            episode_rewards.extend(float(value) for value in batch.get("episode_rewards", []))
            episode_lengths.extend(int(value) for value in batch.get("episode_lengths", []))
            episode_successes.extend(bool(value) for value in batch.get("episode_successes", []))
        return {
            "mean_reward": float(np.mean(episode_rewards)) if episode_rewards else 0.0,
            "std_reward": float(np.std(episode_rewards)) if episode_rewards else 0.0,
            "mean_length": float(np.mean(episode_lengths)) if episode_lengths else 0.0,
            "std_length": float(np.std(episode_lengths)) if episode_lengths else 0.0,
            "episode_rewards": episode_rewards,
            "episode_lengths": episode_lengths,
            "success_rate": float(np.mean(episode_successes)) if episode_successes else 0.0,
            "win_rate": float(np.mean(episode_successes)) if episode_successes else 0.0,
            "episode_successes": episode_successes,
            "num_episodes": len(episode_rewards),
        }

    @staticmethod
    def _start_parallel_callback_dispatcher(
        episode_callback=None,
    ) -> tuple["queue.SimpleQueue[Any]", threading.Thread, Dict[str, Any]]:
        callback_queue: "queue.SimpleQueue[Any]" = queue.SimpleQueue()
        state: Dict[str, Any] = {"error": None}

        def _dispatch() -> None:
            while True:
                payload = callback_queue.get()
                if payload is _PARALLEL_CALLBACK_STOP:
                    return
                if state["error"] is not None:
                    continue
                try:
                    episode_callback(payload)
                except Exception as exc:  # pragma: no cover - defensive path
                    state["error"] = exc

        dispatcher = threading.Thread(
            target=_dispatch,
            name="rayexp-eval-callback-dispatcher",
            daemon=True,
        )
        dispatcher.start()
        return callback_queue, dispatcher, state

    def _run_parallel_evaluation(
        self,
        *,
        n_episodes: int,
        deterministic: bool,
        evaluation_seed: Optional[int],
        episode_callback=None,
    ) -> Dict[str, Any]:
        settings = self._evaluation_parallelism_settings()
        if settings["mode"] not in {"thread", "threads", "local_thread", "local_threads"}:
            raise ValueError(
                "parallelism.evaluation_parallelism.mode currently only supports one of: "
                "thread, threads, local_thread, local_threads"
            )
        worker_count = min(max(1, settings["num_workers"]), max(1, n_episodes))
        episodes_per_worker = max(1, math.ceil(n_episodes / worker_count))
        env_metadata = getattr(self.env, "_rayrl_metadata", {}) if self.env is not None else {}
        env_config = copy.deepcopy(env_metadata.get("rllib_env_config", {}))
        batch_results = []
        callback_queue = None
        callback_dispatcher = None
        callback_state: Dict[str, Any] | None = None

        if episode_callback is not None:
            callback_queue, callback_dispatcher, callback_state = self._start_parallel_callback_dispatcher(
                episode_callback=episode_callback
            )

        try:
            with tempfile.TemporaryDirectory(prefix="rayexp_eval_parallel_") as temp_dir:
                checkpoint_path = Path(temp_dir) / "model.zip"
                self.save_model(checkpoint_path.as_posix())

                with ThreadPoolExecutor(max_workers=worker_count) as executor:
                    futures = []
                    for worker_index in range(worker_count):
                        episode_offset = worker_index * episodes_per_worker
                        if episode_offset >= n_episodes:
                            break
                        episode_count = min(episodes_per_worker, n_episodes - episode_offset)
                        futures.append(
                            executor.submit(
                                _run_parallel_evaluation_chunk,
                                copy.deepcopy(self.config),
                                copy.deepcopy(env_config),
                                checkpoint_path.as_posix(),
                                episode_offset=episode_offset,
                                episode_count=episode_count,
                                deterministic=deterministic,
                                evaluation_seed=evaluation_seed,
                                callback_queue=callback_queue,
                            )
                        )
                    for future in futures:
                        batch_results.append(future.result())
        finally:
            if callback_queue is not None and callback_dispatcher is not None:
                callback_queue.put(_PARALLEL_CALLBACK_STOP)
                callback_dispatcher.join()

        if callback_state is not None and callback_state.get("error") is not None:
            raise callback_state["error"]
        self.logger.info(
            "Completed parallel evaluation: episodes=%s workers=%s mode=%s",
            n_episodes,
            worker_count,
            settings["mode"],
        )
        return self._aggregate_evaluation_batches(batch_results)

    @staticmethod
    def _metric_is_better(candidate: float, best_value: Optional[float], mode: str) -> bool:
        if best_value is None:
            return True
        if mode == "min":
            return candidate < best_value
        return candidate > best_value

    def train(self):
        if self.env is None:
            raise ValueError("Environment not built. Call build_env() first.")
        if self.algorithm is None:
            self.build_algorithm()

        self.logger.info("Starting RLlib training")
        best_cfg = self._best_checkpoint_settings()
        supports_iteration_loop = hasattr(self.algorithm, "train_iteration") and hasattr(
            self.algorithm,
            "get_training_iterations",
        )
        if not supports_iteration_loop:
            result = self.algorithm.train(self.training_config)
            self.logger.info("RLlib training completed")
            return bool(result)

        training_iterations = int(self.algorithm.get_training_iterations(self.training_config))
        best_metric = None
        best_iteration = None
        best_path = Path(best_cfg["path"]) if best_cfg else None
        if best_path is not None:
            best_path.parent.mkdir(parents=True, exist_ok=True)

        for iteration in range(1, training_iterations + 1):
            train_result = self.algorithm.train_iteration()
            metrics_row = self.record_training_iteration(train_result, iteration)
            should_evaluate = bool(best_cfg) and (
                iteration % int(best_cfg["eval_interval"]) == 0 or iteration == training_iterations
            )
            if not should_evaluate:
                continue

            evaluation = self.evaluate(n_episodes=int(best_cfg["num_episodes"]))
            self.log_evaluation_metrics(evaluation, step=iteration)
            metric_value = evaluation.get(best_cfg["metric"])
            metrics_row["evaluation"] = {
                "metric": best_cfg["metric"],
                "metric_value": metric_value,
                "win_rate": evaluation.get("win_rate"),
                "mean_length": evaluation.get("mean_length"),
                "mean_reward": evaluation.get("mean_reward"),
            }
            self._write_training_history(self._training_history)
            if metric_value is None:
                self.logger.warning(
                    "Best-checkpoint metric '%s' is missing from evaluation output at iteration %s",
                    best_cfg["metric"],
                    iteration,
                )
                continue

            candidate_value = float(metric_value)
            self.logger.info(
                "Best-checkpoint evaluation iteration=%s metric=%s value=%.6f",
                iteration,
                best_cfg["metric"],
                candidate_value,
            )
            if self._metric_is_better(candidate_value, best_metric, str(best_cfg["mode"])):
                assert best_path is not None
                self.save_model(best_path.as_posix())
                best_metric = candidate_value
                best_iteration = iteration
                self.logger.info(
                    "Updated best checkpoint: iteration=%s metric=%s value=%.6f path=%s",
                    iteration,
                    best_cfg["metric"],
                    candidate_value,
                    best_path,
                )

        if best_cfg and best_metric is not None and bool(best_cfg["restore_best"]):
            assert best_path is not None
            self.load_model(best_path.as_posix())
            self.logger.info(
                "Restored best checkpoint: iteration=%s metric=%s value=%.6f",
                best_iteration,
                best_cfg["metric"],
                best_metric,
            )
        result = True
        self.logger.info("RLlib training completed")
        return bool(result)

    def evaluate(self, n_episodes: Optional[int] = None, episode_callback=None):
        if self.env is None:
            raise ValueError("Environment not built. Call build_env() first.")
        if self.algorithm is None:
            raise ValueError("Algorithm not trained. Call train() or load_model() first.")

        n_episodes = int(n_episodes or self.training_config.get("n_eval_episodes", 10))
        deterministic = bool(self.training_config.get("deterministic_eval", True))
        evaluation_seed = self.training_config.get("evaluation_seed")
        if evaluation_seed is not None:
            evaluation_seed = int(evaluation_seed)

        if self._can_parallel_evaluate(episode_callback):
            return self._run_parallel_evaluation(
                n_episodes=n_episodes,
                deterministic=deterministic,
                evaluation_seed=evaluation_seed,
                episode_callback=episode_callback,
            )

        emit_info_nodes = _collect_emit_rllib_info_nodes(self.env)
        previous_emit_info = {id(node): bool(getattr(node, "emit_rllib_info", False)) for node in emit_info_nodes}
        for node in emit_info_nodes:
            node.emit_rllib_info = True
        try:
            serial_result = _evaluate_episode_batch(
                self.env,
                self.algorithm,
                n_episodes=n_episodes,
                deterministic=deterministic,
                evaluation_seed=evaluation_seed,
                episode_offset=0,
                episode_callback=episode_callback,
            )
        finally:
            for node in emit_info_nodes:
                node.emit_rllib_info = previous_emit_info.get(id(node), False)
        return self._aggregate_evaluation_batches([serial_result])

    def save_model(self, path: Optional[str] = None):
        if self.algorithm is None:
            raise ValueError("No model to save")
        model_path = path or f"{self.training_config.get('checkpoint_dir', './checkpoints')}/model.zip"
        self.algorithm.save({"path": model_path})
        self.logger.info("Model saved to %s", model_path)

    def load_model(self, path: str):
        if self.algorithm is None:
            self.build_algorithm()
        self.algorithm.load({"path": path})
        self.logger.info("Model loaded from %s", path)

    def close(self):
        if self.algorithm is not None:
            algo_impl = getattr(self.algorithm, "algo", None)
            if algo_impl is not None and hasattr(algo_impl, "stop"):
                try:
                    algo_impl.stop()
                except Exception:
                    pass
            close_method = getattr(self.algorithm, "close", None)
            if callable(close_method):
                try:
                    close_method()
                except Exception:
                    pass
            self.algorithm = None
        if self._tensorboard_writer is not None:
            try:
                self._tensorboard_writer.flush()
                self._tensorboard_writer.close()
            except Exception:
                pass
            finally:
                self._tensorboard_writer = None
        if self.env is not None and hasattr(self.env, "close"):
            self.env.close()
        self.logger.info("Training coordinator closed")


class TensorboardCallback:
    """Compatibility shim for the pre-RLlib callback API."""

    def __init__(self, log_dir: Optional[str] = None, verbose=0):
        self.log_dir = log_dir
        self.verbose = verbose


class CheckpointCallback:
    """Compatibility shim for the pre-RLlib callback API."""

    def __init__(self, save_freq: int, save_path: str, verbose=0):
        self.save_freq = save_freq
        self.save_path = save_path
        self.verbose = verbose
