import copy
import math
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import gymnasium as gym
import numpy as np

from src.define.rl_alg import RLAlgorithm
from src.engine.rllib_env import RLlibMultiAgentAdapter, SingleAgentRLlibAdapter
from src.engine.rllib_env import make_rllib_env_name


_RLLIB_ENV_REGISTRY_LOCK = threading.RLock()


def _build_strip_infos_callback():
    try:
        from ray.rllib.callbacks.callbacks import RLlibCallback
        from ray.rllib.policy.sample_batch import SampleBatch
    except Exception:
        return None

    class _StripInfosCallback(RLlibCallback):
        def on_postprocess_trajectory(
            self,
            *,
            worker,
            episode,
            agent_id,
            policy_id,
            policies,
            postprocessed_batch,
            original_batches,
            **kwargs,
        ) -> None:
            postprocessed_batch.pop(SampleBatch.INFOS, None)

    return _StripInfosCallback


def _ensure_rllib():
    try:
        from ray.tune.registry import register_env
        from ray.rllib.algorithms.dqn import DQNConfig
        from ray.rllib.algorithms.ppo import PPOConfig
        from ray.rllib.algorithms.sac import SACConfig
    except Exception as exc:  # pragma: no cover - depends on local env installation.
        raise RuntimeError(
            "RLlib is not available. Install Ray RLlib dependencies first, for example "
            "by adding `ray[rllib]` or `dm-tree` to the environment."
        ) from exc

    return register_env, {"PPO": PPOConfig, "DQN": DQNConfig, "SAC": SACConfig}


def _infer_batch_size(config: Dict[str, object]) -> int:
    if config.get("train_batch_size"):
        return int(config["train_batch_size"])
    n_steps = int(config.get("n_steps", 200))
    n_envs = int(config.get("num_env_runners", config.get("n_envs", config.get("num_envs", 1))))
    return max(1, n_steps * max(1, n_envs))


def _infer_training_iterations(config: Dict[str, object]) -> int:
    train_batch_size = int(config.get("rllib", {}).get("train_batch_size", _infer_batch_size(config)))
    total_timesteps = int(config.get("total_timesteps", train_batch_size))
    return max(1, math.ceil(total_timesteps / max(1, train_batch_size)))


def _normalize_policy_mapping(agent_id: str, training_agent_key: Optional[str], shared_policy: bool) -> str:
    if shared_policy:
        return "shared_policy"
    if training_agent_key and agent_id == training_agent_key:
        return "train_policy"
    return f"policy_{agent_id}"


def _is_schedule(value: Any) -> bool:
    return isinstance(value, list)


def _copy_if_mapping(value: Any) -> Optional[Dict[str, Any]]:
    if isinstance(value, dict) and value:
        return dict(value)
    return None


def _set_if_present(target: Dict[str, Any], key: str, value: Any) -> None:
    if value is not None:
        target[key] = value


def _setdefault_copy(target: Dict[str, Any], key: str, value: Any) -> None:
    if key not in target:
        target[key] = copy.deepcopy(value)


def _algorithm_default_config(algorithm_name: str):
    try:
        _, supported = _ensure_rllib()
        config_cls = supported[str(algorithm_name or "PPO").upper()]
        return config_cls()
    except Exception:
        return None


def _build_algorithm_training_kwargs(
    algorithm_name: str,
    *,
    training_config: Dict[str, Any],
    train_batch_size: int,
    num_epochs: int,
    minibatch_size: int,
    lr: float,
    gamma: float,
    grad_clip: Any,
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "gamma": gamma,
        "train_batch_size": train_batch_size,
    }
    _set_if_present(kwargs, "grad_clip", grad_clip)

    if algorithm_name != "SAC":
        kwargs["lr"] = lr

    if algorithm_name == "PPO":
        kwargs["num_epochs"] = num_epochs
        kwargs["minibatch_size"] = minibatch_size
        _set_if_present(kwargs, "use_critic", training_config.get("use_critic"))
        _set_if_present(kwargs, "use_gae", training_config.get("use_gae"))
        _set_if_present(kwargs, "lambda_", training_config.get("gae_lambda"))
        _set_if_present(kwargs, "use_kl_loss", training_config.get("use_kl_loss"))
        _set_if_present(kwargs, "kl_coeff", training_config.get("kl_coeff"))
        _set_if_present(kwargs, "kl_target", training_config.get("kl_target"))
        _set_if_present(kwargs, "entropy_coeff", training_config.get("ent_coef"))
        if _is_schedule(training_config.get("entropy_coeff_schedule")):
            kwargs["entropy_coeff_schedule"] = training_config["entropy_coeff_schedule"]
        _set_if_present(kwargs, "vf_loss_coeff", training_config.get("vf_coef"))
        _set_if_present(kwargs, "clip_param", training_config.get("clip_range"))
        _set_if_present(kwargs, "vf_clip_param", training_config.get("vf_clip_param"))
        if _is_schedule(training_config.get("lr_schedule")):
            kwargs["lr_schedule"] = training_config["lr_schedule"]
        return kwargs

    if algorithm_name == "DQN":
        if _is_schedule(training_config.get("lr_schedule")):
            kwargs["lr_schedule"] = training_config["lr_schedule"]
        _set_if_present(kwargs, "target_network_update_freq", training_config.get("target_network_update_freq"))
        _set_if_present(kwargs, "replay_buffer_config", _copy_if_mapping(training_config.get("replay_buffer_config")))
        _set_if_present(kwargs, "store_buffer_in_checkpoints", training_config.get("store_buffer_in_checkpoints"))
        _set_if_present(kwargs, "epsilon", training_config.get("epsilon"))
        _set_if_present(kwargs, "adam_epsilon", training_config.get("adam_epsilon"))
        _set_if_present(
            kwargs,
            "num_steps_sampled_before_learning_starts",
            training_config.get("num_steps_sampled_before_learning_starts"),
        )
        _set_if_present(kwargs, "tau", training_config.get("tau"))
        _set_if_present(kwargs, "num_atoms", training_config.get("num_atoms"))
        _set_if_present(kwargs, "v_min", training_config.get("v_min"))
        _set_if_present(kwargs, "v_max", training_config.get("v_max"))
        _set_if_present(kwargs, "noisy", training_config.get("noisy"))
        _set_if_present(kwargs, "sigma0", training_config.get("sigma0"))
        _set_if_present(kwargs, "dueling", training_config.get("dueling"))
        _set_if_present(kwargs, "double_q", training_config.get("double_q"))
        _set_if_present(kwargs, "n_step", training_config.get("n_step"))
        _set_if_present(kwargs, "training_intensity", training_config.get("training_intensity"))
        _set_if_present(kwargs, "td_error_loss_fn", training_config.get("td_error_loss_fn"))
        _set_if_present(
            kwargs,
            "categorical_distribution_temperature",
            training_config.get("categorical_distribution_temperature"),
        )
        return kwargs

    if algorithm_name == "SAC":
        shared_lr = training_config.get("learning_rate")
        _set_if_present(kwargs, "twin_q", training_config.get("twin_q"))
        _set_if_present(kwargs, "q_model_config", _copy_if_mapping(training_config.get("q_model_config")))
        _set_if_present(kwargs, "policy_model_config", _copy_if_mapping(training_config.get("policy_model_config")))
        _set_if_present(kwargs, "tau", training_config.get("tau"))
        _set_if_present(kwargs, "initial_alpha", training_config.get("initial_alpha"))
        _set_if_present(kwargs, "target_entropy", training_config.get("target_entropy"))
        _set_if_present(kwargs, "n_step", training_config.get("n_step"))
        _set_if_present(kwargs, "store_buffer_in_checkpoints", training_config.get("store_buffer_in_checkpoints"))
        _set_if_present(kwargs, "replay_buffer_config", _copy_if_mapping(training_config.get("replay_buffer_config")))
        _set_if_present(kwargs, "training_intensity", training_config.get("training_intensity"))
        _set_if_present(kwargs, "clip_actions", training_config.get("clip_actions"))
        _set_if_present(kwargs, "optimization_config", _copy_if_mapping(training_config.get("optimization_config")))
        _set_if_present(kwargs, "actor_lr", training_config.get("actor_lr", shared_lr))
        _set_if_present(kwargs, "critic_lr", training_config.get("critic_lr", shared_lr))
        _set_if_present(kwargs, "alpha_lr", training_config.get("alpha_lr", shared_lr))
        _set_if_present(kwargs, "target_network_update_freq", training_config.get("target_network_update_freq"))
        _set_if_present(
            kwargs,
            "num_steps_sampled_before_learning_starts",
            training_config.get("num_steps_sampled_before_learning_starts"),
        )
        return kwargs

    return kwargs


def build_rllib_effective_training_view(
    training_config: Dict[str, Any],
    *,
    env_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    effective = copy.deepcopy(training_config or {})
    env_cfg = env_config or {}
    algorithm_name = str(effective.get("algorithm", "PPO")).upper()
    default_config = _algorithm_default_config(algorithm_name)

    rllib_cfg = effective.setdefault("rllib", {})
    framework = str(effective.get("framework", rllib_cfg.get("framework", "torch")))
    effective.setdefault("framework", framework)
    if "seed" in rllib_cfg and "seed" not in effective:
        effective["seed"] = rllib_cfg.get("seed")
    if "evaluation_seed" not in effective and effective.get("seed") is not None:
        effective["evaluation_seed"] = effective.get("seed")

    if algorithm_name != "SAC":
        _setdefault_copy(effective, "learning_rate", getattr(default_config, "lr", 3e-4) if default_config is not None else 3e-4)
    _setdefault_copy(effective, "gamma", getattr(default_config, "gamma", 0.99) if default_config is not None else 0.99)
    _setdefault_copy(effective, "max_grad_norm", getattr(default_config, "grad_clip", None) if default_config is not None else None)

    if "n_envs" not in effective:
        effective["n_envs"] = int(effective.get("num_envs", rllib_cfg.get("num_env_runners", 1)))
    if "num_envs" not in effective:
        effective["num_envs"] = int(effective.get("n_envs", 1))

    _setdefault_copy(rllib_cfg, "disable_env_checking", True)
    _setdefault_copy(rllib_cfg, "num_env_runners", int(effective.get("n_envs", effective.get("num_envs", 1))))
    _setdefault_copy(rllib_cfg, "num_envs_per_env_runner", 1)
    _setdefault_copy(rllib_cfg, "num_cpus_per_env_runner", 1)
    _setdefault_copy(rllib_cfg, "num_gpus_per_env_runner", 0)
    _setdefault_copy(rllib_cfg, "num_learners", 0)
    _setdefault_copy(rllib_cfg, "num_gpus_per_learner", 0)
    _setdefault_copy(rllib_cfg, "rollout_fragment_length", effective.get("n_steps", "auto"))
    _setdefault_copy(rllib_cfg, "model", {})
    _setdefault_copy(rllib_cfg, "explore", True)
    _setdefault_copy(rllib_cfg, "exploration_config", {})

    if algorithm_name == "PPO":
        _setdefault_copy(effective, "use_critic", getattr(default_config, "use_critic", True) if default_config is not None else True)
        _setdefault_copy(effective, "use_gae", getattr(default_config, "use_gae", True) if default_config is not None else True)
        _setdefault_copy(effective, "gae_lambda", getattr(default_config, "lambda_", 1.0) if default_config is not None else 1.0)
        _setdefault_copy(effective, "use_kl_loss", getattr(default_config, "use_kl_loss", True) if default_config is not None else True)
        _setdefault_copy(effective, "kl_coeff", getattr(default_config, "kl_coeff", 0.2) if default_config is not None else 0.2)
        _setdefault_copy(effective, "kl_target", getattr(default_config, "kl_target", 0.01) if default_config is not None else 0.01)
        _setdefault_copy(effective, "ent_coef", getattr(default_config, "entropy_coeff", 0.0) if default_config is not None else 0.0)
        _setdefault_copy(
            effective,
            "entropy_coeff_schedule",
            getattr(default_config, "entropy_coeff_schedule", None) if default_config is not None else None,
        )
        _setdefault_copy(effective, "vf_coef", getattr(default_config, "vf_loss_coeff", 1.0) if default_config is not None else 1.0)
        _setdefault_copy(effective, "vf_clip_param", getattr(default_config, "vf_clip_param", 10.0) if default_config is not None else 10.0)
        _setdefault_copy(effective, "n_epochs", getattr(default_config, "num_epochs", 30) if default_config is not None else 30)
        _setdefault_copy(effective, "batch_size", getattr(default_config, "minibatch_size", 128) if default_config is not None else 128)
        _setdefault_copy(effective, "clip_range", getattr(default_config, "clip_param", 0.3) if default_config is not None else 0.3)
        _setdefault_copy(
            rllib_cfg,
            "minibatch_size",
            int(effective.get("batch_size", getattr(default_config, "minibatch_size", 128) if default_config is not None else 128)),
        )
    elif algorithm_name == "DQN":
        _setdefault_copy(effective, "lr_schedule", getattr(default_config, "lr_schedule", None) if default_config is not None else None)
        _setdefault_copy(
            effective,
            "adam_epsilon",
            getattr(default_config, "adam_epsilon", 1.0e-8) if default_config is not None else 1.0e-8,
        )
        _setdefault_copy(
            effective,
            "target_network_update_freq",
            getattr(default_config, "target_network_update_freq", 500) if default_config is not None else 500,
        )
        _setdefault_copy(
            effective,
            "num_steps_sampled_before_learning_starts",
            getattr(default_config, "num_steps_sampled_before_learning_starts", 1000) if default_config is not None else 1000,
        )
        _setdefault_copy(effective, "tau", getattr(default_config, "tau", 1.0) if default_config is not None else 1.0)
        _setdefault_copy(effective, "num_atoms", getattr(default_config, "num_atoms", 1) if default_config is not None else 1)
        _setdefault_copy(effective, "v_min", getattr(default_config, "v_min", -10.0) if default_config is not None else -10.0)
        _setdefault_copy(effective, "v_max", getattr(default_config, "v_max", 10.0) if default_config is not None else 10.0)
        _setdefault_copy(effective, "noisy", getattr(default_config, "noisy", False) if default_config is not None else False)
        _setdefault_copy(effective, "sigma0", getattr(default_config, "sigma0", 0.5) if default_config is not None else 0.5)
        _setdefault_copy(effective, "dueling", getattr(default_config, "dueling", True) if default_config is not None else True)
        _setdefault_copy(effective, "double_q", getattr(default_config, "double_q", True) if default_config is not None else True)
        _setdefault_copy(effective, "n_step", getattr(default_config, "n_step", 1) if default_config is not None else 1)
        _setdefault_copy(effective, "training_intensity", getattr(default_config, "training_intensity", None) if default_config is not None else None)
        _setdefault_copy(
            effective,
            "td_error_loss_fn",
            getattr(default_config, "td_error_loss_fn", "huber") if default_config is not None else "huber",
        )
        _setdefault_copy(
            effective,
            "categorical_distribution_temperature",
            getattr(default_config, "categorical_distribution_temperature", 1.0) if default_config is not None else 1.0,
        )
        _setdefault_copy(
            effective,
            "store_buffer_in_checkpoints",
            getattr(default_config, "store_buffer_in_checkpoints", False) if default_config is not None else False,
        )
        _setdefault_copy(
            effective,
            "replay_buffer_config",
            getattr(default_config, "replay_buffer_config", {"type": "PrioritizedEpisodeReplayBuffer", "capacity": 50000, "alpha": 0.6, "beta": 0.4})
            if default_config is not None
            else {"type": "PrioritizedEpisodeReplayBuffer", "capacity": 50000, "alpha": 0.6, "beta": 0.4},
        )
    elif algorithm_name == "SAC":
        _setdefault_copy(effective, "twin_q", getattr(default_config, "twin_q", True) if default_config is not None else True)
        _setdefault_copy(effective, "tau", getattr(default_config, "tau", 0.005) if default_config is not None else 0.005)
        _setdefault_copy(
            effective,
            "initial_alpha",
            getattr(default_config, "initial_alpha", 1.0) if default_config is not None else 1.0,
        )
        _setdefault_copy(
            effective,
            "target_entropy",
            getattr(default_config, "target_entropy", "auto") if default_config is not None else "auto",
        )
        _setdefault_copy(effective, "n_step", getattr(default_config, "n_step", 1) if default_config is not None else 1)
        _setdefault_copy(
            effective,
            "store_buffer_in_checkpoints",
            getattr(default_config, "store_buffer_in_checkpoints", False) if default_config is not None else False,
        )
        _setdefault_copy(effective, "training_intensity", getattr(default_config, "training_intensity", None) if default_config is not None else None)
        _setdefault_copy(effective, "clip_actions", getattr(default_config, "clip_actions", False) if default_config is not None else False)
        _setdefault_copy(effective, "actor_lr", getattr(default_config, "actor_lr", 3.0e-5) if default_config is not None else 3.0e-5)
        _setdefault_copy(effective, "critic_lr", getattr(default_config, "critic_lr", 3.0e-4) if default_config is not None else 3.0e-4)
        _setdefault_copy(effective, "alpha_lr", getattr(default_config, "alpha_lr", 3.0e-4) if default_config is not None else 3.0e-4)
        _setdefault_copy(
            effective,
            "target_network_update_freq",
            getattr(default_config, "target_network_update_freq", 0) if default_config is not None else 0,
        )
        _setdefault_copy(
            effective,
            "num_steps_sampled_before_learning_starts",
            getattr(default_config, "num_steps_sampled_before_learning_starts", 1500) if default_config is not None else 1500,
        )
        _setdefault_copy(
            effective,
            "replay_buffer_config",
            getattr(default_config, "replay_buffer_config", {"type": "PrioritizedEpisodeReplayBuffer", "capacity": 1000000, "alpha": 0.6, "beta": 0.4})
            if default_config is not None
            else {"type": "PrioritizedEpisodeReplayBuffer", "capacity": 1000000, "alpha": 0.6, "beta": 0.4},
        )
        _setdefault_copy(
            effective,
            "q_model_config",
            getattr(default_config, "q_model_config", {"fcnet_hiddens": [256, 256], "fcnet_activation": "relu"})
            if default_config is not None
            else {"fcnet_hiddens": [256, 256], "fcnet_activation": "relu"},
        )
        _setdefault_copy(
            effective,
            "policy_model_config",
            getattr(default_config, "policy_model_config", {"fcnet_hiddens": [256, 256], "fcnet_activation": "relu"})
            if default_config is not None
            else {"fcnet_hiddens": [256, 256], "fcnet_activation": "relu"},
        )

    _setdefault_copy(rllib_cfg, "train_batch_size", _infer_batch_size(effective))
    if algorithm_name == "PPO":
        _setdefault_copy(
            rllib_cfg,
            "minibatch_size",
            int(effective.get("batch_size", getattr(default_config, "minibatch_size", 128) if default_config is not None else 128)),
        )

    ma_cfg = rllib_cfg.setdefault("multi_agent", {})
    multi_agent_enabled = bool(ma_cfg.get("enabled", env_cfg.get("multi_agent_env", False)))
    _setdefault_copy(ma_cfg, "enabled", multi_agent_enabled)
    _setdefault_copy(ma_cfg, "shared_policy", True)
    _setdefault_copy(ma_cfg, "count_steps_by", "env_steps")
    if "policies_to_train" not in ma_cfg:
        if not multi_agent_enabled:
            ma_cfg["policies_to_train"] = []
        elif bool(ma_cfg.get("shared_policy", True)):
            ma_cfg["policies_to_train"] = ["shared_policy"]
        elif env_cfg.get("training_agent_key"):
            ma_cfg["policies_to_train"] = ["train_policy"]
        else:
            ma_cfg["policies_to_train"] = []

    num_epochs = int(effective.get("n_epochs", getattr(default_config, "num_epochs", 10) if default_config is not None else 10))
    minibatch_size = int(rllib_cfg.get("minibatch_size", effective.get("batch_size", getattr(default_config, "minibatch_size", 128) if default_config is not None else 128)))
    lr = float(effective.get("learning_rate", getattr(default_config, "lr", 3e-4) if default_config is not None and getattr(default_config, "lr", None) is not None else 3e-4))
    gamma = float(effective.get("gamma", getattr(default_config, "gamma", 0.99) if default_config is not None else 0.99))
    grad_clip = effective.get("max_grad_norm")
    train_batch_size = int(rllib_cfg.get("train_batch_size", _infer_batch_size(effective)))
    training_kwargs = _build_algorithm_training_kwargs(
        algorithm_name,
        training_config=effective,
        train_batch_size=train_batch_size,
        num_epochs=num_epochs,
        minibatch_size=minibatch_size,
        lr=lr,
        gamma=gamma,
        grad_clip=grad_clip,
    )
    resolved_runtime = {
        "training": {
            "algorithm": algorithm_name,
            "framework": framework,
            "seed": effective.get("seed"),
            "evaluation_seed": effective.get("evaluation_seed"),
            "num_env_runners": int(rllib_cfg.get("num_env_runners", 0)),
            "num_envs_per_env_runner": int(rllib_cfg.get("num_envs_per_env_runner", 1)),
            "rollout_fragment_length": rllib_cfg.get("rollout_fragment_length"),
            "train_batch_size": train_batch_size,
            "minibatch_size": int(rllib_cfg.get("minibatch_size", minibatch_size)) if algorithm_name == "PPO" else None,
            "num_epochs": num_epochs if algorithm_name == "PPO" else None,
            "num_learners": int(rllib_cfg.get("num_learners", 0)),
            "num_gpus_per_learner": float(rllib_cfg.get("num_gpus_per_learner", 0)),
            "disable_env_checking": bool(rllib_cfg.get("disable_env_checking", True)),
            "explore": bool(rllib_cfg.get("explore", True)),
            "exploration_config": copy.deepcopy(rllib_cfg.get("exploration_config", {})),
            "multi_agent": {
                "enabled": bool(ma_cfg.get("enabled", False)),
                "shared_policy": bool(ma_cfg.get("shared_policy", True)),
                "policies_to_train": copy.deepcopy(ma_cfg.get("policies_to_train", [])),
                "count_steps_by": ma_cfg.get("count_steps_by", "env_steps"),
            },
            "training_kwargs": training_kwargs,
        }
    }
    return {
        "effective_training_config": effective,
        "resolved_runtime": resolved_runtime,
    }


class RLlibRL(RLAlgorithm):
    def __init__(self, **kwargs):
        self.config = dict(kwargs)
        self.env = self.config.get("env")
        if self.env is None:
            raise ValueError("RLlibRL requires `env` to be provided")

        metadata = getattr(self.env, "_rayrl_metadata", None)
        if metadata is None:
            metadata = self._build_inference_metadata()
            self.env._rayrl_metadata = metadata

        self.metadata = metadata
        self.algo = None
        self.algorithm_name = str(self.config.get("algorithm", "PPO")).upper()
        self.default_policy_id = metadata.get("default_policy_id", "default_policy")
        self._inference_state = None
        self._prev_action = None
        self._prev_reward = 0.0

    def _uses_new_api_stack(self) -> bool:
        return bool(self.config.get("rllib", {}).get("use_new_api_stack", False))

    def _uses_recurrent_inference(self) -> bool:
        model_cfg = self.config.get("rllib", {}).get("model", {})
        return bool(isinstance(model_cfg, dict) and model_cfg.get("use_lstm", False))

    @staticmethod
    def _zero_like_action(value: Any):
        if isinstance(value, np.ndarray):
            return np.zeros_like(value)
        if isinstance(value, dict):
            return {key: RLlibRL._zero_like_action(item) for key, item in value.items()}
        if isinstance(value, tuple):
            return tuple(RLlibRL._zero_like_action(item) for item in value)
        if isinstance(value, list):
            return [RLlibRL._zero_like_action(item) for item in value]
        if isinstance(value, (float, np.floating)):
            return type(value)(0.0)
        if isinstance(value, (int, np.integer)):
            return type(value)(0)
        return 0

    def _initial_prev_action(self):
        action_space = getattr(self.env, "action_space", None)
        if action_space is None:
            return 0
        try:
            sample = action_space.sample()
        except Exception:
            return 0
        return self._zero_like_action(sample)

    def reset_inference_state(self) -> None:
        if not self._uses_recurrent_inference():
            return
        algo = self._build_algorithm()
        policy = algo.get_policy(self.default_policy_id) if hasattr(algo, "get_policy") else None
        if policy is not None and hasattr(policy, "get_initial_state"):
            self._inference_state = [np.array(item, copy=True) for item in policy.get_initial_state()]
        else:
            self._inference_state = []
        self._prev_action = self._initial_prev_action()
        self._prev_reward = 0.0

    def record_inference_reward(self, reward: float) -> None:
        self._prev_reward = float(reward)

    def _unwrap_env_source(self):
        env = self.env
        seen = set()
        for _ in range(8):
            if id(env) in seen:
                break
            seen.add(id(env))
            next_env = getattr(env, "base_env", None)
            if next_env is None:
                break
            env = next_env
        return env

    def _build_inference_metadata(self) -> Dict[str, Any]:
        env_wrapper = self.env
        env_source = self._unwrap_env_source()
        env_config = copy.deepcopy(getattr(env_wrapper, "config", {}) or getattr(env_source, "config", {}) or {})
        if "module" not in env_config:
            env_config["module"] = env_source.__class__.__module__
        if "class" not in env_config:
            env_config["class"] = env_source.__class__.__name__

        policy_agent_key = str(
            self.config.get("policy_agent_key")
            or self.config.get("agent_name")
            or env_config.get("training_agent_key")
            or "agent_0"
        )
        env_config["training_agent_key"] = policy_agent_key
        env_config["multi_agent_env"] = bool(
            env_config.get("multi_agent_env", hasattr(env_source, "observation_space_dict"))
        )
        env_config["agents"] = {}

        observation_spaces = {}
        action_spaces = {}
        if hasattr(env_source, "observation_space_dict"):
            observation_spaces = {
                agent_id: env_source.observation_space_dict[agent_id]
                for agent_id in getattr(env_source, "agent_names", [])
            }
        if hasattr(env_source, "action_space_dict"):
            action_spaces = {
                agent_id: env_source.action_space_dict[agent_id]
                for agent_id in getattr(env_source, "agent_names", [])
            }

        return {
            "rllib_env_name": make_rllib_env_name(env_config, False),
            "rllib_env_config": env_config,
            "rllib_multi_agent": False,
            "training_agent_key": policy_agent_key,
            "agent_ids": list(getattr(env_source, "agent_names", [])),
            "observation_spaces": observation_spaces,
            "action_spaces": action_spaces,
            "default_policy_id": "default_policy",
        }

    def _register_env(self):
        register_env, supported = _ensure_rllib()
        if self.algorithm_name not in supported:
            raise NotImplementedError(
                f"Algorithm `{self.algorithm_name}` is not wired to RLlib in this refactor. "
                "Supported algorithms: PPO, DQN, SAC."
            )

        env_name = self.metadata["rllib_env_name"]
        env_config = dict(self.metadata["rllib_env_config"])
        multi_agent = bool(self.metadata.get("rllib_multi_agent", False))

        adapter_cls = RLlibMultiAgentAdapter if multi_agent else SingleAgentRLlibAdapter
        with _RLLIB_ENV_REGISTRY_LOCK:
            register_env(env_name, lambda env_ctx: adapter_cls(dict(env_ctx)))
        return supported[self.algorithm_name], env_name, env_config

    def _build_multi_agent_config(self, algo_config):
        agent_ids = list(self.metadata.get("agent_ids", []))
        obs_spaces = self.metadata.get("observation_spaces", {})
        action_spaces = self.metadata.get("action_spaces", {})
        if not agent_ids or not obs_spaces or not action_spaces:
            raise ValueError("Missing per-agent spaces for RLlib multi-agent setup")

        rllib_cfg = self.config.get("rllib", {})
        ma_cfg = rllib_cfg.get("multi_agent", {})
        shared_policy = bool(ma_cfg.get("shared_policy", True))
        training_agent_key = self.metadata.get("training_agent_key")

        policies = {}
        for agent_id in agent_ids:
            policy_id = _normalize_policy_mapping(agent_id, training_agent_key, shared_policy)
            if policy_id not in policies:
                policies[policy_id] = (
                    None,
                    obs_spaces[agent_id],
                    action_spaces[agent_id],
                    {},
                )

        policies_to_train = ma_cfg.get("policies_to_train")
        if not policies_to_train:
            if shared_policy:
                policies_to_train = ["shared_policy"]
            elif training_agent_key:
                policies_to_train = [_normalize_policy_mapping(training_agent_key, training_agent_key, False)]
            else:
                policies_to_train = list(policies.keys())

        def policy_mapping_fn(agent_id, *args, **kwargs):
            return _normalize_policy_mapping(agent_id, training_agent_key, shared_policy)

        self.default_policy_id = policies_to_train[0]
        return algo_config.multi_agent(
            policies=policies,
            policy_mapping_fn=policy_mapping_fn,
            policies_to_train=policies_to_train,
            count_steps_by=str(ma_cfg.get("count_steps_by", "env_steps")),
        )

    def _build_training_kwargs(
        self,
        *,
        training_config: Dict[str, Any],
        train_batch_size: int,
        num_epochs: int,
        minibatch_size: int,
        lr: float,
        gamma: float,
        grad_clip: Any,
    ) -> Dict[str, Any]:
        return _build_algorithm_training_kwargs(
            self.algorithm_name,
            training_config=training_config,
            train_batch_size=train_batch_size,
            num_epochs=num_epochs,
            minibatch_size=minibatch_size,
            lr=lr,
            gamma=gamma,
            grad_clip=grad_clip,
        )

    def _build_algorithm(self):
        if self.algo is not None:
            return self.algo

        config_cls, env_name, env_config = self._register_env()
        training_config = dict(self.config)
        rllib_cfg = dict(training_config.get("rllib", {}))
        seed = training_config.get("seed", rllib_cfg.get("seed"))

        framework = str(training_config.get("framework", rllib_cfg.get("framework", "torch")))
        num_env_runners = int(rllib_cfg.get("num_env_runners", training_config.get("n_envs", training_config.get("num_envs", 1))))
        num_envs_per_env_runner = int(rllib_cfg.get("num_envs_per_env_runner", 1))
        rollout_fragment_length = rllib_cfg.get("rollout_fragment_length", training_config.get("n_steps", "auto"))
        train_batch_size = int(rllib_cfg.get("train_batch_size", _infer_batch_size(training_config)))
        num_epochs = int(training_config.get("n_epochs", rllib_cfg.get("num_epochs", 10)))
        minibatch_size = int(rllib_cfg.get("minibatch_size", training_config.get("batch_size", 128)))
        lr = float(training_config.get("learning_rate", 3e-4))
        gamma = float(training_config.get("gamma", 0.99))
        grad_clip = training_config.get("max_grad_norm")
        num_gpus_per_learner = float(rllib_cfg.get("num_gpus_per_learner", 0.0))
        num_learners = int(rllib_cfg.get("num_learners", 0))

        env_runner_kwargs: Dict[str, Any] = {
            "num_env_runners": max(0, num_env_runners),
            "num_envs_per_env_runner": max(1, num_envs_per_env_runner),
            "rollout_fragment_length": rollout_fragment_length,
            "num_cpus_per_env_runner": float(rllib_cfg.get("num_cpus_per_env_runner", 1)),
            "num_gpus_per_env_runner": float(rllib_cfg.get("num_gpus_per_env_runner", 0)),
            "explore": bool(rllib_cfg.get("explore", True)),
        }
        exploration_config = rllib_cfg.get("exploration_config")
        if isinstance(exploration_config, dict):
            env_runner_kwargs["exploration_config"] = copy.deepcopy(exploration_config)

        algo_config = (
            config_cls()
            .framework(framework=framework)
            .environment(
                env=env_name,
                env_config=env_config,
                disable_env_checking=bool(rllib_cfg.get("disable_env_checking", True)),
            )
            .env_runners(**env_runner_kwargs)
            .resources(num_gpus=float(rllib_cfg.get("num_gpus", 0)))
            .learners(
                num_learners=num_learners,
                num_gpus_per_learner=num_gpus_per_learner,
                num_cpus_per_learner=rllib_cfg.get("num_cpus_per_learner", "auto"),
            )
            .training(
                **self._build_training_kwargs(
                    training_config=training_config,
                    train_batch_size=train_batch_size,
                    num_epochs=num_epochs,
                    minibatch_size=minibatch_size,
                    lr=lr,
                    gamma=gamma,
                    grad_clip=grad_clip,
                )
            )
        )

        use_new_api_stack = bool(rllib_cfg.get("use_new_api_stack", False))
        if hasattr(algo_config, "api_stack"):
            algo_config = algo_config.api_stack(
                enable_rl_module_and_learner=use_new_api_stack,
                enable_env_runner_and_connector_v2=use_new_api_stack,
            )

        if self.metadata.get("rllib_multi_agent", False):
            ma_cfg = rllib_cfg.get("multi_agent", {})
            if not bool(ma_cfg.get("enabled", True)):
                raise ValueError("training.rllib.multi_agent.enabled must be true when environment.multi_agent_env is true")
            algo_config = self._build_multi_agent_config(algo_config)
        else:
            self.default_policy_id = "default_policy"

        model_config = rllib_cfg.get("model")
        if isinstance(model_config, dict) and model_config:
            algo_config = algo_config.training(model=model_config)

        if bool(rllib_cfg.get("strip_infos_for_training", True)):
            callbacks_class = _build_strip_infos_callback()
            if callbacks_class is not None:
                algo_config = algo_config.callbacks(callbacks_class=callbacks_class)

        if seed is not None:
            resolved_seed = int(seed)
            if hasattr(algo_config, "debugging"):
                algo_config = algo_config.debugging(seed=resolved_seed)
            else:
                setattr(algo_config, "seed", resolved_seed)

        self.algo = algo_config.build()
        return self.algo

    def train(self, config: Dict[str, object]):
        algo = self._build_algorithm()
        training_iterations = int(config.get("training_iterations", _infer_training_iterations(config)))

        for _ in range(training_iterations):
            algo.train()
        return True

    def train_iteration(self):
        algo = self._build_algorithm()
        return algo.train()

    def get_training_iterations(self, config: Dict[str, object]) -> int:
        return int(config.get("training_iterations", _infer_training_iterations(config)))

    def save(self, config: Dict[str, object]):
        algo = self._build_algorithm()
        path = Path(str(config.get("path", "./checkpoints/model.zip"))).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        if self._uses_new_api_stack() and hasattr(algo, "save_to_path"):
            return algo.save_to_path(path.as_posix())
        return algo.save(path.as_posix())

    def load(self, config: Dict[str, object]):
        algo = self._build_algorithm()
        path = Path(str(config.get("path", "./checkpoints/model.zip"))).resolve()
        if self._uses_new_api_stack() and hasattr(algo, "restore_from_path"):
            algo.restore_from_path(path.as_posix())
        else:
            algo.restore(path.as_posix())
        return self

    def predict(self, **kwargs):
        algo = self._build_algorithm()
        observations = kwargs.get("observations", kwargs.get("obs"))
        deterministic = bool(kwargs.get("deterministic", True))

        if isinstance(observations, np.ndarray) and observations.ndim >= 2 and not isinstance(self.env.observation_space, gym.spaces.Dict):
            return np.stack(
                [
                    algo.compute_single_action(
                        observation=obs,
                        explore=not deterministic,
                        policy_id=self.default_policy_id,
                    )
                    for obs in observations
                ]
            )

        if self._uses_recurrent_inference():
            if self._inference_state is None:
                self.reset_inference_state()
            action, state_out, _ = algo.compute_single_action(
                observation=observations,
                explore=not deterministic,
                policy_id=self.default_policy_id,
                state=self._inference_state,
                prev_action=self._prev_action,
                prev_reward=float(self._prev_reward),
            )
            self._inference_state = [np.array(item, copy=True) for item in (state_out or [])]
            self._prev_action = copy.deepcopy(action)
            return action

        return algo.compute_single_action(
            observation=observations,
            explore=not deterministic,
            policy_id=self.default_policy_id,
        )
