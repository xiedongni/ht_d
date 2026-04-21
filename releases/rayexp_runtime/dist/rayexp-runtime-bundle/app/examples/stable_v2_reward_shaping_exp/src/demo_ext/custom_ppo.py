from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from src.define.rl_alg import RLAlgorithm


class _ActorCriticMLP(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_sizes: List[int]):
        super().__init__()
        layers: List[nn.Module] = []
        input_dim = obs_dim
        for hidden_dim in hidden_sizes:
            layers.append(nn.Linear(input_dim, int(hidden_dim)))
            layers.append(nn.Tanh())
            input_dim = int(hidden_dim)
        self.backbone = nn.Sequential(*layers)
        self.policy_head = nn.Linear(input_dim, action_dim)
        self.value_head = nn.Linear(input_dim, 1)

    def forward(self, observations: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(observations)
        logits = self.policy_head(features)
        values = self.value_head(features).squeeze(-1)
        return logits, values


class DemoCustomPPO(RLAlgorithm):
    """Minimal PPO implementation for the stable_v2 demo project.

    This implementation intentionally targets the demo use case:
    single-agent environments with 1D Box observations and Discrete actions.
    """

    def __init__(self, **kwargs):
        self.config = dict(kwargs)
        self.env = self.config.get("env")
        if self.env is None:
            raise ValueError("DemoCustomPPO requires `env` to be provided")

        if not isinstance(getattr(self.env, "observation_space", None), gym.spaces.Box):
            raise TypeError("DemoCustomPPO only supports Box observation spaces")
        if not isinstance(getattr(self.env, "action_space", None), gym.spaces.Discrete):
            raise TypeError("DemoCustomPPO only supports Discrete action spaces")

        observation_space: gym.spaces.Box = self.env.observation_space
        action_space: gym.spaces.Discrete = self.env.action_space
        if len(observation_space.shape) != 1:
            raise TypeError("DemoCustomPPO expects 1D observations")

        self.obs_dim = int(observation_space.shape[0])
        self.action_dim = int(action_space.n)
        self.device = torch.device(str(self.config.get("device", "cpu")))
        self.hidden_sizes = [int(v) for v in self.config.get("hidden_sizes", [64, 64])]
        self.learning_rate = float(self.config.get("learning_rate", 3.0e-4))
        self.gamma = float(self.config.get("gamma", 0.99))
        self.gae_lambda = float(self.config.get("gae_lambda", 0.95))
        self.clip_range = float(self.config.get("clip_range", 0.2))
        self.vf_coef = float(self.config.get("vf_coef", 0.5))
        self.ent_coef = float(self.config.get("ent_coef", 0.01))
        self.max_grad_norm = float(self.config.get("max_grad_norm", 0.5))
        self.rollout_steps = int(self.config.get("n_steps", 128))
        self.minibatch_size = int(self.config.get("batch_size", self.rollout_steps))
        self.n_epochs = int(self.config.get("n_epochs", 4))
        self.total_timesteps = int(self.config.get("total_timesteps", self.rollout_steps))
        self.seed = self.config.get("seed")

        if self.seed is not None:
            seed_value = int(self.seed)
            np.random.seed(seed_value)
            torch.manual_seed(seed_value)

        self.model = _ActorCriticMLP(self.obs_dim, self.action_dim, self.hidden_sizes).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)

        self._last_obs: np.ndarray | None = None
        self._current_episode_return = 0.0
        self._current_episode_length = 0
        self._num_env_steps_sampled = 0

    def _ensure_observation(self) -> np.ndarray:
        if self._last_obs is None:
            reset_kwargs = {}
            if self.seed is not None and self._num_env_steps_sampled == 0:
                reset_kwargs["seed"] = int(self.seed)
            obs, _info = self.env.reset(**reset_kwargs)
            self._last_obs = np.asarray(obs, dtype=np.float32)
        return self._last_obs

    def _obs_tensor(self, obs: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)

    def _policy_step(self, obs: np.ndarray) -> Tuple[int, float, float]:
        obs_tensor = self._obs_tensor(obs).unsqueeze(0)
        with torch.no_grad():
            logits, values = self.model(obs_tensor)
            distribution = Categorical(logits=logits)
            action = distribution.sample()
            log_prob = distribution.log_prob(action)
        return int(action.item()), float(log_prob.item()), float(values.squeeze(0).item())

    def _bootstrap_value(self, obs: np.ndarray) -> float:
        obs_tensor = self._obs_tensor(obs).unsqueeze(0)
        with torch.no_grad():
            _logits, values = self.model(obs_tensor)
        return float(values.squeeze(0).item())

    def _collect_rollout(self) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        observations: List[np.ndarray] = []
        actions: List[int] = []
        rewards: List[float] = []
        dones: List[float] = []
        values: List[float] = []
        log_probs: List[float] = []

        completed_returns: List[float] = []
        completed_lengths: List[int] = []

        for _ in range(self.rollout_steps):
            obs = self._ensure_observation()
            action, log_prob, value = self._policy_step(obs)
            next_obs, reward, terminated, truncated, _info = self.env.step(action)
            done = bool(terminated or truncated)

            observations.append(np.asarray(obs, dtype=np.float32).copy())
            actions.append(int(action))
            rewards.append(float(reward))
            dones.append(float(done))
            values.append(float(value))
            log_probs.append(float(log_prob))

            self._num_env_steps_sampled += 1
            self._current_episode_return += float(reward)
            self._current_episode_length += 1

            self._last_obs = np.asarray(next_obs, dtype=np.float32)
            if done:
                completed_returns.append(float(self._current_episode_return))
                completed_lengths.append(int(self._current_episode_length))
                reset_obs, _reset_info = self.env.reset()
                self._last_obs = np.asarray(reset_obs, dtype=np.float32)
                self._current_episode_return = 0.0
                self._current_episode_length = 0

        next_value = self._bootstrap_value(self._ensure_observation())
        returns, advantages = self._compute_returns_and_advantages(
            rewards=np.asarray(rewards, dtype=np.float32),
            values=np.asarray(values, dtype=np.float32),
            dones=np.asarray(dones, dtype=np.float32),
            next_value=float(next_value),
        )

        batch = {
            "observations": np.asarray(observations, dtype=np.float32),
            "actions": np.asarray(actions, dtype=np.int64),
            "old_log_probs": np.asarray(log_probs, dtype=np.float32),
            "returns": returns.astype(np.float32),
            "advantages": advantages.astype(np.float32),
        }
        stats = {
            "completed_returns": completed_returns,
            "completed_lengths": completed_lengths,
        }
        return batch, stats

    def _compute_returns_and_advantages(
        self,
        *,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        next_value: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        advantages = np.zeros_like(rewards, dtype=np.float32)
        gae = 0.0
        for index in reversed(range(len(rewards))):
            next_non_terminal = 1.0 - float(dones[index])
            next_values = next_value if index == len(rewards) - 1 else float(values[index + 1])
            delta = float(rewards[index]) + self.gamma * next_values * next_non_terminal - float(values[index])
            gae = delta + self.gamma * self.gae_lambda * next_non_terminal * gae
            advantages[index] = float(gae)
        returns = advantages + values
        return returns, advantages

    def _update_policy(self, batch: Dict[str, np.ndarray]) -> Dict[str, float]:
        observations = torch.as_tensor(batch["observations"], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch["actions"], dtype=torch.int64, device=self.device)
        old_log_probs = torch.as_tensor(batch["old_log_probs"], dtype=torch.float32, device=self.device)
        returns = torch.as_tensor(batch["returns"], dtype=torch.float32, device=self.device)
        advantages = torch.as_tensor(batch["advantages"], dtype=torch.float32, device=self.device)
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1.0e-8)

        num_samples = int(observations.shape[0])
        minibatch_size = max(1, min(self.minibatch_size, num_samples))

        policy_losses: List[float] = []
        value_losses: List[float] = []
        entropies: List[float] = []
        kls: List[float] = []
        grad_norms: List[float] = []

        for _ in range(self.n_epochs):
            permutation = torch.randperm(num_samples, device=self.device)
            for start in range(0, num_samples, minibatch_size):
                indices = permutation[start : start + minibatch_size]
                logits, predicted_values = self.model(observations[indices])
                distribution = Categorical(logits=logits)
                new_log_probs = distribution.log_prob(actions[indices])
                entropy = distribution.entropy().mean()

                ratios = torch.exp(new_log_probs - old_log_probs[indices])
                unclipped = ratios * advantages[indices]
                clipped = torch.clamp(ratios, 1.0 - self.clip_range, 1.0 + self.clip_range) * advantages[indices]
                policy_loss = -torch.min(unclipped, clipped).mean()
                value_loss = torch.nn.functional.mse_loss(predicted_values, returns[indices])
                loss = policy_loss + self.vf_coef * value_loss - self.ent_coef * entropy

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                approx_kl = (old_log_probs[indices] - new_log_probs).mean()
                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(entropy.item()))
                kls.append(float(approx_kl.item()))
                grad_norms.append(float(grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm))

        return {
            "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
            "vf_loss": float(np.mean(value_losses)) if value_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "kl": float(np.mean(kls)) if kls else 0.0,
            "grad_gnorm": float(np.mean(grad_norms)) if grad_norms else 0.0,
            "lr": float(self.learning_rate),
        }

    @staticmethod
    def _aggregate_episode_metric(values: List[float], reducer: str) -> float:
        if not values:
            return 0.0
        if reducer == "min":
            return float(min(values))
        if reducer == "max":
            return float(max(values))
        return float(np.mean(values))

    def train_iteration(self):
        batch, rollout_stats = self._collect_rollout()
        learner_stats = self._update_policy(batch)
        returns = rollout_stats["completed_returns"]
        lengths = rollout_stats["completed_lengths"]
        return {
            "env_runners": {
                "episode_return_mean": self._aggregate_episode_metric(returns, "mean"),
                "episode_return_min": self._aggregate_episode_metric(returns, "min"),
                "episode_return_max": self._aggregate_episode_metric(returns, "max"),
                "episode_len_mean": self._aggregate_episode_metric(lengths, "mean"),
                "episodes_this_iter": int(len(returns)),
            },
            "info": {
                "learner": {
                    "default_policy": {
                        "learner_stats": learner_stats,
                    }
                }
            },
            "num_env_steps_sampled_lifetime": int(self._num_env_steps_sampled),
        }

    def get_training_iterations(self, config: Dict[str, object]) -> int:
        total_timesteps = int(config.get("total_timesteps", self.total_timesteps))
        rollout_steps = int(config.get("n_steps", self.rollout_steps))
        return max(1, int(math.ceil(total_timesteps / max(1, rollout_steps))))

    def train(self, config: dict):
        iterations = self.get_training_iterations(config or {})
        for _ in range(iterations):
            self.train_iteration()
        return True

    def save(self, config: dict):
        path = Path(str(config.get("path", "model.zip"))).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": {
                "obs_dim": self.obs_dim,
                "action_dim": self.action_dim,
                "hidden_sizes": list(self.hidden_sizes),
            },
            "num_env_steps_sampled": int(self._num_env_steps_sampled),
        }
        torch.save(payload, path.as_posix())

    def load(self, config: dict):
        path = Path(str(config.get("path", "model.zip"))).expanduser()
        checkpoint = torch.load(path.as_posix(), map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        optimizer_state = checkpoint.get("optimizer_state_dict")
        if isinstance(optimizer_state, dict):
            self.optimizer.load_state_dict(optimizer_state)
        self._num_env_steps_sampled = int(checkpoint.get("num_env_steps_sampled", self._num_env_steps_sampled))

    def predict(self, **kwargs):
        observations = kwargs.get("observations")
        if observations is None:
            observations = kwargs.get("obs")
        deterministic = bool(kwargs.get("deterministic", True))
        if observations is None:
            raise ValueError("observations is required")

        obs_tensor = self._obs_tensor(np.asarray(observations, dtype=np.float32)).unsqueeze(0)
        with torch.no_grad():
            logits, _values = self.model(obs_tensor)
            distribution = Categorical(logits=logits)
            if deterministic:
                action = torch.argmax(logits, dim=-1)
            else:
                action = distribution.sample()
        return int(action.item())

