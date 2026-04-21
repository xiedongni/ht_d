from __future__ import annotations

import copy
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from demo_ext.reward_shaping.bundle import resolve_directory_bundle
from demo_ext.reward_shaping.dataset import (
    IndexedDataset,
    TrajectorySubgoalDataset,
    TrajectoryTransitionDataset,
    infer_dataset_dimensions,
    train_val_split_indices,
)
from demo_ext.reward_shaping.interfaces import RewardShapingResult, RewardShapingRuntime, RewardShapingTrainer, StateAdapter


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _load_torch_payload(path: str | Path, device: torch.device) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve().as_posix()
    try:
        payload = torch.load(resolved, map_location=device, weights_only=True)
    except TypeError:
        payload = torch.load(resolved, map_location=device)
    if not isinstance(payload, dict):
        raise TypeError(f"expected checkpoint payload dict, got {type(payload)!r}")
    return payload


def _build_mlp(
    input_dim: int,
    output_dim: int,
    hidden_dims: Iterable[int],
    *,
    activation: type[nn.Module] = nn.GELU,
    use_layer_norm: bool = True,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    in_dim = int(input_dim)
    for hidden_dim in hidden_dims:
        hidden = int(hidden_dim)
        layers.append(nn.Linear(in_dim, hidden))
        if use_layer_norm:
            layers.append(nn.LayerNorm(hidden))
        layers.append(activation())
        in_dim = hidden
    layers.append(nn.Linear(in_dim, int(output_dim)))
    return nn.Sequential(*layers)


class RepresentationModel(nn.Module):
    def __init__(
        self,
        *,
        state_dim: int,
        action_dim: int,
        latent_dim: int = 64,
        hidden_dims: Iterable[int] = (512, 512),
        lambda_rec: float = 0.0,
        lambda_contrast: float = 1.0,
        temperature: float = 1.0,
    ):
        super().__init__()
        self.lambda_rec = float(lambda_rec)
        self.lambda_contrast = float(lambda_contrast)
        self.temperature = float(temperature)
        self.encoder_s = _build_mlp(state_dim, latent_dim, hidden_dims)
        self.encoder_a = _build_mlp(action_dim, latent_dim, hidden_dims)
        self.decoder_s = _build_mlp(latent_dim, state_dim, hidden_dims)
        self.decoder_a = _build_mlp(latent_dim, action_dim, hidden_dims)
        self.transition_net = _build_mlp(latent_dim * 2, latent_dim, hidden_dims)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.encoder_s(state)

    def compute_loss(self, states: torch.Tensor, actions: torch.Tensor, next_states: torch.Tensor):
        z_s = self.encoder_s(states)
        z_a = self.encoder_a(actions)
        z_next_true = self.encoder_s(next_states).detach()
        z_next_pred = z_s + self.transition_net(torch.cat([z_s, z_a], dim=1))
        loss_dyn = F.mse_loss(z_next_pred, z_next_true)
        if self.lambda_rec != 0.0:
            loss_rec = F.mse_loss(self.decoder_s(z_s), states) + F.mse_loss(self.decoder_a(z_a), actions)
        else:
            loss_rec = torch.zeros((), device=states.device)
        batch_size = states.size(0)
        pos_dist = F.pairwise_distance(z_next_pred, z_next_true, p=2)
        perm_idx = torch.randperm(batch_size, device=states.device)
        if batch_size > 1 and torch.all(perm_idx == torch.arange(batch_size, device=states.device)):
            perm_idx = torch.roll(perm_idx, shifts=1)
        neg_dist = F.pairwise_distance(z_next_pred[perm_idx], z_next_true, p=2)
        logits = torch.stack([-pos_dist / self.temperature, -neg_dist / self.temperature], dim=1)
        labels = torch.zeros(batch_size, dtype=torch.long, device=states.device)
        loss_contrast = F.cross_entropy(logits, labels)
        total = loss_dyn + self.lambda_rec * loss_rec + self.lambda_contrast * loss_contrast
        metrics = {
            "loss_total": float(total.item()),
            "loss_dyn": float(loss_dyn.item()),
            "loss_rec": float(loss_rec.item()),
            "loss_contrast": float(loss_contrast.item()),
        }
        return total, metrics


class SubgoalModel(nn.Module):
    def __init__(
        self,
        *,
        state_dim: int,
        output_dim: int | None = None,
        hidden_dims: Iterable[int] = (512, 512),
        min_log_std: float = -10.0,
        max_log_std: float = 2.0,
        eps_var: float = 1e-6,
    ):
        super().__init__()
        self.output_dim = int(output_dim) if output_dim is not None else int(state_dim)
        self.min_log_std = float(min_log_std)
        self.max_log_std = float(max_log_std)
        self.eps_var = float(eps_var)
        self.predictor = _build_mlp(state_dim, self.output_dim * 2, hidden_dims)

    def _dist_params(self, states: torch.Tensor):
        output = self.predictor(states)
        mu, log_std = output.chunk(2, dim=-1)
        log_std = torch.clamp(log_std, min=self.min_log_std, max=self.max_log_std)
        std = torch.exp(log_std)
        var = std.pow(2) + self.eps_var
        return mu, log_std, std, var

    def forward(self, states: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        mu, _, std, _ = self._dist_params(states)
        if deterministic:
            return mu
        return mu + torch.randn_like(std) * std

    def compute_loss(self, states: torch.Tensor, target_subgoals: torch.Tensor, sample_weights: torch.Tensor | None = None):
        mu, log_std, _, var = self._dist_params(states)
        nll_per_dim = F.gaussian_nll_loss(
            input=mu,
            target=target_subgoals,
            var=var,
            eps=self.eps_var,
            reduction="none",
        )
        mse_per_dim = F.mse_loss(mu, target_subgoals, reduction="none")
        nll_per_sample = nll_per_dim.mean(dim=1)
        mse_per_sample = mse_per_dim.mean(dim=1)
        if sample_weights is not None:
            weights = sample_weights / (sample_weights.mean() + 1e-8)
            loss_nll = (weights * nll_per_sample).mean()
            loss_mse = (weights * mse_per_sample).mean()
        else:
            loss_nll = nll_per_sample.mean()
            loss_mse = mse_per_sample.mean()
        total = loss_nll + loss_mse
        metrics = {
            "loss_total": float(total.item()),
            "loss_nll": float(loss_nll.item()),
            "loss_mse": float(loss_mse.item()),
            "sigma_mean": float(torch.exp(log_std).mean().item()),
        }
        return total, metrics


@dataclass
class PotentialReward:
    phi: float
    phi_next: float
    shaping_raw: float
    shaping_value: float


def _compute_shaping_reward(*, phi: float, phi_next: float, gamma: float, phi_cap: float, use_tanh: bool) -> PotentialReward:
    shaping_raw = float(gamma) * float(phi_next) - float(phi)
    shaping_value = np.tanh(shaping_raw) * float(phi_cap) if use_tanh else shaping_raw * float(phi_cap)
    return PotentialReward(
        phi=float(phi),
        phi_next=float(phi_next),
        shaping_raw=float(shaping_raw),
        shaping_value=float(shaping_value),
    )


@dataclass
class _TrainingConfig:
    latent_dim: int = 64
    representation_hidden_dims: tuple[int, ...] = (512, 512)
    subgoal_hidden_dims: tuple[int, ...] = (512, 512)
    lambda_rec: float = 0.0
    lambda_contrast: float = 1.0
    temperature: float = 1.0
    task_type: str = "goal_conditioned"
    goal_subgoal_n: int = -1
    reward_threshold: float = 1.0
    mc_window: int = 50
    mc_gamma: float = 0.99
    mc_search_horizon: int = 25
    target_space: str = "latent"
    batch_size: int = 1024
    representation_epochs: int = 20
    subgoal_epochs: int = 20
    learning_rate: float = 3e-4
    weight_decay: float = 1e-5
    train_ratio: float = 0.8
    device: str = "cpu"
    seed: int = 42


class TopRewardShapingTrainer(RewardShapingTrainer):
    def __init__(self, **kwargs):
        self.config = _TrainingConfig(
            latent_dim=int(kwargs.get("latent_dim", 64)),
            representation_hidden_dims=tuple(kwargs.get("representation_hidden_dims", kwargs.get("hidden_dims", [512, 512]))),
            subgoal_hidden_dims=tuple(kwargs.get("subgoal_hidden_dims", kwargs.get("hidden_dims", [512, 512]))),
            lambda_rec=float(kwargs.get("lambda_rec", 0.0)),
            lambda_contrast=float(kwargs.get("lambda_contrast", 1.0)),
            temperature=float(kwargs.get("temperature", 1.0)),
            task_type=str(kwargs.get("task_type", "goal_conditioned")),
            goal_subgoal_n=int(kwargs.get("goal_subgoal_n", -1)),
            reward_threshold=float(kwargs.get("reward_threshold", 1.0)),
            mc_window=int(kwargs.get("mc_window", 50)),
            mc_gamma=float(kwargs.get("mc_gamma", 0.99)),
            mc_search_horizon=int(kwargs.get("mc_search_horizon", 25)),
            target_space=str(kwargs.get("target_space", "latent")),
            batch_size=int(kwargs.get("batch_size", 1024)),
            representation_epochs=int(kwargs.get("representation_epochs", kwargs.get("epochs", 20))),
            subgoal_epochs=int(kwargs.get("subgoal_epochs", kwargs.get("epochs", 20))),
            learning_rate=float(kwargs.get("learning_rate", 3e-4)),
            weight_decay=float(kwargs.get("weight_decay", 1e-5)),
            train_ratio=float(kwargs.get("train_ratio", 0.8)),
            device=str(kwargs.get("device", "cpu")),
            seed=int(kwargs.get("seed", 42)),
        )

    def fit(self, dataset_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
        dataset_path, _bundle_meta = resolve_directory_bundle(dataset_dir, expected_type="trajectory_dataset")
        dataset_path = Path(dataset_path).expanduser().resolve()
        output_path = Path(output_dir).expanduser().resolve()
        output_path.mkdir(parents=True, exist_ok=True)
        _set_seed(self.config.seed)
        dims = infer_dataset_dimensions(dataset_path)
        device = torch.device(self.config.device)

        rep_model = self._train_representation(dataset_path, dims.state_dim, dims.action_dim, device)
        rep_payload = {
            "model_state_dict": copy.deepcopy(rep_model.state_dict()),
            "state_dim": int(dims.state_dim),
            "action_dim": int(dims.action_dim),
            "latent_dim": int(self.config.latent_dim),
            "hidden_dims": list(self.config.representation_hidden_dims),
            "lambda_rec": float(self.config.lambda_rec),
            "lambda_contrast": float(self.config.lambda_contrast),
            "temperature": float(self.config.temperature),
        }
        rep_ckpt = output_path / "representation.pt"
        torch.save(rep_payload, rep_ckpt.as_posix())

        subgoal_model = self._train_subgoal(dataset_path, rep_model, dims.state_dim, device)
        subgoal_output_dim = int(self.config.latent_dim if self.config.target_space == "latent" else dims.state_dim)
        subgoal_payload = {
            "model_state_dict": copy.deepcopy(subgoal_model.state_dict()),
            "state_dim": int(dims.state_dim),
            "output_dim": int(subgoal_output_dim),
            "hidden_dims": list(self.config.subgoal_hidden_dims),
            "target_space": str(self.config.target_space),
            "task_type": str(self.config.task_type),
            "goal_subgoal_n": int(self.config.goal_subgoal_n),
        }
        subgoal_ckpt = output_path / "subgoal.pt"
        torch.save(subgoal_payload, subgoal_ckpt.as_posix())

        artifact_manifest = {
            "algorithm": "top",
            "representation_checkpoint": rep_ckpt.name,
            "subgoal_checkpoint": subgoal_ckpt.name,
            "dataset_dir": dataset_path.as_posix(),
            "state_dim": int(dims.state_dim),
            "action_dim": int(dims.action_dim),
            "latent_dim": int(self.config.latent_dim),
            "target_space": str(self.config.target_space),
            "task_type": str(self.config.task_type),
            "trainer_config": asdict(self.config),
        }
        manifest_path = output_path / "artifact_manifest.json"
        manifest_path.write_text(json.dumps(artifact_manifest, ensure_ascii=True, indent=2), encoding="utf-8")
        artifact_manifest["artifact_manifest_path"] = manifest_path.as_posix()
        return artifact_manifest

    def _train_representation(self, dataset_dir: Path, state_dim: int, action_dim: int, device: torch.device) -> RepresentationModel:
        dataset = TrajectoryTransitionDataset(dataset_dir)
        train_indices, val_indices = train_val_split_indices(len(dataset), self.config.train_ratio)
        train_loader = DataLoader(IndexedDataset(dataset, train_indices), batch_size=self.config.batch_size, shuffle=True)
        val_loader = DataLoader(IndexedDataset(dataset, val_indices), batch_size=self.config.batch_size, shuffle=False)
        model = RepresentationModel(
            state_dim=state_dim,
            action_dim=action_dim,
            latent_dim=self.config.latent_dim,
            hidden_dims=self.config.representation_hidden_dims,
            lambda_rec=self.config.lambda_rec,
            lambda_contrast=self.config.lambda_contrast,
            temperature=self.config.temperature,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.config.learning_rate, weight_decay=self.config.weight_decay)
        best_loss = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        for _epoch in range(self.config.representation_epochs):
            model.train()
            for states, actions, next_states in train_loader:
                states = states.to(device)
                actions = actions.to(device)
                next_states = next_states.to(device)
                optimizer.zero_grad()
                loss, _metrics = model.compute_loss(states, actions, next_states)
                loss.backward()
                optimizer.step()
            val_loss = self._validate_representation(model, val_loader, device)
            if val_loss <= best_loss:
                best_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        model.eval()
        return model

    @staticmethod
    def _validate_representation(model: RepresentationModel, loader: DataLoader, device: torch.device) -> float:
        model.eval()
        total = 0.0
        count = 0
        with torch.no_grad():
            for states, actions, next_states in loader:
                states = states.to(device)
                actions = actions.to(device)
                next_states = next_states.to(device)
                loss, _metrics = model.compute_loss(states, actions, next_states)
                batch_size = states.shape[0]
                total += float(loss.item()) * batch_size
                count += batch_size
        return float(total / max(count, 1))

    def _train_subgoal(
        self,
        dataset_dir: Path,
        rep_model: RepresentationModel,
        state_dim: int,
        device: torch.device,
    ) -> SubgoalModel:
        dataset = TrajectorySubgoalDataset(
            dataset_dir,
            task_type=self.config.task_type,
            n=self.config.goal_subgoal_n,
            reward_threshold=self.config.reward_threshold,
            mc_window=self.config.mc_window,
            mc_gamma=self.config.mc_gamma,
            mc_search_horizon=self.config.mc_search_horizon,
        )
        train_indices, val_indices = train_val_split_indices(len(dataset), self.config.train_ratio)
        train_loader = DataLoader(IndexedDataset(dataset, train_indices), batch_size=self.config.batch_size, shuffle=True)
        val_loader = DataLoader(IndexedDataset(dataset, val_indices), batch_size=self.config.batch_size, shuffle=False)
        output_dim = self.config.latent_dim if self.config.target_space == "latent" else state_dim
        model = SubgoalModel(
            state_dim=state_dim,
            output_dim=output_dim,
            hidden_dims=self.config.subgoal_hidden_dims,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.config.learning_rate, weight_decay=self.config.weight_decay)
        best_loss = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        rep_model = rep_model.to(device).eval()
        for _epoch in range(self.config.subgoal_epochs):
            model.train()
            for states, subgoals, weights in train_loader:
                states = states.to(device)
                subgoals = subgoals.to(device)
                weights = weights.to(device)
                targets = self._prepare_subgoal_targets(subgoals, rep_model)
                optimizer.zero_grad()
                loss, _metrics = model.compute_loss(states, targets, sample_weights=weights)
                loss.backward()
                optimizer.step()
            val_loss = self._validate_subgoal(model, val_loader, rep_model, device)
            if val_loss <= best_loss:
                best_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        model.eval()
        return model

    def _prepare_subgoal_targets(self, subgoals: torch.Tensor, rep_model: RepresentationModel) -> torch.Tensor:
        if self.config.target_space == "latent":
            with torch.no_grad():
                return rep_model(subgoals)
        return subgoals

    def _validate_subgoal(
        self,
        model: SubgoalModel,
        loader: DataLoader,
        rep_model: RepresentationModel,
        device: torch.device,
    ) -> float:
        model.eval()
        total = 0.0
        count = 0
        with torch.no_grad():
            for states, subgoals, weights in loader:
                states = states.to(device)
                subgoals = subgoals.to(device)
                weights = weights.to(device)
                targets = self._prepare_subgoal_targets(subgoals, rep_model)
                loss, _metrics = model.compute_loss(states, targets, sample_weights=weights)
                batch_size = states.shape[0]
                total += float(loss.item()) * batch_size
                count += batch_size
        return float(total / max(count, 1))


class TopRewardShapingRuntime(RewardShapingRuntime):
    def __init__(self, *, state_adapter: StateAdapter, **kwargs):
        self.state_adapter = state_adapter
        self.gamma = float(kwargs.get("gamma", 0.99))
        self.beta = float(kwargs.get("beta", 1.0))
        self.beta_start = float(kwargs.get("beta_start", self.beta))
        self.beta_warmup_steps = max(0, int(kwargs.get("beta_warmup_steps", 0)))
        self.phi_cap = float(kwargs.get("phi_cap", 1e-3))
        self.subgoal_update_interval = max(1, int(kwargs.get("subgoal_update_interval", 1)))
        self.use_tanh = bool(kwargs.get("use_tanh", True))
        self.device = torch.device(str(kwargs.get("device", "cpu")))
        self.state_scale = float(kwargs.get("state_scale", 1.0))
        self.storage_cfg = copy.deepcopy(kwargs.get("storage", {})) if isinstance(kwargs.get("storage"), dict) else {}

        artifact_path = kwargs.get("artifact_path") or kwargs.get("artifact_manifest") or kwargs.get("artifact_manifest_path")
        representation_checkpoint = kwargs.get("representation_checkpoint")
        subgoal_checkpoint = kwargs.get("subgoal_checkpoint")
        if artifact_path:
            artifact_root, _bundle_meta = resolve_directory_bundle(
                artifact_path,
                storage_cfg=self.storage_cfg,
                expected_type="reward_shaping_artifact",
            )
            artifact_root = Path(artifact_root).expanduser().resolve()
            manifest_candidate = artifact_root if artifact_root.is_file() else artifact_root / "artifact_manifest.json"
            artifact = json.loads(manifest_candidate.read_text(encoding="utf-8"))
            manifest_parent = manifest_candidate.parent
            representation_checkpoint = representation_checkpoint or self._resolve_artifact_ref(
                manifest_parent,
                artifact.get("representation_checkpoint"),
            )
            subgoal_checkpoint = subgoal_checkpoint or self._resolve_artifact_ref(
                manifest_parent,
                artifact.get("subgoal_checkpoint"),
            )
        if not representation_checkpoint or not subgoal_checkpoint:
            raise ValueError("TOP runtime requires artifact_path or both representation_checkpoint/subgoal_checkpoint")

        rep_payload = _load_torch_payload(representation_checkpoint, self.device)
        subgoal_payload = _load_torch_payload(subgoal_checkpoint, self.device)

        self.rep_model = RepresentationModel(
            state_dim=int(rep_payload["state_dim"]),
            action_dim=int(rep_payload["action_dim"]),
            latent_dim=int(rep_payload["latent_dim"]),
            hidden_dims=rep_payload["hidden_dims"],
            lambda_rec=float(rep_payload.get("lambda_rec", 0.0)),
            lambda_contrast=float(rep_payload.get("lambda_contrast", 1.0)),
            temperature=float(rep_payload.get("temperature", 1.0)),
        ).to(self.device)
        self.rep_model.load_state_dict(rep_payload["model_state_dict"])
        self.rep_model.eval()
        for parameter in self.rep_model.parameters():
            parameter.requires_grad = False

        self.subgoal_model = SubgoalModel(
            state_dim=int(subgoal_payload["state_dim"]),
            output_dim=int(subgoal_payload.get("output_dim", rep_payload["state_dim"])),
            hidden_dims=subgoal_payload["hidden_dims"],
        ).to(self.device)
        self.subgoal_model.load_state_dict(subgoal_payload["model_state_dict"])
        self.subgoal_model.eval()
        for parameter in self.subgoal_model.parameters():
            parameter.requires_grad = False

        self.target_space = str(subgoal_payload.get("target_space", "latent"))
        self.current_subgoal_latent: torch.Tensor | None = None
        self.phi = 0.0
        self.steps_since_update = 0
        self.total_env_steps = 0

    @staticmethod
    def _resolve_artifact_ref(base_dir: Path, reference: Any) -> str | None:
        text = str(reference or "").strip()
        if not text:
            return None
        candidate = Path(text)
        if candidate.is_absolute():
            return candidate.as_posix()
        return (base_dir / candidate).resolve().as_posix()

    def reset(self, observation: Any, info: Mapping[str, Any] | None = None) -> None:
        del info
        self.current_subgoal_latent = self._predict_subgoal_latent(observation)
        self.steps_since_update = 0
        self.phi = self._compute_phi(observation, self.current_subgoal_latent)

    def step(
        self,
        *,
        action: Any,
        next_observation: Any,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: Mapping[str, Any] | None = None,
    ) -> RewardShapingResult:
        del action, info
        if self.current_subgoal_latent is None:
            self.reset(next_observation)
        assert self.current_subgoal_latent is not None
        phi_next_same_goal = self._compute_phi(next_observation, self.current_subgoal_latent)
        real_terminal = bool(terminated or truncated)
        phi_next = 0.0 if real_terminal else phi_next_same_goal
        shaping = _compute_shaping_reward(
            phi=self.phi,
            phi_next=phi_next,
            gamma=self.gamma,
            phi_cap=self.phi_cap,
            use_tanh=self.use_tanh,
        )
        beta_now = self._current_beta()
        shaped_reward = float(reward) + beta_now * float(shaping.shaping_value)
        self.total_env_steps += 1
        if real_terminal:
            self.phi = 0.0
            self.steps_since_update = 0
        else:
            self.steps_since_update += 1
            if self.steps_since_update >= self.subgoal_update_interval:
                self.current_subgoal_latent = self._predict_subgoal_latent(next_observation)
                self.steps_since_update = 0
                self.phi = self._compute_phi(next_observation, self.current_subgoal_latent)
            else:
                self.phi = phi_next_same_goal
        return RewardShapingResult(
            raw_reward=float(reward),
            shaped_reward=float(shaped_reward),
            shaping_reward=float(beta_now * shaping.shaping_value),
            diagnostics={
                "algorithm": "top",
                "phi": shaping.phi,
                "phi_next": shaping.phi_next,
                "shaping_raw": shaping.shaping_raw,
                "shaping_value": shaping.shaping_value,
                "beta": beta_now,
                "real_terminal": real_terminal,
            },
        )

    def _current_beta(self) -> float:
        if self.beta_warmup_steps <= 0:
            return self.beta
        progress = min(self.total_env_steps / float(self.beta_warmup_steps), 1.0)
        return self.beta_start + (self.beta - self.beta_start) * progress

    def _to_tensor_state(self, observation: Any) -> torch.Tensor:
        state = self.state_adapter.transform_observation(observation)
        if self.state_scale != 1.0:
            state = state / self.state_scale
        return torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)

    def _predict_subgoal_latent(self, observation: Any) -> torch.Tensor:
        with torch.no_grad():
            state_tensor = self._to_tensor_state(observation)
            predicted = self.subgoal_model(state_tensor, deterministic=True)
            if self.target_space == "latent":
                return predicted
            return self.rep_model(predicted)

    def _compute_phi(self, observation: Any, subgoal_latent: torch.Tensor) -> float:
        with torch.no_grad():
            state_latent = self.rep_model(self._to_tensor_state(observation))
            distance = torch.norm(state_latent - subgoal_latent, p=2, dim=1)
        return -float(distance.item())
