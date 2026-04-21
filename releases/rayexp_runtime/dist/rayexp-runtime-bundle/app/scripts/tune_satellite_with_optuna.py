import argparse
import copy
import json
import pathlib
import sys
import time
from pathlib import Path
from typing import Any, Dict

import optuna

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.engine.training_coordinator import TrainingCoordinator


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _build_trial_override(trial: optuna.Trial, trial_root: Path, total_timesteps: int, eval_episodes: int) -> Dict[str, Any]:
    capture_requires_visibility = trial.suggest_categorical("capture_requires_visibility", [False, True])
    override = {
        "training": {
            "total_timesteps": int(total_timesteps),
            "learning_rate": trial.suggest_float("learning_rate", 5e-5, 3e-4, log=True),
            "ent_coef": trial.suggest_float("ent_coef", 1e-4, 3e-3, log=True),
            "entropy_coeff_schedule": [
                [0, trial.params["ent_coef"]],
                [max(1, total_timesteps // 2), trial.suggest_float("mid_ent_coef", 1e-5, 8e-4, log=True)],
                [int(total_timesteps), 0.0],
            ],
            "n_eval_episodes": int(eval_episodes),
            "best_checkpoint_metric": "win_rate",
            "best_checkpoint_mode": "max",
            "best_checkpoint_eval_interval": 1,
            "best_checkpoint_num_episodes": int(eval_episodes),
            "restore_best_checkpoint_after_training": True,
            "checkpoint_dir": str(trial_root / "checkpoints"),
            "log_dir": str(trial_root / "logs"),
            "tensorboard_log": str(trial_root / "tensorboard"),
        },
        "evaluation": {
            "num_episodes": int(eval_episodes),
            "output_dir": str(trial_root / "evaluation"),
        },
        "environment": {
            "reward_scale": trial.suggest_float("reward_scale", 0.01, 0.05),
            "capture_bonus": trial.suggest_float("capture_bonus", 40.0, 140.0),
            "timeout_penalty": trial.suggest_float("timeout_penalty", 0.0, 60.0),
            "step_penalty": trial.suggest_float("step_penalty", 0.0, 0.05),
            "red_guidance_reward_weight": trial.suggest_float("red_guidance_reward_weight", 0.0, 2.0),
            "capture_requires_visibility": capture_requires_visibility,
            "capture_relative_speed_threshold": trial.suggest_float("capture_relative_speed_threshold", 6.0, 20.0),
        },
    }
    return override


def main() -> int:
    parser = argparse.ArgumentParser(description="Tune satellite PPO config with Optuna.")
    parser.add_argument("--config", required=True, help="Base config JSON path")
    parser.add_argument("--output", required=True, help="Output JSON summary path")
    parser.add_argument("--n-trials", type=int, default=6, help="Number of Optuna trials")
    parser.add_argument("--total-timesteps", type=int, default=32768, help="Training timesteps per trial")
    parser.add_argument("--eval-episodes", type=int, default=12, help="Evaluation episodes per trial")
    parser.add_argument("--seed", type=int, default=42, help="Sampler seed")
    args = parser.parse_args()

    base_config = json.loads(Path(args.config).read_text())
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    trial_root_base = output_path.parent / f"{output_path.stem}_trials"
    trial_root_base.mkdir(parents=True, exist_ok=True)

    trial_results = []

    def objective(trial: optuna.Trial) -> float:
        trial_root = trial_root_base / f"trial_{trial.number:03d}"
        override = _build_trial_override(trial, trial_root, args.total_timesteps, args.eval_episodes)
        config = _deep_merge(base_config, override)
        start = time.time()
        coordinator = None
        try:
            coordinator = TrainingCoordinator(config)
            coordinator.build_env(config["environment"])
            train_ok = coordinator.train()
            evaluation = coordinator.evaluate(n_episodes=args.eval_episodes)
            elapsed_s = round(time.time() - start, 3)
            result = {
                "trial": trial.number,
                "ok": bool(train_ok),
                "elapsed_s": elapsed_s,
                "value": float(evaluation.get("win_rate", 0.0)),
                "mean_length": float(evaluation.get("mean_length", 0.0)),
                "params": copy.deepcopy(trial.params),
                "override": override,
                "evaluation": evaluation,
            }
            trial_results.append(result)
            trial.set_user_attr("result", result)
            return float(evaluation.get("win_rate", 0.0)) - 0.001 * float(evaluation.get("mean_length", 0.0))
        finally:
            if coordinator is not None:
                coordinator.close()

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=args.n_trials)

    best = study.best_trial
    payload = {
        "base_config": args.config,
        "n_trials": args.n_trials,
        "total_timesteps": args.total_timesteps,
        "eval_episodes": args.eval_episodes,
        "best_trial": {
            "number": best.number,
            "value": best.value,
            "params": best.params,
            "result": best.user_attrs.get("result"),
        },
        "trials": trial_results,
    }
    output_path.write_text(json.dumps(payload, indent=2))
    print(output_path.as_posix(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
