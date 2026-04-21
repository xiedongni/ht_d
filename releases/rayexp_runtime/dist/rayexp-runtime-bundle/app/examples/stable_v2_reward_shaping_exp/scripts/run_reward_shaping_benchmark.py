from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[3]
PROJECT_DIR = Path(__file__).resolve().parents[1]
if REPO_ROOT.as_posix() not in sys.path:
    sys.path.insert(0, REPO_ROOT.as_posix())


from src.application.services.config_service import ConfigService


TERMINAL_JOB_STATUSES = {"succeeded", "failed", "canceled", "cancelled"}


@dataclass
class JobRun:
    name: str
    experiment_path: Path
    job_id: str
    result_payload: dict[str, Any]

    @property
    def result(self) -> dict[str, Any]:
        return copy.deepcopy(self.result_payload.get("result") or {})


def parse_args():
    parser = argparse.ArgumentParser(description="Run baseline -> collect -> offline shaping -> shaping benchmark")
    parser.add_argument(
        "--project-dir",
        default=PROJECT_DIR.as_posix(),
        help="project root containing .rayexp/project.yaml",
    )
    parser.add_argument(
        "--base-experiment",
        default="experiments/train_eval_sensor_only_sparse_lstm.yaml",
        help="baseline experiment to clone",
    )
    parser.add_argument("--storage-ref", default="minio_remote_242")
    parser.add_argument("--collection-episodes", type=int, default=128)
    parser.add_argument("--artifact-device", default="cpu")
    parser.add_argument("--representation-epochs", type=int, default=20)
    parser.add_argument("--subgoal-epochs", type=int, default=20)
    parser.add_argument("--artifact-batch-size", type=int, default=512)
    parser.add_argument("--artifact-latent-dim", type=int, default=64)
    parser.add_argument("--shaping-beta", type=float, default=0.2)
    parser.add_argument("--shaping-beta-start", type=float, default=0.0)
    parser.add_argument("--shaping-beta-warmup-steps", type=int, default=4096)
    parser.add_argument("--shaping-phi-cap", type=float, default=0.001)
    parser.add_argument("--shaping-update-interval", type=int, default=8)
    parser.add_argument("--poll-interval", type=float, default=10.0)
    parser.add_argument("--status-timeout", type=float, default=7200.0)
    parser.add_argument("--keep-generated-configs", action="store_true")
    return parser.parse_args()


def _utc_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=False), encoding="utf-8")


def _run_cli_json(project_dir: Path, *args: str) -> dict[str, Any]:
    command = [sys.executable, "-m", "src.cli.app", "--project-dir", project_dir.as_posix(), *args, "--json"]
    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"command failed: {' '.join(command)}\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    stdout = completed.stdout.strip()
    if not stdout:
        return {}
    return json.loads(stdout)


def _submit_and_wait(
    project_dir: Path,
    experiment_path: Path,
    *,
    name: str,
    poll_interval: float,
    timeout_s: float,
) -> JobRun:
    submission = _run_cli_json(project_dir, "run", experiment_path.as_posix())
    job_id = str(submission.get("job_id") or "").strip()
    if not job_id:
        raise RuntimeError(f"{name}: submit result did not contain job_id: {submission}")

    start = time.time()
    while True:
        status_payload = _run_cli_json(project_dir, "jobs", "status", job_id)
        status = str(status_payload.get("status") or "").strip().lower()
        print(f"[{name}] job_id={job_id} status={status_payload.get('status')} progress={status_payload.get('progress_percent')}")
        if status in TERMINAL_JOB_STATUSES:
            break
        if time.time() - start > timeout_s:
            raise TimeoutError(f"{name}: timeout waiting for job {job_id}")
        time.sleep(poll_interval)

    result_payload = _run_cli_json(project_dir, "jobs", "result", job_id, "--view", "full")
    final_status = str(result_payload.get("status") or "").strip().lower()
    if final_status != "succeeded":
        raise RuntimeError(f"{name}: job {job_id} finished with status={final_status}: {json.dumps(result_payload, ensure_ascii=False, indent=2)}")
    return JobRun(name=name, experiment_path=experiment_path, job_id=job_id, result_payload=result_payload)


def _metric_block(job_run: JobRun) -> dict[str, Any]:
    result = job_run.result
    evaluation = result.get("evaluation_results") if isinstance(result.get("evaluation_results"), dict) else result
    return {
        "mean_reward": evaluation.get("mean_reward"),
        "mean_episode_length": evaluation.get("mean_episode_length", evaluation.get("mean_length")),
        "success_rate": evaluation.get("success_rate"),
        "win_rate": evaluation.get("win_rate"),
        "num_episodes": evaluation.get("num_episodes"),
    }


def _find_named_module_path(project_dir: Path, group: str, ref_name: str) -> Path:
    group_dir = project_dir / "configs" / group
    for path in sorted(group_dir.glob("*.yaml")):
        document = _load_yaml(path)
        export_name = str(document.get("export_name") or path.stem).strip()
        if ref_name in {path.stem, export_name}:
            return path
    raise FileNotFoundError(f"could not resolve {group} ref={ref_name}")


def _clone_environment_module(project_dir: Path, env_ref: str) -> dict[str, Any]:
    return _load_yaml(_find_named_module_path(project_dir, "environments", env_ref))


def _clone_experiment_doc(project_dir: Path, experiment_ref: str) -> dict[str, Any]:
    path = project_dir / experiment_ref
    return _load_yaml(path)


def _build_baseline_environment_doc(base_env_doc: dict[str, Any], name: str) -> dict[str, Any]:
    env_doc = copy.deepcopy(base_env_doc)
    env_doc["name"] = name
    env_doc["export_name"] = name
    environment_block = env_doc.setdefault("environment", {})
    environment_block["adapter"] = {
        "module": "demo_ext.reward_shaping.adapter",
        "name": "ProjectSingleAgentAdapter",
    }
    return env_doc


def _build_collection_environment_doc(
    baseline_env_doc: dict[str, Any],
    *,
    name: str,
    dataset_dir: str,
) -> dict[str, Any]:
    env_doc = copy.deepcopy(baseline_env_doc)
    env_doc["name"] = name
    env_doc["export_name"] = name
    env_doc["environment"]["trajectory_collection"] = {
        "enabled": True,
        "kind": "directory_npz",
        "output_dir": dataset_dir,
        "overwrite": True,
        "state_adapter": {
            "kind": "satellite_sensor_only",
        },
    }
    return env_doc


def _build_shaping_environment_doc(
    baseline_env_doc: dict[str, Any],
    *,
    name: str,
    artifact_path: str,
    gamma: float,
    beta: float,
    beta_start: float,
    beta_warmup_steps: int,
    phi_cap: float,
    subgoal_update_interval: int,
) -> dict[str, Any]:
    env_doc = copy.deepcopy(baseline_env_doc)
    env_doc["name"] = name
    env_doc["export_name"] = name
    env_doc["environment"]["reward_shaping"] = {
        "enabled": True,
        "algorithm": "top",
        "artifact_path": artifact_path,
        "gamma": float(gamma),
        "beta": float(beta),
        "beta_start": float(beta_start),
        "beta_warmup_steps": int(beta_warmup_steps),
        "phi_cap": float(phi_cap),
        "subgoal_update_interval": int(subgoal_update_interval),
        "use_tanh": True,
        "device": "cpu",
        "state_adapter": {
            "kind": "satellite_sensor_only",
        },
    }
    return env_doc


def _build_collector_algorithm_doc(
    *,
    name: str,
    dataset_dir: str,
    model_path: str,
    num_episodes: int,
    evaluation_seed: Any,
    policy_training_config: dict[str, Any],
) -> dict[str, Any]:
    return {
        "name": name,
        "export_name": name,
        "training": {
            "module": "demo_ext.reward_shaping.job_algorithms",
            "name": "PolicyTrajectoryCollectorAlgorithm",
            "checkpoint_dir": "./outputs/checkpoints",
            "tensorboard_log": False,
            "dataset_dir": dataset_dir,
            "model_path": model_path,
            "num_episodes": int(num_episodes),
            "deterministic": True,
            "evaluation_seed": evaluation_seed,
            "policy": copy.deepcopy(policy_training_config),
        },
    }


def _build_artifact_algorithm_doc(
    *,
    name: str,
    dataset_path: str,
    artifact_output_dir: str,
    args,
) -> dict[str, Any]:
    return {
        "name": name,
        "export_name": name,
        "training": {
            "module": "demo_ext.reward_shaping.job_algorithms",
            "name": "RewardShapingArtifactTrainerAlgorithm",
            "checkpoint_dir": "./outputs/checkpoints",
            "tensorboard_log": False,
            "dataset_path": dataset_path,
            "artifact_output_dir": artifact_output_dir,
            "trainer": {
                "algorithm": "top",
                "device": str(args.artifact_device),
                "representation_epochs": int(args.representation_epochs),
                "subgoal_epochs": int(args.subgoal_epochs),
                "batch_size": int(args.artifact_batch_size),
                "latent_dim": int(args.artifact_latent_dim),
                "representation_hidden_dims": [128, 128],
                "subgoal_hidden_dims": [128, 128],
                "task_type": "goal_conditioned",
                "goal_subgoal_n": -1,
                "train_ratio": 0.8,
                "seed": 20260419,
            },
        },
    }


def _build_experiment_doc(base_experiment_doc: dict[str, Any], *, name: str, environment_ref: str, algorithm_ref: str | None = None, storage_ref: str | None = None) -> dict[str, Any]:
    document = copy.deepcopy(base_experiment_doc)
    document["name"] = name
    experiment = document.setdefault("experiment", {})
    experiment["environment"] = environment_ref
    if algorithm_ref is not None:
        experiment["algorithm"] = algorithm_ref
    if storage_ref is not None:
        experiment["storage"] = storage_ref
    return document


def _build_collection_experiment_doc(base_experiment_doc: dict[str, Any], *, name: str, environment_ref: str, algorithm_ref: str, storage_ref: str) -> dict[str, Any]:
    document = copy.deepcopy(base_experiment_doc)
    document["name"] = name
    experiment = document["experiment"]
    experiment["task"] = "train"
    experiment["environment"] = environment_ref
    experiment["algorithm"] = algorithm_ref
    experiment["storage"] = storage_ref
    experiment.pop("evaluation", None)
    experiment.pop("training", None)
    experiment["parallelism"] = {
        "experiment_parallelism": 1,
        "training_parallelism": {"num_env_runners": 1},
        "simulation_parallelism": {"mode": "local_process"},
    }
    return document


def _build_artifact_training_experiment_doc(
    base_experiment_doc: dict[str, Any],
    *,
    name: str,
    algorithm_ref: str,
    storage_ref: str,
) -> dict[str, Any]:
    return {
        "name": name,
        "experiment": {
            "task": "train",
            "environment": "demo_counter_env",
            "task_definition": "demo_reward_task",
            "algorithm": algorithm_ref,
            "storage": storage_ref,
            "parallelism": {
                "experiment_parallelism": 1,
                "training_parallelism": {"num_env_runners": 1},
                "simulation_parallelism": {"mode": "local_process"},
            },
            "ray": copy.deepcopy(base_experiment_doc.get("experiment", {}).get("ray", {})),
        },
    }


def _report_markdown(report: dict[str, Any]) -> str:
    baseline = report["baseline"]["metrics"]
    shaping = report["shaping"]["metrics"]
    lines = [
        "# Reward Shaping Benchmark",
        "",
        f"- run_id: `{report['run_id']}`",
        f"- baseline_job_id: `{report['baseline']['job_id']}`",
        f"- collection_job_id: `{report['collection']['job_id']}`",
        f"- artifact_job_id: `{report['artifact_training']['job_id']}`",
        f"- shaping_job_id: `{report['shaping']['job_id']}`",
        "",
        "## Baseline",
        "",
        f"- win_rate: `{baseline.get('win_rate')}`",
        f"- success_rate: `{baseline.get('success_rate')}`",
        f"- mean_reward: `{baseline.get('mean_reward')}`",
        f"- mean_episode_length: `{baseline.get('mean_episode_length')}`",
        "",
        "## Shaping",
        "",
        f"- win_rate: `{shaping.get('win_rate')}`",
        f"- success_rate: `{shaping.get('success_rate')}`",
        f"- mean_reward: `{shaping.get('mean_reward')}`",
        f"- mean_episode_length: `{shaping.get('mean_episode_length')}`",
        "",
        "## Delta",
        "",
        f"- win_rate_delta: `{report['delta'].get('win_rate')}`",
        f"- success_rate_delta: `{report['delta'].get('success_rate')}`",
        f"- mean_reward_delta: `{report['delta'].get('mean_reward')}`",
        f"- mean_episode_length_delta: `{report['delta'].get('mean_episode_length')}`",
    ]
    return "\n".join(lines) + "\n"


def main():
    args = parse_args()
    project_dir = Path(args.project_dir).expanduser().resolve()
    base_experiment_doc = _clone_experiment_doc(project_dir, args.base_experiment)
    base_experiment = base_experiment_doc.get("experiment", {})
    base_env_ref = str(base_experiment.get("environment") or "").strip()
    if not base_env_ref:
        raise ValueError("base experiment does not define experiment.environment")

    rendered = ConfigService().render_experiment(project_dir, (project_dir / args.base_experiment).resolve())
    base_effective_training = copy.deepcopy(rendered.get("effective_config", {}).get("training", {}))
    if not isinstance(base_effective_training, dict) or not base_effective_training.get("module"):
        raise RuntimeError("failed to resolve effective baseline training config")

    run_id = _utc_run_id()
    output_root_rel = Path("outputs") / "reward_shaping" / "benchmark_runs" / run_id
    output_root = project_dir / output_root_rel
    generated = {
        "environments": project_dir / "configs" / "environments",
        "algorithms": project_dir / "configs" / "algorithms",
        "experiments": project_dir / "experiments",
    }

    baseline_env_name = f"benchmark_{run_id}_baseline_env"
    collection_env_name = f"benchmark_{run_id}_collection_env"
    shaping_env_name = f"benchmark_{run_id}_shaping_env"
    collector_alg_name = f"benchmark_{run_id}_collector_alg"
    artifact_alg_name = f"benchmark_{run_id}_artifact_alg"
    baseline_exp_name = f"benchmark_{run_id}_baseline_train_eval"
    collection_exp_name = f"benchmark_{run_id}_collect_dataset"
    artifact_exp_name = f"benchmark_{run_id}_train_artifact"
    shaping_exp_name = f"benchmark_{run_id}_shaping_train_eval"

    dataset_dir_rel = (output_root_rel / "dataset").as_posix()
    artifact_output_dir_rel = (output_root_rel / "artifact").as_posix()

    base_env_doc = _clone_environment_module(project_dir, base_env_ref)
    baseline_env_doc = _build_baseline_environment_doc(base_env_doc, baseline_env_name)
    _write_yaml(generated["environments"] / f"{baseline_env_name}.yaml", baseline_env_doc)

    baseline_experiment_doc = _build_experiment_doc(
        base_experiment_doc,
        name=baseline_exp_name,
        environment_ref=baseline_env_name,
        storage_ref=args.storage_ref,
    )
    baseline_experiment_path = generated["experiments"] / f"{baseline_exp_name}.yaml"
    _write_yaml(baseline_experiment_path, baseline_experiment_doc)

    baseline_run = _submit_and_wait(
        project_dir,
        baseline_experiment_path,
        name="baseline",
        poll_interval=float(args.poll_interval),
        timeout_s=float(args.status_timeout),
    )
    baseline_checkpoint = str(baseline_run.result.get("checkpoint_path") or baseline_run.result.get("model_path") or "").strip()
    if not baseline_checkpoint:
        raise RuntimeError(f"baseline run did not produce checkpoint_path: {baseline_run.result}")

    collection_env_doc = _build_collection_environment_doc(
        baseline_env_doc,
        name=collection_env_name,
        dataset_dir=dataset_dir_rel,
    )
    _write_yaml(generated["environments"] / f"{collection_env_name}.yaml", collection_env_doc)

    collector_algorithm_doc = _build_collector_algorithm_doc(
        name=collector_alg_name,
        dataset_dir=dataset_dir_rel,
        model_path=baseline_checkpoint,
        num_episodes=int(args.collection_episodes),
        evaluation_seed=base_effective_training.get("evaluation_seed"),
        policy_training_config=base_effective_training,
    )
    _write_yaml(generated["algorithms"] / f"{collector_alg_name}.yaml", collector_algorithm_doc)

    collection_experiment_doc = _build_collection_experiment_doc(
        baseline_experiment_doc,
        name=collection_exp_name,
        environment_ref=collection_env_name,
        algorithm_ref=collector_alg_name,
        storage_ref=args.storage_ref,
    )
    collection_experiment_path = generated["experiments"] / f"{collection_exp_name}.yaml"
    _write_yaml(collection_experiment_path, collection_experiment_doc)

    collection_run = _submit_and_wait(
        project_dir,
        collection_experiment_path,
        name="collection",
        poll_interval=float(args.poll_interval),
        timeout_s=float(args.status_timeout),
    )
    dataset_bundle_path = str(collection_run.result.get("checkpoint_path") or collection_run.result.get("model_path") or "").strip()
    if not dataset_bundle_path:
        raise RuntimeError(f"collection run did not produce dataset bundle checkpoint_path: {collection_run.result}")

    artifact_algorithm_doc = _build_artifact_algorithm_doc(
        name=artifact_alg_name,
        dataset_path=dataset_bundle_path,
        artifact_output_dir=artifact_output_dir_rel,
        args=args,
    )
    _write_yaml(generated["algorithms"] / f"{artifact_alg_name}.yaml", artifact_algorithm_doc)

    artifact_experiment_doc = _build_artifact_training_experiment_doc(
        base_experiment_doc,
        name=artifact_exp_name,
        algorithm_ref=artifact_alg_name,
        storage_ref=args.storage_ref,
    )
    artifact_experiment_path = generated["experiments"] / f"{artifact_exp_name}.yaml"
    _write_yaml(artifact_experiment_path, artifact_experiment_doc)

    artifact_run = _submit_and_wait(
        project_dir,
        artifact_experiment_path,
        name="artifact",
        poll_interval=float(args.poll_interval),
        timeout_s=float(args.status_timeout),
    )
    artifact_bundle_path = str(artifact_run.result.get("checkpoint_path") or artifact_run.result.get("model_path") or "").strip()
    if not artifact_bundle_path:
        raise RuntimeError(f"artifact run did not produce artifact bundle checkpoint_path: {artifact_run.result}")

    shaping_env_doc = _build_shaping_environment_doc(
        baseline_env_doc,
        name=shaping_env_name,
        artifact_path=artifact_bundle_path,
        gamma=float(base_effective_training.get("gamma", 0.99)),
        beta=float(args.shaping_beta),
        beta_start=float(args.shaping_beta_start),
        beta_warmup_steps=int(args.shaping_beta_warmup_steps),
        phi_cap=float(args.shaping_phi_cap),
        subgoal_update_interval=int(args.shaping_update_interval),
    )
    _write_yaml(generated["environments"] / f"{shaping_env_name}.yaml", shaping_env_doc)

    shaping_experiment_doc = _build_experiment_doc(
        baseline_experiment_doc,
        name=shaping_exp_name,
        environment_ref=shaping_env_name,
        storage_ref=args.storage_ref,
    )
    shaping_experiment_path = generated["experiments"] / f"{shaping_exp_name}.yaml"
    _write_yaml(shaping_experiment_path, shaping_experiment_doc)

    shaping_run = _submit_and_wait(
        project_dir,
        shaping_experiment_path,
        name="shaping",
        poll_interval=float(args.poll_interval),
        timeout_s=float(args.status_timeout),
    )

    baseline_metrics = _metric_block(baseline_run)
    shaping_metrics = _metric_block(shaping_run)
    delta = {}
    for key in ("win_rate", "success_rate", "mean_reward", "mean_episode_length"):
        left = baseline_metrics.get(key)
        right = shaping_metrics.get(key)
        delta[key] = None if left is None or right is None else float(right) - float(left)

    report = {
        "run_id": run_id,
        "project_dir": project_dir.as_posix(),
        "base_experiment": args.base_experiment,
        "generated_configs": {
            "baseline_experiment": baseline_experiment_path.as_posix(),
            "collection_experiment": collection_experiment_path.as_posix(),
            "artifact_experiment": artifact_experiment_path.as_posix(),
            "shaping_experiment": shaping_experiment_path.as_posix(),
        },
        "baseline": {
            "job_id": baseline_run.job_id,
            "metrics": baseline_metrics,
            "checkpoint_path": baseline_checkpoint,
        },
        "collection": {
            "job_id": collection_run.job_id,
            "dataset_bundle_path": dataset_bundle_path,
        },
        "artifact_training": {
            "job_id": artifact_run.job_id,
            "artifact_bundle_path": artifact_bundle_path,
        },
        "shaping": {
            "job_id": shaping_run.job_id,
            "metrics": shaping_metrics,
        },
        "delta": delta,
    }

    output_root.mkdir(parents=True, exist_ok=True)
    report_json_path = output_root / "benchmark_report.json"
    report_md_path = output_root / "benchmark_report.md"
    report_json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report_md_path.write_text(_report_markdown(report), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))

    if not args.keep_generated_configs:
        for path in [
            generated["environments"] / f"{baseline_env_name}.yaml",
            generated["environments"] / f"{collection_env_name}.yaml",
            generated["environments"] / f"{shaping_env_name}.yaml",
            generated["algorithms"] / f"{collector_alg_name}.yaml",
            generated["algorithms"] / f"{artifact_alg_name}.yaml",
            baseline_experiment_path,
            collection_experiment_path,
            artifact_experiment_path,
            shaping_experiment_path,
        ]:
            if path.exists():
                path.unlink()


if __name__ == "__main__":
    main()
