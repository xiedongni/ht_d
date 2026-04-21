from __future__ import annotations

import json
from pathlib import Path


def test_build_artifact_index_uses_project_relative_paths_and_hides_missing_eval_outputs(tmp_path: Path):
    from src.storage_utils import build_artifact_index

    project_root = tmp_path / "demo_project"
    task_root = project_root / "artifacts" / "exported" / "jobs" / "job-001" / "train"
    checkpoint_dir = task_root / "checkpoints"
    logs_dir = task_root / "logs"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / "service").mkdir(parents=True, exist_ok=True)
    (logs_dir / "coordinator").mkdir(parents=True, exist_ok=True)

    config = {
        "task": "train",
        "job_id": "job-001",
        "runtime_extensions": {
            "workspaces": [
                {
                    "uri": project_root.resolve().as_uri(),
                }
            ]
        },
        "storage": {
            "enabled": True,
            "resolved": {
                "backend": "filesystem",
                "root_dir": (project_root / "artifacts" / "exported").as_posix(),
                "job_root": (project_root / "artifacts" / "exported" / "jobs" / "job-001").as_posix(),
                "task_root": task_root.as_posix(),
                "service_log_dir": (logs_dir / "service").as_posix(),
                "service_log_path": (logs_dir / "service" / "train.log").as_posix(),
                "coordinator_log_dir": (logs_dir / "coordinator").as_posix(),
                "coordinator_log_path": (logs_dir / "coordinator" / "training.log").as_posix(),
                "checkpoint_dir": checkpoint_dir.as_posix(),
                "model_path": (checkpoint_dir / "model.zip").as_posix(),
                "evaluation_output_dir": (task_root / "evaluation").as_posix(),
                "evaluation_results_path": (task_root / "evaluation" / "evaluation_results.json").as_posix(),
                "artifact_index_path": (task_root / "artifact_index.json").as_posix(),
            },
        },
    }
    result = {
        "train_success": True,
        "checkpoint_path": (checkpoint_dir / "model.zip").as_posix(),
        "model_path": (checkpoint_dir / "model.zip").as_posix(),
        "submitted_config": {
            "training": {"checkpoint_dir": (project_root / "outputs" / "checkpoints").as_posix()},
        },
        "effective_config": {
            "storage": {"root_dir": (project_root / "artifacts" / "exported").as_posix()},
        },
        "resolved_runtime": {},
    }

    artifact_index = build_artifact_index(config, result)

    assert artifact_index is not None
    assert artifact_index["storage"]["rootDir"] == "./artifacts/exported"
    assert artifact_index["storage"]["taskRoot"] == "./artifacts/exported/jobs/job-001/train"
    assert artifact_index["artifacts"]["modelPath"] == "./artifacts/exported/jobs/job-001/train/checkpoints/model.zip"
    assert artifact_index["artifacts"]["evaluationOutputDir"] is None
    assert artifact_index["artifacts"]["evaluationResultsPath"] is None
    assert artifact_index["artifacts"]["tensorboardPath"] is None
    assert artifact_index["artifacts"]["stepTracePath"] is None
    assert artifact_index["config"]["submitted"]["training"]["checkpoint_dir"] == "./outputs/checkpoints"
    assert artifact_index["config"]["effective"]["storage"]["root_dir"] == "./artifacts/exported"


def test_build_artifact_index_includes_tensorboard_and_step_trace_paths(tmp_path: Path):
    from src.storage_utils import build_artifact_index

    project_root = tmp_path / "demo_project"
    task_root = project_root / "artifacts" / "exported" / "jobs" / "job-002" / "train_and_evaluate"
    checkpoint_dir = task_root / "checkpoints"
    logs_dir = task_root / "logs"
    evaluation_dir = task_root / "evaluation"
    tensorboard_dir = task_root / "logs" / "tensorboard"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / "service").mkdir(parents=True, exist_ok=True)
    (logs_dir / "coordinator").mkdir(parents=True, exist_ok=True)
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    tensorboard_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "task": "train_and_evaluate",
        "job_id": "job-002",
        "runtime_extensions": {
            "workspaces": [
                {
                    "uri": project_root.resolve().as_uri(),
                }
            ]
        },
        "storage": {
            "enabled": True,
            "resolved": {
                "backend": "filesystem",
                "root_dir": (project_root / "artifacts" / "exported").as_posix(),
                "job_root": (project_root / "artifacts" / "exported" / "jobs" / "job-002").as_posix(),
                "task_root": task_root.as_posix(),
                "service_log_dir": (logs_dir / "service").as_posix(),
                "service_log_path": (logs_dir / "service" / "train_and_evaluate.log").as_posix(),
                "coordinator_log_dir": (logs_dir / "coordinator").as_posix(),
                "coordinator_log_path": (logs_dir / "coordinator" / "training.log").as_posix(),
                "checkpoint_dir": checkpoint_dir.as_posix(),
                "model_path": (checkpoint_dir / "model.zip").as_posix(),
                "evaluation_output_dir": evaluation_dir.as_posix(),
                "evaluation_results_path": (evaluation_dir / "evaluation_results.json").as_posix(),
                "evaluation_step_trace_path": (evaluation_dir / "evaluation_steps.jsonl").as_posix(),
                "tensorboard_dir": tensorboard_dir.as_posix(),
                "artifact_index_path": (task_root / "artifact_index.json").as_posix(),
            },
        },
    }
    result = {
        "train_success": True,
        "checkpoint_path": (checkpoint_dir / "model.zip").as_posix(),
        "model_path": (checkpoint_dir / "model.zip").as_posix(),
        "output_path": (evaluation_dir / "evaluation_results.json").as_posix(),
        "tensorboard_path": tensorboard_dir.as_posix(),
        "step_trace_path": (evaluation_dir / "evaluation_steps.jsonl").as_posix(),
        "submitted_config": {},
        "effective_config": {},
        "resolved_runtime": {},
    }

    artifact_index = build_artifact_index(config, result)

    assert artifact_index is not None
    assert artifact_index["artifacts"]["tensorboardPath"] == "./artifacts/exported/jobs/job-002/train_and_evaluate/logs/tensorboard"
    assert artifact_index["artifacts"]["stepTracePath"] == "./artifacts/exported/jobs/job-002/train_and_evaluate/evaluation/evaluation_steps.jsonl"


def test_apply_storage_layout_supports_object_storage_backend(tmp_path: Path):
    from src.storage_utils import apply_storage_layout

    project_root = tmp_path / "demo_project"
    project_root.mkdir(parents=True, exist_ok=True)
    config = {
        "task": "train_and_evaluate",
        "job_id": "job-s3-001",
        "runtime_extensions": {
            "workspaces": [{"uri": project_root.resolve().as_uri()}],
        },
        "storage": {
            "enabled": True,
            "backend": "minio",
            "bucket": "satgame-data",
            "root_dir": "runs/demo",
            "local_cache_dir": (tmp_path / "cache").as_posix(),
            "s3": {
                "endpoint_url": "http://127.0.0.1:9000",
                "access_key_id": "minioadmin",
                "secret_access_key": "minioadmin",
            },
        },
        "training": {
            "tensorboard_log": True,
        },
    }

    resolved = apply_storage_layout(config)
    storage_resolved = resolved["storage"]["resolved"]

    assert storage_resolved["backend"] == "minio"
    assert storage_resolved["bucket"] == "satgame-data"
    assert storage_resolved["root_dir"] == "s3://satgame-data/runs/demo"
    assert storage_resolved["job_root"] == "s3://satgame-data/runs/demo/jobs/job-s3-001"
    assert storage_resolved["task_root"] == "s3://satgame-data/runs/demo/jobs/job-s3-001/train_and_evaluate"
    assert storage_resolved["remote_model_key"] == "runs/demo/jobs/job-s3-001/train_and_evaluate/checkpoints/model.zip"
    assert Path(storage_resolved["checkpoint_dir"]).is_dir()
    assert Path(storage_resolved["evaluation_output_dir"]).is_dir()


def test_persist_artifact_index_uploads_object_storage_and_rewrites_paths(tmp_path: Path, monkeypatch):
    from src import storage_utils

    uploads = []

    class _FakeObjectClient:
        endpoint_url = "http://127.0.0.1:9000"
        presign_expiration_s = 600

        def upload_file(self, local_path, bucket, key):
            uploads.append(("upload", Path(local_path).name, bucket, key))
            return {"uri": f"s3://{bucket}/{key}"}

        def presign_get_url(self, bucket, key, *, expires_in=None):
            uploads.append(("presign", bucket, key, expires_in))
            return f"http://127.0.0.1:9000/{bucket}/{key}"

    monkeypatch.setattr(storage_utils.ObjectStorageClient, "from_storage_config", lambda cfg: _FakeObjectClient())

    project_root = tmp_path / "demo_project"
    task_root = project_root / "artifacts" / "cache" / "jobs" / "job-s3-002" / "evaluate"
    checkpoint_dir = task_root / "checkpoints"
    logs_dir = task_root / "logs"
    evaluation_dir = task_root / "evaluation"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / "service").mkdir(parents=True, exist_ok=True)
    (logs_dir / "coordinator").mkdir(parents=True, exist_ok=True)
    evaluation_dir.mkdir(parents=True, exist_ok=True)

    service_log = logs_dir / "service" / "evaluate.log"
    coordinator_log = logs_dir / "coordinator" / "training.log"
    evaluation_results = evaluation_dir / "evaluation_results.json"
    step_trace = evaluation_dir / "evaluation_steps.jsonl"
    service_log.write_text("service-log\n", encoding="utf-8")
    coordinator_log.write_text("coord-log\n", encoding="utf-8")
    evaluation_results.write_text(json.dumps({"ok": True}), encoding="utf-8")
    step_trace.write_text(json.dumps({"episode": 1, "step": 1}) + "\n", encoding="utf-8")

    config = {
        "task": "evaluate",
        "job_id": "job-s3-002",
        "runtime_extensions": {
            "workspaces": [{"uri": project_root.resolve().as_uri()}],
        },
        "storage": {
            "enabled": True,
            "backend": "minio",
            "bucket": "satgame-data",
            "root_dir": "runs/demo",
            "resolved": {
                "backend": "minio",
                "bucket": "satgame-data",
                "root_dir": "s3://satgame-data/runs/demo",
                "job_root": "s3://satgame-data/runs/demo/jobs/job-s3-002",
                "task_root": "s3://satgame-data/runs/demo/jobs/job-s3-002/evaluate",
                "service_log_path": service_log.as_posix(),
                "coordinator_log_path": coordinator_log.as_posix(),
                "artifact_index_path": (task_root / "artifact_index.json").as_posix(),
                "remote_service_log_key": "runs/demo/jobs/job-s3-002/evaluate/logs/service/evaluate.log",
                "remote_coordinator_log_key": "runs/demo/jobs/job-s3-002/evaluate/logs/coordinator/training.log",
                "remote_evaluation_results_key": "runs/demo/jobs/job-s3-002/evaluate/evaluation/evaluation_results.json",
                "remote_evaluation_step_trace_key": "runs/demo/jobs/job-s3-002/evaluate/evaluation/evaluation_steps.jsonl",
                "remote_artifact_index_key": "runs/demo/jobs/job-s3-002/evaluate/artifact_index.json",
                "service_log_uri": "s3://satgame-data/runs/demo/jobs/job-s3-002/evaluate/logs/service/evaluate.log",
                "coordinator_log_uri": "s3://satgame-data/runs/demo/jobs/job-s3-002/evaluate/logs/coordinator/training.log",
                "evaluation_results_uri": "s3://satgame-data/runs/demo/jobs/job-s3-002/evaluate/evaluation/evaluation_results.json",
                "evaluation_step_trace_uri": "s3://satgame-data/runs/demo/jobs/job-s3-002/evaluate/evaluation/evaluation_steps.jsonl",
                "artifact_index_uri": "s3://satgame-data/runs/demo/jobs/job-s3-002/evaluate/artifact_index.json",
                "endpoint_url": "http://127.0.0.1:9000",
            },
        },
    }
    result = {
        "output_path": evaluation_results.as_posix(),
        "step_trace_path": step_trace.as_posix(),
        "submitted_config": {},
        "effective_config": {},
        "resolved_runtime": {},
    }

    persisted = storage_utils.persist_artifact_index(config, result)

    assert persisted["output_path"] == "http://127.0.0.1:9000/satgame-data/runs/demo/jobs/job-s3-002/evaluate/evaluation/evaluation_results.json"
    assert persisted["step_trace_path"] == "http://127.0.0.1:9000/satgame-data/runs/demo/jobs/job-s3-002/evaluate/evaluation/evaluation_steps.jsonl"
    assert persisted["artifact_index_path"] == "http://127.0.0.1:9000/satgame-data/runs/demo/jobs/job-s3-002/evaluate/artifact_index.json"
    assert persisted["artifact_index"]["storage"]["bucket"] == "satgame-data"
    assert any(item[0] == "upload" and item[1] == "artifact_index.json" for item in uploads)
