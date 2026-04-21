from __future__ import annotations


def test_filter_job_result_payload_summary_view_extracts_compact_sections():
    from src.application.services.result_view_service import filter_job_result_payload

    payload = {
        "job_id": "job-001",
        "task": "train_and_evaluate",
        "status": "succeeded",
        "error": None,
        "result": {
            "train_success": True,
            "duration_seconds": 12.5,
            "model_path": "./artifacts/exported/jobs/job-001/train/model.zip",
            "tensorboard_path": "./artifacts/exported/jobs/job-001/train/logs/tensorboard",
            "step_trace": {
                "enabled": True,
                "path": "./artifacts/exported/jobs/job-001/train/evaluation/evaluation_steps.jsonl",
                "records": 64,
            },
            "artifact_index_path": "./artifacts/exported/jobs/job-001/train/artifact_index.json",
            "evaluation_results": {
                "mean_reward": 1.25,
                "mean_episode_length": 24.0,
                "success_rate": 0.75,
                "win_rate": 0.5,
                "num_episodes": 8,
            },
            "artifact_index": {
                "artifacts": {
                    "serviceLogPath": "./artifacts/exported/jobs/job-001/train/logs/service/train.log",
                }
            },
        },
    }

    filtered = filter_job_result_payload(payload, view="summary", include_config=False)

    assert filtered["job_id"] == "job-001"
    assert filtered["view"] == "summary"
    assert "result" not in filtered
    assert filtered["summary"]["train_success"] is True
    assert filtered["metrics"]["mean_reward"] == 1.25
    assert filtered["paths"]["tensorboard_path"].endswith("/logs/tensorboard")
    assert filtered["step_trace"]["records"] == 64


def test_filter_job_result_payload_configs_view_requires_include_config():
    from src.application.services.result_view_service import filter_job_result_payload

    payload = {
        "job_id": "job-002",
        "status": "succeeded",
        "submitted_config": {"task": "train"},
        "effective_config": {"task": "train", "training": {"algorithm": "PPO"}},
        "resolved_runtime": {"ray": {"address": "ray://127.0.0.1:10001"}},
    }

    without_configs = filter_job_result_payload(payload, view="configs", include_config=False)
    with_configs = filter_job_result_payload(payload, view="configs", include_config=True)

    assert "submitted_config" not in without_configs
    assert with_configs["submitted_config"]["task"] == "train"
    assert with_configs["effective_config"]["training"]["algorithm"] == "PPO"


def test_filter_job_result_payload_summary_view_uses_top_level_progress_for_running_job():
    from src.application.services.result_view_service import filter_job_result_payload

    payload = {
        "job_id": "job-003",
        "task": "train",
        "status": "running",
        "progress_percent": 37.5,
        "completed_iterations": 3,
        "total_iterations": 8,
        "result": {},
    }

    filtered = filter_job_result_payload(payload, view="summary", include_config=False)

    assert filtered["task"] == "train"
    assert filtered["status"] == "running"
    assert filtered["summary"]["progress_percent"] == 37.5
    assert filtered["summary"]["completed_iterations"] == 3
    assert filtered["summary"]["total_iterations"] == 8


def test_filter_job_result_payload_summary_view_keeps_failure_message():
    from src.application.services.result_view_service import filter_job_result_payload

    payload = {
        "job_id": "job-004",
        "task": "train_and_evaluate",
        "status": "failed",
        "message": "failed to start managed job actor",
        "error": None,
        "result": {},
    }

    filtered = filter_job_result_payload(payload, view="summary", include_config=False)

    assert filtered["message"] == "failed to start managed job actor"
    assert filtered["error"] is None


def test_filter_job_result_payload_summary_view_supports_plain_evaluate_result_shape():
    from src.application.services.result_view_service import filter_job_result_payload

    payload = {
        "job_id": "job-005",
        "task": "evaluate",
        "status": "succeeded",
        "message": "job completed",
        "result": {
            "mean_reward": 0.0,
            "mean_episode_length": 24.0,
            "num_episodes": 64,
            "success_rate": 0.0,
            "win_rate": 0.0,
            "metrics": {
                "std_episode_length": 0.0,
                "std_reward": 0.0,
                "success_count": 0,
                "win_count": 0,
            },
            "output_path": "./outputs/evaluation/evaluation_results.json",
            "step_trace": {"enabled": True, "records": 10},
        },
    }

    filtered = filter_job_result_payload(payload, view="summary", include_config=False)

    assert filtered["summary"]["num_episodes"] == 64
    assert filtered["metrics"]["mean_episode_length"] == 24.0
    assert filtered["metrics"]["mean_reward"] == 0.0
    assert filtered["metrics"]["raw_metrics"]["success_count"] == 0
