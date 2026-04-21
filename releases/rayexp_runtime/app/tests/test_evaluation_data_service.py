from __future__ import annotations

import json
from pathlib import Path

import pytest

import src.evaluation_data_service as evaluation_data_service


class _FakeObjectClient:
    def __init__(self, objects: dict[str, str]) -> None:
        self._objects = objects
        self.presign_expiration_s = 1234

    def list_objects(self, bucket, *, prefix="", max_items=None):
        prefix_text = str(prefix or "").strip("/")
        items = []
        for key in sorted(self._objects):
            if prefix_text and not key.startswith(prefix_text):
                continue
            items.append(
                {
                    "bucket": bucket,
                    "key": key,
                    "uri": f"s3://{bucket}/{key}",
                    "size": len(self._objects[key].encode("utf-8")),
                    "last_modified": "2026-04-07T00:00:00Z",
                }
            )
            if max_items is not None and len(items) >= int(max_items):
                break
        return items

    def download_file(self, bucket, key, destination):
        dest = Path(destination)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(self._objects[str(key)], encoding="utf-8")
        return dest

    def upload_file(self, local_path, bucket, key):
        text = Path(local_path).read_text(encoding="utf-8")
        self._objects[str(key)] = text
        return {
            "bucket": str(bucket),
            "key": str(key),
            "uri": f"s3://{bucket}/{key}",
        }

    def presign_get_url(self, bucket, key, *, expires_in=None):
        ttl = int(expires_in or self.presign_expiration_s)
        return f"https://example.invalid/{bucket}/{key}?expires_in={ttl}"


def test_query_evaluation_data_supports_object_storage_sources(monkeypatch):
    bucket = "satgame-data"
    prefix = "runs/demo/jobs"
    artifact_key = f"{prefix}/job-s3-001/evaluate/artifact_index.json"
    eval_key = f"{prefix}/job-s3-001/evaluate/evaluation/evaluation_results.json"
    step_key = f"{prefix}/job-s3-001/evaluate/evaluation/evaluation_steps.jsonl"
    objects = {
        artifact_key: json.dumps(
            {
                "jobId": "job-s3-001",
                "task": "evaluate",
                "createdAt": "2026-04-07T12:00:00Z",
                "storage": {
                    "backend": "minio",
                    "bucket": bucket,
                },
                "artifacts": {
                    "evaluationResultsPath": f"s3://{bucket}/{eval_key}",
                    "stepTracePath": f"s3://{bucket}/{step_key}",
                },
            }
        ),
        eval_key: json.dumps(
            {
                "success": True,
                "num_episodes": 16,
                "mean_reward": 0.8,
                "mean_episode_length": 18.0,
                "success_rate": 0.625,
                "win_rate": 0.625,
                "step_trace": {
                    "enabled": True,
                    "path": f"s3://{bucket}/{step_key}",
                    "records": 2,
                },
            }
        ),
        step_key: "\n".join(
            [
                json.dumps({"episode": 1, "step": 0, "reward": 0.0}),
                json.dumps({"episode": 1, "step": 1, "reward": 1.0}),
            ]
        )
        + "\n",
    }

    monkeypatch.setattr(
        evaluation_data_service.ObjectStorageClient,
        "from_storage_config",
        lambda cfg: _FakeObjectClient(objects),
    )

    result = evaluation_data_service.query_evaluation_data(
        roots=[f"s3://{bucket}/{prefix}"],
        storage={"backend": "minio"},
        filters={
            "storage_backends": ["minio"],
            "min_win_rate": 0.5,
            "has_step_trace": True,
        },
    )

    assert result["total"] == 1
    item = result["items"][0]
    assert item["job_id"] == "job-s3-001"
    assert item["metrics"]["win_rate"] == pytest.approx(0.625)
    assert item["paths"]["artifact_index_path"] == f"s3://{bucket}/{artifact_key}"
    assert item["paths"]["step_trace_path"] == f"s3://{bucket}/{step_key}"

    detail = evaluation_data_service.get_evaluation_data_detail(
        path=item["source_path"],
        storage={"backend": "minio"},
        step_trace_query={"episode": 1, "start_step": 1, "end_step": 1, "limit": 5},
    )

    assert detail["record"]["artifact_index"]["jobId"] == "job-s3-001"
    assert detail["record"]["evaluation_results"]["num_episodes"] == 16
    assert detail["step_trace"]["returned_records"] == 1
    assert detail["step_trace"]["items"][0]["step"] == 1


def test_query_evaluation_data_rejects_unsupported_sort_key(tmp_path: Path):
    with pytest.raises(ValueError, match="unsupported sort_by"):
        evaluation_data_service.query_evaluation_data(
            roots=[tmp_path.as_posix()],
            sort_by="unknown_field",
        )


def test_query_evaluation_data_keeps_missing_sort_metrics_last(tmp_path: Path):
    jobs_root = tmp_path / "jobs"
    full_task_root = jobs_root / "job-full" / "evaluate"
    missing_task_root = jobs_root / "job-missing" / "evaluate"
    (full_task_root / "evaluation").mkdir(parents=True, exist_ok=True)
    (missing_task_root / "evaluation").mkdir(parents=True, exist_ok=True)

    (full_task_root / "artifact_index.json").write_text(
        json.dumps(
            {
                "jobId": "job-full",
                "task": "evaluate",
                "createdAt": "2026-04-07T12:00:00Z",
                "storage": {"backend": "filesystem"},
                "artifacts": {
                    "evaluationResultsPath": (full_task_root / "evaluation" / "evaluation_results.json").as_posix(),
                },
            }
        ),
        encoding="utf-8",
    )
    (full_task_root / "evaluation" / "evaluation_results.json").write_text(
        json.dumps({"success": True, "win_rate": 0.9, "num_episodes": 4}),
        encoding="utf-8",
    )

    (missing_task_root / "artifact_index.json").write_text(
        json.dumps(
            {
                "jobId": "job-missing",
                "task": "evaluate",
                "createdAt": "2026-04-07T11:00:00Z",
                "storage": {"backend": "filesystem"},
                "artifacts": {
                    "evaluationResultsPath": (missing_task_root / "evaluation" / "evaluation_results.json").as_posix(),
                },
            }
        ),
        encoding="utf-8",
    )
    (missing_task_root / "evaluation" / "evaluation_results.json").write_text(
        json.dumps({"success": True, "num_episodes": 4}),
        encoding="utf-8",
    )

    result = evaluation_data_service.query_evaluation_data(
        roots=[jobs_root.as_posix()],
        sort_by="win_rate",
        sort_order="desc",
    )

    assert [item["job_id"] for item in result["items"]] == ["job-full", "job-missing"]


def test_query_evaluation_data_skips_incomplete_artifact_bundles(tmp_path: Path):
    jobs_root = tmp_path / "jobs"
    healthy_task_root = jobs_root / "job-healthy" / "evaluate"
    broken_task_root = jobs_root / "job-broken" / "evaluate"
    (healthy_task_root / "evaluation").mkdir(parents=True, exist_ok=True)
    (broken_task_root / "evaluation").mkdir(parents=True, exist_ok=True)

    healthy_results_path = healthy_task_root / "evaluation" / "evaluation_results.json"
    healthy_index_path = healthy_task_root / "artifact_index.json"
    healthy_index_path.write_text(
        json.dumps(
            {
                "jobId": "job-healthy",
                "task": "evaluate",
                "createdAt": "2026-04-07T12:00:00Z",
                "storage": {"backend": "filesystem"},
                "artifacts": {
                    "evaluationResultsPath": healthy_results_path.as_posix(),
                },
            }
        ),
        encoding="utf-8",
    )
    healthy_results_path.write_text(
        json.dumps({"success": True, "win_rate": 1.0, "num_episodes": 8}),
        encoding="utf-8",
    )

    broken_index_path = broken_task_root / "artifact_index.json"
    broken_index_path.write_text(
        json.dumps(
            {
                "jobId": "job-broken",
                "task": "evaluate",
                "createdAt": "2026-04-07T11:00:00Z",
                "storage": {"backend": "filesystem"},
                "artifacts": {
                    "evaluationResultsPath": (broken_task_root / "evaluation" / "evaluation_results.json").as_posix(),
                },
            }
        ),
        encoding="utf-8",
    )

    result = evaluation_data_service.query_evaluation_data(
        roots=[jobs_root.as_posix()],
        sort_by="created_at",
        sort_order="desc",
    )

    assert result["discovered_sources"] == 2
    assert result["total"] == 1
    assert [item["job_id"] for item in result["items"]] == ["job-healthy"]


def test_export_evaluation_query_csv_can_group_records(tmp_path: Path):
    jobs_root = tmp_path / "jobs"
    eval_a = jobs_root / "job-a" / "evaluate"
    eval_b = jobs_root / "job-b" / "evaluate"
    for task_root, job_id, win_rate in [
        (eval_a, "job-a", 0.75),
        (eval_b, "job-b", 0.25),
    ]:
        (task_root / "evaluation").mkdir(parents=True, exist_ok=True)
        (task_root / "artifact_index.json").write_text(
            json.dumps(
                {
                    "jobId": job_id,
                    "task": "evaluate",
                    "createdAt": "2026-04-07T12:00:00Z",
                    "storage": {"backend": "filesystem"},
                    "artifacts": {
                        "evaluationResultsPath": (task_root / "evaluation" / "evaluation_results.json").as_posix(),
                    },
                }
            ),
            encoding="utf-8",
        )
        (task_root / "evaluation" / "evaluation_results.json").write_text(
            json.dumps({"success": True, "win_rate": win_rate, "mean_reward": win_rate, "num_episodes": 4}),
            encoding="utf-8",
        )

    output_path = tmp_path / "export" / "summary.csv"
    result = evaluation_data_service.export_evaluation_query_csv(
        roots=[jobs_root.as_posix()],
        query={
            "from": "evaluation_records",
            "select": [
                {"expr": "task"},
                {"agg": "count", "expr": "*", "alias": "n"},
                {"agg": "avg", "expr": "metrics.win_rate", "alias": "avg_win_rate"},
            ],
            "group_by": ["task"],
            "order_by": [{"expr": "avg_win_rate", "direction": "desc"}],
        },
        output={"path": output_path.as_posix()},
    )

    assert result["row_count"] == 1
    text = output_path.read_text(encoding="utf-8")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    assert lines[0] == "task,n,avg_win_rate"
    assert "evaluate,2,0.5" in lines[1]


def test_export_evaluation_query_csv_can_export_step_rows(tmp_path: Path):
    task_root = tmp_path / "jobs" / "job-step" / "evaluate"
    evaluation_dir = task_root / "evaluation"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    step_trace_path = evaluation_dir / "evaluation_steps.jsonl"
    step_trace_path.write_text(
        "\n".join(
            [
                json.dumps({"episode": 1, "step": 0, "reward": 0.1, "info": {"phase": "init"}}),
                json.dumps({"episode": 1, "step": 1, "reward": 0.2, "info": {"phase": "track"}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (task_root / "artifact_index.json").write_text(
        json.dumps(
            {
                "jobId": "job-step",
                "task": "evaluate",
                "createdAt": "2026-04-07T12:00:00Z",
                "storage": {"backend": "filesystem"},
                "artifacts": {
                    "evaluationResultsPath": (evaluation_dir / "evaluation_results.json").as_posix(),
                    "stepTracePath": step_trace_path.as_posix(),
                },
            }
        ),
        encoding="utf-8",
    )
    (evaluation_dir / "evaluation_results.json").write_text(
        json.dumps(
            {
                "success": True,
                "num_episodes": 1,
                "win_rate": 1.0,
                "step_trace": {"enabled": True, "path": step_trace_path.as_posix(), "records": 2},
            }
        ),
        encoding="utf-8",
    )

    output_path = tmp_path / "export" / "steps.csv"
    result = evaluation_data_service.export_evaluation_query_csv(
        roots=[(tmp_path / "jobs").as_posix()],
        query={
            "from": "evaluation_steps",
            "select": ["job_id", "episode", "step", "reward", {"expr": "info.phase", "alias": "phase"}],
            "where": [{"expr": "step", "op": ">=", "value": 1}],
        },
        output={"path": output_path.as_posix()},
    )

    assert result["row_count"] == 1
    lines = [line.strip() for line in output_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines[0] == "job_id,episode,step,reward,phase"
    assert lines[1] == "job-step,1,1,0.2,track"


def test_export_evaluation_query_csv_returns_download_url_for_object_storage(monkeypatch, tmp_path: Path):
    jobs_root = tmp_path / "jobs"
    task_root = jobs_root / "job-a" / "evaluate"
    (task_root / "evaluation").mkdir(parents=True, exist_ok=True)
    (task_root / "artifact_index.json").write_text(
        json.dumps(
            {
                "jobId": "job-a",
                "task": "evaluate",
                "createdAt": "2026-04-07T12:00:00Z",
                "storage": {"backend": "filesystem"},
                "artifacts": {
                    "evaluationResultsPath": (task_root / "evaluation" / "evaluation_results.json").as_posix(),
                },
            }
        ),
        encoding="utf-8",
    )
    (task_root / "evaluation" / "evaluation_results.json").write_text(
        json.dumps({"success": True, "win_rate": 0.75, "mean_reward": 0.75, "num_episodes": 4}),
        encoding="utf-8",
    )

    objects: dict[str, str] = {}
    monkeypatch.setattr(
        evaluation_data_service.ObjectStorageClient,
        "from_storage_config",
        lambda cfg: _FakeObjectClient(objects),
    )

    result = evaluation_data_service.export_evaluation_query_csv(
        roots=[jobs_root.as_posix()],
        query={
            "from": "evaluation_records",
            "select": ["job_id", {"expr": "metrics.win_rate", "alias": "win_rate"}],
            "order_by": [{"expr": "win_rate", "direction": "desc"}],
        },
        output={"path": "s3://demo-bucket/exports/eval_summary.csv"},
        storage={"backend": "minio"},
    )

    assert result["output"]["path"] == "s3://demo-bucket/exports/eval_summary.csv"
    assert result["output"]["s3_uri"] == "s3://demo-bucket/exports/eval_summary.csv"
    assert result["output"]["bucket"] == "demo-bucket"
    assert result["output"]["key"] == "exports/eval_summary.csv"
    assert result["output"]["download_url"] == "https://example.invalid/demo-bucket/exports/eval_summary.csv?expires_in=1234"
    assert result["output"]["presign_expiration_s"] == 1234
    assert objects["exports/eval_summary.csv"].splitlines()[0] == "job_id,win_rate"
