from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import types

import pytest


class _FakeGateway:
    def __init__(self):
        self.calls = []

    def validate_experiment(self, project_dir, experiment_ref):
        self.calls.append(("validate_experiment", project_dir, experiment_ref))
        return {"valid": True, "warnings": [], "errors": []}

    def render_experiment(self, project_dir, experiment_ref):
        self.calls.append(("render_experiment", project_dir, experiment_ref))
        return {
            "submitted_config": {"task": "train"},
            "effective_config": {"task": "train"},
            "resolved_runtime": {"execution": {"mode": "direct"}},
            "artifact_plan": {"policy": "local_cache_and_remote_persist"},
            "bundle_preview": {"workspace_root": str(project_dir)},
        }

    def submit_experiment(self, project_dir, experiment_ref):
        self.calls.append(("submit_experiment", project_dir, experiment_ref))
        return {
            "job_id": "job-cli-001",
            "task": "train",
            "status": "submitted",
            "submitted_config": {"task": "train"},
            "effective_config": {"task": "train"},
            "resolved_runtime": {"execution": {"mode": "direct"}},
            "artifact_plan": {"policy": "local_cache_and_remote_persist"},
            "warnings": [],
        }

    def validate_plan(self, project_dir, plan_ref):
        self.calls.append(("validate_plan", project_dir, plan_ref))
        return {"valid": True, "warnings": [], "errors": [], "plan_name": "demo"}

    def render_plan(self, project_dir, plan_ref):
        self.calls.append(("render_plan", project_dir, plan_ref))
        return {"plan_name": "demo", "steps": [], "execution": {"mode": "sequential"}}

    def submit_plan(self, project_dir, plan_ref):
        self.calls.append(("submit_plan", project_dir, plan_ref))
        return {
            "plan_run_id": "plan-cli-001",
            "plan_name": "demo",
            "status": "submitted",
            "warnings": [],
            "next": {
                "status": "rayexp plan status plan-cli-001",
                "logs": "rayexp plan logs plan-cli-001",
                "result": "rayexp plan result plan-cli-001",
            },
        }

    def list_plan_runs(self, filters=None):
        self.calls.append(("list_plan_runs", filters))
        return {"items": [{"plan_run_id": "plan-cli-001", "status": "submitted"}], "total": 1}

    def query_plan(self, plan_run_id):
        self.calls.append(("query_plan", plan_run_id))
        return {"plan_run_id": plan_run_id, "status": "running"}

    def get_plan_result(self, plan_run_id):
        self.calls.append(("get_plan_result", plan_run_id))
        return {
            "run_id": plan_run_id,
            "plan_run_id": plan_run_id,
            "plan_name": "demo",
            "status": "succeeded",
            "message": "plan succeeded",
            "summary": {"total_steps": 4, "succeeded_steps": 4},
            "outputs": {"checkpoint_path": "/tmp/model.zip"},
            "warnings": [],
            "steps": [{"id": "baseline_train", "status": "succeeded"}],
        }

    def get_plan_logs(self, plan_run_id, tail=200):
        self.calls.append(("get_plan_logs", plan_run_id, tail))
        return {"plan_run_id": plan_run_id, "tail": tail, "items": [{"message": "ok"}]}

    def query_job(self, job_id):
        self.calls.append(("query_job", job_id))
        return {
            "job_id": job_id,
            "status": "submitted",
            "message": "waiting for scheduling",
            "metadata": {"queue": "default"},
        }

    def get_job_result(self, job_id, *, view="full", include_config=False):
        self.calls.append(("get_job_result", job_id, view, include_config))
        return {
            "job_id": job_id,
            "status": "succeeded",
            "result": {"train_success": True},
            "artifacts": [{"kind": "model", "path": "/tmp/model.zip"}],
        }

    def cancel_job(self, job_id):
        self.calls.append(("cancel_job", job_id))
        return {
            "job_id": job_id,
            "status": "canceling",
            "message": "cancel requested",
        }

    def get_job_step_trace(self, job_id, *, episode=None, start_step=None, end_step=None, limit=None):
        self.calls.append(("get_job_step_trace", job_id, episode, start_step, end_step, limit))
        return {
            "job_id": job_id,
            "path": "/tmp/evaluation_steps.jsonl",
            "returned_records": 1,
            "items": [{"episode": episode or 1, "step": start_step or 1, "reward": 0.25}],
        }

    def list_jobs(self, filters=None):
        self.calls.append(("list_jobs", filters))
        return {
            "items": [
                {"job_id": "job-cli-001", "status": "submitted"},
                {"job_id": "job-cli-002", "status": "succeeded"},
            ],
            "total": 2,
        }

    def get_job_logs(self, job_id, tail=200):
        self.calls.append(("get_job_logs", job_id, tail))
        return {
            "job_id": job_id,
            "lines": ["log-1", "log-2"],
        }

    def fetch_artifacts(self, job_id):
        self.calls.append(("fetch_artifacts", job_id))
        return {
            "job_id": job_id,
            "artifacts": [{"kind": "model", "path": "/tmp/model.zip"}],
        }


def test_cli_status_reports_project_summary(rayexp_project):
    from src.cli.app import main

    stdout = io.StringIO()
    exit_code = main(["status"], cwd=rayexp_project, stdout=stdout)
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["project"]["name"] == "rayexp-demo"
    assert payload["project"]["root_dir"] == rayexp_project.resolve().as_posix()


def test_cli_config_validate_and_render_use_gateway(rayexp_project):
    from src.cli.app import main

    gateway = _FakeGateway()

    def _gateway_factory(mode, project_dir):
        assert mode == "direct"
        assert project_dir == rayexp_project
        return gateway

    validate_stdout = io.StringIO()
    validate_code = main(
        ["config", "validate", "experiments/train_demo.yaml"],
        cwd=rayexp_project,
        stdout=validate_stdout,
        gateway_factory=_gateway_factory,
    )
    validate_text = validate_stdout.getvalue()

    render_stdout = io.StringIO()
    render_code = main(
        ["config", "render", "experiments/train_demo.yaml"],
        cwd=rayexp_project,
        stdout=render_stdout,
        gateway_factory=_gateway_factory,
    )
    render_payload = json.loads(render_stdout.getvalue())

    assert validate_code == 0
    assert render_code == 0
    assert "valid: True" in validate_text
    assert "warnings: []" in validate_text
    assert "errors: []" in validate_text
    assert render_payload["artifact_plan"]["policy"] == "local_cache_and_remote_persist"
    assert gateway.calls == [
        ("validate_experiment", rayexp_project, rayexp_project / "experiments" / "train_demo.yaml"),
        ("render_experiment", rayexp_project, rayexp_project / "experiments" / "train_demo.yaml"),
    ]


def test_cli_config_validate_json_includes_migration_hints(rayexp_project):
    from src.cli.app import main

    class _InvalidSweepGateway(_FakeGateway):
        def validate_experiment(self, project_dir, experiment_ref):
            self.calls.append(("validate_experiment", project_dir, experiment_ref))
            return {
                "valid": False,
                "warnings": [],
                "errors": [
                    "experiment.sweep.training.total_timesteps: list-style sweep specs are no longer supported; "
                    "use an explicit descriptor such as {kind: values, values: [200000, 400000]}"
                ],
            }

    gateway = _InvalidSweepGateway()

    def _gateway_factory(mode, project_dir):
        assert mode == "direct"
        assert project_dir == rayexp_project
        return gateway

    stdout = io.StringIO()
    exit_code = main(
        ["config", "validate", "experiments/train_demo.yaml", "--json"],
        cwd=rayexp_project,
        stdout=stdout,
        gateway_factory=_gateway_factory,
    )
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["valid"] is False
    assert payload["migration_hints"] == [
        "Replace list-style sweep specs with an explicit descriptor, for example: "
        "experiment.sweep.training.total_timesteps: {kind: values, values: [200000, 400000]}"
    ]


def test_cli_config_render_summary_only_shows_sweep_cross_values(rayexp_project):
    from src.cli.app import main

    class _SweepGateway(_FakeGateway):
        def render_experiment(self, project_dir, experiment_ref):
            self.calls.append(("render_experiment", project_dir, experiment_ref))
            return {
                "submitted_config": {"task": "train"},
                "effective_config": {"task": "train", "training": {"total_timesteps": 2048}},
                "resolved_runtime": {"execution": {"mode": "direct"}},
                "artifact_plan": {"policy": "local_cache_and_remote_persist"},
                "bundle_preview": {"workspace_root": str(project_dir)},
                "sweep": {
                    "enabled": True,
                    "variant_count": 2,
                    "dimensions": [
                        {"path": "training.total_timesteps", "count": 2},
                        {"path": "training.lr", "count": 2},
                    ],
                },
                "variants": [
                    {
                        "variant_index": 0,
                        "variant_name": "training.total_timesteps=2048,training.lr=0.0001",
                        "sweep_values": {"training.total_timesteps": 2048, "training.lr": 0.0001},
                        "submitted_config": {"task": "train", "training": {"total_timesteps": 2048, "lr": 0.0001}},
                        "effective_config": {"task": "train", "training": {"total_timesteps": 2048, "lr": 0.0001}},
                    },
                    {
                        "variant_index": 1,
                        "variant_name": "training.total_timesteps=4096,training.lr=0.0003",
                        "sweep_values": {"training.total_timesteps": 4096, "training.lr": 0.0003},
                        "submitted_config": {"task": "train", "training": {"total_timesteps": 4096, "lr": 0.0003}},
                        "effective_config": {"task": "train", "training": {"total_timesteps": 4096, "lr": 0.0003}},
                    },
                ],
            }

    gateway = _SweepGateway()

    def _gateway_factory(mode, project_dir):
        assert mode == "direct"
        assert project_dir == rayexp_project
        return gateway

    stdout = io.StringIO()
    exit_code = main(
        ["config", "render", "experiments/train_demo.yaml", "--view", "summary"],
        cwd=rayexp_project,
        stdout=stdout,
        gateway_factory=_gateway_factory,
    )
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["task"] == "train"
    assert payload["sweep"]["enabled"] is True
    assert payload["sweep"]["variant_count"] == 2
    assert payload["variants"][0]["sweep_values"] == {"training.total_timesteps": 2048, "training.lr": 0.0001}
    assert "effective_config" not in payload
    assert "artifact_plan" not in payload


def test_cli_run_uses_direct_gateway_in_direct_mode(rayexp_project):
    from src.cli.app import main

    gateway = _FakeGateway()

    def _gateway_factory(mode, project_dir):
        assert mode == "direct"
        assert project_dir == rayexp_project
        return gateway

    stdout = io.StringIO()
    exit_code = main(
        ["run", "experiments/train_demo.yaml"],
        cwd=rayexp_project,
        stdout=stdout,
        gateway_factory=_gateway_factory,
    )
    text = stdout.getvalue()

    assert exit_code == 0
    assert "job_id: job-cli-001" in text
    assert "status: submitted" in text
    assert "rayexp jobs status job-cli-001" in text
    assert gateway.calls == [
        ("submit_experiment", rayexp_project, rayexp_project / "experiments" / "train_demo.yaml"),
    ]


def test_cli_plan_commands_use_gateway(rayexp_project):
    from src.cli.app import main

    gateway = _FakeGateway()

    def _gateway_factory(mode, project_dir):
        assert mode == "direct"
        assert project_dir == rayexp_project
        return gateway

    stdout = io.StringIO()
    exit_code = main(
        ["plan", "run", "plans/demo.yaml"],
        cwd=rayexp_project,
        stdout=stdout,
        gateway_factory=_gateway_factory,
    )
    text = stdout.getvalue()

    status_stdout = io.StringIO()
    status_code = main(
        ["plan", "status", "plan-cli-001", "--json"],
        cwd=rayexp_project,
        stdout=status_stdout,
        gateway_factory=_gateway_factory,
    )
    status_payload = json.loads(status_stdout.getvalue())

    assert exit_code == 0
    assert status_code == 0
    assert "plan_run_id: plan-cli-001" in text
    assert "rayexp plan status plan-cli-001" in text
    assert status_payload["status"] == "running"
    assert gateway.calls == [
        ("submit_plan", rayexp_project, rayexp_project / "plans" / "demo.yaml"),
        ("query_plan", "plan-cli-001"),
    ]


def test_cli_plan_result_supports_summary_view(rayexp_project):
    from src.cli.app import main

    gateway = _FakeGateway()

    def _gateway_factory(mode, project_dir):
        assert mode == "direct"
        assert project_dir == rayexp_project
        return gateway

    stdout = io.StringIO()
    exit_code = main(
        ["plan", "result", "plan-cli-001", "--view", "summary", "--json"],
        cwd=rayexp_project,
        stdout=stdout,
        gateway_factory=_gateway_factory,
    )
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["plan_run_id"] == "plan-cli-001"
    assert payload["summary"] == {"total_steps": 4, "succeeded_steps": 4}
    assert payload["outputs"] == {"checkpoint_path": "/tmp/model.zip"}
    assert "steps" not in payload
    assert gateway.calls == [("get_plan_result", "plan-cli-001")]


def test_cli_plan_commands_forward_input_overrides(rayexp_project):
    from src.cli.app import main

    class _PlanInputGateway(_FakeGateway):
        def validate_plan(self, project_dir, plan_ref, *, inputs=None):
            self.calls.append(("validate_plan", project_dir, plan_ref, inputs))
            return {"valid": True, "warnings": [], "errors": [], "plan_name": "demo", "inputs": inputs or {}}

        def render_plan(self, project_dir, plan_ref, *, inputs=None):
            self.calls.append(("render_plan", project_dir, plan_ref, inputs))
            return {"plan_name": "demo", "steps": [], "execution": {"mode": "sequential"}, "inputs": inputs or {}}

        def submit_plan(self, project_dir, plan_ref, *, inputs=None):
            self.calls.append(("submit_plan", project_dir, plan_ref, inputs))
            return {
                "plan_run_id": "plan-cli-001",
                "plan_name": "demo",
                "status": "submitted",
                "inputs": inputs or {},
                "warnings": [],
                "next": {
                    "status": "rayexp plan status plan-cli-001",
                    "logs": "rayexp plan logs plan-cli-001",
                    "result": "rayexp plan result plan-cli-001",
                },
            }

    gateway = _PlanInputGateway()

    def _gateway_factory(mode, project_dir):
        assert mode == "direct"
        assert project_dir == rayexp_project
        return gateway

    validate_stdout = io.StringIO()
    validate_code = main(
        ["plan", "validate", "plans/demo.yaml", "--input", "baseline_total_timesteps=2048", "--input", "dry_run=true", "--json"],
        cwd=rayexp_project,
        stdout=validate_stdout,
        gateway_factory=_gateway_factory,
    )
    render_stdout = io.StringIO()
    render_code = main(
        ["plan", "render", "plans/demo.yaml", "--input", "shaped_total_timesteps=1024", "--input", "scale=0.25", "--json"],
        cwd=rayexp_project,
        stdout=render_stdout,
        gateway_factory=_gateway_factory,
    )
    run_stdout = io.StringIO()
    run_code = main(
        ["plan", "run", "plans/demo.yaml", "--input", "dataset_num_episodes=64", "--input", "note='fast-debug'"],
        cwd=rayexp_project,
        stdout=run_stdout,
        gateway_factory=_gateway_factory,
    )

    assert validate_code == 0
    assert render_code == 0
    assert run_code == 0
    assert gateway.calls == [
        (
            "validate_plan",
            rayexp_project,
            rayexp_project / "plans" / "demo.yaml",
            {"baseline_total_timesteps": 2048, "dry_run": True},
        ),
        (
            "render_plan",
            rayexp_project,
            rayexp_project / "plans" / "demo.yaml",
            {"shaped_total_timesteps": 1024, "scale": 0.25},
        ),
        (
            "submit_plan",
            rayexp_project,
            rayexp_project / "plans" / "demo.yaml",
            {"dataset_num_episodes": 64, "note": "fast-debug"},
        ),
    ]


def test_cli_run_reports_batch_submission_when_experiment_uses_sweep(rayexp_project):
    from src.cli.app import main

    class _BatchGateway(_FakeGateway):
        def submit_experiment(self, project_dir, experiment_ref):
            self.calls.append(("submit_experiment", project_dir, experiment_ref))
            return {
                "mode": "batch",
                "count": 2,
                "task": "train",
                "status": "submitted",
                "warnings": [],
                "items": [
                    {
                        "variant_index": 0,
                        "variant_name": "training.total_timesteps=2048",
                        "sweep_values": {"training.total_timesteps": 2048},
                        "job_id": "job-cli-001",
                        "task": "train",
                        "status": "submitted",
                    },
                    {
                        "variant_index": 1,
                        "variant_name": "training.total_timesteps=4096",
                        "sweep_values": {"training.total_timesteps": 4096},
                        "job_id": "job-cli-002",
                        "task": "train",
                        "status": "submitted",
                    },
                ],
            }

    gateway = _BatchGateway()

    def _gateway_factory(mode, project_dir):
        assert mode == "direct"
        assert project_dir == rayexp_project
        return gateway

    stdout = io.StringIO()
    exit_code = main(
        ["run", "experiments/train_demo.yaml"],
        cwd=rayexp_project,
        stdout=stdout,
        gateway_factory=_gateway_factory,
    )
    text = stdout.getvalue()

    assert exit_code == 0
    assert "mode: batch" in text
    assert "count: 2" in text
    assert "job-cli-001" in text
    assert "job-cli-002" in text
    assert gateway.calls == [
        ("submit_experiment", rayexp_project, rayexp_project / "experiments" / "train_demo.yaml"),
    ]


def test_cli_run_uses_service_gateway_in_service_mode(rayexp_project):
    from src.cli.app import main

    project_file = rayexp_project / ".rayexp" / "project.yaml"
    project_file.write_text(
        textwrap.dedent(
            """
            project:
              name: rayexp-demo

            system:
              execution:
                mode: service
                service:
                  base_url: http://127.0.0.1:18080
              ray:
                mode: remote
                address: ray://127.0.0.1:10001
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    gateway = _FakeGateway()

    def _gateway_factory(mode, project_dir):
        assert mode == "service"
        assert project_dir == rayexp_project
        return gateway

    stdout = io.StringIO()
    exit_code = main(
        ["run", "experiments/train_demo.yaml"],
        cwd=rayexp_project,
        stdout=stdout,
        gateway_factory=_gateway_factory,
    )
    text = stdout.getvalue()

    assert exit_code == 0
    assert "job_id: job-cli-001" in text
    assert gateway.calls == [
        ("submit_experiment", rayexp_project, rayexp_project / "experiments" / "train_demo.yaml"),
    ]


def test_cli_data_export_csv_can_write_local_file(rayexp_project):
    from src.cli.app import main

    jobs_root = rayexp_project / "artifacts" / "exported" / "jobs"
    task_root = jobs_root / "job-export-cli" / "evaluate"
    evaluation_dir = task_root / "evaluation"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    (task_root / "artifact_index.json").write_text(
        json.dumps(
            {
                "jobId": "job-export-cli",
                "task": "evaluate",
                "createdAt": "2026-04-07T12:00:00Z",
                "storage": {"backend": "filesystem"},
                "artifacts": {
                    "evaluationResultsPath": (evaluation_dir / "evaluation_results.json").as_posix(),
                },
            }
        ),
        encoding="utf-8",
    )
    (evaluation_dir / "evaluation_results.json").write_text(
        json.dumps(
            {
                "success": True,
                "num_episodes": 4,
                "mean_reward": 0.75,
                "win_rate": 0.75,
            }
        ),
        encoding="utf-8",
    )

    query_dir = rayexp_project / "queries"
    query_dir.mkdir(parents=True, exist_ok=True)
    query_path = query_dir / "export_eval.json"
    query_path.write_text(
        json.dumps(
            {
                "roots": [jobs_root.as_posix()],
                "query": {
                    "from": "evaluation_records",
                    "select": [
                        "job_id",
                        {"expr": "metrics.win_rate", "alias": "win_rate"},
                    ],
                },
                "output": {
                    "path": (rayexp_project / "exports" / "evaluation.csv").as_posix(),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    stdout = io.StringIO()
    exit_code = main(
        ["data", "export-csv", "queries/export_eval.json"],
        cwd=rayexp_project,
        stdout=stdout,
    )

    assert exit_code == 0
    text = stdout.getvalue()
    assert "dataset: evaluation_records" in text
    assert "row_count: 1" in text
    csv_path = rayexp_project / "exports" / "evaluation.csv"
    assert csv_path.is_file()
    lines = [line.strip() for line in csv_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines[0] == "job_id,win_rate"
    assert lines[1] == "job-export-cli,0.75"


def test_cli_data_query_can_read_local_evaluation_records(rayexp_project):
    from src.cli.app import main

    jobs_root = rayexp_project / "artifacts" / "exported" / "jobs"
    task_root = jobs_root / "job-query-cli" / "evaluate"
    evaluation_dir = task_root / "evaluation"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    (task_root / "artifact_index.json").write_text(
        json.dumps(
            {
                "jobId": "job-query-cli",
                "task": "evaluate",
                "createdAt": "2026-04-07T12:00:00Z",
                "storage": {"backend": "filesystem"},
                "artifacts": {
                    "evaluationResultsPath": (evaluation_dir / "evaluation_results.json").as_posix(),
                },
            }
        ),
        encoding="utf-8",
    )
    (evaluation_dir / "evaluation_results.json").write_text(
        json.dumps(
            {
                "success": True,
                "num_episodes": 4,
                "mean_reward": 0.75,
                "win_rate": 0.75,
            }
        ),
        encoding="utf-8",
    )

    query_dir = rayexp_project / "queries"
    query_dir.mkdir(parents=True, exist_ok=True)
    query_path = query_dir / "query_eval.json"
    query_path.write_text(
        json.dumps(
            {
                "roots": [jobs_root.as_posix()],
                "filters": {"tasks": ["evaluate"], "min_win_rate": 0.5},
                "limit": 10,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    stdout = io.StringIO()
    exit_code = main(
        ["data", "query", "queries/query_eval.json"],
        cwd=rayexp_project,
        stdout=stdout,
    )

    assert exit_code == 0
    text = stdout.getvalue()
    assert "total: 1" in text
    assert "job-query-cli" in text


def test_cli_data_export_csv_uses_http_service_in_service_mode(rayexp_project, monkeypatch):
    from src.cli.app import main

    project_file = rayexp_project / ".rayexp" / "project.yaml"
    project_file.write_text(
        textwrap.dedent(
            """
            project:
              name: rayexp-demo

            system:
              execution:
                mode: service
                service:
                  base_url: http://127.0.0.1:18083
              ray:
                mode: remote
                address: ray://127.0.0.1:10001
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    query_dir = rayexp_project / "queries"
    query_dir.mkdir(parents=True, exist_ok=True)
    query_path = query_dir / "export_eval_remote.json"
    query_path.write_text(
        json.dumps(
            {
                "roots": ["s3://demo/jobs"],
                "storage": {
                    "backend": "minio",
                    "s3": {
                        "endpoint_url": "http://127.0.0.1:9000",
                        "access_key_id": "demo",
                        "secret_access_key": "secret",
                    },
                },
                "query": {
                    "from": "evaluation_records",
                    "select": ["job_id", {"expr": "metrics.win_rate", "alias": "win_rate"}],
                },
                "output": {
                    "path": "s3://demo/exports/evaluation.csv",
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    captured = {}

    def _fake_post(base_url, path, payload):
        captured["base_url"] = base_url
        captured["path"] = path
        captured["payload"] = payload
        return {
            "success": True,
            "data": {
                "dataset": "evaluation_records",
                "row_count": 3,
                "output": {"path": "s3://demo/exports/evaluation.csv", "format": "csv", "compression": None},
            },
        }

    monkeypatch.setattr("src.cli.app._post_json_request", _fake_post)

    stdout = io.StringIO()
    exit_code = main(
        ["data", "export-csv", "queries/export_eval_remote.json", "--json"],
        cwd=rayexp_project,
        stdout=stdout,
    )

    assert exit_code == 0
    payload = json.loads(stdout.getvalue())
    assert payload["dataset"] == "evaluation_records"
    assert payload["row_count"] == 3
    assert captured["base_url"] == "http://127.0.0.1:18083"
    assert captured["path"] == "/data/evaluations/export/csv"
    assert captured["payload"]["query"]["from"] == "evaluation_records"


def test_cli_data_query_uses_http_service_in_service_mode(rayexp_project, monkeypatch):
    from src.cli.app import main

    project_file = rayexp_project / ".rayexp" / "project.yaml"
    project_file.write_text(
        textwrap.dedent(
            """
            project:
              name: rayexp-demo

            system:
              execution:
                mode: service
                service:
                  base_url: http://127.0.0.1:18083
              ray:
                mode: remote
                address: ray://127.0.0.1:10001
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    query_dir = rayexp_project / "queries"
    query_dir.mkdir(parents=True, exist_ok=True)
    query_path = query_dir / "query_eval_remote.json"
    query_path.write_text(
        json.dumps(
            {
                "roots": ["s3://demo/jobs"],
                "storage": {
                    "backend": "minio",
                    "s3": {
                        "endpoint_url": "http://127.0.0.1:9000",
                        "access_key_id": "demo",
                        "secret_access_key": "secret",
                    },
                },
                "filters": {"tasks": ["evaluate"], "has_step_trace": True},
                "limit": 5,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    captured = {}

    def _fake_post(base_url, path, payload):
        captured["base_url"] = base_url
        captured["path"] = path
        captured["payload"] = payload
        return {
            "success": True,
            "data": {
                "total": 2,
                "returned": 2,
                "items": [{"job_id": "job-a"}, {"job_id": "job-b"}],
            },
        }

    monkeypatch.setattr("src.cli.app._post_json_request", _fake_post)

    stdout = io.StringIO()
    exit_code = main(
        ["data", "query", "queries/query_eval_remote.json", "--json"],
        cwd=rayexp_project,
        stdout=stdout,
    )

    assert exit_code == 0
    payload = json.loads(stdout.getvalue())
    assert payload["total"] == 2
    assert len(payload["items"]) == 2
    assert captured["base_url"] == "http://127.0.0.1:18083"
    assert captured["path"] == "/data/evaluations/query"
    assert captured["payload"]["filters"]["has_step_trace"] is True


def test_cli_jobs_status_default_output_is_human_readable(rayexp_project):
    from src.cli.app import main

    gateway = _FakeGateway()

    def _gateway_factory(mode, project_dir):
        assert mode == "direct"
        assert project_dir == rayexp_project
        return gateway

    stdout = io.StringIO()
    exit_code = main(
        ["jobs", "status", "job-cli-001"],
        cwd=rayexp_project,
        stdout=stdout,
        gateway_factory=_gateway_factory,
    )
    text = stdout.getvalue()

    assert exit_code == 0
    assert "job_id: job-cli-001" in text
    assert "status: submitted" in text
    assert "message: waiting for scheduling" in text
    assert gateway.calls == [("query_job", "job-cli-001")]


def test_cli_jobs_status_supports_json_output(rayexp_project):
    from src.cli.app import main

    gateway = _FakeGateway()

    def _gateway_factory(mode, project_dir):
        assert mode == "direct"
        assert project_dir == rayexp_project
        return gateway

    stdout = io.StringIO()
    exit_code = main(
        ["jobs", "status", "job-cli-001", "--json"],
        cwd=rayexp_project,
        stdout=stdout,
        gateway_factory=_gateway_factory,
    )
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["job_id"] == "job-cli-001"
    assert payload["status"] == "submitted"
    assert gateway.calls == [("query_job", "job-cli-001")]


def test_cli_jobs_result_and_cancel_use_gateway(rayexp_project):
    from src.cli.app import main

    gateway = _FakeGateway()

    def _gateway_factory(mode, project_dir):
        assert mode == "direct"
        assert project_dir == rayexp_project
        return gateway

    result_stdout = io.StringIO()
    result_code = main(
        ["jobs", "result", "job-cli-001", "--json"],
        cwd=rayexp_project,
        stdout=result_stdout,
        gateway_factory=_gateway_factory,
    )
    result_payload = json.loads(result_stdout.getvalue())

    cancel_stdout = io.StringIO()
    cancel_code = main(
        ["jobs", "cancel", "job-cli-001", "--json"],
        cwd=rayexp_project,
        stdout=cancel_stdout,
        gateway_factory=_gateway_factory,
    )
    cancel_payload = json.loads(cancel_stdout.getvalue())

    assert result_code == 0
    assert cancel_code == 0
    assert result_payload["result"]["train_success"] is True
    assert cancel_payload["status"] == "canceling"
    assert gateway.calls == [
        ("get_job_result", "job-cli-001", "full", False),
        ("cancel_job", "job-cli-001"),
    ]


def test_cli_jobs_step_trace_reads_records_and_filters_by_step_range(rayexp_project):
    from src.cli.app import main

    gateway = _FakeGateway()

    def _gateway_factory(mode, project_dir):
        assert mode == "direct"
        assert project_dir == rayexp_project
        return gateway

    stdout = io.StringIO()
    exit_code = main(
        [
            "jobs",
            "step-trace",
            "job-cli-001",
            "--episode",
            "1",
            "--start-step",
            "2",
            "--end-step",
            "3",
            "--limit",
            "5",
            "--json",
        ],
        cwd=rayexp_project,
        stdout=stdout,
        gateway_factory=_gateway_factory,
    )
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["job_id"] == "job-cli-001"
    assert payload["returned_records"] == 1
    assert [item["step"] for item in payload["items"]] == [2]
    assert gateway.calls == [
        ("get_job_step_trace", "job-cli-001", 1, 2, 3, 5),
    ]


def test_cli_jobs_step_trace_rejects_invalid_step_range(rayexp_project):
    from src.cli.app import main

    stdout = io.StringIO()
    try:
        main(
            ["jobs", "step-trace", "job-cli-001", "--start-step", "5", "--end-step", "2", "--json"],
            cwd=rayexp_project,
            stdout=stdout,
        )
    except ValueError as exc:
        assert "--start-step cannot be greater than --end-step" in str(exc)
    else:
        raise AssertionError("expected ValueError for invalid step range")


def test_cli_jobs_step_trace_falls_back_to_local_artifact_index_when_job_manager_misses(rayexp_project):
    from src.cli.app import main

    job_id = "job-cli-archived-001"
    step_trace_path = (
        rayexp_project
        / "artifacts"
        / "exported"
        / "jobs"
        / job_id
        / "train_and_evaluate"
        / "evaluation"
        / "evaluation_steps.jsonl"
    )
    step_trace_path.parent.mkdir(parents=True, exist_ok=True)
    step_trace_path.write_text(
        "\n".join(
            [
                json.dumps({"episode": 1, "step": 1, "reward": 0.1, "info": {"value": "a"}}, ensure_ascii=False),
                json.dumps({"episode": 1, "step": 2, "reward": 0.2, "info": {"value": "b"}}, ensure_ascii=False),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    artifact_index_path = step_trace_path.parents[1] / "artifact_index.json"
    artifact_index_path.write_text(
        json.dumps(
            {
                "artifacts": {
                    "stepTracePath": (
                        "./artifacts/exported/jobs/"
                        f"{job_id}/train_and_evaluate/evaluation/evaluation_steps.jsonl"
                    ),
                }
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    gateway = _FakeGateway()

    def _get_job_result(job_id, *, view="full", include_config=False):
        gateway.calls.append(("get_job_result", job_id, view, include_config))
        raise KeyError(f"job_id not found: {job_id}")

    gateway.get_job_result = _get_job_result
    gateway.get_job_step_trace = lambda job_id, **kwargs: (_ for _ in ()).throw(KeyError(f"job_id not found: {job_id}"))

    def _gateway_factory(mode, project_dir):
        assert mode == "direct"
        assert project_dir == rayexp_project
        return gateway

    stdout = io.StringIO()
    exit_code = main(
        ["jobs", "step-trace", job_id, "--start-step", "2", "--end-step", "2", "--json"],
        cwd=rayexp_project,
        stdout=stdout,
        gateway_factory=_gateway_factory,
    )
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["job_id"] == job_id
    assert payload["returned_records"] == 1
    assert [item["step"] for item in payload["items"]] == [2]


def test_cli_jobs_list_and_logs_support_json_output(rayexp_project):
    from src.cli.app import main

    gateway = _FakeGateway()

    def _gateway_factory(mode, project_dir):
        assert mode == "direct"
        assert project_dir == rayexp_project
        return gateway

    list_stdout = io.StringIO()
    list_code = main(
        ["jobs", "list", "--status", "submitted", "--json"],
        cwd=rayexp_project,
        stdout=list_stdout,
        gateway_factory=_gateway_factory,
    )
    list_payload = json.loads(list_stdout.getvalue())

    logs_stdout = io.StringIO()
    logs_code = main(
        ["jobs", "logs", "job-cli-001", "--tail", "20", "--json"],
        cwd=rayexp_project,
        stdout=logs_stdout,
        gateway_factory=_gateway_factory,
    )
    logs_payload = json.loads(logs_stdout.getvalue())

    assert list_code == 0
    assert logs_code == 0
    assert list_payload["total"] == 2
    assert logs_payload["lines"] == ["log-1", "log-2"]
    assert gateway.calls == [
        ("list_jobs", {"status": "submitted"}),
        ("get_job_logs", "job-cli-001", 20),
    ]


def test_cli_artifacts_list_and_pull_use_gateway(rayexp_project):
    from src.cli.app import main

    gateway = _FakeGateway()

    def _gateway_factory(mode, project_dir):
        assert mode == "direct"
        assert project_dir == rayexp_project
        return gateway

    list_stdout = io.StringIO()
    list_code = main(
        ["artifacts", "list", "job-cli-001", "--json"],
        cwd=rayexp_project,
        stdout=list_stdout,
        gateway_factory=_gateway_factory,
    )
    list_payload = json.loads(list_stdout.getvalue())

    pull_stdout = io.StringIO()
    pull_code = main(
        ["artifacts", "pull", "job-cli-001", "--json"],
        cwd=rayexp_project,
        stdout=pull_stdout,
        gateway_factory=_gateway_factory,
    )
    pull_payload = json.loads(pull_stdout.getvalue())

    assert list_code == 0
    assert pull_code == 0
    assert list_payload["artifacts"][0]["kind"] == "model"
    assert pull_payload["artifacts"][0]["path"] == "/tmp/model.zip"
    assert gateway.calls == [
        ("fetch_artifacts", "job-cli-001"),
        ("fetch_artifacts", "job-cli-001"),
    ]


def test_cli_service_mode_default_gateway_reads_base_url(monkeypatch, rayexp_project):
    from src.cli.app import main

    project_file = rayexp_project / ".rayexp" / "project.yaml"
    project_file.write_text(
        (
            "project:\n"
            "  name: rayexp-demo\n\n"
            "system:\n"
            "  execution:\n"
            "    mode: service\n"
            "    service:\n"
            "      base_url: http://127.0.0.1:18080\n"
            "  ray:\n"
            "    mode: remote\n"
            "    address: ray://127.0.0.1:10001\n"
        ),
        encoding="utf-8",
    )

    captured = {}

    class _FakeGateway:
        def __init__(self, *, execution_service, base_url, requester=None, project_dir=None):
            captured["execution_service"] = execution_service
            captured["base_url"] = base_url
            captured["requester"] = requester
            captured["init_project_dir"] = project_dir

        def submit_experiment(self, project_dir, experiment_ref):
            captured["project_dir"] = project_dir
            captured["experiment_ref"] = experiment_ref
            return {"job_id": "job-service-cli-1", "status": "submitted"}

    monkeypatch.setattr("src.application.gateways.service.ServiceExecutionGateway", _FakeGateway)

    stdout = io.StringIO()
    exit_code = main(
        ["run", "experiments/train_demo.yaml"],
        cwd=rayexp_project,
        stdout=stdout,
    )
    text = stdout.getvalue()

    assert exit_code == 0
    assert "job_id: job-service-cli-1" in text
    assert captured["base_url"] == "http://127.0.0.1:18080"
    assert captured["project_dir"] == rayexp_project
    assert captured["experiment_ref"] == rayexp_project / "experiments" / "train_demo.yaml"


def test_cli_run_uses_service_gateway_when_direct_persistent_client_is_enabled(monkeypatch, rayexp_project):
    from src.cli.app import main

    project_file = rayexp_project / ".rayexp" / "project.yaml"
    project_file.write_text(
        textwrap.dedent(
            """
            project:
              name: rayexp-demo

            system:
              execution:
                mode: direct
                direct:
                  persistent_client: true
                daemon:
                  enabled: true
                  auto_start: true
                  host: 0.0.0.0
                  port: 18084
              ray:
                mode: remote
                address: ray://127.0.0.1:10001
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    captured = {}
    gateway = _FakeGateway()

    def _fake_ensure(project_dir, *, auto_start=True):
        captured["project_dir"] = project_dir
        captured["auto_start"] = auto_start
        return {"base_url": "http://127.0.0.1:18084", "running": True, "health": {"reachable": True}}

    def _gateway_factory(mode, project_dir):
        captured["mode"] = mode
        captured["gateway_project_dir"] = project_dir
        return gateway

    monkeypatch.setattr("src.cli.app._ensure_daemon_ready", _fake_ensure)

    stdout = io.StringIO()
    exit_code = main(
        ["run", "experiments/train_demo.yaml"],
        cwd=rayexp_project,
        stdout=stdout,
        gateway_factory=_gateway_factory,
    )

    assert exit_code == 0
    assert captured["project_dir"] == rayexp_project
    assert captured["auto_start"] is True
    assert captured["mode"] == "service"
    assert gateway.calls == [
        ("submit_experiment", rayexp_project, rayexp_project / "experiments" / "train_demo.yaml"),
    ]


def test_cli_service_start_updates_project_settings(monkeypatch, rayexp_project):
    from src.cli.app import main

    def _fake_start_service(
        project_dir,
        *,
        host="127.0.0.1",
        port=18083,
        app_module="src.http_service:app",
        reset_manager=False,
        ray_address=None,
        warmup=True,
        warmup_ray_address=None,
        persist_config=True,
    ):
        return {
            "started": True,
            "already_running": False,
            "pid": 43210,
            "log_path": str(project_dir / ".rayexp" / "runtime" / "http-service" / f"http-service-{port}.log"),
            "ray_address": ray_address or "ray://127.0.0.1:10001",
            "health": {"reachable": True, "base_url": f"http://{host}:{port}"},
        }

    monkeypatch.setattr("src.cli.app._start_service", _fake_start_service)

    stdout = io.StringIO()
    exit_code = main(
        ["service", "start", "--host", "0.0.0.0", "--port", "19090", "--json"],
        cwd=rayexp_project,
        stdout=stdout,
    )
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["health"]["base_url"] == "http://0.0.0.0:19090"


def test_cli_service_stop_returns_stop_payload(monkeypatch, rayexp_project):
    from src.cli.app import main

    project_file = rayexp_project / ".rayexp" / "project.yaml"
    project_file.write_text(
        textwrap.dedent(
            """
            project:
              name: rayexp-demo

            system:
              execution:
                mode: direct
                direct:
                  persistent_client: true
                daemon:
                  enabled: true
                  auto_start: true
                  host: 127.0.0.1
                  port: 18084
              ray:
                mode: remote
                address: ray://127.0.0.1:10001
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "src.cli.app._stop_service",
        lambda project_dir, *, port=None, force=False: {
            "stopped": True,
            "already_stopped": False,
            "forced": bool(force),
            "port": port,
            "pid": 54321,
            "log_path": str(project_dir / ".rayexp" / "runtime" / "http-service" / f"http-service-{port}.log"),
        },
    )

    stdout = io.StringIO()
    exit_code = main(["service", "stop", "--json"], cwd=rayexp_project, stdout=stdout)
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["stopped"] is True
    assert payload["pid"] == 54321


def test_cli_no_longer_exposes_daemon_command():
    from src.cli.app import _build_parser

    parser = _build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["daemon", "status"])


def test_cli_activate_prints_source_command(monkeypatch, rayexp_project: Path):
    from src.cli.app import main

    monkeypatch.setenv("SHELL", "/bin/bash")
    stdout = io.StringIO()
    exit_code = main(["activate", "--print-script"], cwd=rayexp_project, stdout=stdout)
    command = stdout.getvalue().strip()

    assert exit_code == 0
    assert command.startswith("source ")
    assert "scripts/rayexp-activate.sh" in command
    assert rayexp_project.as_posix() in command


def test_cli_activate_launches_shell_script(monkeypatch, rayexp_project: Path):
    from src.cli.app import main

    captured = {}

    class _Completed:
        returncode = 0

    def _fake_run(command, cwd=None, env=None):
        captured["command"] = command
        captured["cwd"] = cwd
        captured["env"] = env
        return _Completed()

    monkeypatch.setattr("src.cli.app.subprocess.run", _fake_run)

    stdout = io.StringIO()
    exit_code = main(["activate"], cwd=rayexp_project, stdout=stdout)

    assert exit_code == 0
    assert captured["command"][0].endswith("scripts/rayexp-shell.sh")
    assert captured["command"][1] == rayexp_project.as_posix()
    assert captured["cwd"] == rayexp_project.as_posix()
    assert str(Path(__file__).resolve().parents[2]) in captured["env"]["PYTHONPATH"]


def test_cli_shell_init_prints_source_command(monkeypatch):
    from src.cli.app import main

    monkeypatch.setenv("SHELL", "/bin/zsh")
    stdout = io.StringIO()
    exit_code = main(["shell-init", "--print-script", "--json"], stdout=stdout)
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["shell"] == "zsh"
    assert payload["source_command"].startswith("source ")
    assert "scripts/rayexp-shell-init.sh" in payload["source_command"]
    assert payload["rc_file"].endswith(".zshrc")


def test_cli_shell_init_install_writes_rc_block(tmp_path: Path):
    from src.cli.app import main

    rc_file = tmp_path / ".bashrc"
    stdout = io.StringIO()
    exit_code = main(
        ["shell-init", "--shell", "bash", "--install", "--rc-file", rc_file.as_posix(), "--json"],
        stdout=stdout,
    )
    payload = json.loads(stdout.getvalue())
    content = rc_file.read_text(encoding="utf-8")

    assert exit_code == 0
    assert payload["installed"] is True
    assert payload["already_installed"] is False
    assert ">>> rayexp shell init >>>" in content
    assert "scripts/rayexp-shell-init.sh" in content

    stdout_again = io.StringIO()
    exit_code_again = main(
        ["shell-init", "--shell", "bash", "--install", "--rc-file", rc_file.as_posix(), "--json"],
        stdout=stdout_again,
    )
    payload_again = json.loads(stdout_again.getvalue())

    assert exit_code_again == 0
    assert payload_again["already_installed"] is True


def test_cli_shell_init_supports_fish(monkeypatch):
    from src.cli.app import main

    monkeypatch.setenv("SHELL", "/usr/bin/fish")
    stdout = io.StringIO()
    exit_code = main(["shell-init", "--print-script", "--json"], stdout=stdout)
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["shell"] == "fish"
    assert payload["source_command"].endswith("scripts/rayexp-shell-init.fish")
    assert payload["rc_file"].endswith(".config/fish/config.fish")


def test_cli_self_install_doctor_and_uninstall_manage_rc_block(tmp_path: Path):
    from src.cli.app import main

    rc_file = tmp_path / "config.fish"

    install_stdout = io.StringIO()
    install_code = main(
        ["self", "install", "--shell", "fish", "--rc-file", rc_file.as_posix(), "--json"],
        stdout=install_stdout,
    )
    install_payload = json.loads(install_stdout.getvalue())

    doctor_stdout = io.StringIO()
    doctor_code = main(
        ["self", "doctor", "--shell", "fish", "--rc-file", rc_file.as_posix(), "--json"],
        stdout=doctor_stdout,
    )
    doctor_payload = json.loads(doctor_stdout.getvalue())

    uninstall_stdout = io.StringIO()
    uninstall_code = main(
        ["self", "uninstall", "--shell", "fish", "--rc-file", rc_file.as_posix(), "--json"],
        stdout=uninstall_stdout,
    )
    uninstall_payload = json.loads(uninstall_stdout.getvalue())

    assert install_code == 0
    assert doctor_code == 0
    assert uninstall_code == 0
    assert install_payload["installed"] is True
    assert install_payload["shell"] == "fish"
    assert doctor_payload["installed"] is True
    assert uninstall_payload["removed"] is True
    assert "rayexp shell init" not in rc_file.read_text(encoding="utf-8")


def test_cli_ray_connect_updates_project_config(rayexp_project: Path):
    from src.cli.app import main

    from pytest import MonkeyPatch

    monkeypatch = MonkeyPatch()
    monkeypatch.setattr(
        "src.cli.app._spawn_ray_warmup",
        lambda address, project_dir, suffix: {"submitted": True, "address": address, "suffix": suffix},
    )
    stdout = io.StringIO()
    try:
        exit_code = main(
            ["ray", "connect", "--address", "ray://10.0.0.5:10001", "--json"],
            cwd=rayexp_project,
            stdout=stdout,
        )
        payload = json.loads(stdout.getvalue())
        project_yaml = (rayexp_project / ".rayexp" / "project.yaml").read_text(encoding="utf-8")

        assert exit_code == 0
        assert payload["connected"] is True
        assert payload["ray"]["address"] == "ray://10.0.0.5:10001"
        assert payload["warmup"]["submitted"] is True
        assert "mode: remote" in project_yaml
        assert "address: ray://10.0.0.5:10001" in project_yaml
    finally:
        monkeypatch.undo()


def test_cli_ray_status_warns_about_ephemeral_local_fallback(rayexp_project: Path):
    from src.cli.app import main

    project_file = rayexp_project / ".rayexp" / "project.yaml"
    project_file.write_text(
        textwrap.dedent(
            """
            project:
              name: rayexp-demo

            system:
              execution:
                mode: direct
              ray:
                mode: remote
                address:
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    stdout = io.StringIO()
    exit_code = main(["ray", "status", "--json"], cwd=rayexp_project, stdout=stdout)
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["effective_backend"] == "local_ephemeral_fallback"
    assert payload["persistent_jobs_supported"] is False
    assert any("ephemeral local Ray" in warning for warning in payload["warnings"])


def test_cli_ray_status_reports_project_python_mismatch(rayexp_project: Path):
    from src.cli.app import main

    project_file = rayexp_project / ".rayexp" / "project.yaml"
    project_file.write_text(
        textwrap.dedent(
            """
            project:
              name: rayexp-demo

            system:
              execution:
                mode: direct
              ray:
                mode: remote
                address:
              python:
                conda_env: marl_ray_310
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    from pytest import MonkeyPatch

    monkeypatch = MonkeyPatch()
    monkeypatch.setenv("CONDA_DEFAULT_ENV", "base")
    stdout = io.StringIO()
    try:
        exit_code = main(["ray", "status", "--json"], cwd=rayexp_project, stdout=stdout)
        payload = json.loads(stdout.getvalue())

        assert exit_code == 0
        assert payload["python"]["configured_conda_env"] == "marl_ray_310"
        assert payload["python"]["matches_project_preference"] is False
        assert any("configured Python environment" in warning for warning in payload["warnings"])
    finally:
        monkeypatch.undo()


def test_cli_ray_resources_emits_json(monkeypatch, rayexp_project: Path):
    from src.cli.app import main

    expected = {
        "address": "ray://10.0.0.5:10001",
        "node_count": 2,
        "cluster_resources": {"CPU": 16.0},
        "available_resources": {"CPU": 12.0},
        "used_resources": {"CPU": 4.0},
        "nodes": [],
        "summary": {"CPU": {"used": 4.0, "available": 12.0, "total": 16.0}},
        "warnings": [],
    }
    monkeypatch.setattr("src.cli.app._ray_resources_payload", lambda project_dir: expected)

    stdout = io.StringIO()
    exit_code = main(["ray", "resources", "--json"], cwd=rayexp_project, stdout=stdout)
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload == expected


def test_ray_resources_payload_requires_configured_address(rayexp_project: Path):
    from src.cli.app import _ray_resources_payload

    project_file = rayexp_project / ".rayexp" / "project.yaml"
    project_file.write_text(
        textwrap.dedent(
            """
            project:
              name: rayexp-demo

            system:
              execution:
                mode: direct
              ray:
                mode: remote
                address:
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    import pytest

    with pytest.raises(ValueError, match="configured Ray address"):
        _ray_resources_payload(rayexp_project)


def test_ray_resources_payload_collects_cluster_usage(monkeypatch, rayexp_project: Path):
    from src.cli.app import _ray_resources_payload

    project_file = rayexp_project / ".rayexp" / "project.yaml"
    project_file.write_text(
        textwrap.dedent(
            """
            project:
              name: rayexp-demo

            system:
              execution:
                mode: direct
              ray:
                mode: remote
                address: ray://10.0.0.5:10001
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    calls = []

    fake_ray = types.SimpleNamespace(
        init=lambda **kwargs: calls.append(("init", kwargs)),
        shutdown=lambda: calls.append(("shutdown", {})),
        cluster_resources=lambda: {"CPU": 16, "GPU": 2, "memory": 100, "node:10.0.0.5": 1},
        available_resources=lambda: {"CPU": 12, "GPU": 1, "memory": 70, "node:10.0.0.5": 1},
        nodes=lambda: [
            {
                "NodeID": "node-1",
                "NodeManagerAddress": "10.0.0.5",
                "NodeManagerHostname": "ray-head",
                "Alive": True,
                "Resources": {"CPU": 8, "GPU": 1, "memory": 50},
                "Labels": {"role": "head"},
            },
            {
                "NodeID": "node-2",
                "NodeManagerAddress": "10.0.0.6",
                "NodeManagerHostname": "ray-worker",
                "Alive": True,
                "Resources": {"CPU": 8, "GPU": 1, "memory": 50},
                "Labels": {"role": "worker"},
            },
        ],
    )
    monkeypatch.setitem(sys.modules, "ray", fake_ray)

    payload = _ray_resources_payload(rayexp_project)

    assert calls[0] == (
        "init",
        {"address": "ray://10.0.0.5:10001", "ignore_reinit_error": True, "log_to_driver": False, "logging_level": 40},
    )
    assert calls[-1] == ("shutdown", {})
    assert payload["address"] == "ray://10.0.0.5:10001"
    assert payload["node_count"] == 2
    assert payload["cluster_resources"]["CPU"] == 16.0
    assert payload["available_resources"]["CPU"] == 12.0
    assert payload["used_resources"]["CPU"] == 4.0
    assert payload["used_resources"]["GPU"] == 1.0
    assert payload["summary"]["CPU"] == {"used": 4.0, "available": 12.0, "total": 16.0}
    assert payload["summary"]["GPU"] == {"used": 1.0, "available": 1.0, "total": 2.0}
    assert payload["nodes"][0]["node_name"] == "ray-head"
    assert payload["nodes"][1]["resources"]["CPU"] == 8.0


def test_cli_ray_start_local_can_persist_project_address(monkeypatch, rayexp_project: Path):
    from src.cli.app import main

    wait_results = iter([None, "ray://10.10.0.8:10001"])

    class _FakeProcess:
        def poll(self):
            return None

    def _fake_wait_for_ray_ready(addresses, timeout_s=20.0, poll_interval_s=0.5):
        return next(wait_results)

    captured = {}

    def _fake_start_local_ray_process(command, log_path):
        captured["command"] = command
        captured["log_path"] = log_path
        return _FakeProcess()

    monkeypatch.setattr("src.cli.app._detect_primary_ip", lambda: "10.10.0.8")
    monkeypatch.setattr("src.cli.app._wait_for_ray_ready", _fake_wait_for_ray_ready)
    monkeypatch.setattr("src.cli.app._start_local_ray_process", _fake_start_local_ray_process)
    monkeypatch.setattr(
        "src.cli.app._spawn_ray_warmup",
        lambda address, project_dir, suffix: {"submitted": True, "address": address, "suffix": suffix},
    )

    stdout = io.StringIO()
    exit_code = main(["ray", "start-local", "--json"], cwd=rayexp_project, stdout=stdout)
    payload = json.loads(stdout.getvalue())
    project_yaml = (rayexp_project / ".rayexp" / "project.yaml").read_text(encoding="utf-8")

    assert exit_code == 0
    assert payload["started"] is True
    assert payload["persisted"] is True
    assert payload["address"] == "ray://10.10.0.8:10001"
    assert payload["bind_host"] == "10.10.0.8"
    assert payload["warmup"]["submitted"] is True
    assert captured["command"][:4] == [__import__("sys").executable, "-m", "ray.scripts.scripts", "start"]
    assert "mode: local" in project_yaml
    assert "address: ray://10.10.0.8:10001" in project_yaml


def test_cli_reexecs_into_project_conda_env_when_configured(monkeypatch, rayexp_project: Path):
    from src.cli.app import main

    project_file = rayexp_project / ".rayexp" / "project.yaml"
    project_file.write_text(
        textwrap.dedent(
            """
            project:
              name: rayexp-demo

            system:
              execution:
                mode: direct
              ray:
                mode: remote
                address:
              python:
                conda_env: marl_ray_310
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    captured = {}

    class _Completed:
        returncode = 0

    monkeypatch.setenv("CONDA_DEFAULT_ENV", "base")
    monkeypatch.delenv("RAYEXP_PYTHON_REEXEC", raising=False)
    monkeypatch.setattr("src.cli.app.shutil.which", lambda name: "/opt/conda/bin/conda" if name == "conda" else None)

    def _fake_run(command, env=None, **kwargs):
        captured["command"] = command
        captured["env"] = env
        captured["kwargs"] = kwargs
        return _Completed()

    monkeypatch.setattr("src.cli.app.subprocess.run", _fake_run)

    exit_code = main(["run", "experiments/train_demo.yaml"], cwd=rayexp_project)

    assert exit_code == 0
    assert captured["command"][:6] == [
        "/opt/conda/bin/conda",
        "run",
        "--no-capture-output",
        "-n",
        "marl_ray_310",
        "python",
    ]
    assert captured["command"][6:8] == ["-m", "src.cli.app"]
    assert captured["command"][8:] == ["run", "experiments/train_demo.yaml"]
    assert captured["env"]["RAYEXP_PYTHON_REEXEC"] == "1"


def test_cli_ray_warmup_uses_configured_address(monkeypatch, rayexp_project: Path):
    from src.cli.app import main

    monkeypatch.setattr(
        "src.cli.app._warmup_ray_backend",
        lambda address: {"ok": True, "address": address},
    )

    project_file = rayexp_project / ".rayexp" / "project.yaml"
    project_file.write_text(
        textwrap.dedent(
            """
            project:
              name: rayexp-demo

            system:
              execution:
                mode: direct
              ray:
                mode: remote
                address: ray://10.0.0.5:10001
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    stdout = io.StringIO()
    exit_code = main(["ray", "warmup", "--json"], cwd=rayexp_project, stdout=stdout)
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["ok"] is True
    assert payload["address"] == "ray://10.0.0.5:10001"


def test_project_uses_remote_connection_bundle_only_for_http_file_server(rayexp_project: Path):
    from src.cli.app import _project_uses_remote_connection_bundle

    project_file = rayexp_project / ".rayexp" / "project.yaml"
    project_file.write_text(
        textwrap.dedent(
            """
            project:
              name: rayexp-demo

            system:
              execution:
                mode: service
              ray:
                mode: remote
                address: ray://10.0.0.5:10001
                client_runtime_env:
                  enabled: true
                  storage:
                    backend: minio
                    bucket: demo
                    s3:
                      endpoint_url: http://minio.example:9000
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    assert _project_uses_remote_connection_bundle(rayexp_project) is False

    project_file.write_text(
        textwrap.dedent(
            """
            project:
              name: rayexp-demo

            system:
              execution:
                mode: service
              ray:
                mode: remote
                address: ray://10.0.0.5:10001
                client_runtime_env:
                  enabled: true
                  storage:
                    backend: http_file_server
                    file_server:
                      base_url: https://files.example/runtime-env
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    assert _project_uses_remote_connection_bundle(rayexp_project) is True


def test_reset_service_manager_uses_project_runtime_config_without_forcing_skip_flag(monkeypatch, rayexp_project: Path):
    from src.cli.app import _reset_service_manager

    project_file = rayexp_project / ".rayexp" / "project.yaml"
    project_file.write_text(
        textwrap.dedent(
            """
            project:
              name: rayexp-demo

            system:
              execution:
                mode: service
              ray:
                mode: remote
                address: ray://10.0.0.5:10001
                client_runtime_env:
                  enabled: true
                  storage:
                    backend: minio
                    bucket: demo
                    s3:
                      endpoint_url: http://minio.example:9000
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    captured = {}
    monkeypatch.delenv("RAYRL_SKIP_RUNTIME_ENV_ON_CONNECT", raising=False)

    def _fake_delete_manager_actor(*, ray_address=None, config=None):
        captured["ray_address"] = ray_address
        captured["config"] = config
        captured["skip_flag"] = os.environ.get("RAYRL_SKIP_RUNTIME_ENV_ON_CONNECT")
        return {"deleted": True}

    monkeypatch.setattr("src.service.ray_job_manager.delete_manager_actor", _fake_delete_manager_actor)

    payload = _reset_service_manager(rayexp_project)

    assert payload == {"deleted": True}
    assert captured["ray_address"] == "ray://10.0.0.5:10001"
    assert captured["config"]["ray"]["client_runtime_env"]["storage"]["backend"] == "minio"
    assert captured["skip_flag"] is None
    assert "RAYRL_SKIP_RUNTIME_ENV_ON_CONNECT" not in os.environ


def test_warmup_ray_backend_uses_project_runtime_config_without_forcing_skip_flag(monkeypatch, rayexp_project: Path):
    from src.cli.app import _warmup_ray_backend

    project_file = rayexp_project / ".rayexp" / "project.yaml"
    project_file.write_text(
        textwrap.dedent(
            """
            project:
              name: rayexp-demo

            system:
              execution:
                mode: service
              ray:
                mode: remote
                address: ray://10.0.0.5:10001
                client_runtime_env:
                  enabled: true
                  storage:
                    backend: minio
                    bucket: demo
                    s3:
                      endpoint_url: http://minio.example:9000
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    captured = {}
    monkeypatch.delenv("RAYRL_SKIP_RUNTIME_ENV_ON_CONNECT", raising=False)

    class _DummyClient:
        def warmup(self):
            captured["skip_flag"] = os.environ.get("RAYRL_SKIP_RUNTIME_ENV_ON_CONNECT")
            return {"ready": True}

    def _fake_get_job_service_client(*, ray_address=None, config=None):
        captured["ray_address"] = ray_address
        captured["config"] = config
        return _DummyClient()

    monkeypatch.setattr("src.service.get_job_service_client", _fake_get_job_service_client)

    payload = _warmup_ray_backend("ray://10.0.0.5:10001", rayexp_project.as_posix())

    assert payload["ok"] is True
    assert captured["ray_address"] == "ray://10.0.0.5:10001"
    assert captured["config"]["ray"]["client_runtime_env"]["storage"]["backend"] == "minio"
    assert captured["skip_flag"] is None
    assert "RAYRL_SKIP_RUNTIME_ENV_ON_CONNECT" not in os.environ


def test_cli_project_reload_runtime_restarts_local_ray_and_clears_runtime_state(monkeypatch, rayexp_project: Path):
    from src.cli.app import main
    import src.runtime_extensions as runtime_extensions

    project_file = rayexp_project / ".rayexp" / "project.yaml"
    project_file.write_text(
        textwrap.dedent(
            """
            project:
              name: rayexp-demo

            system:
              execution:
                mode: direct
              ray:
                mode: local
                address: ray://127.0.0.1:10001
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    runtime_dir = rayexp_project / ".rayexp" / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    (runtime_dir / "stale.log").write_text("old", encoding="utf-8")
    native_dir = rayexp_project / "outputs" / "native"
    native_dir.mkdir(parents=True, exist_ok=True)
    (native_dir / "libdemo_native.so").write_text("old-binary", encoding="utf-8")
    remote_cache = rayexp_project / ".cache" / "remote_workspaces"
    remote_cache.mkdir(parents=True, exist_ok=True)
    (remote_cache / "cache.txt").write_text("old-cache", encoding="utf-8")
    monkeypatch.setattr(runtime_extensions, "REMOTE_WORKSPACE_CACHE", remote_cache)
    monkeypatch.setattr("src.service.ray_job_manager.delete_manager_actor", lambda ray_address=None, config=None: None)

    calls = []

    def _fake_stop_local(project_dir, *, clear_address, force):
        calls.append(("stop", project_dir, clear_address, force))
        return {"stopped": True, "cleared_project_address": False}

    def _fake_start_local(project_dir, *, host, port, client_port, dashboard_port, persist):
        calls.append(("start", project_dir, host, port, client_port, dashboard_port, persist))
        return {
            "started": True,
            "address": "ray://127.0.0.1:10001",
            "warmup": {"submitted": True, "address": "ray://127.0.0.1:10001"},
        }

    monkeypatch.setattr("src.cli.app._stop_local_ray", _fake_stop_local)
    monkeypatch.setattr("src.cli.app._start_local_ray", _fake_start_local)
    monkeypatch.setattr("src.cli.app._ray_status_payload", lambda project_dir: {"project_dir": project_dir.as_posix()})
    monkeypatch.setattr("src.cli.app._invoke_internal", lambda debug_enabled, fn, *args, **kwargs: fn(*args, **kwargs))

    stdout = io.StringIO()
    exit_code = main(["project", "reload-runtime", "--json"], cwd=rayexp_project, stdout=stdout)
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["reloaded"] is True
    assert payload["strategy"] == "restart_local_ray"
    assert payload["cleared"]["runtime_dir"] == runtime_dir.as_posix()
    assert payload["cleared"]["remote_workspace_cache"] == remote_cache.as_posix()
    assert payload["cleared"]["native_output_dir"] == native_dir.as_posix()
    assert calls == [
        ("stop", rayexp_project, False, True),
        ("start", rayexp_project, "127.0.0.1", 6379, 10001, 8265, True),
    ]
    assert runtime_dir.is_dir()
    assert remote_cache.is_dir()
    assert not (runtime_dir / "stale.log").exists()
    assert not (remote_cache / "cache.txt").exists()
    assert not native_dir.exists()


def test_cli_project_reload_runtime_on_remote_ray_only_warmups(monkeypatch, rayexp_project: Path):
    from src.cli.app import main

    project_file = rayexp_project / ".rayexp" / "project.yaml"
    project_file.write_text(
        textwrap.dedent(
            """
            project:
              name: rayexp-demo

            system:
              execution:
                mode: direct
              ray:
                mode: remote
                address: ray://10.0.0.5:10001
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    stop_calls = []
    start_calls = []
    warmup_calls = []

    monkeypatch.setattr("src.service.ray_job_manager.delete_manager_actor", lambda ray_address=None, config=None: None)
    monkeypatch.setattr("src.cli.app._stop_local_ray", lambda *args, **kwargs: stop_calls.append((args, kwargs)))
    monkeypatch.setattr("src.cli.app._start_local_ray", lambda *args, **kwargs: start_calls.append((args, kwargs)))
    monkeypatch.setattr(
        "src.cli.app._warmup_ray_backend",
        lambda address, project_dir=None: warmup_calls.append(address) or {"ok": True, "address": address},
    )
    monkeypatch.setattr("src.cli.app._ray_status_payload", lambda project_dir: {"project_dir": project_dir.as_posix()})
    monkeypatch.setattr("src.cli.app._invoke_internal", lambda debug_enabled, fn, *args, **kwargs: fn(*args, **kwargs))

    stdout = io.StringIO()
    exit_code = main(["project", "reload-runtime", "--json"], cwd=rayexp_project, stdout=stdout)
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["reloaded"] is True
    assert payload["strategy"] == "warmup_only"
    assert payload["warmup"]["ok"] is True
    assert warmup_calls == ["ray://10.0.0.5:10001"]
    assert stop_calls == []
    assert start_calls == []


def test_cli_complete_strips_double_dash_sentinel_and_lists_dynamic_ray_commands(rayexp_project: Path):
    from src.cli.app import main

    stdout = io.StringIO()
    exit_code = main(
        ["__complete", "--shell", "bash", "--index", "1", "--", "rayexp", "r"],
        cwd=rayexp_project,
        stdout=stdout,
    )
    candidates = stdout.getvalue().splitlines()

    ray_stdout = io.StringIO()
    ray_exit_code = main(
        ["__complete", "--shell", "bash", "--index", "2", "--", "rayexp", "ray", "s"],
        cwd=rayexp_project,
        stdout=ray_stdout,
    )
    ray_candidates = ray_stdout.getvalue().splitlines()

    assert exit_code == 0
    assert ray_exit_code == 0
    assert "ray" in candidates
    assert "run" in candidates
    assert "start-local" in ray_candidates
    assert "status" in ray_candidates


def test_cli_complete_suggests_plan_result_view_choices(rayexp_project: Path):
    from src.cli.app import main

    stdout = io.StringIO()
    exit_code = main(
        ["__complete", "--shell", "bash", "--index", "4", "--", "rayexp", "plan", "result", "--view", "s"],
        cwd=rayexp_project,
        stdout=stdout,
    )
    candidates = stdout.getvalue().splitlines()

    assert exit_code == 0
    assert "summary" in candidates


def test_shell_completion_scripts_do_not_shell_out_to_cli_for_every_tab():
    repo_root = Path(__file__).resolve().parents[2]
    bash_script = (repo_root / "scripts" / "rayexp-completion.bash").read_text(encoding="utf-8")
    zsh_script = (repo_root / "scripts" / "rayexp-completion.zsh").read_text(encoding="utf-8")
    fish_script = (repo_root / "scripts" / "rayexp-completion.fish").read_text(encoding="utf-8")

    assert "__complete" not in bash_script
    assert "__complete" not in zsh_script
    assert "__complete" not in fish_script


def test_shell_completion_scripts_embed_static_command_tree():
    repo_root = Path(__file__).resolve().parents[2]
    bash_script = (repo_root / "scripts" / "rayexp-completion.bash").read_text(encoding="utf-8")

    assert "_rayexp_top_commands" in bash_script
    assert "plan jobs" in bash_script
    assert "tensorboard data" in bash_script
    assert "_rayexp_subcommands" in bash_script
    assert "start-local stop-local" in bash_script


def test_cli_completion_script_exports_current_command_tree():
    from src.cli.app import main

    stdout = io.StringIO()
    exit_code = main(["__completion-script", "--shell", "bash"], stdout=stdout)
    payload = stdout.getvalue()

    assert exit_code == 0
    assert "_rayexp_top_commands" in payload
    assert "plan" in payload
    assert "plan) printf '%s\\n' list logs render result run status validate ;;" in payload


def test_bash_completion_can_suggest_project_root_prefixes(rayexp_project: Path):
    repo_root = Path(__file__).resolve().parents[2]
    command = (
        f"source {repo_root / 'scripts' / 'rayexp-shell-init.sh'} >/dev/null 2>&1; "
        f"export RAYEXP_PROJECT_DIR={rayexp_project}; "
        "COMP_WORDS=(rayexp run ex); COMP_CWORD=2; _rayexp_completion; "
        "printf 'RUN=%s\\n' \"${COMPREPLY[*]}\"; "
        "COMP_WORDS=(rayexp config show conf); COMP_CWORD=3; _rayexp_completion; "
        "printf 'SHOW=%s\\n' \"${COMPREPLY[*]}\""
    )
    completed = subprocess.run(
        ["bash", "-lc", command],
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=True,
    )

    assert "RUN=experiments/" in completed.stdout
    assert "SHOW=configs/" in completed.stdout


def test_bash_completion_registration_does_not_fallback_to_default_file_completion():
    repo_root = Path(__file__).resolve().parents[2]
    completed = subprocess.run(
        ["bash", "-lc", f"source {repo_root / 'scripts' / 'rayexp-shell-init.sh'} >/dev/null 2>&1; complete -p rayexp"],
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=True,
    )

    assert " -F _rayexp_completion rayexp" in completed.stdout
    assert "-o default" not in completed.stdout
    assert "-o bashdefault" not in completed.stdout


def test_cli_non_debug_mode_suppresses_internal_stdout_and_stderr(rayexp_project: Path):
    from src.cli.app import main

    class _NoisyGateway:
        def submit_experiment(self, project_dir, experiment_ref):
            print("noisy stdout line")
            print("noisy stderr line", file=__import__("sys").stderr)
            return {"job_id": "job-quiet-1", "status": "submitted"}

    stdout = io.StringIO()
    exit_code = main(
        ["run", "experiments/train_demo.yaml"],
        cwd=rayexp_project,
        stdout=stdout,
        gateway_factory=lambda mode, project_dir: _NoisyGateway(),
    )
    text = stdout.getvalue()

    assert exit_code == 0
    assert "job_id: job-quiet-1" in text
    assert "noisy stdout line" not in text
    assert "noisy stderr line" not in text


def test_cli_tensorboard_start_can_resolve_logdir_from_job_result(monkeypatch, rayexp_project):
    from src.cli.app import main

    class _Gateway(_FakeGateway):
        def get_job_result(self, job_id, *, view="full", include_config=False):
            self.calls.append(("get_job_result", job_id, view, include_config))
            return {
                "job_id": job_id,
                "view": view,
                "paths": {"tensorboard_path": "./artifacts/exported/jobs/job-cli-001/train/logs/tensorboard"},
            }

    gateway = _Gateway()

    def _gateway_factory(mode, project_dir):
        assert mode == "direct"
        assert project_dir == rayexp_project
        return gateway

    monkeypatch.setattr(
        "src.cli.app.resolve_tensorboard_logdir",
        lambda value, project_dir=None: (
            rayexp_project / "artifacts" / "exported" / "jobs" / "job-cli-001" / "train" / "logs" / "tensorboard"
        ),
    )
    monkeypatch.setattr(
        "src.cli.app.start_tensorboard",
        lambda logdir, project_dir, host, port, **kwargs: {
            "started": True,
            "logdir": logdir.as_posix(),
            "url": f"http://{host}:{port}",
        },
    )

    stdout = io.StringIO()
    exit_code = main(
        ["tensorboard", "start", "--job-id", "job-cli-001", "--json"],
        cwd=rayexp_project,
        stdout=stdout,
        gateway_factory=_gateway_factory,
    )
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["started"] is True
    assert payload["url"] == "http://127.0.0.1:6006"
    assert gateway.calls == [("get_job_result", "job-cli-001", "artifacts", False)]


def test_cli_tensorboard_start_can_fallback_to_artifact_directory(monkeypatch, rayexp_project):
    from src.cli.app import main

    tensorboard_dir = rayexp_project / "artifacts" / "exported" / "jobs" / "job-cli-old" / "train" / "logs" / "tensorboard"
    tensorboard_dir.mkdir(parents=True, exist_ok=True)

    class _Gateway(_FakeGateway):
        def get_job_result(self, job_id, *, view="full", include_config=False):
            self.calls.append(("get_job_result", job_id, view, include_config))
            raise KeyError(job_id)

    gateway = _Gateway()

    monkeypatch.setattr(
        "src.cli.app.start_tensorboard",
        lambda logdir, project_dir, host, port, **kwargs: {
            "started": True,
            "logdir": logdir.as_posix(),
            "url": f"http://{host}:{port}",
        },
    )

    stdout = io.StringIO()
    exit_code = main(
        ["tensorboard", "start", "--job-id", "job-cli-old", "--json"],
        cwd=rayexp_project,
        stdout=stdout,
        gateway_factory=lambda mode, project_dir: gateway,
    )
    payload = json.loads(stdout.getvalue())

    assert exit_code == 0
    assert payload["logdir"] == tensorboard_dir.as_posix()
    assert gateway.calls == [("get_job_result", "job-cli-old", "artifacts", False)]


def test_cli_tensorboard_status_and_stop_use_service_helpers(monkeypatch, rayexp_project):
    from src.cli.app import main

    monkeypatch.setattr(
        "src.cli.app.tensorboard_status",
        lambda project_dir=None: {"configured": True, "running": True, "url": "http://127.0.0.1:6006"},
    )
    monkeypatch.setattr(
        "src.cli.app.stop_tensorboard",
        lambda project_dir=None: {"stopped": True, "pid": 1234},
    )

    status_stdout = io.StringIO()
    status_code = main(["tensorboard", "status", "--json"], cwd=rayexp_project, stdout=status_stdout)
    stop_stdout = io.StringIO()
    stop_code = main(["tensorboard", "stop", "--json"], cwd=rayexp_project, stdout=stop_stdout)

    assert status_code == 0
    assert stop_code == 0
    assert json.loads(status_stdout.getvalue())["running"] is True
    assert json.loads(stop_stdout.getvalue())["stopped"] is True


def test_cli_completion_can_suggest_tensorboard_job_ids(rayexp_project: Path):
    from src.cli.app import main

    jobs_root = rayexp_project / "artifacts" / "exported" / "jobs" / "job-cli-123"
    jobs_root.mkdir(parents=True, exist_ok=True)

    stdout = io.StringIO()
    exit_code = main(
        ["__complete", "--shell", "bash", "--index", "4", "--", "rayexp", "tensorboard", "start", "--job-id", "job"],
        cwd=rayexp_project,
        stdout=stdout,
    )
    candidates = stdout.getvalue().splitlines()

    assert exit_code == 0
    assert "job-cli-123" in candidates


def test_cli_service_start_and_status_use_internal_manager(rayexp_project, monkeypatch):
    from src.cli import app as cli_app

    calls = []

    def _fake_start_service(project_dir, **kwargs):
        calls.append(("start", project_dir, kwargs))
        return {
            "started": True,
            "running": True,
            "base_url": "http://127.0.0.1:18083",
            "port": 18083,
        }

    def _fake_status(project_dir, *, port=None, host=None):
        calls.append(("status", project_dir, {"port": port, "host": host}))
        return {
            "running": True,
            "base_url": "http://127.0.0.1:18083",
            "port": 18083,
        }

    monkeypatch.setattr(cli_app, "_start_service", _fake_start_service)
    monkeypatch.setattr(cli_app, "_service_status_payload", _fake_status)

    start_stdout = io.StringIO()
    start_code = cli_app.main(
        ["service", "start", "--port", "18083", "--json"],
        cwd=rayexp_project,
        stdout=start_stdout,
    )
    status_stdout = io.StringIO()
    status_code = cli_app.main(
        ["service", "status", "--json"],
        cwd=rayexp_project,
        stdout=status_stdout,
    )

    assert start_code == 0
    assert status_code == 0
    assert json.loads(start_stdout.getvalue())["started"] is True
    assert json.loads(status_stdout.getvalue())["running"] is True
    assert calls == [
        (
            "start",
            rayexp_project,
            {
                "host": "0.0.0.0",
                "port": 18083,
                "app_module": "src.http_service:app",
                "reset_manager": False,
                "ray_address": None,
                "warmup": True,
                "warmup_ray_address": None,
                "persist_config": True,
            },
        ),
        ("status", rayexp_project, {"port": None, "host": None}),
    ]


def test_start_service_passes_ray_env_to_background_process(rayexp_project, monkeypatch):
    from src.cli import app as cli_app

    captured = {}

    class _Process:
        pid = 45678

    def _fake_start_background_process(command, log_path, *, env=None):
        captured["command"] = command
        captured["log_path"] = log_path
        captured["env"] = dict(env or {})
        return _Process()

    monkeypatch.setattr(cli_app, "_start_background_process", _fake_start_background_process)
    monkeypatch.setattr(
        cli_app,
        "_wait_for_service_ready",
        lambda base_url, *, timeout_s=60.0, require_backend_ready=False: {
            "reachable": True,
            "ready": True,
            "payload": {"data": {"ready": True}},
        },
    )
    monkeypatch.setattr(
        cli_app,
        "_service_status_payload",
        lambda project_dir, *, port=None, host=None: {
            "project_dir": project_dir.as_posix(),
            "port": port,
            "host": host,
            "base_url": f"http://{host}:{port}",
            "pid": 45678,
            "running": True,
            "log_path": str(project_dir / ".rayexp" / "runtime" / "http-service" / f"http-service-{port}.log"),
            "health": {"reachable": True, "base_url": f"http://{host}:{port}"},
        },
    )

    payload = cli_app._start_service(
        rayexp_project,
        host="127.0.0.1",
        port=18085,
        ray_address="ray://127.0.0.1:10001",
        warmup=True,
        persist_config=False,
    )

    assert payload["started"] is True
    assert captured["env"]["RAY_ADDRESS"] == "ray://127.0.0.1:10001"
    assert captured["env"]["RAYRL_WARMUP_ON_START"] == "0"
    assert captured["env"]["RAYRL_WARMUP_RAY_ADDRESS"] == "ray://127.0.0.1:10001"
    assert captured["env"]["RAYRL_RESET_MANAGER_ON_START"] == "0"
    assert captured["env"]["RAYEXP_PROJECT_DIR"] == rayexp_project.as_posix()


def test_start_service_succeeds_when_health_is_reachable_but_backend_not_ready(rayexp_project, monkeypatch):
    from src.cli import app as cli_app

    class _Process:
        pid = 56789

    monkeypatch.setattr(
        cli_app,
        "_start_background_process",
        lambda command, log_path, *, env=None: _Process(),
    )
    monkeypatch.setattr(
        cli_app,
        "_wait_for_service_ready",
        lambda base_url, *, timeout_s=60.0, require_backend_ready=False: {
            "reachable": True,
            "ready": False,
            "payload": {
                "success": True,
                "message": "ok",
                "data": {
                    "service": "rayrl",
                    "status": "degraded",
                    "ready": False,
                    "startup": {
                        "ray_warmup": {
                            "enabled": True,
                            "pending": True,
                        }
                    },
                },
                "error": None,
            },
        },
    )
    monkeypatch.setattr(
        cli_app,
        "_service_status_payload",
        lambda project_dir, *, port=None, host=None: {
            "project_dir": project_dir.as_posix(),
            "port": port,
            "host": host,
            "base_url": f"http://{host}:{port}",
            "pid": 56789,
            "running": True,
            "log_path": str(project_dir / ".rayexp" / "runtime" / "http-service" / f"http-service-{port}.log"),
            "health": {
                "reachable": True,
                "base_url": f"http://{host}:{port}",
                "health": {
                    "success": True,
                    "message": "ok",
                    "data": {
                        "service": "rayrl",
                        "status": "degraded",
                        "ready": False,
                    },
                    "error": None,
                },
            },
        },
    )

    payload = cli_app._start_service(
        rayexp_project,
        host="127.0.0.1",
        port=18086,
        ray_address="ray://127.0.0.1:10001",
        warmup=True,
        persist_config=False,
    )

    assert payload["started"] is True
    assert payload["health"]["reachable"] is True
    assert payload["health"]["health"]["data"]["ready"] is False


def test_service_status_recovers_pid_from_live_http_service_process(rayexp_project, monkeypatch):
    from src.cli import app as cli_app

    runtime_dir = rayexp_project / ".rayexp" / "runtime" / "http-service"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    pid_path = runtime_dir / "http-service-18083.pid"
    pid_path.write_text("999999\n", encoding="utf-8")

    monkeypatch.setattr(cli_app, "_discover_http_service_pid", lambda port: 2161956 if int(port) == 18083 else None)
    monkeypatch.setattr(cli_app, "_process_running", lambda pid: int(pid or 0) == 2161956)
    monkeypatch.setattr(
        cli_app,
        "_service_health_payload",
        lambda base_url: {"reachable": True, "base_url": base_url, "health": {"success": True}},
    )

    payload = cli_app._service_status_payload(rayexp_project, port=18083, host="127.0.0.1")

    assert payload["running"] is True
    assert payload["pid"] == 2161956
    assert pid_path.read_text(encoding="utf-8").strip() == "2161956"


def test_start_service_treats_discovered_live_process_as_already_running(rayexp_project, monkeypatch):
    from src.cli import app as cli_app

    monkeypatch.setattr(cli_app, "_discover_http_service_pid", lambda port: 2161956 if int(port) == 18083 else None)
    monkeypatch.setattr(cli_app, "_process_running", lambda pid: int(pid or 0) == 2161956)
    monkeypatch.setattr(
        cli_app,
        "_service_status_payload",
        lambda project_dir, *, port=None, host=None: {
            "project_dir": project_dir.as_posix(),
            "port": port,
            "host": host,
            "base_url": f"http://{host}:{port}",
            "pid": 2161956,
            "running": True,
            "log_path": str(project_dir / ".rayexp" / "runtime" / "http-service" / f"http-service-{port}.log"),
            "health": {"reachable": True, "base_url": f"http://{host}:{port}"},
        },
    )

    start_called = {"value": False}

    def _unexpected_start(*args, **kwargs):
        start_called["value"] = True
        raise AssertionError("background process should not be started when live service is discovered")

    monkeypatch.setattr(cli_app, "_start_background_process", _unexpected_start)

    payload = cli_app._start_service(rayexp_project, host="127.0.0.1", port=18083)

    assert payload["already_running"] is True
    assert payload["running"] is True
    assert start_called["value"] is False
