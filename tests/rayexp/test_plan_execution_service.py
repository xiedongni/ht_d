from __future__ import annotations

import copy
from pathlib import Path


class _FakeExecutionService:
    def __init__(self, *, fail_on_submit: str | None = None):
        self.config_service = object()
        self.fail_on_submit = fail_on_submit
        self.render_calls = []
        self.submit_calls = []
        self.query_calls = []
        self.result_calls = []
        self._job_results = {}

    def render_experiment(self, project_dir, experiment_path):
        step_name = Path(str(experiment_path)).stem
        self.render_calls.append((Path(project_dir), str(experiment_path)))
        return {
            "submitted_config": {
                "task": "train",
                "training": {},
                "evaluation": {},
                "metadata": {"step_name": step_name},
            },
            "effective_config": {
                "task": "train",
                "training": {},
                "evaluation": {},
                "metadata": {"step_name": step_name},
            },
            "resolved_runtime": {"runtime_guards": {}},
        }

    def submit_config(self, project_dir, *, submitted_config, effective_config=None, resolved_runtime=None):
        step_name = submitted_config.get("metadata", {}).get("step_name")
        if step_name == self.fail_on_submit:
            raise RuntimeError(f"submit failed for {step_name}")

        job_id = f"job-{len(self.submit_calls) + 1:03d}"
        payload = {
            "project_dir": Path(project_dir),
            "submitted_config": copy.deepcopy(submitted_config),
            "effective_config": copy.deepcopy(effective_config),
            "resolved_runtime": copy.deepcopy(resolved_runtime),
        }
        self.submit_calls.append(payload)
        self._job_results[job_id] = {
            "job_id": job_id,
            "status": "succeeded",
            "message": f"{step_name} done",
            "result": {
                "checkpoint": f"/tmp/{step_name}.ckpt",
                "metrics": {"win_rate": 0.75},
            },
            "artifacts": [
                {"kind": "model", "path": f"/tmp/{step_name}.zip"},
            ],
            "submitted_config": copy.deepcopy(submitted_config),
            "effective_config": copy.deepcopy(effective_config),
            "resolved_runtime": copy.deepcopy(resolved_runtime),
        }
        return {"job_id": job_id, "status": "submitted"}

    def query_job(self, job_id, *, project_dir=None):
        self.query_calls.append((job_id, Path(project_dir) if project_dir is not None else None))
        result = self._job_results[job_id]
        return {"job_id": job_id, "status": result["status"], "message": result["message"]}

    def get_job_result(self, job_id, *, project_dir=None, view="full", include_config=True):
        self.result_calls.append((job_id, Path(project_dir) if project_dir is not None else None, view, include_config))
        return copy.deepcopy(self._job_results[job_id])


def test_plan_execution_service_runs_sequential_plan_and_resolves_outputs(rayexp_project: Path, monkeypatch):
    from src.application.services.plan_execution_service import PlanExecutionService

    execution_backend = _FakeExecutionService()
    service = PlanExecutionService(execution_backend, plan_config_service=object())
    monkeypatch.setattr(service, "_spawn_runner", lambda project_dir, plan_run_id: None)

    rendered_plan = {
        "valid": True,
        "plan_name": "demo_plan",
        "plan_path": (rayexp_project / "plans" / "demo.yaml").as_posix(),
        "execution": {
            "mode": "sequential",
            "max_parallel": 1,
            "fail_fast": True,
            "poll_interval_s": 0.2,
        },
        "warnings": [],
        "errors": [],
        "outputs": {
            "final_model_path": "${steps.train.outputs.model_path}",
            "evaluation_score": "${steps.evaluate.outputs.win_rate}",
        },
        "steps": [
            {
                "id": "train",
                "name": "train",
                "depends_on": [],
                "bindings": {},
                "outputs": {
                    "model_path": "${artifacts.0.path}",
                    "checkpoint": "${result.checkpoint}",
                },
                "experiment_path": (rayexp_project / "experiments" / "train.yaml").as_posix(),
            },
            {
                "id": "evaluate",
                "name": "evaluate",
                "depends_on": ["train"],
                "bindings": {
                    "evaluation.model_path": "${steps.train.outputs.model_path}",
                    "evaluation.checkpoint": "${steps.train.outputs.checkpoint}",
                },
                "outputs": {
                    "win_rate": "${result.metrics.win_rate}",
                },
                "experiment_path": (rayexp_project / "experiments" / "evaluate.yaml").as_posix(),
            },
        ],
    }
    monkeypatch.setattr(
        service,
        "render_plan",
        lambda project_dir, plan_ref=None, plan=None: copy.deepcopy(rendered_plan),
    )

    submission = service.submit_plan(rayexp_project, "plans/demo.yaml")
    final_snapshot = service.run_submitted_plan(rayexp_project, submission["run_id"])
    result = service.get_plan_result(rayexp_project, submission["run_id"])
    logs = service.get_plan_logs(rayexp_project, submission["run_id"], tail=20)

    assert final_snapshot["status"] == "succeeded"
    assert final_snapshot["outputs"] == {
        "final_model_path": "/tmp/train.zip",
        "evaluation_score": 0.75,
    }
    assert result["summary"]["succeeded_steps"] == 2
    assert result["outputs"]["final_model_path"] == "/tmp/train.zip"
    assert [step["status"] for step in result["steps"]] == ["succeeded", "succeeded"]
    assert logs["total"] >= 4

    assert len(execution_backend.submit_calls) == 2
    assert execution_backend.submit_calls[1]["submitted_config"]["evaluation"] == {
        "model_path": "/tmp/train.zip",
        "checkpoint": "/tmp/train.ckpt",
    }
    assert execution_backend.query_calls == [
        ("job-001", rayexp_project),
        ("job-002", rayexp_project),
    ]


def test_plan_execution_service_marks_pending_steps_skipped_when_fail_fast(rayexp_project: Path, monkeypatch):
    from src.application.services.plan_execution_service import PlanExecutionService

    execution_backend = _FakeExecutionService(fail_on_submit="train")
    service = PlanExecutionService(execution_backend, plan_config_service=object())
    monkeypatch.setattr(service, "_spawn_runner", lambda project_dir, plan_run_id: None)

    rendered_plan = {
        "valid": True,
        "plan_name": "failing_plan",
        "plan_path": (rayexp_project / "plans" / "failing.yaml").as_posix(),
        "execution": {
            "mode": "sequential",
            "max_parallel": 1,
            "fail_fast": True,
            "poll_interval_s": 0.2,
        },
        "warnings": [],
        "errors": [],
        "outputs": {},
        "steps": [
            {
                "id": "train",
                "name": "train",
                "depends_on": [],
                "bindings": {},
                "outputs": {},
                "experiment_path": (rayexp_project / "experiments" / "train.yaml").as_posix(),
            },
            {
                "id": "evaluate",
                "name": "evaluate",
                "depends_on": ["train"],
                "bindings": {},
                "outputs": {},
                "experiment_path": (rayexp_project / "experiments" / "evaluate.yaml").as_posix(),
            },
        ],
    }
    monkeypatch.setattr(
        service,
        "render_plan",
        lambda project_dir, plan_ref=None, plan=None: copy.deepcopy(rendered_plan),
    )

    submission = service.submit_plan(rayexp_project, "plans/failing.yaml")
    final_snapshot = service.run_submitted_plan(rayexp_project, submission["run_id"])

    assert final_snapshot["status"] == "failed"
    assert [step["status"] for step in final_snapshot["steps"]] == ["failed", "skipped"]
    assert final_snapshot["steps"][1]["message"] == "skipped because dependencies did not succeed"
    assert len(execution_backend.submit_calls) == 0


def test_plan_execution_service_does_not_crash_on_unresolved_outputs_after_step_failure(rayexp_project: Path, monkeypatch):
    from src.application.services.plan_execution_service import PlanExecutionService

    execution_backend = _FakeExecutionService(fail_on_submit="train")
    service = PlanExecutionService(execution_backend, plan_config_service=object())
    monkeypatch.setattr(service, "_spawn_runner", lambda project_dir, plan_run_id: None)

    rendered_plan = {
        "valid": True,
        "plan_name": "failing_outputs_plan",
        "plan_path": (rayexp_project / "plans" / "failing_outputs.yaml").as_posix(),
        "execution": {
            "mode": "sequential",
            "max_parallel": 1,
            "fail_fast": True,
            "poll_interval_s": 0.2,
        },
        "warnings": [],
        "errors": [],
        "outputs": {
            "train_model": "${steps.train.outputs.model_path}",
            "evaluation_score": "${steps.evaluate.outputs.win_rate}",
        },
        "steps": [
            {
                "id": "train",
                "name": "train",
                "depends_on": [],
                "bindings": {},
                "outputs": {
                    "model_path": "${artifacts.0.path}",
                },
                "experiment_path": (rayexp_project / "experiments" / "train.yaml").as_posix(),
            },
            {
                "id": "evaluate",
                "name": "evaluate",
                "depends_on": ["train"],
                "bindings": {},
                "outputs": {
                    "win_rate": "${result.metrics.win_rate}",
                },
                "experiment_path": (rayexp_project / "experiments" / "evaluate.yaml").as_posix(),
            },
        ],
    }
    monkeypatch.setattr(
        service,
        "render_plan",
        lambda project_dir, plan_ref=None, plan=None: copy.deepcopy(rendered_plan),
    )

    submission = service.submit_plan(rayexp_project, "plans/failing_outputs.yaml")
    final_snapshot = service.run_submitted_plan(rayexp_project, submission["run_id"])

    assert final_snapshot["status"] == "failed"
    assert final_snapshot["message"] == "plan failed"
    assert final_snapshot["outputs"] == {}
    assert [step["status"] for step in final_snapshot["steps"]] == ["failed", "skipped"]
    assert any("failed to resolve plan output 'train_model'" in item["message"] for item in final_snapshot["warnings"])
    assert any("failed to resolve plan output 'evaluation_score'" in item["message"] for item in final_snapshot["warnings"])


def test_plan_execution_service_resolves_plan_inputs_into_bindings(rayexp_project: Path, monkeypatch):
    from src.application.services.plan_execution_service import PlanExecutionService

    execution_backend = _FakeExecutionService()
    service = PlanExecutionService(execution_backend, plan_config_service=object())
    monkeypatch.setattr(service, "_spawn_runner", lambda project_dir, plan_run_id: None)

    rendered_plan = {
        "valid": True,
        "plan_name": "inputs_plan",
        "plan_path": (rayexp_project / "plans" / "inputs.yaml").as_posix(),
        "execution": {
            "mode": "sequential",
            "max_parallel": 1,
            "fail_fast": True,
            "poll_interval_s": 0.2,
        },
        "warnings": [],
        "errors": [],
        "inputs": {
            "baseline_steps": 1234,
            "result_episodes": 5,
        },
        "outputs": {},
        "steps": [
            {
                "id": "train",
                "name": "train",
                "depends_on": [],
                "bindings": {
                    "training.total_timesteps": "${inputs.baseline_steps}",
                    "evaluation.num_episodes": "${inputs.result_episodes}",
                },
                "outputs": {},
                "experiment_path": (rayexp_project / "experiments" / "train.yaml").as_posix(),
            },
        ],
    }
    monkeypatch.setattr(
        service,
        "render_plan",
        lambda project_dir, plan_ref=None, plan=None, inputs=None: copy.deepcopy(rendered_plan),
    )

    submission = service.submit_plan(rayexp_project, "plans/inputs.yaml")
    final_snapshot = service.run_submitted_plan(rayexp_project, submission["run_id"])

    assert final_snapshot["status"] == "succeeded"
    assert final_snapshot["inputs"] == {"baseline_steps": 1234, "result_episodes": 5}
    assert execution_backend.submit_calls[0]["submitted_config"]["training"]["total_timesteps"] == 1234
    assert execution_backend.submit_calls[0]["submitted_config"]["evaluation"]["num_episodes"] == 5
