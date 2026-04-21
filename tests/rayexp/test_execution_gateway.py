from __future__ import annotations

from pathlib import Path


class _FakeExecutionService:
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
            "artifact_plan": {"policy": "local_only"},
            "bundle_preview": {"workspace_root": str(project_dir)},
        }

    def submit_experiment(self, project_dir, experiment_ref):
        self.calls.append(("submit_experiment", project_dir, experiment_ref))
        return {
            "job_id": "job-direct-001",
            "task": "train",
            "status": "submitted",
            "submitted_config": {"task": "train"},
            "effective_config": {"task": "train"},
            "resolved_runtime": {"execution": {"mode": "direct"}},
            "artifact_plan": {"policy": "local_only"},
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
        return {"plan_run_id": "plan-direct-001", "plan_name": "demo", "status": "submitted"}

    def list_plan_runs(self, project_dir, *, status=None, limit=100, offset=0):
        self.calls.append(("list_plan_runs", project_dir, status, limit, offset))
        return {"items": [{"plan_run_id": "plan-direct-001", "status": "submitted"}], "total": 1}

    def query_plan(self, project_dir, plan_run_id):
        self.calls.append(("query_plan", project_dir, plan_run_id))
        return {"plan_run_id": plan_run_id, "status": "running"}

    def get_plan_result(self, project_dir, plan_run_id):
        self.calls.append(("get_plan_result", project_dir, plan_run_id))
        return {"plan_run_id": plan_run_id, "status": "succeeded", "outputs": {"checkpoint_path": "/tmp/model.zip"}}

    def get_plan_logs(self, project_dir, plan_run_id, *, tail=200):
        self.calls.append(("get_plan_logs", project_dir, plan_run_id, tail))
        return {"plan_run_id": plan_run_id, "items": [{"message": "ok"}], "tail": tail}

    def query_job(self, job_id, *, project_dir=None):
        self.calls.append(("query_job", job_id, project_dir))
        return {
            "job_id": job_id,
            "status": "submitted",
            "message": "waiting for scheduling",
            "metadata": {},
        }

    def cancel_job(self, job_id, *, project_dir=None):
        self.calls.append(("cancel_job", job_id, project_dir))
        return {"job_id": job_id, "status": "cancelling"}

    def list_jobs(self, *, project_dir=None, filters=None):
        self.calls.append(("list_jobs", filters, project_dir))
        return {
            "items": [
                {"job_id": "job-direct-001", "status": "submitted"},
                {"job_id": "job-direct-002", "status": "succeeded"},
            ],
            "total": 2,
        }

    def get_job_logs(self, job_id, *, project_dir=None, tail=200):
        self.calls.append(("get_job_logs", job_id, tail, project_dir))
        return {
            "job_id": job_id,
            "lines": ["line-1", "line-2"],
        }

    def get_job_result(self, job_id, *, project_dir=None, view="full", include_config=False):
        self.calls.append(("get_job_result", job_id, project_dir, view, include_config))
        return {
            "job_id": job_id,
            "status": "succeeded",
            "result": {"train_success": True},
            "artifacts": [],
        }

    def fetch_artifacts(self, job_id, *, project_dir=None):
        self.calls.append(("fetch_artifacts", job_id, project_dir))
        return {"job_id": job_id, "artifacts": []}


def test_direct_execution_gateway_delegates_to_execution_service(rayexp_project: Path):
    from src.application.gateways.direct import DirectExecutionGateway

    execution_service = _FakeExecutionService()
    gateway = DirectExecutionGateway(execution_service=execution_service, project_dir=rayexp_project)
    experiment_ref = rayexp_project / "experiments" / "train_demo.yaml"

    validate_result = gateway.validate_experiment(rayexp_project, experiment_ref)
    render_result = gateway.render_experiment(rayexp_project, experiment_ref)
    submit_result = gateway.submit_experiment(rayexp_project, experiment_ref)
    plan_ref = rayexp_project / "plans" / "demo.yaml"
    plan_validate_result = gateway.validate_plan(rayexp_project, plan_ref)
    plan_render_result = gateway.render_plan(rayexp_project, plan_ref)
    plan_submit_result = gateway.submit_plan(rayexp_project, plan_ref)
    plan_list_result = gateway.list_plan_runs({"status": "submitted"})
    plan_status_result = gateway.query_plan("plan-direct-001")
    plan_logs_result = gateway.get_plan_logs("plan-direct-001", tail=25)
    plan_result_result = gateway.get_plan_result("plan-direct-001")
    list_result = gateway.list_jobs({"status": "submitted"})
    status_result = gateway.query_job("job-direct-001")
    logs_result = gateway.get_job_logs("job-direct-001", tail=50)
    result_result = gateway.get_job_result("job-direct-001")
    cancel_result = gateway.cancel_job("job-direct-001")
    artifacts_result = gateway.fetch_artifacts("job-direct-001")

    assert validate_result["valid"] is True
    assert render_result["resolved_runtime"]["execution"]["mode"] == "direct"
    assert submit_result["job_id"] == "job-direct-001"
    assert plan_validate_result["valid"] is True
    assert plan_render_result["plan_name"] == "demo"
    assert plan_submit_result["plan_run_id"] == "plan-direct-001"
    assert plan_list_result["total"] == 1
    assert plan_status_result["status"] == "running"
    assert plan_logs_result["tail"] == 25
    assert plan_result_result["status"] == "succeeded"
    assert list_result["total"] == 2
    assert status_result["status"] == "submitted"
    assert logs_result["lines"] == ["line-1", "line-2"]
    assert result_result["status"] == "succeeded"
    assert cancel_result["status"] == "cancelling"
    assert artifacts_result["artifacts"] == []
    assert execution_service.calls == [
        ("validate_experiment", rayexp_project, experiment_ref),
        ("render_experiment", rayexp_project, experiment_ref),
        ("submit_experiment", rayexp_project, experiment_ref),
        ("validate_plan", rayexp_project, plan_ref),
        ("render_plan", rayexp_project, plan_ref),
        ("submit_plan", rayexp_project, plan_ref),
        ("list_plan_runs", rayexp_project, "submitted", 100, 0),
        ("query_plan", rayexp_project, "plan-direct-001"),
        ("get_plan_logs", rayexp_project, "plan-direct-001", 25),
        ("get_plan_result", rayexp_project, "plan-direct-001"),
        ("list_jobs", {"status": "submitted"}, rayexp_project),
        ("query_job", "job-direct-001", rayexp_project),
        ("get_job_logs", "job-direct-001", 50, rayexp_project),
        ("get_job_result", "job-direct-001", rayexp_project, "full", False),
        ("cancel_job", "job-direct-001", rayexp_project),
        ("fetch_artifacts", "job-direct-001", rayexp_project),
    ]


def test_direct_execution_gateway_forwards_plan_inputs_when_provided(rayexp_project: Path):
    from src.application.gateways.direct import DirectExecutionGateway

    class _InputsExecutionService(_FakeExecutionService):
        def validate_plan(self, project_dir, plan_ref, *, inputs=None):
            self.calls.append(("validate_plan", project_dir, plan_ref, inputs))
            return {"valid": True, "inputs": inputs or {}}

        def render_plan(self, project_dir, plan_ref, *, inputs=None):
            self.calls.append(("render_plan", project_dir, plan_ref, inputs))
            return {"plan_name": "demo", "inputs": inputs or {}}

        def submit_plan(self, project_dir, plan_ref, *, inputs=None):
            self.calls.append(("submit_plan", project_dir, plan_ref, inputs))
            return {"plan_run_id": "plan-direct-001", "inputs": inputs or {}}

    execution_service = _InputsExecutionService()
    gateway = DirectExecutionGateway(execution_service=execution_service, project_dir=rayexp_project)
    plan_ref = rayexp_project / "plans" / "demo.yaml"
    inputs = {"baseline_total_timesteps": 2048, "dataset_num_episodes": 64}

    validate_result = gateway.validate_plan(rayexp_project, plan_ref, inputs=inputs)
    render_result = gateway.render_plan(rayexp_project, plan_ref, inputs=inputs)
    submit_result = gateway.submit_plan(rayexp_project, plan_ref, inputs=inputs)

    assert validate_result["inputs"] == inputs
    assert render_result["inputs"] == inputs
    assert submit_result["inputs"] == inputs
    assert execution_service.calls == [
        ("validate_plan", rayexp_project, plan_ref, inputs),
        ("render_plan", rayexp_project, plan_ref, inputs),
        ("submit_plan", rayexp_project, plan_ref, inputs),
    ]
