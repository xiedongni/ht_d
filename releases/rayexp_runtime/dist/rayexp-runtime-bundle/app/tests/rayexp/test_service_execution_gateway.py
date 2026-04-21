from __future__ import annotations


class _FakeServiceBackend:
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
            "resolved_runtime": {"execution": {"mode": "service"}},
            "artifact_plan": {"policy": "remote_only"},
            "bundle_preview": {"workspace_root": str(project_dir)},
        }

    def submit_experiment(self, project_dir, experiment_ref):
        self.calls.append(("submit_experiment", project_dir, experiment_ref))
        return {
            "job_id": "job-service-001",
            "task": "train",
            "status": "submitted",
            "submitted_config": {"task": "train"},
            "effective_config": {"task": "train"},
            "resolved_runtime": {"execution": {"mode": "service"}},
            "artifact_plan": {"policy": "remote_only"},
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
        return {"plan_run_id": "plan-service-001", "plan_name": "demo", "status": "submitted"}

    def list_plan_runs(self, project_dir, *, status=None, limit=100, offset=0):
        self.calls.append(("list_plan_runs", project_dir, status, limit, offset))
        return {"items": [{"plan_run_id": "plan-service-001", "status": "submitted"}], "total": 1}

    def query_plan(self, project_dir, plan_run_id):
        self.calls.append(("query_plan", project_dir, plan_run_id))
        return {"plan_run_id": plan_run_id, "status": "running"}

    def get_plan_result(self, project_dir, plan_run_id):
        self.calls.append(("get_plan_result", project_dir, plan_run_id))
        return {"plan_run_id": plan_run_id, "status": "succeeded"}

    def get_plan_logs(self, project_dir, plan_run_id, tail=200):
        self.calls.append(("get_plan_logs", project_dir, plan_run_id, tail))
        return {"plan_run_id": plan_run_id, "items": [{"message": "ok"}], "tail": tail}

    def query_job(self, job_id):
        self.calls.append(("query_job", job_id))
        return {
            "job_id": job_id,
            "status": "submitted",
            "message": "waiting for remote service scheduling",
            "metadata": {},
        }

    def cancel_job(self, job_id):
        self.calls.append(("cancel_job", job_id))
        return {"job_id": job_id, "status": "canceling"}

    def list_jobs(self, filters=None):
        self.calls.append(("list_jobs", filters))
        return {
            "items": [
                {"job_id": "job-service-001", "status": "submitted"},
                {"job_id": "job-service-002", "status": "succeeded"},
            ],
            "total": 2,
        }

    def get_job_logs(self, job_id, tail=200):
        self.calls.append(("get_job_logs", job_id, tail))
        return {
            "job_id": job_id,
            "lines": ["remote-1", "remote-2"],
        }

    def get_job_result(self, job_id, *, view="full", include_config=False):
        self.calls.append(("get_job_result", job_id, view, include_config))
        return {
            "job_id": job_id,
            "status": "succeeded",
            "result": {"train_success": True},
            "artifacts": [],
        }

    def fetch_artifacts(self, job_id):
        self.calls.append(("fetch_artifacts", job_id))
        return {"job_id": job_id, "artifacts": []}


def test_service_execution_gateway_delegates_to_execution_service(rayexp_project):
    from src.application.gateways.service import ServiceExecutionGateway

    execution_service = _FakeServiceBackend()
    gateway = ServiceExecutionGateway(execution_service=execution_service)
    experiment_ref = rayexp_project / "experiments" / "train_demo.yaml"

    validate_result = gateway.validate_experiment(rayexp_project, experiment_ref)
    render_result = gateway.render_experiment(rayexp_project, experiment_ref)
    submit_result = gateway.submit_experiment(rayexp_project, experiment_ref)
    plan_ref = rayexp_project / "plans" / "demo.yaml"
    plan_validate_result = gateway.validate_plan(rayexp_project, plan_ref)
    plan_render_result = gateway.render_plan(rayexp_project, plan_ref)
    plan_submit_result = gateway.submit_plan(rayexp_project, plan_ref)
    plan_list_result = gateway.list_plan_runs({"status": "submitted"})
    plan_status_result = gateway.query_plan("plan-service-001")
    plan_logs_result = gateway.get_plan_logs("plan-service-001", tail=20)
    plan_result_result = gateway.get_plan_result("plan-service-001")
    list_result = gateway.list_jobs({"status": "submitted"})
    status_result = gateway.query_job("job-service-001")
    logs_result = gateway.get_job_logs("job-service-001", tail=20)
    result_result = gateway.get_job_result("job-service-001")
    cancel_result = gateway.cancel_job("job-service-001")
    artifacts_result = gateway.fetch_artifacts("job-service-001")

    assert validate_result["valid"] is True
    assert render_result["resolved_runtime"]["execution"]["mode"] == "service"
    assert submit_result["job_id"] == "job-service-001"
    assert plan_validate_result["valid"] is True
    assert plan_render_result["plan_name"] == "demo"
    assert plan_submit_result["plan_run_id"] == "plan-service-001"
    assert plan_list_result["total"] == 1
    assert plan_status_result["status"] == "running"
    assert plan_logs_result["tail"] == 20
    assert plan_result_result["status"] == "succeeded"
    assert list_result["total"] == 2
    assert status_result["message"] == "waiting for remote service scheduling"
    assert logs_result["lines"] == ["remote-1", "remote-2"]
    assert result_result["status"] == "succeeded"
    assert cancel_result["status"] == "canceling"
    assert artifacts_result["artifacts"] == []
    assert execution_service.calls == [
        ("validate_experiment", rayexp_project, experiment_ref),
        ("render_experiment", rayexp_project, experiment_ref),
        ("submit_experiment", rayexp_project, experiment_ref),
        ("validate_plan", rayexp_project, plan_ref),
        ("render_plan", rayexp_project, plan_ref),
        ("submit_plan", rayexp_project, plan_ref),
        ("list_plan_runs", None, "submitted", 100, 0),
        ("query_plan", None, "plan-service-001"),
        ("get_plan_logs", None, "plan-service-001", 20),
        ("get_plan_result", None, "plan-service-001"),
        ("list_jobs", {"status": "submitted"}),
        ("query_job", "job-service-001"),
        ("get_job_logs", "job-service-001", 20),
        ("get_job_result", "job-service-001", "full", False),
        ("cancel_job", "job-service-001"),
        ("fetch_artifacts", "job-service-001"),
    ]
