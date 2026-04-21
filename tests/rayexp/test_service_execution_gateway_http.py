from __future__ import annotations


class _FakeExecutionService:
    def __init__(self):
        self.calls = []
        self.batch_mode = False

    def validate_experiment(self, project_dir, experiment_ref):
        self.calls.append(("validate_experiment", project_dir, experiment_ref))
        return {"valid": True, "warnings": [], "errors": []}

    def render_experiment(self, project_dir, experiment_ref):
        self.calls.append(("render_experiment", project_dir, experiment_ref))
        if self.batch_mode:
            return {
                "submitted_config": {"task": "train", "training": {"algorithm": "PPO", "total_timesteps": 2048}},
                "effective_config": {"task": "train", "training": {"algorithm": "PPO", "total_timesteps": 2048}},
                "resolved_runtime": {"execution": {"mode": "service"}},
                "artifact_plan": {"policy": "remote_only"},
                "bundle_preview": {"workspace_root": str(project_dir)},
                "sweep": {
                    "enabled": True,
                    "variant_count": 2,
                    "dimensions": [{"path": "training.total_timesteps", "count": 2}],
                },
                "variants": [
                    {
                        "variant_index": 0,
                        "variant_name": "training.total_timesteps=2048",
                        "sweep_values": {"training.total_timesteps": 2048},
                        "submitted_config": {"task": "train", "training": {"algorithm": "PPO", "total_timesteps": 2048}},
                        "effective_config": {"task": "train", "training": {"algorithm": "PPO", "total_timesteps": 2048}},
                    },
                    {
                        "variant_index": 1,
                        "variant_name": "training.total_timesteps=4096",
                        "sweep_values": {"training.total_timesteps": 4096},
                        "submitted_config": {"task": "train", "training": {"algorithm": "PPO", "total_timesteps": 4096}},
                        "effective_config": {"task": "train", "training": {"algorithm": "PPO", "total_timesteps": 4096}},
                    },
                ],
            }
        return {
            "submitted_config": {"task": "train"},
            "effective_config": {"task": "train", "training": {"algorithm": "PPO"}},
            "resolved_runtime": {"execution": {"mode": "service"}},
            "artifact_plan": {"policy": "remote_only"},
            "bundle_preview": {"workspace_root": str(project_dir)},
        }

    def validate_plan(self, project_dir, plan_ref):
        self.calls.append(("validate_plan", project_dir, plan_ref))
        return {"valid": True, "warnings": [], "errors": [], "plan_name": "demo"}

    def render_plan(self, project_dir, plan_ref):
        self.calls.append(("render_plan", project_dir, plan_ref))
        return {"plan_name": "demo", "steps": [], "execution": {"mode": "sequential"}}


class _FakeRequester:
    def __init__(self):
        self.calls = []
        self.submit_counter = 0
        self.batch_mode = False

    def post(self, url, json=None):
        self.calls.append(("post", url, json))
        if url.endswith("/plans/run"):
            return {
                "success": True,
                "data": {
                    "plan_run_id": "plan-http-001",
                    "plan_name": "demo",
                    "status": "submitted",
                },
            }
        if url.endswith("/experiments/submit"):
            self.submit_counter += 1
            task = "train"
            if not self.batch_mode:
                return {
                    "success": True,
                    "data": {
                        "job_id": "job-http-001",
                        "task": task,
                        "status": "submitted",
                        "submitted_config": {"task": task},
                        "effective_config": {"task": task, "training": {"algorithm": "PPO"}},
                        "resolved_runtime": {"execution": {"mode": "service"}},
                        "artifact_plan": {"policy": "remote_only"},
                    },
                    "warnings": [],
                }
            return {
                "success": True,
                "data": {
                    "mode": "batch",
                    "count": 2,
                    "task": task,
                    "status": "submitted",
                    "items": [
                        {
                            "variant_index": 0,
                            "variant_name": "training.total_timesteps=2048",
                            "sweep_values": {"training.total_timesteps": 2048},
                            "job_id": "job-http-001",
                            "task": task,
                            "status": "submitted",
                        },
                        {
                            "variant_index": 1,
                            "variant_name": "training.total_timesteps=4096",
                            "sweep_values": {"training.total_timesteps": 4096},
                            "job_id": "job-http-002",
                            "task": task,
                            "status": "submitted",
                        },
                    ],
                },
                "warnings": [],
            }
        if url.endswith("/jobs/job-http-001/cancel"):
            return {
                "success": True,
                "data": {
                    "job_id": "job-http-001",
                    "status": "canceling",
                    "message": "cancel request accepted",
                },
            }
        raise AssertionError(f"unexpected POST url: {url}")

    def get(self, url, params=None):
        self.calls.append(("get", url, params))
        if url.endswith("/plans"):
            return {
                "success": True,
                "data": {
                    "items": [{"plan_run_id": "plan-http-001", "status": "submitted"}],
                    "total": 1,
                },
            }
        if url.endswith("/plans/plan-http-001"):
            return {
                "success": True,
                "data": {
                    "plan_run_id": "plan-http-001",
                    "status": "running",
                },
            }
        if url.endswith("/plans/plan-http-001/result"):
            return {
                "success": True,
                "data": {
                    "plan_run_id": "plan-http-001",
                    "status": "succeeded",
                    "outputs": {"checkpoint_path": "/tmp/model.zip"},
                },
            }
        if url.endswith("/plans/plan-http-001/logs"):
            return {
                "success": True,
                "data": {
                    "plan_run_id": "plan-http-001",
                    "tail": params.get("tail", 200) if isinstance(params, dict) else 200,
                    "items": [{"message": "ok"}],
                },
            }
        if url.endswith("/jobs"):
            return {
                "success": True,
                "data": {
                    "items": [{"job_id": "job-http-001", "status": "submitted"}],
                    "count": 1,
                },
            }
        if url.endswith("/jobs/job-http-001"):
            return {
                "success": True,
                "data": {
                    "job_id": "job-http-001",
                    "status": "submitted",
                    "message": "waiting for remote scheduling",
                    "metadata": {"queue": "default"},
                },
            }
        if url.endswith("/jobs/job-http-001/logs"):
            return {
                "success": True,
                "data": {
                    "job_id": "job-http-001",
                    "lines": ["line-1", "line-2"],
                },
            }
        if url.endswith("/jobs/job-http-001/result"):
            return {
                "code": 0,
                "message": "success",
                "data": {
                    "jobId": "job-http-001",
                    "status": "succeeded",
                    "message": "job completed",
                    "result": {"train_success": True, "artifacts": [{"kind": "model", "path": "/tmp/model.zip"}]},
                },
            }
        if url.endswith("/jobs/job-http-001/step-trace"):
            return {
                "success": True,
                "data": {
                    "job_id": "job-http-001",
                    "returned_records": 1,
                    "items": [{"episode": 1, "step": 2, "reward": 0.5}],
                },
            }
        raise AssertionError(f"unexpected GET url: {url}")


def test_service_execution_gateway_can_use_http_requester(rayexp_project):
    from src.application.gateways.service import ServiceExecutionGateway

    execution_service = _FakeExecutionService()
    requester = _FakeRequester()
    gateway = ServiceExecutionGateway(
        execution_service=execution_service,
        base_url="http://127.0.0.1:18080",
        requester=requester,
        project_dir=rayexp_project,
    )
    experiment_ref = rayexp_project / "experiments" / "train_demo.yaml"
    plan_ref = rayexp_project / "plans" / "demo.yaml"

    validate_result = gateway.validate_experiment(rayexp_project, experiment_ref)
    render_result = gateway.render_experiment(rayexp_project, experiment_ref)
    plan_validate_result = gateway.validate_plan(rayexp_project, plan_ref)
    plan_render_result = gateway.render_plan(rayexp_project, plan_ref)
    plan_submit_result = gateway.submit_plan(rayexp_project, plan_ref)
    plan_list_result = gateway.list_plan_runs({"status": "submitted"})
    plan_status_result = gateway.query_plan("plan-http-001")
    plan_result_result = gateway.get_plan_result("plan-http-001")
    plan_logs_result = gateway.get_plan_logs("plan-http-001", tail=20)
    submit_result = gateway.submit_experiment(rayexp_project, experiment_ref)
    list_result = gateway.list_jobs({"status": "submitted"})
    status_result = gateway.query_job("job-http-001")
    logs_result = gateway.get_job_logs("job-http-001", tail=20)
    result_result = gateway.get_job_result("job-http-001")
    step_trace_result = gateway.get_job_step_trace("job-http-001", episode=1, start_step=2, end_step=2, limit=10)
    cancel_result = gateway.cancel_job("job-http-001")
    artifacts_result = gateway.fetch_artifacts("job-http-001")

    assert validate_result["valid"] is True
    assert render_result["resolved_runtime"]["execution"]["mode"] == "service"
    assert plan_validate_result["valid"] is True
    assert plan_render_result["plan_name"] == "demo"
    assert plan_submit_result["plan_run_id"] == "plan-http-001"
    assert plan_list_result["total"] == 1
    assert plan_status_result["status"] == "running"
    assert plan_result_result["status"] == "succeeded"
    assert plan_logs_result["tail"] == 20
    assert submit_result["job_id"] == "job-http-001"
    assert submit_result["resolved_runtime"]["execution"]["mode"] == "service"
    assert list_result["items"][0]["job_id"] == "job-http-001"
    assert status_result["message"] == "waiting for remote scheduling"
    assert logs_result["lines"] == ["line-1", "line-2"]
    assert result_result["job_id"] == "job-http-001"
    assert result_result["message"] == "job completed"
    assert result_result["result"]["train_success"] is True
    assert step_trace_result["job_id"] == "job-http-001"
    assert step_trace_result["items"][0]["step"] == 2
    assert cancel_result["status"] == "canceling"
    assert artifacts_result["artifacts"][0]["kind"] == "model"

    assert execution_service.calls == [
        ("validate_experiment", rayexp_project, experiment_ref),
        ("render_experiment", rayexp_project, experiment_ref),
        ("validate_plan", rayexp_project, plan_ref),
        ("render_plan", rayexp_project, plan_ref),
    ]
    assert requester.calls == [
        (
            "post",
            "http://127.0.0.1:18080/plans/run",
            {"project_dir": str(rayexp_project), "plan_ref": str(plan_ref)},
        ),
        ("get", "http://127.0.0.1:18080/plans", {"status": "submitted", "project_dir": str(rayexp_project)}),
        ("get", "http://127.0.0.1:18080/plans/plan-http-001", {"project_dir": str(rayexp_project)}),
        ("get", "http://127.0.0.1:18080/plans/plan-http-001/result", {"project_dir": str(rayexp_project)}),
        ("get", "http://127.0.0.1:18080/plans/plan-http-001/logs", {"tail": 20, "project_dir": str(rayexp_project)}),
        (
            "post",
            "http://127.0.0.1:18080/experiments/submit",
            {"project_dir": str(rayexp_project), "experiment_ref": str(experiment_ref)},
        ),
        ("get", "http://127.0.0.1:18080/jobs", {"status": "submitted", "project_dir": str(rayexp_project)}),
        ("get", "http://127.0.0.1:18080/jobs/job-http-001", {"project_dir": str(rayexp_project)}),
        ("get", "http://127.0.0.1:18080/jobs/job-http-001/logs", {"tail": 20, "project_dir": str(rayexp_project)}),
        (
            "get",
            "http://127.0.0.1:18080/jobs/job-http-001/result",
            {"view": "full", "include_config": False, "project_dir": str(rayexp_project)},
        ),
        (
            "get",
            "http://127.0.0.1:18080/jobs/job-http-001/step-trace",
            {"episode": 1, "start_step": 2, "end_step": 2, "limit": 10, "project_dir": str(rayexp_project)},
        ),
        ("post", "http://127.0.0.1:18080/jobs/job-http-001/cancel", {"project_dir": str(rayexp_project)}),
        (
            "get",
            "http://127.0.0.1:18080/jobs/job-http-001/result",
            {"view": "artifacts", "include_config": False, "project_dir": str(rayexp_project)},
        ),
    ]


def test_service_execution_gateway_http_can_submit_sweep_batch(rayexp_project):
    from src.application.gateways.service import ServiceExecutionGateway

    execution_service = _FakeExecutionService()
    execution_service.batch_mode = True
    requester = _FakeRequester()
    requester.batch_mode = True
    gateway = ServiceExecutionGateway(
        execution_service=execution_service,
        base_url="http://127.0.0.1:18080",
        requester=requester,
        project_dir=rayexp_project,
    )
    experiment_ref = rayexp_project / "experiments" / "train_demo.yaml"

    submit_result = gateway.submit_experiment(rayexp_project, experiment_ref)

    assert submit_result["mode"] == "batch"
    assert submit_result["count"] == 2
    assert [item["job_id"] for item in submit_result["items"]] == ["job-http-001", "job-http-002"]
    assert submit_result["items"][1]["sweep_values"] == {"training.total_timesteps": 4096}
    assert requester.calls == [
        (
            "post",
            "http://127.0.0.1:18080/experiments/submit",
            {"project_dir": str(rayexp_project), "experiment_ref": str(experiment_ref)},
        ),
    ]


def test_service_execution_gateway_http_includes_plan_inputs_in_submit_payload(rayexp_project):
    from src.application.gateways.service import ServiceExecutionGateway

    execution_service = _FakeExecutionService()
    requester = _FakeRequester()
    gateway = ServiceExecutionGateway(
        execution_service=execution_service,
        base_url="http://127.0.0.1:18080",
        requester=requester,
        project_dir=rayexp_project,
    )
    plan_ref = rayexp_project / "plans" / "demo.yaml"
    inputs = {"baseline_total_timesteps": 2048, "dataset_num_episodes": 64}

    submit_result = gateway.submit_plan(rayexp_project, plan_ref, inputs=inputs)

    assert submit_result["plan_run_id"] == "plan-http-001"
    assert requester.calls == [
        (
            "post",
            "http://127.0.0.1:18080/plans/run",
            {"project_dir": str(rayexp_project), "plan_ref": str(plan_ref), "inputs": inputs},
        ),
    ]
