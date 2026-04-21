from __future__ import annotations

from typing import Any


class DirectExecutionGateway:
    def __init__(self, execution_service: Any, *, project_dir: Any = None):
        self.execution_service = execution_service
        self.project_dir = project_dir

    def validate_experiment(self, project_dir: Any, experiment_ref: Any):
        return self.execution_service.validate_experiment(project_dir, experiment_ref)

    def render_experiment(self, project_dir: Any, experiment_ref: Any):
        return self.execution_service.render_experiment(project_dir, experiment_ref)

    def submit_experiment(self, project_dir: Any, experiment_ref: Any):
        return self.execution_service.submit_experiment(project_dir, experiment_ref)

    def validate_plan(self, project_dir: Any, plan_ref: Any, *, inputs: Any = None):
        if inputs is None:
            return self.execution_service.validate_plan(project_dir, plan_ref)
        return self.execution_service.validate_plan(project_dir, plan_ref, inputs=inputs)

    def render_plan(self, project_dir: Any, plan_ref: Any, *, inputs: Any = None):
        if inputs is None:
            return self.execution_service.render_plan(project_dir, plan_ref)
        return self.execution_service.render_plan(project_dir, plan_ref, inputs=inputs)

    def submit_plan(self, project_dir: Any, plan_ref: Any, *, inputs: Any = None):
        if inputs is None:
            return self.execution_service.submit_plan(project_dir, plan_ref)
        return self.execution_service.submit_plan(project_dir, plan_ref, inputs=inputs)

    def list_plan_runs(self, filters=None):
        filters = filters or {}
        return self.execution_service.list_plan_runs(
            self.project_dir,
            status=filters.get("status"),
            limit=int(filters.get("limit", 100) or 100),
            offset=int(filters.get("offset", 0) or 0),
        )

    def query_plan(self, plan_run_id: str):
        return self.execution_service.query_plan(self.project_dir, plan_run_id)

    def get_plan_result(self, plan_run_id: str):
        return self.execution_service.get_plan_result(self.project_dir, plan_run_id)

    def get_plan_logs(self, plan_run_id: str, tail: int = 200):
        return self.execution_service.get_plan_logs(self.project_dir, plan_run_id, tail=tail)

    def query_job(self, job_id: str):
        return self.execution_service.query_job(job_id, project_dir=self.project_dir)

    def list_jobs(self, filters=None):
        return self.execution_service.list_jobs(project_dir=self.project_dir, filters=filters)

    def get_job_logs(self, job_id: str, tail: int = 200):
        return self.execution_service.get_job_logs(job_id, project_dir=self.project_dir, tail=tail)

    def get_job_result(self, job_id: str, *, view: Any = "full", include_config: bool = False):
        return self.execution_service.get_job_result(
            job_id,
            project_dir=self.project_dir,
            view=view,
            include_config=include_config,
        )

    def get_job_step_trace(
        self,
        job_id: str,
        *,
        episode: Any = None,
        start_step: Any = None,
        end_step: Any = None,
        limit: Any = None,
    ):
        return self.execution_service.get_job_step_trace(
            job_id,
            project_dir=self.project_dir,
            episode=episode,
            start_step=start_step,
            end_step=end_step,
            limit=limit,
        )

    def cancel_job(self, job_id: str):
        return self.execution_service.cancel_job(job_id, project_dir=self.project_dir)

    def fetch_artifacts(self, job_id: str):
        return self.execution_service.fetch_artifacts(job_id, project_dir=self.project_dir)
