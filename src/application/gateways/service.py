from __future__ import annotations

import json
import urllib.parse
import urllib.request
from typing import Any, Optional


class _UrllibJsonRequester:
    def get(self, url: str, params: Optional[dict] = None) -> dict:
        final_url = url
        if params:
            query = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
            if query:
                separator = "&" if "?" in final_url else "?"
                final_url = f"{final_url}{separator}{query}"
        request = urllib.request.Request(final_url, method="GET")
        with urllib.request.urlopen(request) as response:
            return json.loads(response.read().decode("utf-8"))

    def post(self, url: str, json: Optional[dict] = None) -> dict:
        payload = b""
        headers = {}
        if json is not None:
            payload = __import__("json").dumps(json).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(request) as response:
            return __import__("json").loads(response.read().decode("utf-8"))


class ServiceExecutionGateway:
    def __init__(
        self,
        execution_service: Any,
        *,
        base_url: Optional[str] = None,
        requester: Any = None,
        project_dir: Any = None,
    ):
        self.execution_service = execution_service
        self.base_url = str(base_url).rstrip("/") if base_url else None
        self.requester = requester or _UrllibJsonRequester()
        self.project_dir = str(project_dir) if project_dir is not None else None

    def _http_enabled(self) -> bool:
        return bool(self.base_url)

    def _build_url(self, path: str) -> str:
        if not self.base_url:
            raise ValueError("service base_url is required for remote HTTP operations")
        normalized_path = path if path.startswith("/") else f"/{path}"
        return f"{self.base_url}{normalized_path}"

    def _job_query_params(self, params: Optional[dict] = None) -> Optional[dict]:
        merged = dict(params or {})
        if self.project_dir:
            merged["project_dir"] = self.project_dir
        return merged or None

    def validate_experiment(self, project_dir: Any, experiment_ref: Any):
        return self.execution_service.validate_experiment(project_dir, experiment_ref)

    def render_experiment(self, project_dir: Any, experiment_ref: Any):
        return self.execution_service.render_experiment(project_dir, experiment_ref)

    def submit_experiment(self, project_dir: Any, experiment_ref: Any):
        if not self._http_enabled():
            return self.execution_service.submit_experiment(project_dir, experiment_ref)
        response = self.requester.post(
            self._build_url("/experiments/submit"),
            json={
                "project_dir": str(project_dir),
                "experiment_ref": str(experiment_ref),
            },
        )
        data = response.get("data", {}) if isinstance(response, dict) else {}
        items = data.get("items")
        if isinstance(items, list):
            return {
                "mode": data.get("mode", "batch"),
                "count": data.get("count", len(items)),
                "task": data.get("task"),
                "status": data.get("status", "submitted"),
                "items": items,
                "warnings": response.get("warnings", []) if isinstance(response, dict) else [],
            }
        return {
            "job_id": data.get("job_id") or data.get("jobId"),
            "task": data.get("task"),
            "status": data.get("status", "submitted"),
            "submitted_config": data.get("submitted_config"),
            "effective_config": data.get("effective_config"),
            "resolved_runtime": data.get("resolved_runtime"),
            "artifact_plan": data.get("artifact_plan"),
            "warnings": response.get("warnings", []) if isinstance(response, dict) else [],
        }

    def validate_plan(self, project_dir: Any, plan_ref: Any, *, inputs: Any = None):
        if inputs is None:
            return self.execution_service.validate_plan(project_dir, plan_ref)
        return self.execution_service.validate_plan(project_dir, plan_ref, inputs=inputs)

    def render_plan(self, project_dir: Any, plan_ref: Any, *, inputs: Any = None):
        if inputs is None:
            return self.execution_service.render_plan(project_dir, plan_ref)
        return self.execution_service.render_plan(project_dir, plan_ref, inputs=inputs)

    def submit_plan(self, project_dir: Any, plan_ref: Any, *, inputs: Any = None):
        if not self._http_enabled():
            if inputs is None:
                return self.execution_service.submit_plan(project_dir, plan_ref)
            return self.execution_service.submit_plan(project_dir, plan_ref, inputs=inputs)
        payload = {
            "project_dir": str(project_dir),
            "plan_ref": str(plan_ref),
        }
        if inputs is not None:
            payload["inputs"] = inputs
        response = self.requester.post(self._build_url("/plans/run"), json=payload)
        return response.get("data", {}) if isinstance(response, dict) else {}

    def list_plan_runs(self, filters=None):
        if not self._http_enabled():
            filters = filters or {}
            return self.execution_service.list_plan_runs(
                self.project_dir,
                status=filters.get("status"),
                limit=int(filters.get("limit", 100) or 100),
                offset=int(filters.get("offset", 0) or 0),
            )
        response = self.requester.get(self._build_url("/plans"), params=self._job_query_params(filters))
        data = response.get("data", {}) if isinstance(response, dict) else {}
        return {"items": data.get("items", []), "total": data.get("total", data.get("count", 0))}

    def query_plan(self, plan_run_id: str):
        if not self._http_enabled():
            return self.execution_service.query_plan(self.project_dir, plan_run_id)
        response = self.requester.get(self._build_url(f"/plans/{plan_run_id}"), params=self._job_query_params())
        return response.get("data", {}) if isinstance(response, dict) else {}

    def get_plan_result(self, plan_run_id: str):
        if not self._http_enabled():
            return self.execution_service.get_plan_result(self.project_dir, plan_run_id)
        response = self.requester.get(self._build_url(f"/plans/{plan_run_id}/result"), params=self._job_query_params())
        return response.get("data", {}) if isinstance(response, dict) else {}

    def get_plan_logs(self, plan_run_id: str, tail: int = 200):
        if not self._http_enabled():
            return self.execution_service.get_plan_logs(self.project_dir, plan_run_id, tail=tail)
        response = self.requester.get(
            self._build_url(f"/plans/{plan_run_id}/logs"),
            params=self._job_query_params({"tail": tail}),
        )
        return response.get("data", {}) if isinstance(response, dict) else {}

    def query_job(self, job_id: str):
        if not self._http_enabled():
            return self.execution_service.query_job(job_id)
        response = self.requester.get(self._build_url(f"/jobs/{job_id}"), params=self._job_query_params())
        return response.get("data", {}) if isinstance(response, dict) else {}

    def list_jobs(self, filters=None):
        if not self._http_enabled():
            return self.execution_service.list_jobs(filters=filters)
        response = self.requester.get(self._build_url("/jobs"), params=self._job_query_params(filters))
        data = response.get("data", {}) if isinstance(response, dict) else {}
        items = data.get("items", [])
        total = data.get("count", len(items))
        return {"items": items, "total": total}

    def get_job_logs(self, job_id: str, tail: int = 200):
        if not self._http_enabled():
            return self.execution_service.get_job_logs(job_id, tail=tail)
        response = self.requester.get(
            self._build_url(f"/jobs/{job_id}/logs"),
            params=self._job_query_params({"tail": tail}),
        )
        return response.get("data", {}) if isinstance(response, dict) else {}

    def get_job_result(self, job_id: str, *, view: Any = "full", include_config: bool = False):
        if not self._http_enabled():
            return self.execution_service.get_job_result(job_id, view=view, include_config=include_config)
        response = self.requester.get(
            self._build_url(f"/jobs/{job_id}/result"),
            params=self._job_query_params({"view": view, "include_config": include_config}),
        )
        data = response.get("data", {}) if isinstance(response, dict) else {}
        normalized = {
            "job_id": data.get("job_id") or data.get("jobId"),
            "task": data.get("task"),
            "status": data.get("status"),
            "message": data.get("message"),
            "error": data.get("error"),
            "result": data.get("result"),
            "artifacts": data.get("artifacts") or ((data.get("result") or {}).get("artifacts", [])),
            "artifact_index": data.get("artifact_index"),
            "summary": data.get("summary"),
            "metrics": data.get("metrics"),
            "paths": data.get("paths"),
            "submitted_config": data.get("submitted_config"),
            "effective_config": data.get("effective_config"),
            "resolved_runtime": data.get("resolved_runtime"),
            "view": data.get("view", view),
        }
        return {key: value for key, value in normalized.items() if value is not None}

    def get_job_step_trace(
        self,
        job_id: str,
        *,
        episode: Any = None,
        start_step: Any = None,
        end_step: Any = None,
        limit: Any = None,
    ):
        if not self._http_enabled():
            return self.execution_service.get_job_step_trace(
                job_id,
                episode=episode,
                start_step=start_step,
                end_step=end_step,
                limit=limit,
            )
        response = self.requester.get(
            self._build_url(f"/jobs/{job_id}/step-trace"),
            params=self._job_query_params({
                "episode": episode,
                "start_step": start_step,
                "end_step": end_step,
                "limit": limit,
            }),
        )
        data = response.get("data", {}) if isinstance(response, dict) else {}
        if isinstance(data, dict) and data.get("job_id") is None:
            data = {"job_id": job_id, **data}
        return data

    def cancel_job(self, job_id: str):
        if not self._http_enabled():
            return self.execution_service.cancel_job(job_id)
        payload = {"project_dir": self.project_dir} if self.project_dir else {}
        response = self.requester.post(self._build_url(f"/jobs/{job_id}/cancel"), json=payload)
        return response.get("data", {}) if isinstance(response, dict) else {}

    def fetch_artifacts(self, job_id: str):
        if not self._http_enabled():
            return self.execution_service.fetch_artifacts(job_id)
        result = self.get_job_result(job_id, view="artifacts")
        return {"job_id": result.get("job_id"), "artifacts": result.get("artifacts", [])}
