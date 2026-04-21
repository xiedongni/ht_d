from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.application.services.plan_config_service import PlanConfigService
from src.service.plan_state_store import FilesystemPlanStateStore


class PlanExecutionService:
    _FINAL_STEP_STATUSES = {"succeeded", "failed", "skipped"}

    def __init__(self, execution_service: Any, *, plan_config_service: Optional[PlanConfigService] = None) -> None:
        self.execution_service = execution_service
        self.plan_config_service = plan_config_service or PlanConfigService(
            config_service=execution_service.config_service,
        )

    def validate_plan(
        self,
        project_dir: Any,
        plan_ref: Any = None,
        *,
        plan: Optional[Dict[str, Any]] = None,
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if inputs is None:
            return self.plan_config_service.validate_plan(project_dir, plan_ref, plan=plan)
        return self.plan_config_service.validate_plan(project_dir, plan_ref, plan=plan, inputs=inputs)

    def render_plan(
        self,
        project_dir: Any,
        plan_ref: Any = None,
        *,
        plan: Optional[Dict[str, Any]] = None,
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if inputs is None:
            return self.plan_config_service.render_plan(project_dir, plan_ref, plan=plan)
        return self.plan_config_service.render_plan(project_dir, plan_ref, plan=plan, inputs=inputs)

    def submit_plan(
        self,
        project_dir: Any,
        plan_ref: Any = None,
        *,
        plan: Optional[Dict[str, Any]] = None,
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if inputs is None:
            rendered = self.render_plan(project_dir, plan_ref, plan=plan)
        else:
            rendered = self.render_plan(project_dir, plan_ref, plan=plan, inputs=inputs)
        errors = list(rendered.get("errors", [])) if isinstance(rendered.get("errors"), list) else []
        if errors:
            raise ValueError("; ".join(str(item) for item in errors))

        run_id = uuid.uuid4().hex
        created_at = self._utc_now_iso()
        snapshot = {
            "run_id": run_id,
            "plan_run_id": run_id,
            "plan_name": rendered["plan_name"],
            "plan_path": rendered["plan_path"],
            "project_dir": Path(str(project_dir)).expanduser().resolve().as_posix(),
            "status": "submitted",
            "message": "plan submitted",
            "created_at": created_at,
            "updated_at": created_at,
            "started_at": None,
            "finished_at": None,
            "execution": copy.deepcopy(rendered.get("execution", {})),
            "inputs": copy.deepcopy(rendered.get("inputs", {})),
            "warnings": copy.deepcopy(rendered.get("warnings", [])),
            "outputs": {},
            "steps": [
                {
                    "id": step["id"],
                    "name": step["name"],
                    "status": "pending",
                    "message": "waiting for dependencies",
                    "depends_on": copy.deepcopy(step.get("depends_on", [])),
                    "bindings": copy.deepcopy(step.get("bindings", {})),
                    "outputs_spec": copy.deepcopy(step.get("outputs", {})),
                    "outputs": {},
                    "job_id": None,
                    "submitted_at": None,
                    "started_at": None,
                    "finished_at": None,
                    "result": None,
                }
                for step in rendered.get("steps", [])
                if isinstance(step, dict)
            ],
            "summary": {
                "total_steps": len(rendered.get("steps", [])),
                "pending_steps": len(rendered.get("steps", [])),
                "running_steps": 0,
                "succeeded_steps": 0,
                "failed_steps": 0,
                "skipped_steps": 0,
            },
        }
        request = {
            "project_dir": snapshot["project_dir"],
            "plan_run_id": run_id,
            "rendered_plan": copy.deepcopy(rendered),
        }
        store = self._store(project_dir)
        store.create_run(snapshot, request=request)
        store.append_log(
            run_id,
            {
                "time": created_at,
                "level": "info",
                "message": f"submitted plan '{rendered['plan_name']}'",
            },
        )
        self._spawn_runner(project_dir, run_id)
        result = copy.deepcopy(snapshot)
        result["next"] = {
            "status": f"rayexp plan status {run_id}",
            "logs": f"rayexp plan logs {run_id}",
            "result": f"rayexp plan result {run_id}",
        }
        return result

    def list_plan_runs(self, project_dir: Any, *, status: Any = None, limit: int = 100, offset: int = 0) -> Dict[str, Any]:
        return self._store(project_dir).list_runs(status=status, limit=limit, offset=offset)

    def query_plan(self, project_dir: Any, plan_run_id: str) -> Dict[str, Any]:
        return self._store(project_dir).load_snapshot(plan_run_id)

    def get_plan_result(self, project_dir: Any, plan_run_id: str) -> Dict[str, Any]:
        snapshot = self._store(project_dir).load_snapshot(plan_run_id)
        return {
            "run_id": snapshot.get("run_id"),
            "plan_run_id": snapshot.get("plan_run_id"),
            "plan_name": snapshot.get("plan_name"),
            "status": snapshot.get("status"),
            "message": snapshot.get("message"),
            "inputs": copy.deepcopy(snapshot.get("inputs", {})),
            "outputs": copy.deepcopy(snapshot.get("outputs", {})),
            "steps": copy.deepcopy(snapshot.get("steps", [])),
            "summary": copy.deepcopy(snapshot.get("summary", {})),
            "warnings": copy.deepcopy(snapshot.get("warnings", [])),
            "created_at": snapshot.get("created_at"),
            "updated_at": snapshot.get("updated_at"),
            "started_at": snapshot.get("started_at"),
            "finished_at": snapshot.get("finished_at"),
        }

    def get_plan_logs(self, project_dir: Any, plan_run_id: str, *, tail: int = 200) -> Dict[str, Any]:
        return self._store(project_dir).get_logs(plan_run_id, tail=tail)

    def run_submitted_plan(self, project_dir: Any, plan_run_id: str) -> Dict[str, Any]:
        store = self._store(project_dir)
        snapshot = store.load_snapshot(plan_run_id)
        request = store.load_request(plan_run_id)
        rendered = copy.deepcopy(request.get("rendered_plan", {}))
        if not isinstance(rendered, dict):
            raise ValueError(f"persisted rendered plan is invalid for {plan_run_id}")

        steps_spec = [copy.deepcopy(step) for step in rendered.get("steps", []) if isinstance(step, dict)]
        execution = copy.deepcopy(rendered.get("execution", {}))
        fail_fast = bool(execution.get("fail_fast", True))
        max_parallel = max(1, int(execution.get("max_parallel", 1) or 1))
        poll_interval_s = max(0.2, float(execution.get("poll_interval_s", 5.0) or 5.0))
        mode = str(execution.get("mode", "sequential")).strip().lower() or "sequential"

        context: Dict[str, Any] = {
            "inputs": copy.deepcopy(rendered.get("inputs", {})),
            "steps": {},
            "plan": {
                "run_id": plan_run_id,
                "plan_run_id": plan_run_id,
                "name": rendered.get("plan_name"),
                "path": rendered.get("plan_path"),
            },
        }
        active: Dict[str, str] = {}
        step_state_by_id = {step["id"]: self._step_snapshot(snapshot, step["id"]) for step in steps_spec}

        snapshot["status"] = "running"
        snapshot["message"] = "plan is running"
        snapshot["started_at"] = snapshot.get("started_at") or self._utc_now_iso()
        self._persist_snapshot(store, snapshot)
        self._log(store, plan_run_id, "info", "plan runner started")

        while True:
            if fail_fast and any(self._step_snapshot(snapshot, step["id"]).get("status") == "failed" for step in steps_spec):
                for step in steps_spec:
                    state = self._step_snapshot(snapshot, step["id"])
                    if state.get("status") == "pending":
                        state["status"] = "skipped"
                        state["message"] = "skipped because an upstream step failed and fail_fast=true"
                        state["finished_at"] = self._utc_now_iso()
                        self._log(store, plan_run_id, "warning", state["message"], step_id=step["id"])
                break

            ready = self._ready_steps(snapshot, steps_spec, active=active, mode=mode)
            available_slots = max(0, max_parallel - len(active))
            for step in ready[:available_slots]:
                step_id = step["id"]
                state = self._step_snapshot(snapshot, step_id)
                state["status"] = "running"
                state["message"] = "rendering and submitting job"
                state["started_at"] = state.get("started_at") or self._utc_now_iso()
                self._persist_snapshot(store, snapshot)
                try:
                    rendered_experiment = self.execution_service.render_experiment(project_dir, step["experiment_path"])
                    bound_submitted = self._apply_bindings(
                        rendered_experiment.get("submitted_config", {}),
                        step.get("bindings", {}),
                        context=context,
                    )
                    bound_effective = self._apply_bindings(
                        rendered_experiment.get("effective_config", {}),
                        step.get("bindings", {}),
                        context=context,
                    )
                    submission = self.execution_service.submit_config(
                        project_dir,
                        submitted_config=bound_submitted,
                        effective_config=bound_effective,
                        resolved_runtime=rendered_experiment.get("resolved_runtime"),
                    )
                    state["job_id"] = submission.get("job_id")
                    state["message"] = "job submitted"
                    state["submitted_at"] = self._utc_now_iso()
                    active[step_id] = str(submission.get("job_id"))
                    self._log(
                        store,
                        plan_run_id,
                        "info",
                        f"submitted step '{step_id}' as job {state['job_id']}",
                        step_id=step_id,
                        data={"job_id": state["job_id"]},
                    )
                except Exception as exc:
                    state["status"] = "failed"
                    state["message"] = str(exc)
                    state["finished_at"] = self._utc_now_iso()
                    state["result"] = {
                        "error": {
                            "type": type(exc).__name__,
                            "message": str(exc),
                            "traceback": traceback.format_exc(),
                        }
                    }
                    self._log(
                        store,
                        plan_run_id,
                        "error",
                        f"step '{step_id}' failed before submit: {exc}",
                        step_id=step_id,
                    )
                self._persist_snapshot(store, snapshot)

            finished_steps: List[str] = []
            for step_id, job_id in list(active.items()):
                state = self._step_snapshot(snapshot, step_id)
                try:
                    status_payload = self.execution_service.query_job(job_id, project_dir=project_dir)
                except Exception as exc:
                    state["status"] = "failed"
                    state["message"] = f"failed to query job {job_id}: {exc}"
                    state["finished_at"] = self._utc_now_iso()
                    self._log(store, plan_run_id, "error", state["message"], step_id=step_id)
                    finished_steps.append(step_id)
                    continue

                status = str(status_payload.get("status") or "").strip().lower()
                state["job_status"] = status
                state["message"] = str(status_payload.get("message") or state.get("message") or "")
                if status in {"succeeded", "failed", "stopped", "canceled"}:
                    result_payload = self.execution_service.get_job_result(
                        job_id,
                        project_dir=project_dir,
                        view="full",
                        include_config=True,
                    )
                    state["result"] = copy.deepcopy(result_payload)
                    state["finished_at"] = self._utc_now_iso()
                    if status == "succeeded":
                        state["status"] = "succeeded"
                        state["outputs"] = self._extract_step_outputs(
                            result_payload=result_payload,
                            outputs_spec=step_state_by_id[step_id].get("outputs_spec", {}),
                            step_id=step_id,
                        )
                        context["steps"][step_id] = {
                            "job_id": job_id,
                            "status": state["status"],
                            "outputs": copy.deepcopy(state.get("outputs", {})),
                            "result": copy.deepcopy(result_payload),
                        }
                        self._log(
                            store,
                            plan_run_id,
                            "info",
                            f"step '{step_id}' succeeded",
                            step_id=step_id,
                            data={"outputs": state.get("outputs", {})},
                        )
                    else:
                        state["status"] = "failed"
                        self._log(
                            store,
                            plan_run_id,
                            "error",
                            f"step '{step_id}' finished with status {status}",
                            step_id=step_id,
                        )
                    finished_steps.append(step_id)

            for step_id in finished_steps:
                active.pop(step_id, None)

            self._persist_snapshot(store, snapshot)

            if self._all_steps_final(snapshot):
                break
            if not active and not self._ready_steps(snapshot, steps_spec, active=active, mode=mode):
                pending_ids = [
                    step["id"]
                    for step in steps_spec
                    if self._step_snapshot(snapshot, step["id"]).get("status") == "pending"
                ]
                if pending_ids:
                    for step_id in pending_ids:
                        state = self._step_snapshot(snapshot, step_id)
                        state["status"] = "skipped"
                        state["message"] = "skipped because dependencies did not succeed"
                        state["finished_at"] = self._utc_now_iso()
                    self._persist_snapshot(store, snapshot)
                break
            time.sleep(poll_interval_s)

        failed = any(step.get("status") == "failed" for step in snapshot.get("steps", []))
        output_resolution = self._resolve_plan_outputs(copy.deepcopy(rendered.get("outputs", {})), context=context)
        snapshot["outputs"] = output_resolution["outputs"]
        if output_resolution["warnings"]:
            warnings = snapshot.setdefault("warnings", [])
            warnings.extend(output_resolution["warnings"])
            for warning in output_resolution["warnings"]:
                self._log(store, plan_run_id, "warning", str(warning.get("message") or "failed to resolve plan output"))

        output_resolution_failed = bool(output_resolution["warnings"]) and not failed
        snapshot["status"] = "failed" if failed or output_resolution_failed else "succeeded"
        if failed:
            snapshot["message"] = "plan failed"
        elif output_resolution_failed:
            snapshot["message"] = "plan outputs could not be fully resolved"
        else:
            snapshot["message"] = "plan succeeded"
        snapshot["finished_at"] = self._utc_now_iso()
        self._persist_snapshot(store, snapshot)
        self._log(store, plan_run_id, "info", snapshot["message"])
        return snapshot

    def _spawn_runner(self, project_dir: Any, plan_run_id: str) -> None:
        project_root = Path(str(project_dir)).expanduser().resolve()
        store = self._store(project_dir)
        log_path = store.run_dir(plan_run_id) / "runner.stdout.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = log_path.open("a", encoding="utf-8")
        repo_root = Path(__file__).resolve().parents[3]
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{repo_root.as_posix()}:{env.get('PYTHONPATH', '')}".rstrip(":")
        command = [
            sys.executable,
            "-m",
            "src.service.plan_runner_entrypoint",
            "--project-dir",
            project_root.as_posix(),
            "--plan-run-id",
            plan_run_id,
        ]
        try:
            subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
                cwd=repo_root.as_posix(),
                env=env,
            )
        finally:
            log_file.close()

    def _store(self, project_dir: Any) -> FilesystemPlanStateStore:
        return FilesystemPlanStateStore(project_dir)

    def _utc_now_iso(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _step_snapshot(self, snapshot: Dict[str, Any], step_id: str) -> Dict[str, Any]:
        for step in snapshot.get("steps", []):
            if isinstance(step, dict) and step.get("id") == step_id:
                return step
        raise KeyError(f"plan step not found in snapshot: {step_id}")

    def _persist_snapshot(self, store: FilesystemPlanStateStore, snapshot: Dict[str, Any]) -> None:
        snapshot["updated_at"] = self._utc_now_iso()
        snapshot["summary"] = self._build_summary(snapshot)
        store.persist_snapshot(snapshot)

    def _build_summary(self, snapshot: Dict[str, Any]) -> Dict[str, Any]:
        steps = [step for step in snapshot.get("steps", []) if isinstance(step, dict)]
        counts = {
            "total_steps": len(steps),
            "pending_steps": 0,
            "running_steps": 0,
            "succeeded_steps": 0,
            "failed_steps": 0,
            "skipped_steps": 0,
        }
        for step in steps:
            status = str(step.get("status") or "").strip().lower()
            if status == "pending":
                counts["pending_steps"] += 1
            elif status == "running":
                counts["running_steps"] += 1
            elif status == "succeeded":
                counts["succeeded_steps"] += 1
            elif status == "failed":
                counts["failed_steps"] += 1
            elif status == "skipped":
                counts["skipped_steps"] += 1
        return counts

    def _log(
        self,
        store: FilesystemPlanStateStore,
        plan_run_id: str,
        level: str,
        message: str,
        *,
        step_id: Optional[str] = None,
        data: Optional[Dict[str, Any]] = None,
    ) -> None:
        payload = {
            "time": self._utc_now_iso(),
            "level": str(level or "info"),
            "message": str(message or ""),
        }
        if step_id:
            payload["step_id"] = str(step_id)
        if isinstance(data, dict) and data:
            payload["data"] = copy.deepcopy(data)
        store.append_log(plan_run_id, payload)

    def _all_steps_final(self, snapshot: Dict[str, Any]) -> bool:
        steps = [step for step in snapshot.get("steps", []) if isinstance(step, dict)]
        return bool(steps) and all(str(step.get("status") or "") in self._FINAL_STEP_STATUSES for step in steps)

    def _ready_steps(
        self,
        snapshot: Dict[str, Any],
        steps_spec: List[Dict[str, Any]],
        *,
        active: Dict[str, str],
        mode: str,
    ) -> List[Dict[str, Any]]:
        ready: List[Dict[str, Any]] = []
        for index, step in enumerate(steps_spec):
            step_id = step["id"]
            if step_id in active:
                continue
            state = self._step_snapshot(snapshot, step_id)
            if state.get("status") != "pending":
                continue
            dependencies = [self._step_snapshot(snapshot, dep) for dep in step.get("depends_on", [])]
            if dependencies and not all(dep.get("status") == "succeeded" for dep in dependencies):
                continue
            if mode == "sequential":
                earlier = steps_spec[:index]
                blocked = False
                for candidate in earlier:
                    candidate_state = self._step_snapshot(snapshot, candidate["id"])
                    if candidate_state.get("status") not in self._FINAL_STEP_STATUSES:
                        blocked = True
                        break
                if blocked:
                    continue
            ready.append(step)
        return ready

    def _apply_bindings(self, config: Dict[str, Any], bindings: Dict[str, Any], *, context: Dict[str, Any]) -> Dict[str, Any]:
        result = copy.deepcopy(config)
        for path, raw_value in bindings.items():
            path_text = str(path or "").strip()
            if not path_text:
                continue
            value = self._resolve_value(copy.deepcopy(raw_value), context=context)
            self._set_dotted_path(result, path_text, value)
        return result

    def _extract_step_outputs(self, *, result_payload: Dict[str, Any], outputs_spec: Dict[str, Any], step_id: str) -> Dict[str, Any]:
        if not outputs_spec:
            result = result_payload.get("result") if isinstance(result_payload.get("result"), dict) else {}
            return {
                "job_id": result_payload.get("job_id"),
                "status": result_payload.get("status"),
                "result": copy.deepcopy(result),
            }
        context = {
            "job_id": result_payload.get("job_id"),
            "status": result_payload.get("status"),
            "message": result_payload.get("message"),
            "result": copy.deepcopy(result_payload.get("result")),
            "submitted_config": copy.deepcopy(result_payload.get("submitted_config")),
            "effective_config": copy.deepcopy(result_payload.get("effective_config")),
            "resolved_runtime": copy.deepcopy(result_payload.get("resolved_runtime")),
            "artifacts": copy.deepcopy(result_payload.get("artifacts")),
        }
        try:
            return self._resolve_value(copy.deepcopy(outputs_spec), context=context)
        except Exception as exc:
            raise ValueError(f"failed to extract outputs for step '{step_id}': {exc}") from exc

    def _resolve_plan_outputs(self, outputs_spec: Any, *, context: Dict[str, Any]) -> Dict[str, Any]:
        warnings: List[Dict[str, Any]] = []
        if isinstance(outputs_spec, dict):
            resolved: Dict[str, Any] = {}
            for key, raw_value in outputs_spec.items():
                try:
                    resolved[key] = self._resolve_value(copy.deepcopy(raw_value), context=context)
                except Exception as exc:
                    warnings.append(
                        {
                            "type": type(exc).__name__,
                            "message": f"failed to resolve plan output '{key}': {exc}",
                            "output": key,
                        }
                    )
            return {"outputs": resolved, "warnings": warnings}
        try:
            return {"outputs": self._resolve_value(outputs_spec, context=context), "warnings": warnings}
        except Exception as exc:
            warnings.append(
                {
                    "type": type(exc).__name__,
                    "message": f"failed to resolve plan outputs: {exc}",
                }
            )
            return {"outputs": {}, "warnings": warnings}

    def _resolve_value(self, value: Any, *, context: Dict[str, Any]) -> Any:
        if isinstance(value, str):
            text = value.strip()
            if text.startswith("${") and text.endswith("}"):
                return copy.deepcopy(self._resolve_reference(text[2:-1].strip(), context))
            return value
        if isinstance(value, list):
            return [self._resolve_value(item, context=context) for item in value]
        if isinstance(value, dict):
            return {key: self._resolve_value(item, context=context) for key, item in value.items()}
        return copy.deepcopy(value)

    def _resolve_reference(self, path: str, context: Dict[str, Any]) -> Any:
        current: Any = context
        for segment in [item for item in str(path or "").split(".") if item]:
            if isinstance(current, dict):
                if segment not in current:
                    raise KeyError(f"missing binding reference segment '{segment}' in '{path}'")
                current = current[segment]
                continue
            if isinstance(current, list):
                try:
                    index = int(segment)
                except ValueError as exc:
                    raise KeyError(f"list segment '{segment}' in '{path}' is not an integer index") from exc
                try:
                    current = current[index]
                except IndexError as exc:
                    raise KeyError(f"list index '{segment}' out of range in '{path}'") from exc
                continue
            raise KeyError(f"cannot descend into non-container while resolving '{path}'")
        return current

    def _set_dotted_path(self, root: Dict[str, Any], path: str, value: Any) -> None:
        segments = [item for item in str(path or "").split(".") if item]
        if not segments:
            raise ValueError("binding target path is empty")
        current: Dict[str, Any] = root
        for segment in segments[:-1]:
            existing = current.get(segment)
            if existing is None:
                existing = {}
                current[segment] = existing
            if not isinstance(existing, dict):
                raise ValueError(f"binding target '{path}' cannot descend into non-mapping segment '{segment}'")
            current = existing
        current[segments[-1]] = copy.deepcopy(value)
