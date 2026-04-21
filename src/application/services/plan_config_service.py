from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml

from src.application.services.config_ref_service import ConfigRefService
from src.application.services.config_service import ConfigService
from src.application.services.project_service import ProjectService
from src.util.yaml_util import load_config_to_dict


class PlanConfigService:
    def __init__(
        self,
        *,
        config_service: Optional[ConfigService] = None,
        config_ref_service: Optional[ConfigRefService] = None,
    ) -> None:
        self.config_service = config_service or ConfigService()
        self.config_ref_service = config_ref_service or ConfigRefService()

    def validate_plan(
        self,
        project_dir: Any,
        plan_ref: Any = None,
        *,
        plan: Optional[Dict[str, Any]] = None,
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        rendered = self.render_plan(project_dir, plan_ref, plan=plan, inputs=inputs)
        return {
            "valid": not bool(rendered.get("errors")),
            "warnings": copy.deepcopy(rendered.get("warnings", [])),
            "errors": copy.deepcopy(rendered.get("errors", [])),
            "plan_name": rendered.get("plan_name"),
            "plan_path": rendered.get("plan_path"),
            "step_count": rendered.get("step_count", 0),
            "inputs": copy.deepcopy(rendered.get("inputs", {})),
        }

    def render_plan(
        self,
        project_dir: Any,
        plan_ref: Any = None,
        *,
        plan: Optional[Dict[str, Any]] = None,
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        project = ProjectService().open_project(project_dir)
        system_config = load_config_to_dict(project["system_config_path"]) or {}
        plan_path, plan_document = self._resolve_plan_document(project, system_config, plan_ref, plan=plan)
        core = self._extract_plan_core(plan_document)

        plan_name = str(core.get("name") or Path(plan_path).stem).strip() or "plan"
        execution = self._normalize_execution_config(core.get("execution"), step_count=len(core.get("steps", []) or []))

        warnings: List[str] = []
        errors: List[str] = []
        inputs_spec, resolved_inputs, input_errors = self._normalize_plan_inputs(core.get("inputs"), inputs=inputs)
        errors.extend(input_errors)
        steps_value = core.get("steps")
        if not isinstance(steps_value, list) or not steps_value:
            errors.append("plan.steps must be a non-empty list")
            steps_value = []

        known_ids: Set[str] = set()
        normalized_steps: List[Dict[str, Any]] = []
        for index, raw_step in enumerate(steps_value):
            normalized_step, step_warnings, step_errors = self._normalize_step(
                project_dir,
                project,
                system_config,
                plan_path,
                raw_step,
                index=index,
                known_ids=known_ids,
            )
            warnings.extend(step_warnings)
            errors.extend(step_errors)
            if normalized_step is not None:
                known_ids.add(normalized_step["id"])
                normalized_steps.append(normalized_step)

        step_ids = {step["id"] for step in normalized_steps}
        for step in normalized_steps:
            missing = [dep for dep in step["depends_on"] if dep not in step_ids]
            if missing:
                errors.append(
                    f"plan step '{step['id']}' depends on missing step(s): {', '.join(missing)}"
                )

        cycle_error = self._detect_cycle(normalized_steps)
        if cycle_error:
            errors.append(cycle_error)

        outputs = copy.deepcopy(core.get("outputs", {})) if isinstance(core.get("outputs"), dict) else {}
        if core.get("outputs") is not None and not isinstance(core.get("outputs"), dict):
            errors.append("plan.outputs must be a mapping when provided")

        return {
            "valid": not errors,
            "plan_name": plan_name,
            "plan_path": Path(plan_path).resolve().as_posix(),
            "execution": execution,
            "step_count": len(normalized_steps),
            "inputs_spec": inputs_spec,
            "inputs": resolved_inputs,
            "steps": normalized_steps,
            "outputs": outputs,
            "warnings": warnings,
            "errors": errors,
        }

    def _resolve_plan_document(
        self,
        project: Dict[str, Any],
        system_config: Dict[str, Any],
        plan_ref: Any,
        *,
        plan: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Path, Dict[str, Any]]:
        if plan is not None:
            payload = copy.deepcopy(plan)
            if not isinstance(payload, dict):
                raise TypeError("inline plan must be a mapping")
            plan_path = self._materialize_inline_plan(project, payload)
            return plan_path, payload

        text = str(plan_ref or "").strip()
        if not text:
            raise ValueError("plan_ref is required")
        default_dir = Path(project["root_dir"])
        resolved = self.config_ref_service.resolve_config_source(
            project,
            system_config,
            text,
            default_dir=default_dir,
        )
        document = load_config_to_dict(resolved.as_posix(), resolve=False) or {}
        if not isinstance(document, dict):
            raise TypeError(f"expected mapping plan at {resolved}, got {type(document)!r}")
        return resolved, document

    def _materialize_inline_plan(self, project: Dict[str, Any], payload: Dict[str, Any]) -> Path:
        cache_root = (Path(project["root_dir"]) / ".rayexp" / "cache" / "inline_plans").resolve()
        cache_root.mkdir(parents=True, exist_ok=True)
        fingerprint = hashlib.sha1(repr(payload).encode("utf-8")).hexdigest()[:16]
        target = (cache_root / f"{fingerprint}.yaml").resolve()
        target.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=False), encoding="utf-8")
        return target

    def _extract_plan_core(self, document: Dict[str, Any]) -> Dict[str, Any]:
        if isinstance(document.get("plan"), dict):
            core = copy.deepcopy(document.get("plan"))
            if "name" not in core and document.get("name") is not None:
                core["name"] = copy.deepcopy(document.get("name"))
            return core
        return copy.deepcopy(document)

    def _normalize_plan_inputs(
        self,
        raw_inputs: Any,
        *,
        inputs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any], List[str]]:
        errors: List[str] = []
        provided_inputs = copy.deepcopy(inputs) if isinstance(inputs, dict) else {}
        if inputs is not None and not isinstance(inputs, dict):
            errors.append("plan.inputs override payload must be a mapping")
        if raw_inputs is None:
            return {}, provided_inputs, errors
        if not isinstance(raw_inputs, dict):
            errors.append("plan.inputs must be a mapping when provided")
            return {}, provided_inputs, errors

        normalized: Dict[str, Dict[str, Any]] = {}
        resolved: Dict[str, Any] = {}
        for raw_name, raw_spec in raw_inputs.items():
            name = str(raw_name or "").strip()
            if not name:
                errors.append("plan.inputs contains an empty input name")
                continue
            if isinstance(raw_spec, dict):
                spec = {
                    "required": bool(raw_spec.get("required", False)),
                    "description": copy.deepcopy(raw_spec.get("description")),
                }
                if "default" in raw_spec:
                    spec["default"] = copy.deepcopy(raw_spec.get("default"))
            else:
                spec = {
                    "default": copy.deepcopy(raw_spec),
                    "required": False,
                    "description": None,
                }
            normalized[name] = spec
            if name in provided_inputs:
                resolved[name] = copy.deepcopy(provided_inputs[name])
            elif "default" in spec:
                resolved[name] = copy.deepcopy(spec["default"])
            if spec.get("required") and name not in resolved:
                errors.append(f"plan input '{name}' is required")

        for extra_name, extra_value in provided_inputs.items():
            name = str(extra_name or "").strip()
            if not name:
                continue
            if name not in resolved:
                resolved[name] = copy.deepcopy(extra_value)
                normalized.setdefault(
                    name,
                    {
                        "default": None,
                        "required": False,
                        "description": None,
                    },
                )
        return normalized, resolved, errors

    def _normalize_execution_config(self, raw: Any, *, step_count: int) -> Dict[str, Any]:
        execution = copy.deepcopy(raw) if isinstance(raw, dict) else {}
        mode = str(execution.get("mode") or "sequential").strip().lower()
        if mode not in {"sequential", "dag"}:
            raise ValueError("plan.execution.mode must be one of: sequential, dag")
        if mode == "sequential":
            max_parallel = 1
        else:
            try:
                parsed_max_parallel = int(execution.get("max_parallel", 1) or 1)
            except (TypeError, ValueError):
                parsed_max_parallel = 1
            max_parallel = max(1, min(parsed_max_parallel, max(1, step_count or 1)))
        try:
            poll_interval_s = float(execution.get("poll_interval_s", 5.0) or 5.0)
        except (TypeError, ValueError):
            poll_interval_s = 5.0
        return {
            "mode": mode,
            "max_parallel": max_parallel,
            "fail_fast": bool(execution.get("fail_fast", True)),
            "poll_interval_s": max(0.2, poll_interval_s),
        }

    def _normalize_step(
        self,
        project_dir: Any,
        project: Dict[str, Any],
        system_config: Dict[str, Any],
        plan_path: Path,
        raw_step: Any,
        *,
        index: int,
        known_ids: Set[str],
    ) -> Tuple[Optional[Dict[str, Any]], List[str], List[str]]:
        warnings: List[str] = []
        errors: List[str] = []
        if not isinstance(raw_step, dict):
            return None, warnings, [f"plan.steps[{index}] must be a mapping"]

        step_id = str(raw_step.get("id") or "").strip()
        if not step_id:
            step_id = f"step_{index + 1}"
        if step_id in known_ids:
            errors.append(f"duplicate plan step id: {step_id}")

        name = str(raw_step.get("name") or step_id).strip() or step_id
        depends_on_raw = raw_step.get("depends_on", raw_step.get("dependsOn", []))
        if depends_on_raw is None:
            depends_on: List[str] = []
        elif isinstance(depends_on_raw, list):
            depends_on = [str(item).strip() for item in depends_on_raw if str(item).strip()]
        else:
            errors.append(f"plan step '{step_id}' depends_on must be a list")
            depends_on = []

        bindings = copy.deepcopy(raw_step.get("bindings", {})) if isinstance(raw_step.get("bindings"), dict) else {}
        if raw_step.get("bindings") is not None and not isinstance(raw_step.get("bindings"), dict):
            errors.append(f"plan step '{step_id}' bindings must be a mapping")

        outputs = copy.deepcopy(raw_step.get("outputs", {})) if isinstance(raw_step.get("outputs"), dict) else {}
        if raw_step.get("outputs") is not None and not isinstance(raw_step.get("outputs"), dict):
            errors.append(f"plan step '{step_id}' outputs must be a mapping")

        experiment_ref = raw_step.get("experiment_ref", raw_step.get("experimentRef"))
        experiment_inline = raw_step.get("experiment")
        if experiment_ref and experiment_inline is not None:
            errors.append(f"plan step '{step_id}' cannot define both experiment_ref and experiment")

        experiment_path: Optional[Path] = None
        experiment_source: Optional[str] = None
        if experiment_ref:
            experiment_source = str(experiment_ref).strip()
            try:
                experiment_path = self.config_service._resolve_experiment_path(project, experiment_source)
            except Exception as exc:
                errors.append(f"plan step '{step_id}' failed to resolve experiment_ref '{experiment_source}': {exc}")
        elif isinstance(experiment_inline, dict):
            experiment_source = "inline"
            wrapped = copy.deepcopy(experiment_inline)
            if "experiment" not in wrapped:
                wrapped = {"experiment": wrapped}
            try:
                experiment_path = self.config_ref_service.materialize_inline_document(
                    project,
                    plan_path=plan_path,
                    step_id=step_id,
                    payload=wrapped,
                )
            except Exception as exc:
                errors.append(f"plan step '{step_id}' failed to materialize inline experiment: {exc}")
        else:
            errors.append(f"plan step '{step_id}' must define either experiment_ref or experiment")

        rendered_preview: Optional[Dict[str, Any]] = None
        if experiment_path is not None:
            try:
                validation = self.config_service.validate_experiment(project_dir, experiment_path.as_posix())
                warnings.extend(
                    f"plan step '{step_id}': {item}"
                    for item in validation.get("warnings", [])
                )
                if not validation.get("valid", False):
                    errors.extend(
                        f"plan step '{step_id}': {item}"
                        for item in validation.get("errors", [])
                    )
                else:
                    rendered = self.config_service.render_experiment(project_dir, experiment_path.as_posix())
                    rendered_preview = {
                        "task": (rendered.get("submitted_config") or {}).get("task"),
                        "warnings": copy.deepcopy(rendered.get("warnings", [])),
                        "errors": copy.deepcopy(rendered.get("errors", [])),
                    }
                    if rendered.get("errors"):
                        errors.extend(
                            f"plan step '{step_id}': {item}"
                            for item in rendered.get("errors", [])
                        )
            except Exception as exc:
                errors.append(f"plan step '{step_id}' failed to validate/render experiment: {exc}")

        return (
            {
                "id": step_id,
                "name": name,
                "depends_on": depends_on,
                "bindings": bindings,
                "outputs": outputs,
                "experiment_source": experiment_source,
                "experiment_path": None if experiment_path is None else experiment_path.resolve().as_posix(),
                "render_preview": rendered_preview,
            },
            warnings,
            errors,
        )

    def _detect_cycle(self, steps: List[Dict[str, Any]]) -> Optional[str]:
        graph = {step["id"]: list(step.get("depends_on", [])) for step in steps}
        visiting: Set[str] = set()
        visited: Set[str] = set()

        def _visit(node: str, trail: List[str]) -> Optional[str]:
            if node in visited:
                return None
            if node in visiting:
                cycle = trail[trail.index(node) :] + [node]
                return "plan dependency cycle detected: " + " -> ".join(cycle)
            visiting.add(node)
            next_trail = trail + [node]
            for dep in graph.get(node, []):
                if dep not in graph:
                    continue
                cycle_error = _visit(dep, next_trail)
                if cycle_error:
                    return cycle_error
            visiting.remove(node)
            visited.add(node)
            return None

        for node in graph:
            cycle_error = _visit(node, [])
            if cycle_error:
                return cycle_error
        return None
