from __future__ import annotations

import copy
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.config_runtime import deep_merge_dicts
from src.application.environment_bridge import build_legacy_environment_config
from src.application.services.blue_policy_service import materialize_blue_policy_config, validate_blue_policy_spec
from src.application.services.config_ref_service import ConfigRefService
from src.application.services.project_service import ProjectService
from src.application.services.runtime_service import RuntimeService
from src.application.services.sweep_service import SweepSpecError, expand_configs, normalize_sweep_spec
from src.util.yaml_util import load_config_to_dict


class ConfigService:
    _LOCAL_PARALLEL_BACKENDS = {"", "local", "locals", "thread", "threads", "sequential", "sync"}

    def __init__(self, *, config_ref_service: Optional[ConfigRefService] = None):
        self.config_ref_service = config_ref_service or ConfigRefService()

    def _normalize_named_module_ref(self, value: Any) -> str | None:
        text = str(value or "").strip()
        return text or None

    def _coerce_positive_int(self, value: Any) -> Optional[int]:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return None
        return parsed if parsed > 0 else None

    def _parallelism_guard_mode(self, runtime_guards: Dict[str, Any]) -> str:
        parallelism_cfg = runtime_guards.get("parallelism", {}) if isinstance(runtime_guards, dict) else {}
        mode = str(parallelism_cfg.get("mode") or "off").strip().lower()
        if mode not in {"off", "warn", "strict"}:
            return "off"
        return mode

    def _estimate_environment_agent_count(self, environment_cfg: Dict[str, Any]) -> Optional[int]:
        if not isinstance(environment_cfg, dict):
            return None
        counts: List[int] = []
        red_names = environment_cfg.get("red_names")
        blue_names = environment_cfg.get("blue_names")
        if isinstance(red_names, list):
            counts.append(len(red_names))
        if isinstance(blue_names, list):
            counts.append(len(blue_names))
        num_red = self._coerce_positive_int(environment_cfg.get("num_red"))
        num_blue = self._coerce_positive_int(environment_cfg.get("num_blue"))
        if num_red is not None:
            counts.append(num_red)
        if num_blue is not None:
            counts.append(num_blue)
        if not counts:
            simulation_cfg = environment_cfg.get("simulation")
            if isinstance(simulation_cfg, dict):
                return self._estimate_environment_agent_count(simulation_cfg)
            return None
        return sum(counts)

    def _analyze_parallelism_guard(
        self,
        runtime_guards: Dict[str, Any],
        effective_config: Dict[str, Any],
    ) -> Dict[str, Any]:
        parallelism_cfg = runtime_guards.get("parallelism", {}) if isinstance(runtime_guards, dict) else {}
        mode = self._parallelism_guard_mode(runtime_guards)
        enabled = bool(parallelism_cfg.get("enabled", False)) and mode != "off"
        if not enabled:
            return {"mode": mode, "enabled": False, "warnings": [], "errors": [], "summary": {}}

        training_cfg = effective_config.get("training", {}) if isinstance(effective_config.get("training"), dict) else {}
        rllib_cfg = training_cfg.get("rllib", {}) if isinstance(training_cfg.get("rllib"), dict) else {}
        environment_cfg = effective_config.get("environment", {}) if isinstance(effective_config.get("environment"), dict) else {}

        num_env_runners = self._coerce_positive_int(
            rllib_cfg.get("num_env_runners", training_cfg.get("n_envs", training_cfg.get("num_envs", 1)))
        ) or 1
        num_envs_per_env_runner = self._coerce_positive_int(rllib_cfg.get("num_envs_per_env_runner")) or 1
        env_instances = max(1, num_env_runners * num_envs_per_env_runner)

        propagation_backend = str(environment_cfg.get("propagation_backend") or "").strip().lower()
        propagation_workers = self._coerce_positive_int(environment_cfg.get("propagation_workers")) or 1
        use_compute_graph_proxy = bool(environment_cfg.get("use_compute_graph_proxy"))
        remote_inner_parallelism = use_compute_graph_proxy and propagation_backend not in self._LOCAL_PARALLEL_BACKENDS

        agent_count = self._estimate_environment_agent_count(environment_cfg)
        estimated_inner_workers_per_env = 0
        if remote_inner_parallelism:
            estimated_inner_workers_per_env = propagation_workers
            if agent_count is not None:
                estimated_inner_workers_per_env = min(estimated_inner_workers_per_env, max(1, agent_count))

        estimated_inner_workers = env_instances * estimated_inner_workers_per_env
        estimated_total_workers = 1 + num_env_runners + estimated_inner_workers

        max_estimated_inner_workers = self._coerce_positive_int(parallelism_cfg.get("max_estimated_inner_workers"))
        max_estimated_total_workers = self._coerce_positive_int(parallelism_cfg.get("max_estimated_total_workers"))

        summary = {
            "num_env_runners": num_env_runners,
            "num_envs_per_env_runner": num_envs_per_env_runner,
            "estimated_env_instances": env_instances,
            "propagation_backend": propagation_backend or "sequential",
            "propagation_workers": propagation_workers,
            "use_compute_graph_proxy": use_compute_graph_proxy,
            "estimated_inner_workers_per_env": estimated_inner_workers_per_env,
            "estimated_inner_workers": estimated_inner_workers,
            "estimated_total_workers": estimated_total_workers,
            "agent_count": agent_count,
        }

        messages: List[str] = []
        if max_estimated_inner_workers is not None and estimated_inner_workers > max_estimated_inner_workers:
            messages.append(
                "project runtime guard: estimated inner Ray workers "
                f"{estimated_inner_workers} exceeds limit {max_estimated_inner_workers} "
                f"(num_env_runners={num_env_runners}, num_envs_per_env_runner={num_envs_per_env_runner}, "
                f"propagation_backend={propagation_backend or 'sequential'}, "
                f"estimated_inner_workers_per_env={estimated_inner_workers_per_env})."
            )
        if max_estimated_total_workers is not None and estimated_total_workers > max_estimated_total_workers:
            messages.append(
                "project runtime guard: estimated total Ray worker pressure "
                f"{estimated_total_workers} exceeds limit {max_estimated_total_workers} "
                f"(managed_actor=1 + env_runners={num_env_runners} + estimated_inner_workers={estimated_inner_workers})."
            )

        warnings: List[str] = []
        errors: List[str] = []
        if messages:
            if mode == "strict":
                errors.extend(messages)
            else:
                warnings.extend(messages)
        return {
            "mode": mode,
            "enabled": enabled,
            "warnings": warnings,
            "errors": errors,
            "summary": summary,
        }

    def _normalize_blue_policy_ref(self, value: Any) -> str | None:
        return self._normalize_named_module_ref(value)

    def _load_blue_policy_spec_by_ref(self, project: Dict[str, Any], blue_policy_ref: Any) -> Dict[str, Any]:
        ref_name = self._normalize_blue_policy_ref(blue_policy_ref)
        if ref_name is None:
            raise ValueError("blue_policy_ref is empty")
        blue_policy_spec = self._load_named_module(project, "blue_policies", ref_name)
        validate_blue_policy_spec(blue_policy_spec)
        return blue_policy_spec

    def _apply_blue_policy_reference(
        self,
        project: Dict[str, Any],
        config: Dict[str, Any],
        *,
        keep_blue_policy: bool,
        keep_blue_policy_ref: bool,
        prefer_blue_policy_ref: bool,
    ) -> Dict[str, Any]:
        resolved = copy.deepcopy(config)
        blue_policy_ref = self._normalize_blue_policy_ref(resolved.get("blue_policy_ref"))
        has_inline_blue_policy = isinstance(resolved.get("blue_policy"), dict)
        if blue_policy_ref is not None and (prefer_blue_policy_ref or not has_inline_blue_policy):
            blue_policy_spec = self._load_blue_policy_spec_by_ref(project, blue_policy_ref)
            resolved["blue_policy"] = copy.deepcopy(blue_policy_spec.get("blue_policy", {}))
            if keep_blue_policy_ref:
                resolved["blue_policy_ref"] = blue_policy_ref
            else:
                resolved.pop("blue_policy_ref", None)
        elif not keep_blue_policy_ref:
            resolved.pop("blue_policy_ref", None)
        if not keep_blue_policy:
            resolved.pop("blue_policy", None)
        return resolved

    def _require_environment_mapping(self, environment_spec: Dict[str, Any]) -> Dict[str, Any]:
        environment_value = environment_spec.get("environment")
        if environment_value is None:
            raise ValueError("environment config must define an 'environment' mapping")
        if not isinstance(environment_value, dict):
            raise TypeError("environment.environment must be a mapping")
        module_name = str(environment_value.get("module") or "").strip()
        class_name = str(environment_value.get("class") or "").strip()
        if not module_name or not class_name:
            raise ValueError("environment.environment must define both 'module' and 'class'")
        return environment_value

    def _project_relative_path(self, project_root: Path, raw_value: Any) -> Any:
        if raw_value is None:
            return raw_value
        text = str(raw_value).strip()
        if not text:
            return raw_value
        path = Path(text)
        if path.is_absolute():
            return path.resolve().as_posix()
        return (project_root / path).resolve().as_posix()

    def _project_and_system(self, project_dir: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        project = ProjectService().open_project(project_dir)
        system_config = load_config_to_dict(project["system_config_path"]) or {}
        return project, system_config

    def _load_system_config(self, project: Dict[str, Any]) -> Dict[str, Any]:
        return load_config_to_dict(project["system_config_path"]) or {}

    def _load_yaml(self, path: Path) -> Dict[str, Any]:
        loaded = load_config_to_dict(path.as_posix()) or {}
        if not isinstance(loaded, dict):
            raise TypeError(f"expected mapping config at {path}, got {type(loaded)!r}")
        return loaded

    def _build_named_module_registry(self, project: Dict[str, Any], group: str) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
        group_dir = Path(project["config_dir"]) / group
        registry: Dict[str, Dict[str, Any]] = {}
        exported_names: List[str] = []

        for path in sorted(group_dir.glob("*.yaml")):
            document = self._load_yaml(path)
            export_name = self._normalize_named_module_ref(document.get("export_name"))
            aliases = [path.stem]
            if export_name and export_name not in aliases:
                aliases.append(export_name)
            for alias in aliases:
                existing = registry.get(alias)
                if existing is not None and existing["path"] != path:
                    raise ValueError(
                        f"duplicate ref '{alias}' in config group '{group}': "
                        f"{existing['path']} and {path}"
                    )
                registry[alias] = {
                    "path": path,
                    "document": document,
                    "export_name": export_name,
                }
            exported_names.append(export_name or path.stem)

        return registry, sorted(set(exported_names))

    def _load_named_module(self, project: Dict[str, Any], group: str, name: str) -> Dict[str, Any]:
        ref_name = self._normalize_named_module_ref(name)
        if ref_name is None:
            raise ValueError(f"{group} ref is empty")
        system_config = self._load_system_config(project)
        group_dir = Path(project["config_dir"]) / group
        is_remote_or_path_ref = (
            self.config_ref_service._is_path_like(ref_name)
            or ref_name.startswith("http://")
            or ref_name.startswith("https://")
            or ref_name.startswith("s3://")
        )
        if is_remote_or_path_ref:
            return self._load_yaml(
                self.config_ref_service.resolve_config_source(
                    project,
                    system_config,
                    ref_name,
                    default_dir=group_dir,
                )
            )
        registry, exported_names = self._build_named_module_registry(project, group)
        entry = registry.get(ref_name)
        if entry is None:
            available = ", ".join(exported_names) if exported_names else "<none>"
            raise FileNotFoundError(
                f"config group '{group}' does not define ref '{ref_name}'. Available refs: {available}"
            )
        return copy.deepcopy(dict(entry["document"]))

    def _resolve_environment_spec(self, project: Dict[str, Any], environment_spec: Dict[str, Any]) -> Dict[str, Any]:
        resolved = copy.deepcopy(environment_spec)
        self._require_environment_mapping(resolved)

        simulation_ref = str(resolved.get("simulation_ref") or "").strip() or None
        simulation_value = resolved.get("simulation")
        simulation_overrides: Dict[str, Any] = {}

        if simulation_value is not None:
            if not isinstance(simulation_value, dict):
                raise TypeError("environment.simulation must be a mapping when provided")
            simulation_overrides = copy.deepcopy(simulation_value)

        if simulation_ref:
            simulation_spec = self._load_named_module(project, "simulations", simulation_ref)
            simulation_block = simulation_spec.get("simulation", {})
            if not isinstance(simulation_block, dict):
                raise TypeError(
                    f"simulation module '{simulation_ref}' must define a 'simulation' mapping"
                )
            resolved["simulation"] = deep_merge_dicts(copy.deepcopy(simulation_block), simulation_overrides)
            resolved["simulation_ref"] = simulation_ref
            return resolved

        if simulation_value is None:
            resolved["simulation"] = {}
        return resolved

    def _flatten_resolved_environment_spec(
        self,
        environment_spec: Dict[str, Any],
        *,
        preserve_sections: bool = False,
    ) -> Dict[str, Any]:
        flattened = copy.deepcopy(dict(environment_spec.get("environment", {})))
        simulation_value = environment_spec.get("simulation")
        if isinstance(simulation_value, dict) and simulation_value:
            if preserve_sections:
                flattened["simulation"] = copy.deepcopy(simulation_value)
            for key, value in simulation_value.items():
                if key in {"module", "class"}:
                    continue
                flattened.setdefault(key, copy.deepcopy(value))
        if environment_spec.get("simulation_ref") is not None:
            flattened["simulation_ref"] = copy.deepcopy(environment_spec.get("simulation_ref"))
        return flattened

    def _collapse_legacy_environment_config(
        self,
        config: Dict[str, Any],
        *,
        preserve_sections: bool = False,
    ) -> Dict[str, Any]:
        collapsed = copy.deepcopy(config)
        if preserve_sections:
            return collapsed
        collapsed.pop("environment", None)
        collapsed.pop("simulation", None)
        return collapsed

    def _materialize_ui_environment_fragment(
        self,
        project: Dict[str, Any],
        environment_fragment: Dict[str, Any],
        *,
        task_spec: Optional[Dict[str, Any]] = None,
        preserve_sections: bool = False,
    ) -> Dict[str, Any]:
        environment_mapping = copy.deepcopy(environment_fragment)
        nested_environment_value = environment_mapping.pop("environment", None)
        simulation_ref = environment_mapping.pop("simulation_ref", None)
        simulation_value = environment_mapping.pop("simulation", None)

        if isinstance(nested_environment_value, dict):
            for key, value in nested_environment_value.items():
                environment_mapping.setdefault(key, copy.deepcopy(value))

        environment_spec: Dict[str, Any] = {"environment": environment_mapping}
        if simulation_ref is not None:
            environment_spec["simulation_ref"] = copy.deepcopy(simulation_ref)
        if isinstance(simulation_value, dict):
            environment_spec["simulation"] = copy.deepcopy(simulation_value)

        resolved_spec = self._resolve_environment_spec(project, environment_spec)
        if isinstance(task_spec, dict):
            return self._collapse_legacy_environment_config(
                build_legacy_environment_config(resolved_spec, task_spec),
                preserve_sections=preserve_sections,
            )
        return self._flatten_resolved_environment_spec(
            resolved_spec,
            preserve_sections=preserve_sections,
        )

    def materialize_ui_template_config(
        self,
        project_dir: Any,
        slot: Any,
        config: Any,
        *,
        preserve_environment_sections: bool = False,
    ) -> Dict[str, Any]:
        project, _system = self._project_and_system(project_dir)
        slot_name = str(slot or "").strip().lower()
        resolved = copy.deepcopy(config if isinstance(config, dict) else {})

        if slot_name == "environment":
            if isinstance(resolved.get("environment"), dict):
                task_spec = resolved.get("task") if isinstance(resolved.get("task"), dict) else None
                resolved["environment"] = self._materialize_ui_environment_fragment(
                    project,
                    resolved["environment"],
                    task_spec={"task": task_spec} if isinstance(task_spec, dict) else None,
                    preserve_sections=preserve_environment_sections,
                )
                return resolved
            return self._materialize_ui_environment_fragment(
                project,
                resolved,
                preserve_sections=preserve_environment_sections,
            )

        if slot_name != "job":
            return resolved

        task_spec = None
        task_definition_ref = self._normalize_named_module_ref(resolved.get("task_definition"))
        if task_definition_ref is not None:
            task_spec = self._load_named_module(project, "tasks", task_definition_ref)
            if not isinstance(resolved.get("task"), dict) and isinstance(task_spec.get("task"), dict):
                resolved["task"] = copy.deepcopy(task_spec.get("task", {}))

        algorithm_ref = self._normalize_named_module_ref(resolved.get("algorithm"))
        if algorithm_ref is not None:
            algorithm_spec = self._load_named_module(project, "algorithms", algorithm_ref)
            for section in ["training", "evaluation", "logging", "run", "redis", "service"]:
                if not isinstance(algorithm_spec.get(section), dict):
                    continue
                current = resolved.get(section, {})
                if not isinstance(current, dict):
                    current = {}
                resolved[section] = deep_merge_dicts(copy.deepcopy(algorithm_spec.get(section, {})), current)

        storage_ref = self._normalize_named_module_ref(resolved.get("storage_ref") or resolved.get("storage"))
        if storage_ref is not None and not isinstance(resolved.get("storage"), dict):
            storage_spec = self._load_named_module(project, "storages", storage_ref)
            if isinstance(storage_spec.get("storage"), dict):
                resolved["storage"] = copy.deepcopy(storage_spec.get("storage", {}))

        blue_policy_ref = self._normalize_blue_policy_ref(resolved.get("blue_policy_ref"))
        if blue_policy_ref is not None and not isinstance(resolved.get("blue_policy"), dict):
            blue_policy_spec = self._load_blue_policy_spec_by_ref(project, blue_policy_ref)
            resolved["blue_policy"] = copy.deepcopy(blue_policy_spec.get("blue_policy", {}))

        environment_value = resolved.get("environment")
        if isinstance(environment_value, str) and environment_value.strip():
            environment_spec = self._resolve_environment_spec(
                project,
                self._load_named_module(project, "environments", environment_value),
            )
            if isinstance(task_spec, dict):
                resolved["environment"] = self._collapse_legacy_environment_config(
                    build_legacy_environment_config(environment_spec, task_spec),
                    preserve_sections=preserve_environment_sections,
                )
            else:
                resolved["environment"] = self._flatten_resolved_environment_spec(
                    environment_spec,
                    preserve_sections=preserve_environment_sections,
                )
        elif isinstance(environment_value, dict):
            resolved["environment"] = self._materialize_ui_environment_fragment(
                project,
                environment_value,
                task_spec=task_spec,
                preserve_sections=preserve_environment_sections,
            )

        return resolved

    def _validate_environment_simulation_reference(
        self,
        project: Dict[str, Any],
        field_name: str,
        environment_module_name: str,
        errors: List[str],
    ) -> None:
        try:
            environment_spec = self._load_named_module(project, "environments", environment_module_name)
        except Exception as exc:
            errors.append(f"experiment.{field_name} failed to load module '{environment_module_name}': {exc}")
            return

        environment_value = environment_spec.get("environment")
        if environment_value is None:
            errors.append(f"environment '{environment_module_name}' must define an 'environment' mapping")
            return
        if not isinstance(environment_value, dict):
            errors.append(f"environment '{environment_module_name}'.environment must be a mapping")
            return
        module_name = str(environment_value.get("module") or "").strip()
        class_name = str(environment_value.get("class") or "").strip()
        if not module_name or not class_name:
            errors.append(
                f"environment '{environment_module_name}'.environment must define both 'module' and 'class'"
            )

        simulation_ref = environment_spec.get("simulation_ref")
        simulation_value = environment_spec.get("simulation")
        if simulation_ref is not None:
            simulation_module_name = str(simulation_ref).strip()
            try:
                self._load_named_module(project, "simulations", simulation_module_name)
            except Exception as exc:
                errors.append(
                    f"environment '{environment_module_name}' failed to load simulation module "
                    f"'{simulation_module_name}': {exc}"
                )
        elif simulation_value is not None and not isinstance(simulation_value, dict):
            errors.append(f"environment '{environment_module_name}'.simulation must be a mapping when provided")

    def _resolve_experiment_path(self, project: Dict[str, Any], experiment_ref: Any) -> Path:
        text = str(experiment_ref or "").strip()
        if text:
            candidate = Path(text).expanduser()
            if (
                not candidate.is_absolute()
                and self.config_ref_service._is_path_like(text)
                and not text.startswith("http://")
                and not text.startswith("https://")
                and not text.startswith("s3://")
            ):
                project_root = Path(project["root_dir"]).expanduser().resolve()
                project_relative = (project_root / candidate).resolve()
                experiments_relative = (Path(project["experiments_dir"]).expanduser().resolve() / candidate).resolve()
                if project_relative.exists() and not experiments_relative.exists():
                    return project_relative
                if candidate.parts and candidate.parts[0] == "experiments":
                    return project_relative
        system_config = self._load_system_config(project)
        return self.config_ref_service.resolve_config_source(
            project,
            system_config,
            experiment_ref,
            default_dir=Path(project["experiments_dir"]),
        )

    def _load_experiment(self, project: Dict[str, Any], experiment_ref: Any) -> Dict[str, Any]:
        return self._load_yaml(self._resolve_experiment_path(project, experiment_ref))

    def list_configs(self, project_dir: Any) -> Dict[str, Any]:
        project, _system = self._project_and_system(project_dir)
        modules: Dict[str, List[str]] = {}
        for group in [
            "systems",
            "simulations",
            "environments",
            "blue_policies",
            "tasks",
            "algorithms",
            "storages",
            "hooks",
        ]:
            _registry, exported_names = self._build_named_module_registry(project, group)
            modules[group] = exported_names
        experiments_dir = Path(project["experiments_dir"])
        experiments = sorted(path.stem for path in experiments_dir.glob("*.yaml")) if experiments_dir.exists() else []
        return {"modules": modules, "experiments": experiments}

    def show_config(self, project_dir: Any, config_ref: Any) -> Dict[str, Any]:
        project, system_config = self._project_and_system(project_dir)
        path = self.config_ref_service.resolve_config_source(
            project,
            system_config,
            config_ref,
            default_dir=Path(project["root_dir"]),
        )
        return self._load_yaml(path)

    def list_experiments(self, project_dir: Any) -> Dict[str, Any]:
        project, _system = self._project_and_system(project_dir)
        experiments_dir = Path(project["experiments_dir"])
        return {"experiments": sorted(path.stem for path in experiments_dir.glob("*.yaml"))}

    def describe_experiment(self, project_dir: Any, experiment_ref: Any) -> Dict[str, Any]:
        project, _system = self._project_and_system(project_dir)
        return self._load_yaml(self._resolve_experiment_path(project, experiment_ref))

    def clone_experiment(self, project_dir: Any, experiment_ref: Any, target_name: str) -> Dict[str, Any]:
        project, _system = self._project_and_system(project_dir)
        source_path = Path(experiment_ref)
        if not source_path.is_absolute():
            source_path = (Path(project["root_dir"]) / source_path).resolve()
        target_path = Path(project["experiments_dir"]) / f"{target_name}.yaml"
        shutil.copyfile(source_path, target_path)
        return {
            "source_path": source_path.as_posix(),
            "target_path": target_path.resolve().as_posix(),
        }

    def validate_experiment(self, project_dir: Any, experiment_ref: Any) -> Dict[str, Any]:
        project, _system = self._project_and_system(project_dir)
        experiment_doc = self._load_experiment(project, experiment_ref)
        experiment = experiment_doc.get("experiment", {}) if isinstance(experiment_doc, dict) else {}

        warnings = []
        errors = []

        references = {
            "environment": ("environments", experiment.get("environment")),
            "task_definition": ("tasks", experiment.get("task_definition")),
            "algorithm": ("algorithms", experiment.get("algorithm")),
            "storage": ("storages", experiment.get("storage")),
        }
        for field_name, (group, module_name) in references.items():
            if not module_name:
                errors.append(f"experiment.{field_name} is required")
                continue
            try:
                self._load_named_module(project, group, str(module_name))
            except Exception as exc:
                errors.append(f"experiment.{field_name} failed to load module '{module_name}': {exc}")
                continue
            if field_name == "environment":
                self._validate_environment_simulation_reference(project, field_name, str(module_name), errors)

        hook_names = experiment.get("hooks", [])
        if hook_names is not None and not isinstance(hook_names, list):
            errors.append("experiment.hooks must be a list when provided")
        for hook_name in hook_names or []:
            try:
                self._load_named_module(project, "hooks", str(hook_name))
            except Exception as exc:
                errors.append(f"experiment.hooks failed to load module '{hook_name}': {exc}")

        blue_policy_name = self._normalize_blue_policy_ref(experiment.get("blue_policy"))
        blue_policy_ref_name = self._normalize_blue_policy_ref(experiment.get("blue_policy_ref"))
        if blue_policy_name and blue_policy_ref_name and blue_policy_name != blue_policy_ref_name:
            warnings.append(
                "experiment.blue_policy and experiment.blue_policy_ref are both set; blue_policy_ref takes precedence during render"
            )
        selected_blue_policy_ref = blue_policy_ref_name or blue_policy_name
        if selected_blue_policy_ref:
            try:
                self._load_blue_policy_spec_by_ref(project, selected_blue_policy_ref)
            except Exception as exc:
                errors.append(f"experiment.blue_policy failed to load module '{selected_blue_policy_ref}': {exc}")

        try:
            dimensions = normalize_sweep_spec(experiment.get("sweep"))
        except SweepSpecError as exc:
            message = str(exc)
            raw_sweep = experiment.get("sweep")
            if isinstance(raw_sweep, dict) and len(raw_sweep) == 1:
                only_key = next(iter(raw_sweep.keys()))
                errors.append(f"experiment.sweep.{only_key}: {message}")
            else:
                errors.append(f"experiment.sweep: {message}")
            dimensions = []
        for dimension in dimensions:
            if str(dimension.get("path")) != "blue_policy_ref":
                continue
            for value in dimension.get("values", []):
                ref_name = self._normalize_blue_policy_ref(value)
                if ref_name is None:
                    errors.append("experiment.sweep.blue_policy_ref contains an empty value")
                    continue
                try:
                    self._load_blue_policy_spec_by_ref(project, ref_name)
                except Exception as exc:
                    errors.append(f"experiment.sweep.blue_policy_ref failed to load module '{ref_name}': {exc}")

        return {
            "valid": not errors,
            "warnings": warnings,
            "errors": errors,
        }

    def render_experiment(self, project_dir: Any, experiment_ref: Any) -> Dict[str, Any]:
        project, system_config = self._project_and_system(project_dir)
        project_root = Path(project["root_dir"])
        validation = self.validate_experiment(project_dir, experiment_ref)
        if not validation["valid"]:
            raise ValueError("; ".join(validation["errors"]))

        system = system_config.get("system", {}) if isinstance(system_config, dict) else {}
        experiment_doc = self._load_experiment(project, experiment_ref)
        experiment = experiment_doc.get("experiment", {}) if isinstance(experiment_doc, dict) else {}

        environment_spec = self._resolve_environment_spec(
            project,
            self._load_named_module(project, "environments", str(experiment["environment"])),
        )
        task_spec = self._load_named_module(project, "tasks", str(experiment["task_definition"]))
        algorithm_spec = self._load_named_module(project, "algorithms", str(experiment["algorithm"]))
        storage_spec = self._load_named_module(project, "storages", str(experiment["storage"]))
        hook_specs = [
            self._load_named_module(project, "hooks", str(hook_name))
            for hook_name in (experiment.get("hooks") or [])
        ]
        blue_policy_spec = None
        blue_policy_ref_name = self._normalize_blue_policy_ref(experiment.get("blue_policy_ref"))
        blue_policy_name = self._normalize_blue_policy_ref(experiment.get("blue_policy"))
        selected_blue_policy_ref = blue_policy_ref_name or blue_policy_name
        if selected_blue_policy_ref:
            blue_policy_spec = self._load_blue_policy_spec_by_ref(project, selected_blue_policy_ref)

        submitted_config = {
            "task": experiment.get("task", "train"),
            "ray": copy.deepcopy(system.get("ray", {})),
            "training": copy.deepcopy(algorithm_spec.get("training", {})),
            "storage": copy.deepcopy(storage_spec.get("storage", {})),
            "environment": build_legacy_environment_config(environment_spec, task_spec),
            "runtime_extensions": {
                "workspaces": [RuntimeService().build_workspace_descriptor(project_dir)],
            },
        }
        if isinstance(system.get("job_store"), dict):
            submitted_config["job_store"] = copy.deepcopy(system.get("job_store", {}))
        if isinstance(system.get("artifact_storage"), dict):
            submitted_config["artifact_storage"] = copy.deepcopy(system.get("artifact_storage", {}))
        for algorithm_section in ["evaluation", "logging", "run", "redis", "service"]:
            if isinstance(algorithm_spec.get(algorithm_section), dict):
                submitted_config[algorithm_section] = copy.deepcopy(algorithm_spec.get(algorithm_section, {}))
        if blue_policy_spec is not None:
            submitted_config["blue_policy_ref"] = str(selected_blue_policy_ref)
            submitted_config["blue_policy"] = copy.deepcopy(blue_policy_spec.get("blue_policy", {}))

        for hook_spec in hook_specs:
            for section in ["evaluation", "logging", "run", "service"]:
                if isinstance(hook_spec.get(section), dict):
                    existing = submitted_config.get(section, {})
                    if not isinstance(existing, dict):
                        existing = {}
                    submitted_config[section] = deep_merge_dicts(existing, hook_spec.get(section, {}))
        training_cfg = submitted_config["training"]
        if isinstance(training_cfg, dict) and training_cfg.get("checkpoint_dir") is not None:
            training_cfg["checkpoint_dir"] = self._project_relative_path(project_root, training_cfg.get("checkpoint_dir"))
        storage_cfg = submitted_config["storage"]
        backend = str(storage_cfg.get("backend", "filesystem")).strip().lower() if isinstance(storage_cfg, dict) else ""
        if isinstance(storage_cfg, dict) and backend in {"", "filesystem"} and storage_cfg.get("root_dir") is not None:
            storage_cfg["root_dir"] = self._project_relative_path(project_root, storage_cfg.get("root_dir"))
        artifact_storage_cfg = submitted_config.get("artifact_storage")
        artifact_storage_backend = (
            str(artifact_storage_cfg.get("backend", "filesystem")).strip().lower()
            if isinstance(artifact_storage_cfg, dict)
            else ""
        )
        if (
            isinstance(artifact_storage_cfg, dict)
            and artifact_storage_backend in {"", "filesystem"}
            and artifact_storage_cfg.get("root_dir") is not None
        ):
            artifact_storage_cfg["root_dir"] = self._project_relative_path(project_root, artifact_storage_cfg.get("root_dir"))
        if (
            isinstance(artifact_storage_cfg, dict)
            and artifact_storage_backend not in {"", "filesystem"}
            and artifact_storage_cfg.get("local_cache_dir") is not None
        ):
            artifact_storage_cfg["local_cache_dir"] = self._project_relative_path(
                project_root,
                artifact_storage_cfg.get("local_cache_dir"),
            )
        job_store_cfg = submitted_config.get("job_store")
        if isinstance(job_store_cfg, dict):
            job_store_backend = str(job_store_cfg.get("backend", "filesystem")).strip().lower() if isinstance(job_store_cfg, dict) else ""
            if job_store_backend in {"", "filesystem"} and job_store_cfg.get("root_dir") is not None:
                job_store_cfg["root_dir"] = self._project_relative_path(project_root, job_store_cfg.get("root_dir"))
            if job_store_backend not in {"", "filesystem"} and job_store_cfg.get("local_cache_dir") is not None:
                job_store_cfg["local_cache_dir"] = self._project_relative_path(project_root, job_store_cfg.get("local_cache_dir"))
            index_cfg = job_store_cfg.get("index")
            if (
                isinstance(index_cfg, dict)
                and job_store_backend in {"", "filesystem"}
                and index_cfg.get("root_dir") is not None
            ):
                index_cfg["root_dir"] = self._project_relative_path(project_root, index_cfg.get("root_dir"))
        if isinstance(experiment.get("parallelism"), dict):
            submitted_config["parallelism"] = copy.deepcopy(experiment.get("parallelism"))
        reserved_experiment_keys = {
            "task",
            "environment",
            "task_definition",
            "algorithm",
            "storage",
            "hooks",
            "blue_policy",
            "blue_policy_ref",
            "parallelism",
            "sweep",
        }
        for key, value in experiment.items():
            if key in reserved_experiment_keys:
                continue
            if isinstance(value, dict):
                existing = submitted_config.get(key, {})
                if not isinstance(existing, dict):
                    existing = {}
                submitted_config[key] = deep_merge_dicts(existing, value)
            else:
                submitted_config[key] = copy.deepcopy(value)

        effective_config = deep_merge_dicts(submitted_config, {})
        sweep_render = expand_configs(submitted_config, effective_config, experiment.get("sweep"))
        sweep_dimension_paths = {str(item.get("path")) for item in sweep_render.get("dimensions", []) if isinstance(item, dict)}
        sweep_prefers_blue_policy_ref = "blue_policy_ref" in sweep_dimension_paths
        submitted_config = self._apply_blue_policy_reference(
            project,
            submitted_config,
            keep_blue_policy=True,
            keep_blue_policy_ref=False,
            prefer_blue_policy_ref=False,
        )
        effective_config = self._apply_blue_policy_reference(
            project,
            effective_config,
            keep_blue_policy=True,
            keep_blue_policy_ref=True,
            prefer_blue_policy_ref=False,
        )
        submitted_config = materialize_blue_policy_config(submitted_config, keep_blue_policy=False)
        effective_config = materialize_blue_policy_config(effective_config, keep_blue_policy=True)
        if sweep_render["variants"]:
            for variant in sweep_render["variants"]:
                variant["submitted_config"] = self._apply_blue_policy_reference(
                    project,
                    variant["submitted_config"],
                    keep_blue_policy=True,
                    keep_blue_policy_ref=False,
                    prefer_blue_policy_ref=sweep_prefers_blue_policy_ref,
                )
                variant["effective_config"] = self._apply_blue_policy_reference(
                    project,
                    variant["effective_config"],
                    keep_blue_policy=True,
                    keep_blue_policy_ref=True,
                    prefer_blue_policy_ref=sweep_prefers_blue_policy_ref,
                )
                variant["submitted_config"] = materialize_blue_policy_config(
                    variant["submitted_config"],
                    keep_blue_policy=False,
                )
                variant["effective_config"] = materialize_blue_policy_config(
                    variant["effective_config"],
                    keep_blue_policy=True,
                )
        if sweep_render["variants"]:
            first_variant = sweep_render["variants"][0]
            submitted_config = copy.deepcopy(first_variant["submitted_config"])
            effective_config = copy.deepcopy(first_variant["effective_config"])
        runtime_guards = copy.deepcopy(system.get("runtime_guards", {})) if isinstance(system.get("runtime_guards"), dict) else {}
        guard_analysis = self._analyze_parallelism_guard(runtime_guards, effective_config)
        resolved_runtime = {
            "execution": copy.deepcopy(system.get("execution", {})),
            "ray": copy.deepcopy(system.get("ray", {})),
        }
        if isinstance(submitted_config.get("job_store"), dict):
            resolved_runtime["job_store"] = copy.deepcopy(submitted_config.get("job_store", {}))
        if "parallelism" in submitted_config:
            resolved_runtime["parallelism"] = copy.deepcopy(submitted_config["parallelism"])
        if runtime_guards:
            resolved_runtime["runtime_guards"] = copy.deepcopy(runtime_guards)
        if guard_analysis.get("summary"):
            resolved_runtime["parallelism_guard"] = copy.deepcopy(guard_analysis["summary"])
        artifact_plan = {
            "policy": str(system.get("artifact_policy", {}).get("mode", "local_only")),
            "storage": copy.deepcopy(submitted_config["storage"]),
        }
        bundle_preview = RuntimeService().preview_bundle(project_dir)

        payload = {
            "submitted_config": submitted_config,
            "effective_config": effective_config,
            "resolved_runtime": resolved_runtime,
            "artifact_plan": artifact_plan,
            "bundle_preview": bundle_preview,
            "warnings": list(guard_analysis.get("warnings", [])),
            "errors": list(guard_analysis.get("errors", [])),
        }
        if sweep_render["variants"]:
            for variant in sweep_render["variants"]:
                if not isinstance(variant, dict):
                    continue
                variant_guard = self._analyze_parallelism_guard(runtime_guards, variant.get("effective_config", {}))
                if variant_guard.get("summary"):
                    variant["parallelism_guard"] = copy.deepcopy(variant_guard["summary"])
                variant["warnings"] = list(variant_guard.get("warnings", []))
                variant["errors"] = list(variant_guard.get("errors", []))
            payload["sweep"] = {
                "enabled": True,
                "variant_count": sweep_render["variant_count"],
                "dimensions": sweep_render["dimensions"],
            }
            payload["variants"] = sweep_render["variants"]
        return payload
