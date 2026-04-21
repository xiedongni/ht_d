from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config_runtime import resolve_config_path, resolve_config_references
from src.config_template_parsers import (
    annotate_schema_for_ui,
    build_template_config,
    describe_template,
    load_template_fragment,
    matches_component,
    split_ui_fields,
    summarize_template,
)
from src.http_file_storage import HTTPFileStorageClient, is_http_url, materialize_http_artifact, normalize_remote_path
from src.storage_utils import HTTP_FILE_SERVER_BACKENDS
from src.util.yaml_util import load_config_to_dict


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_TEMPLATE_ROOT = PROJECT_ROOT / "configs" / "http_templates" / "modules"
CONFIG_TEMPLATE_CACHE = PROJECT_ROOT / ".cache" / "config_templates"
PROJECT_TEMPLATE_ROOT_RELATIVE = Path("resources") / "http_templates" / "modules"


def _project_template_root(project_dir: Optional[str]) -> Optional[Path]:
    project_dir_text = str(project_dir or "").strip()
    if not project_dir_text:
        return None
    try:
        from src.application.services.project_service import ProjectService

        project_root = Path(ProjectService().find_project_root(project_dir_text))
    except Exception:
        return None
    return (project_root / PROJECT_TEMPLATE_ROOT_RELATIVE).resolve()


def _template_roots(project_dir: Optional[str] = None) -> List[tuple[Path, str]]:
    roots: List[tuple[Path, str]] = []
    project_root = _project_template_root(project_dir)
    if project_root is not None and project_root.exists():
        roots.append((project_root, "project"))
    if CONFIG_TEMPLATE_ROOT.exists():
        roots.append((CONFIG_TEMPLATE_ROOT, "local"))
    return roots


def _resolve_storage_backed_template_source(source: str, storage: Optional[Dict[str, Any]]) -> str:
    storage_cfg = resolve_config_references(dict(storage or {}))
    backend = str(storage_cfg.get("backend", "filesystem")).strip().lower()
    root_dir = storage_cfg.get("root_dir") or storage_cfg.get("remote_root_dir") or storage_cfg.get("base_dir")
    source_text = str(source or "").strip()

    if backend in HTTP_FILE_SERVER_BACKENDS:
        file_server_cfg = storage_cfg.get("file_server", {}) if isinstance(storage_cfg.get("file_server"), dict) else {}
        base_url = file_server_cfg.get("base_url") or storage_cfg.get("base_url")
        if not base_url:
            raise ValueError("storage.file_server.base_url is required for remote template lookup")
        client = HTTPFileStorageClient(base_url)
        remote_path = normalize_remote_path(source_text if not root_dir else f"{root_dir.rstrip('/')}/{source_text.lstrip('/')}")
        CONFIG_TEMPLATE_CACHE.mkdir(parents=True, exist_ok=True)
        return materialize_http_artifact(client.build_download_url(remote_path), cache_dir=CONFIG_TEMPLATE_CACHE)

    if root_dir:
        return (Path(str(root_dir)).expanduser().resolve() / source_text).resolve().as_posix()
    return resolve_config_path(source_text)


def _materialize_template_source(source: str, storage: Optional[Dict[str, Any]] = None) -> str:
    source_text = str(source or "").strip()
    if not source_text:
        raise ValueError("template_source is required")
    if is_http_url(source_text):
        CONFIG_TEMPLATE_CACHE.mkdir(parents=True, exist_ok=True)
        return materialize_http_artifact(source_text, cache_dir=CONFIG_TEMPLATE_CACHE)
    candidate = Path(source_text)
    if candidate.is_absolute() or candidate.exists() or "/" in source_text or candidate.suffix in {".yaml", ".yml", ".json"}:
        if storage:
            try:
                return _resolve_storage_backed_template_source(source_text, storage)
            except Exception:
                pass
        return resolve_config_path(source_text)
    if storage:
        return _resolve_storage_backed_template_source(source_text, storage)
    return resolve_config_path(source_text)


def _prepare_template_dict(template: Dict[str, Any], *, source_path: str, source_type: str) -> Dict[str, Any]:
    resolved = resolve_config_references(dict(template))
    if not isinstance(resolved, dict):
        raise TypeError(f"resolved template must be dict: {source_path}")
    resolved.setdefault("name", Path(source_path).stem)
    slot = str(resolved.get("slot") or "").strip().lower()
    if not slot:
        raise ValueError(f"template slot is required: {source_path}")
    resolved["slot"] = slot
    resolved.setdefault("replaceable", slot != "storage")
    resolved["_source_path"] = source_path
    resolved["_source_type"] = source_type
    return resolved


def _load_template_file(path: Path, *, source_type: str = "local") -> Dict[str, Any]:
    loaded = load_config_to_dict(path.as_posix()) or {}
    if not isinstance(loaded, dict):
        raise TypeError(f"template file must resolve to dict: {path}")
    return _prepare_template_dict(loaded, source_path=path.resolve().as_posix(), source_type=source_type)


def _load_template_source(source: str, *, storage: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    materialized_path = _materialize_template_source(source, storage=storage)
    loaded = load_config_to_dict(materialized_path) or {}
    if not isinstance(loaded, dict):
        raise TypeError(f"template source must resolve to dict: {source}")
    source_type = "http" if is_http_url(source) else ("storage" if storage else "local")
    prepared = _prepare_template_dict(loaded, source_path=materialized_path, source_type=source_type)
    prepared["_template_source"] = source
    return prepared


def _all_templates(project_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    templates_by_name: Dict[str, Dict[str, Any]] = {}
    for root, source_type in _template_roots(project_dir):
        for path in sorted(candidate for candidate in root.rglob("*.yaml") if not candidate.name.startswith("_")):
            template = _load_template_file(path, source_type=source_type)
            name = str(template.get("name") or path.stem).strip()
            if name and name not in templates_by_name:
                templates_by_name[name] = template
    return list(templates_by_name.values())


def _candidate_templates(
    project_dir: Optional[str] = None,
    *,
    slot: Optional[str] = None,
    module: Optional[str] = None,
    class_name: Optional[str] = None,
    component_name: Optional[str] = None,
    algorithm: Optional[str] = None,
    replaceable: Optional[bool] = None,
    filters: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    return [
        template
        for template in _all_templates(project_dir)
        if matches_component(
            template,
            slot=slot,
            module=module,
            class_name=class_name,
            component_name=component_name,
            algorithm=algorithm,
            replaceable=replaceable,
        )
        and _matches_filters(template, filters)
    ]


def _build_filter_options(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    values_by_path: Dict[str, List[Any]] = {}
    for template in candidates:
        summary = summarize_template(template)
        for path, value in (summary.get("filter_values") or {}).items():
            if path not in values_by_path:
                values_by_path[path] = []
            if value not in values_by_path[path]:
                values_by_path[path].append(value)
    items: List[Dict[str, Any]] = []
    for path in sorted(values_by_path):
        values = values_by_path[path]
        values.sort(key=lambda item: str(item))
        items.append(
            {
                "path": path,
                "values": values,
            }
        )
    return items


def _get_filter_value(config: Dict[str, Any], dotted_path: str) -> Any:
    current: Any = config
    for part in str(dotted_path).split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _matches_filters(template: Dict[str, Any], filters: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(filters, dict) or not filters:
        return True
    fragment = load_template_fragment(template)
    for key, expected in filters.items():
        actual = _get_filter_value(fragment, str(key))
        if actual != expected:
            return False
    return True


def resolve_template_definition(
    project_dir: Optional[str] = None,
    *,
    template_name: Optional[str] = None,
    template_source: Optional[str] = None,
    storage: Optional[Dict[str, Any]] = None,
    slot: Optional[str] = None,
    module: Optional[str] = None,
    class_name: Optional[str] = None,
    component_name: Optional[str] = None,
    algorithm: Optional[str] = None,
    replaceable: Optional[bool] = None,
    filters: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    normalized_name = str(template_name or "").strip()
    normalized_source = str(template_source or "").strip()
    if normalized_source:
        return _load_template_source(normalized_source, storage=storage)

    if normalized_name:
        for template in _all_templates(project_dir):
            if str(template.get("name") or "").strip() == normalized_name and _matches_filters(template, filters):
                return template
        raise KeyError(normalized_name)

    candidates = _candidate_templates(
        project_dir=project_dir,
        slot=slot,
        module=module,
        class_name=class_name,
        component_name=component_name,
        algorithm=algorithm,
        replaceable=replaceable,
        filters=filters,
    )
    if not candidates:
        raise KeyError("template_lookup")
    if len(candidates) > 1:
        names = ", ".join(str(item.get("name") or "") for item in candidates[:5])
        raise ValueError(f"multiple templates matched the query: {names}")
    return candidates[0]


def list_config_templates(
    project_dir: Optional[str] = None,
    *,
    slot: Optional[str] = None,
    module: Optional[str] = None,
    class_name: Optional[str] = None,
    component_name: Optional[str] = None,
    algorithm: Optional[str] = None,
    replaceable: Optional[bool] = None,
    filters: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    items = [
        summarize_template(template, template_name=str(template.get("name") or ""))
        for template in _candidate_templates(
            project_dir=project_dir,
            slot=slot,
            module=module,
            class_name=class_name,
            component_name=component_name,
            algorithm=algorithm,
            replaceable=replaceable,
            filters=filters,
        )
    ]
    items.sort(key=lambda item: (str(item.get("slot") or ""), str(item.get("name") or "")))
    return items


def _inject_project_workspace_defaults(selected_detail: Dict[str, Any], project_dir: Optional[str]) -> Dict[str, Any]:
    if not isinstance(selected_detail, dict):
        return selected_detail
    if str(selected_detail.get("source_type") or "").strip().lower() != "project":
        return selected_detail
    if str(selected_detail.get("slot") or "").strip().lower() != "job":
        return selected_detail
    project_dir_text = str(project_dir or "").strip()
    if not project_dir_text:
        return selected_detail

    try:
        from src.application.services.runtime_service import RuntimeService

        workspace = RuntimeService().build_workspace_descriptor(project_dir_text)
    except Exception:
        return selected_detail

    patched = copy.deepcopy(selected_detail)
    default_config = patched.setdefault("default_config", {})
    if not isinstance(default_config, dict):
        return patched
    runtime_extensions = default_config.setdefault("runtime_extensions", {})
    if not isinstance(runtime_extensions, dict):
        runtime_extensions = {}
        default_config["runtime_extensions"] = runtime_extensions
    workspaces = runtime_extensions.get("workspaces")
    if not isinstance(workspaces, list) or not workspaces:
        runtime_extensions["workspaces"] = [workspace]
    return patched


def describe_config_template(
    template_name: Optional[str] = None,
    *,
    project_dir: Optional[str] = None,
    template_source: Optional[str] = None,
    storage: Optional[Dict[str, Any]] = None,
    slot: Optional[str] = None,
    module: Optional[str] = None,
    class_name: Optional[str] = None,
    component_name: Optional[str] = None,
    algorithm: Optional[str] = None,
    replaceable: Optional[bool] = None,
    filters: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    template = resolve_template_definition(
        project_dir=project_dir,
        template_name=template_name,
        template_source=template_source,
        storage=storage,
        slot=slot,
        module=module,
        class_name=class_name,
        component_name=component_name,
        algorithm=algorithm,
        replaceable=replaceable,
        filters=filters,
    )
    return describe_template(template, template_name=str(template.get("name") or template_name or ""))


def build_config_from_template(
    template_name: Optional[str] = None,
    *,
    project_dir: Optional[str] = None,
    template_source: Optional[str] = None,
    storage: Optional[Dict[str, Any]] = None,
    overrides: Optional[Dict[str, Any]] = None,
    slot: Optional[str] = None,
    module: Optional[str] = None,
    class_name: Optional[str] = None,
    component_name: Optional[str] = None,
    algorithm: Optional[str] = None,
    replaceable: Optional[bool] = None,
    filters: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    template = resolve_template_definition(
        project_dir=project_dir,
        template_name=template_name,
        template_source=template_source,
        storage=storage,
        slot=slot,
        module=module,
        class_name=class_name,
        component_name=component_name,
        algorithm=algorithm,
        replaceable=replaceable,
        filters=filters,
    )
    return build_template_config(template, overrides=overrides)


def build_template_ui_schema(
    *,
    project_dir: Optional[str] = None,
    template_name: Optional[str] = None,
    template_source: Optional[str] = None,
    storage: Optional[Dict[str, Any]] = None,
    slot: Optional[str] = None,
    module: Optional[str] = None,
    class_name: Optional[str] = None,
    component_name: Optional[str] = None,
    algorithm: Optional[str] = None,
    replaceable: Optional[bool] = None,
    filters: Optional[Dict[str, Any]] = None,
    preserve_environment_sections: bool = False,
) -> Dict[str, Any]:
    filter_payload = copy.deepcopy(filters or {})
    has_explicit_query = any(
        [
            str(template_name or "").strip(),
            str(template_source or "").strip(),
            str(slot or "").strip(),
            str(module or "").strip(),
            str(class_name or "").strip(),
            str(component_name or "").strip(),
            str(algorithm or "").strip(),
            replaceable is not None,
            bool(filter_payload),
        ]
    )
    if not has_explicit_query:
        for candidate in _all_templates(project_dir):
            if str(candidate.get("_source_type") or "").strip().lower() != "project":
                continue
            if not bool(candidate.get("default_for_ui", False)):
                continue
            template_name = str(candidate.get("name") or "").strip() or template_name
            break

    candidates = list_config_templates(
        project_dir=project_dir,
        slot=slot,
        module=module,
        class_name=class_name,
        component_name=component_name,
        algorithm=algorithm,
        replaceable=replaceable,
        filters=filter_payload,
    )

    selected = None
    selected_detail = None
    raw_form = None
    form_error = None
    resolved = False
    ambiguous = False

    if template_name or template_source:
        try:
            selected_detail = describe_config_template(
                template_name,
                project_dir=project_dir,
                template_source=template_source,
                storage=storage,
                slot=slot,
                module=module,
                class_name=class_name,
                component_name=component_name,
                algorithm=algorithm,
                replaceable=replaceable,
                filters=filter_payload,
            )
            selected_detail = _inject_project_workspace_defaults(selected_detail, project_dir)
            selected = {
                "name": selected_detail["name"],
                "slot": selected_detail["slot"],
                "title": selected_detail["title"],
                "target": copy.deepcopy(selected_detail.get("target") or {}),
                "filter_values": copy.deepcopy(selected_detail.get("filter_values") or {}),
                "replaceable": bool(selected_detail.get("replaceable", True)),
            }
            resolved = True
        except Exception:
            selected_detail = None
    elif len(candidates) == 1:
        selected = copy.deepcopy(candidates[0])
        selected_detail = describe_config_template(selected["name"], project_dir=project_dir)
        selected_detail = _inject_project_workspace_defaults(selected_detail, project_dir)
        resolved = True
    else:
        ambiguous = len(candidates) > 1

    if selected_detail is not None:
        raw_form = _build_ui_form_payload(selected_detail)
        try:
            compiled_form = _build_compiled_ui_form_payload(
                selected_detail,
                project_dir=project_dir,
                preserve_environment_sections=preserve_environment_sections,
            )
        except Exception as exc:
            compiled_form = None
            form_error = str(exc)
        form_payload = compiled_form or raw_form
    else:
        form_payload = None

    return {
        "schema_version": 1,
        "query": {
            "template_name": template_name,
            "template_source": template_source,
            "project_dir": project_dir,
            "slot": slot,
            "module": module,
            "class_name": class_name,
            "component_name": component_name,
            "algorithm": algorithm,
            "replaceable": replaceable,
            "filters": filter_payload,
            "preserve_environment_sections": preserve_environment_sections,
        },
        "selection": {
            "resolved": resolved,
            "ambiguous": ambiguous,
            "candidate_count": len(candidates),
            "candidates": copy.deepcopy(candidates),
            "selected_template": copy.deepcopy(selected),
            "filter_options": _build_filter_options(_candidate_templates(
                project_dir=project_dir,
                slot=slot,
                module=module,
                class_name=class_name,
                component_name=component_name,
                algorithm=algorithm,
                replaceable=replaceable,
                filters=filter_payload,
            )),
            "selector_fields": [
                "template_name",
                "template_source",
                "slot",
                "module",
                "class_name",
                "component_name",
                "algorithm",
                "filters",
            ],
        },
        "form": form_payload,
        "raw_form": raw_form,
        "form_error": form_error,
    }


def _build_ui_form_payload(
    selected_detail: Dict[str, Any],
    *,
    defaults_override: Optional[Dict[str, Any]] = None,
    schema_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    defaults = copy.deepcopy(defaults_override if isinstance(defaults_override, dict) else (selected_detail.get("default_config") or {}))
    schema = annotate_schema_for_ui(
        schema_override if isinstance(schema_override, dict) else (selected_detail.get("schema") or {}),
        defaults,
    )
    field_groups = split_ui_fields(schema)
    return {
        "template": {
            "name": selected_detail["name"],
            "title": selected_detail["title"],
            "description": selected_detail["description"],
            "slot": selected_detail["slot"],
            "replaceable": bool(selected_detail.get("replaceable", True)),
            "target": copy.deepcopy(selected_detail.get("target") or {}),
            "filter_values": copy.deepcopy(selected_detail.get("filter_values") or {}),
        },
        "defaults": defaults,
        "schema": schema,
        "fields": copy.deepcopy(schema.get("fields") or {}),
        "required_fields": copy.deepcopy(field_groups["required_fields"]),
        "optional_fields": copy.deepcopy(field_groups["optional_fields"]),
    }


def _infer_schema_from_value(value: Any) -> Dict[str, Any]:
    if isinstance(value, bool):
        return {"type": "boolean"}
    if isinstance(value, int) and not isinstance(value, bool):
        return {"type": "integer"}
    if isinstance(value, float):
        return {"type": "number"}
    if isinstance(value, dict):
        return {
            "type": "object",
            "fields": {str(key): _infer_schema_from_value(item) for key, item in value.items()},
        }
    if isinstance(value, list):
        item_schema = {"type": "string", "nullable": True}
        for item in value:
            if item is None:
                continue
            item_schema = _infer_schema_from_value(item)
            break
        return {
            "type": "array",
            "items": item_schema,
        }
    if value is None:
        return {"type": "string", "nullable": True}
    return {"type": "string"}


def _build_compiled_ui_form_payload(
    selected_detail: Dict[str, Any],
    *,
    project_dir: Optional[str],
    preserve_environment_sections: bool,
) -> Optional[Dict[str, Any]]:
    project_dir_text = str(project_dir or "").strip()
    if not project_dir_text:
        return None

    from src.application.services.config_service import ConfigService

    compiled_defaults = ConfigService().materialize_ui_template_config(
        project_dir_text,
        selected_detail.get("slot"),
        selected_detail.get("default_config") or {},
        preserve_environment_sections=preserve_environment_sections,
    )
    compiled_schema = _infer_schema_from_value(compiled_defaults)
    return _build_ui_form_payload(
        selected_detail,
        defaults_override=compiled_defaults,
        schema_override=compiled_schema,
    )
