from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from src.config_runtime import deep_merge_dicts, resolve_config_path, resolve_config_references
from src.util.yaml_util import load_config_to_dict


FILTERABLE_TEMPLATE_PATHS = (
    "algorithm",
    "framework",
    "policy",
    "multi_agent_env",
    "training_agent_key",
    "rllib.multi_agent.enabled",
    "rllib.multi_agent.shared_policy",
    "rllib.multi_agent.count_steps_by",
)
_MISSING = object()


def _format_range(range_spec: Dict[str, Any]) -> str:
    if not isinstance(range_spec, dict):
        return "unbounded"
    kind = str(range_spec.get("kind", "unbounded")).strip().lower()
    if kind == "unbounded":
        return "unbounded"
    if kind != "interval":
        return kind

    lower = "-inf" if range_spec.get("minimum") is None else str(range_spec.get("minimum"))
    upper = "+inf" if range_spec.get("maximum") is None else str(range_spec.get("maximum"))
    left = "[" if bool(range_spec.get("minimum_inclusive", True)) else "("
    right = "]" if bool(range_spec.get("maximum_inclusive", True)) else ")"
    return f"{left}{lower}, {upper}{right}"


def _format_path_spec(path_spec: Dict[str, Any]) -> str:
    if not isinstance(path_spec, dict):
        return "unspecified"
    path_kind = str(path_spec.get("path_kind", "either")).strip().lower()
    cardinality = str(path_spec.get("cardinality", "one")).strip().lower()

    kind_label = {
        "file": "file",
        "directory": "directory",
        "either": "file_or_directory",
    }.get(path_kind, path_kind or "file_or_directory")
    count_label = {
        "one": "single",
        "many": "multiple",
        "one_or_many": "single_or_multiple",
    }.get(cardinality, cardinality or "single")
    return f"{count_label}:{kind_label}"


def normalize_schema_node(node: Any) -> Any:
    if not isinstance(node, dict):
        return copy.deepcopy(node)

    normalized = copy.deepcopy(node)
    if "type" not in normalized:
        if "fields" in normalized:
            normalized["type"] = "object"
        elif "items" in normalized:
            normalized["type"] = "array"

    if "range" in normalized and isinstance(normalized["range"], dict):
        normalized["range_display"] = _format_range(normalized["range"])

    if "path_spec" in normalized and isinstance(normalized["path_spec"], dict):
        normalized["path_spec_display"] = _format_path_spec(normalized["path_spec"])

    if isinstance(normalized.get("fields"), dict):
        normalized["fields"] = {
            str(key): normalize_schema_node(value) for key, value in normalized["fields"].items()
        }

    if isinstance(normalized.get("items"), dict):
        normalized["items"] = normalize_schema_node(normalized["items"])

    additional_properties = normalized.get("additional_properties")
    if isinstance(additional_properties, dict):
        normalized["additional_properties"] = normalize_schema_node(additional_properties)

    return normalized


def _schema_allows_null(node: Dict[str, Any]) -> bool:
    if not isinstance(node, dict):
        return False
    if bool(node.get("nullable")):
        return True
    node_type = node.get("type")
    if isinstance(node_type, list) and "null" in node_type:
        return True
    enum_values = node.get("enum")
    if isinstance(enum_values, list) and any(value is None for value in enum_values):
        return True
    return False


def _annotate_schema_node_for_ui(node: Any, default_value: Any = _MISSING, *, path: str = "") -> Any:
    normalized = normalize_schema_node(node)
    if not isinstance(normalized, dict):
        return normalized

    annotated = copy.deepcopy(normalized)
    nullable = _schema_allows_null(annotated)
    has_default = default_value is not _MISSING

    if path:
        annotated["path"] = path
        annotated["nullable"] = nullable
        annotated["has_default"] = has_default
        annotated["required"] = not has_default and not nullable

    if isinstance(annotated.get("fields"), dict):
        annotated_fields = {}
        for key, child in annotated["fields"].items():
            child_default = _MISSING
            if isinstance(default_value, dict) and key in default_value:
                child_default = default_value[key]
            child_path = f"{path}.{key}" if path else str(key)
            annotated_fields[key] = _annotate_schema_node_for_ui(child, child_default, path=child_path)
        annotated["fields"] = annotated_fields

    if isinstance(annotated.get("items"), dict):
        item_default = _MISSING
        if isinstance(default_value, list) and default_value:
            item_default = default_value[0]
        item_path = f"{path}[]" if path else "[]"
        annotated["items"] = _annotate_schema_node_for_ui(annotated["items"], item_default, path=item_path)

    additional_properties = annotated.get("additional_properties")
    if isinstance(additional_properties, dict):
        ap_path = f"{path}.*" if path else "*"
        annotated["additional_properties"] = _annotate_schema_node_for_ui(
            additional_properties,
            _MISSING,
            path=ap_path,
        )

    return annotated


def annotate_schema_for_ui(schema: Dict[str, Any], defaults: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return _annotate_schema_node_for_ui(schema or {}, defaults if isinstance(defaults, dict) else _MISSING)


def split_ui_fields(schema: Dict[str, Any]) -> Dict[str, Any]:
    required_fields = []
    optional_fields = []

    def _visit(node: Any) -> None:
        if not isinstance(node, dict):
            return
        path = str(node.get("path") or "").strip()
        if path:
            item = {
                "path": path,
                "type": node.get("type"),
                "required": bool(node.get("required", False)),
                "nullable": bool(node.get("nullable", False)),
                "has_default": bool(node.get("has_default", False)),
            }
            if item["required"]:
                required_fields.append(item)
            else:
                optional_fields.append(item)

        for child in (node.get("fields") or {}).values():
            _visit(child)
        if isinstance(node.get("items"), dict):
            _visit(node["items"])
        if isinstance(node.get("additional_properties"), dict):
            _visit(node["additional_properties"])

    _visit(schema)
    return {
        "required_fields": required_fields,
        "optional_fields": optional_fields,
    }


def load_template_fragment(template: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(template.get("config_fragment"), dict):
        fragment = copy.deepcopy(template["config_fragment"])
    elif isinstance(template.get("config_fragment_path"), str):
        fragment = load_config_to_dict(resolve_config_path(str(template["config_fragment_path"]))) or {}
    elif isinstance(template.get("example_config"), dict):
        fragment = copy.deepcopy(template["example_config"])
    elif isinstance(template.get("example_config_path"), str):
        fragment = load_config_to_dict(resolve_config_path(str(template["example_config_path"]))) or {}
    else:
        fragment = {}
    return resolve_config_references(fragment)


def extract_template_target(template: Dict[str, Any], fragment: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    config = fragment if isinstance(fragment, dict) else load_template_fragment(template)
    target = {
        "module": config.get("module"),
        "class": config.get("class"),
        "name": config.get("name"),
        "algorithm": config.get("algorithm"),
    }
    component_name = target.get("class") or target.get("name")
    target["component"] = component_name
    return target


def _get_path_value(data: Dict[str, Any], dotted_path: str) -> Any:
    current: Any = data
    for part in str(dotted_path).split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def extract_filter_values(fragment: Dict[str, Any]) -> Dict[str, Any]:
    values: Dict[str, Any] = {}
    for path in FILTERABLE_TEMPLATE_PATHS:
        value = _get_path_value(fragment, path)
        if isinstance(value, (str, int, float, bool)) or value is None:
            if value is not None:
                values[path] = value
    return values


def summarize_template(template: Dict[str, Any], template_name: Optional[str] = None) -> Dict[str, Any]:
    fragment = load_template_fragment(template)
    slot = str(template.get("slot") or "").strip().lower()
    return {
        "name": str(template_name or template.get("name") or "").strip(),
        "title": str(template.get("title") or template_name or template.get("name") or "").strip(),
        "description": str(template.get("description") or "").strip(),
        "slot": slot,
        "replaceable": bool(template.get("replaceable", slot != "storage")),
        "tags": copy.deepcopy(template.get("tags") or []),
        "tasks": copy.deepcopy(template.get("tasks") or []),
        "target": extract_template_target(template, fragment),
        "filter_values": extract_filter_values(fragment),
        "source_path": template.get("_source_path"),
        "source_type": template.get("_source_type"),
    }


def describe_template(
    template: Dict[str, Any],
    *,
    template_name: Optional[str] = None,
    include_config: bool = True,
) -> Dict[str, Any]:
    fragment = load_template_fragment(template)
    result = {
        **summarize_template(template, template_name=template_name),
        "schema": normalize_schema_node(template.get("schema") or {}),
    }
    if include_config:
        result["default_config"] = fragment
    return result


def build_template_config(template: Dict[str, Any], *, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return resolve_config_references(deep_merge_dicts(load_template_fragment(template), copy.deepcopy(overrides or {})))


def matches_component(
    template: Dict[str, Any],
    *,
    slot: Optional[str] = None,
    module: Optional[str] = None,
    class_name: Optional[str] = None,
    component_name: Optional[str] = None,
    algorithm: Optional[str] = None,
    replaceable: Optional[bool] = None,
) -> bool:
    summary = summarize_template(template)
    target = summary.get("target", {})

    if slot and str(summary.get("slot") or "").strip().lower() != str(slot).strip().lower():
        return False
    if replaceable is not None and bool(summary.get("replaceable")) != bool(replaceable):
        return False
    if module and str(target.get("module") or "").strip() != str(module).strip():
        return False
    if algorithm and str(target.get("algorithm") or "").strip() != str(algorithm).strip():
        return False

    normalized_class = str(class_name or "").strip()
    normalized_component = str(component_name or "").strip()
    target_class = str(target.get("class") or "").strip()
    target_name = str(target.get("name") or "").strip()
    fallback_component = str(target.get("component") or "").strip()

    if normalized_class and normalized_class not in {target_class, target_name, fallback_component}:
        return False
    if normalized_component and normalized_component not in {target_name, target_class, fallback_component}:
        return False
    return True
