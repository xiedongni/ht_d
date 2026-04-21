from __future__ import annotations

import copy
import itertools
import math
from decimal import Decimal
from typing import Any, Dict, List, Sequence


class SweepSpecError(ValueError):
    pass


_SWEEP_VALUES_EXAMPLE = "{kind: values, values: [200000, 400000]}"
_SWEEP_RANGE_EXAMPLE = "{kind: range, start: 0.0001, stop: 0.0003, step: 0.0001}"


def _coerce_decimal(value: Any) -> Decimal:
    return Decimal(str(value))


def _range_values(spec: Dict[str, Any]) -> List[Any]:
    if "start" not in spec or "stop" not in spec:
        raise SweepSpecError("range sweep spec must define 'start' and 'stop'")
    start = spec.get("start")
    stop = spec.get("stop")
    step = spec.get("step", 1)
    if step in {None, 0, 0.0}:
        raise SweepSpecError("range sweep spec must define a non-zero 'step'")

    integer_range = all(isinstance(value, int) and not isinstance(value, bool) for value in (start, stop, step))
    if integer_range:
        if step > 0:
            if start > stop:
                return []
            return list(range(start, stop + 1, step))
        if start < stop:
            return []
        return list(range(start, stop - 1, step))

    start_decimal = _coerce_decimal(start)
    stop_decimal = _coerce_decimal(stop)
    step_decimal = _coerce_decimal(step)
    if step_decimal == 0:
        raise SweepSpecError("range sweep spec must define a non-zero 'step'")

    values: List[Any] = []
    current = start_decimal
    epsilon = Decimal("1e-12")
    if step_decimal > 0:
        while current <= stop_decimal + epsilon:
            values.append(float(current))
            current += step_decimal
    else:
        while current >= stop_decimal - epsilon:
            values.append(float(current))
            current += step_decimal
    return values


def _values_from_descriptor(spec: Dict[str, Any]) -> Sequence[Any]:
    kind = str(spec.get("kind", "")).strip().lower()
    if not kind:
        raise SweepSpecError(
            "each experiment.sweep item must be an explicit descriptor with 'kind'; "
            f"for example {_SWEEP_VALUES_EXAMPLE} or {_SWEEP_RANGE_EXAMPLE}"
        )
    if kind in {"values", "list", "discrete"}:
        values = spec.get("values")
        if not isinstance(values, list):
            raise SweepSpecError(
                "values sweep spec must define a 'values' list; "
                f"for example {_SWEEP_VALUES_EXAMPLE}"
            )
        return values
    if kind in {"range", "iterator"}:
        return _range_values(spec)
    raise SweepSpecError(
        "explicit sweep kind must be one of: values, range, iterator; "
        f"for example {_SWEEP_VALUES_EXAMPLE}"
    )


def _normalize_dimension(path: Any, spec: Any) -> Dict[str, Any]:
    path_text = str(path or "").strip()
    if not path_text:
        raise SweepSpecError("sweep path cannot be empty")

    if isinstance(spec, list):
        raise SweepSpecError(
            "list-style sweep specs are no longer supported; "
            f"use an explicit descriptor such as {_SWEEP_VALUES_EXAMPLE}"
        )
    if not isinstance(spec, dict):
        raise SweepSpecError(
            "each experiment.sweep item must be an explicit descriptor mapping; "
            f"for example {_SWEEP_VALUES_EXAMPLE}"
        )
    if "sweep" in spec:
        raise SweepSpecError(
            "nested 'sweep' wrappers are no longer supported; "
            "write the descriptor directly under the config path, "
            f"for example {_SWEEP_VALUES_EXAMPLE}"
        )
    descriptor = spec
    values = _values_from_descriptor(descriptor)

    normalized_values = [copy.deepcopy(item) for item in values]
    if not normalized_values:
        raise SweepSpecError("sweep dimension resolved to zero candidate values")

    return {
        "path": path_text,
        "segments": path_text.split("."),
        "values": normalized_values,
        "count": len(normalized_values),
    }


def normalize_sweep_spec(raw_sweep: Any) -> List[Dict[str, Any]]:
    if raw_sweep is None:
        return []
    if isinstance(raw_sweep, dict) and not raw_sweep:
        return []
    if not isinstance(raw_sweep, dict):
        raise SweepSpecError("experiment.sweep must be a mapping of config paths to sweep specs")
    dimensions: List[Dict[str, Any]] = []
    for path, spec in raw_sweep.items():
        dimensions.append(_normalize_dimension(path, spec))
    return dimensions


def _set_nested_value(root: Dict[str, Any], segments: Sequence[str], value: Any) -> None:
    current: Dict[str, Any] = root
    for segment in segments[:-1]:
        existing = current.get(segment)
        if existing is None:
            existing = {}
            current[segment] = existing
        if not isinstance(existing, dict):
            raise SweepSpecError(
                f"sweep path '{'.'.join(segments)}' cannot descend into non-mapping segment '{segment}'"
            )
        current = existing
    current[segments[-1]] = copy.deepcopy(value)


def _display_value(value: Any) -> str:
    if isinstance(value, float):
        if math.isfinite(value):
            return f"{value:.12g}"
        return str(value)
    return str(value)


def expand_configs(
    submitted_config: Dict[str, Any],
    effective_config: Dict[str, Any],
    raw_sweep: Any,
) -> Dict[str, Any]:
    dimensions = normalize_sweep_spec(raw_sweep)
    if not dimensions:
        return {
            "dimensions": [],
            "variants": [],
            "variant_count": 0,
        }

    variants: List[Dict[str, Any]] = []
    products = itertools.product(*(dimension["values"] for dimension in dimensions))
    for variant_index, combination in enumerate(products):
        submitted_variant = copy.deepcopy(submitted_config)
        effective_variant = copy.deepcopy(effective_config)
        sweep_values: Dict[str, Any] = {}
        labels: List[str] = []
        for dimension, value in zip(dimensions, combination):
            _set_nested_value(submitted_variant, dimension["segments"], value)
            _set_nested_value(effective_variant, dimension["segments"], value)
            sweep_values[dimension["path"]] = copy.deepcopy(value)
            labels.append(f"{dimension['path']}={_display_value(value)}")
        variants.append(
            {
                "variant_index": variant_index,
                "variant_name": ",".join(labels),
                "sweep_values": sweep_values,
                "submitted_config": submitted_variant,
                "effective_config": effective_variant,
            }
        )

    return {
        "dimensions": [{"path": dimension["path"], "count": dimension["count"]} for dimension in dimensions],
        "variants": variants,
        "variant_count": len(variants),
    }
