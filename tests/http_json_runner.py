from __future__ import annotations

import copy
import json
import re
import socket
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator

import requests
import uvicorn

import src.http_service as http_service


_MISSING = object()
_TEMPLATE_PATTERN = re.compile(r"{{\s*([^{}]+?)\s*}}")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _deep_merge(base: Any, override: Any) -> Any:
    if isinstance(base, dict) and isinstance(override, dict):
        merged = copy.deepcopy(base)
        for key, value in override.items():
            if key in merged:
                merged[key] = _deep_merge(merged[key], value)
            else:
                merged[key] = copy.deepcopy(value)
        return merged
    if isinstance(override, list):
        return copy.deepcopy(override)
    return copy.deepcopy(override)


def _lookup_path(data: Any, path: str) -> Any:
    current = data
    for part in path.split("."):
        if isinstance(current, dict):
            if part not in current:
                return _MISSING
            current = current[part]
            continue
        if isinstance(current, list):
            try:
                index = int(part)
            except ValueError:
                return _MISSING
            if index < 0 or index >= len(current):
                return _MISSING
            current = current[index]
            continue
        return _MISSING
    return current


def _resolve_json_file(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _resolve_templates(value: Any, base_dir: Path) -> Any:
    if isinstance(value, list):
        return [_resolve_templates(item, base_dir) for item in value]

    if not isinstance(value, dict):
        return copy.deepcopy(value)

    template_ref = value.get("template")
    if isinstance(template_ref, str):
        template_path = Path(template_ref)
        if not template_path.is_absolute():
            template_path = (base_dir / template_ref).resolve()
        template_data = _resolve_templates(_resolve_json_file(template_path), template_path.parent)
        override = {key: _resolve_templates(item, base_dir) for key, item in value.items() if key != "template"}
        return _deep_merge(template_data, override)

    return {key: _resolve_templates(item, base_dir) for key, item in value.items()}


def load_http_json_case(path: Path) -> Dict[str, Any]:
    case_data = _resolve_templates(_resolve_json_file(path), path.parent)
    if not isinstance(case_data, dict):
        raise TypeError(f"case file must resolve to dict, got {type(case_data)!r}")
    return case_data


def _render_string(value: str, context: Dict[str, Any]) -> Any:
    match = _TEMPLATE_PATTERN.fullmatch(value)
    if match:
        resolved = _lookup_path(context, match.group(1))
        if resolved is _MISSING:
            raise KeyError(f"missing context variable: {match.group(1)}")
        return copy.deepcopy(resolved)

    def _replace(item: re.Match[str]) -> str:
        resolved = _lookup_path(context, item.group(1))
        if resolved is _MISSING:
            raise KeyError(f"missing context variable: {item.group(1)}")
        return str(resolved)

    return _TEMPLATE_PATTERN.sub(_replace, value)


def render_case_value(value: Any, context: Dict[str, Any]) -> Any:
    if isinstance(value, str):
        return _render_string(value, context)
    if isinstance(value, list):
        return [render_case_value(item, context) for item in value]
    if isinstance(value, dict):
        return {key: render_case_value(item, context) for key, item in value.items()}
    return copy.deepcopy(value)


def build_requests_session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False
    return session


class _ThreadedUvicornServer(uvicorn.Server):
    def install_signal_handlers(self) -> None:  # pragma: no cover
        return None


@contextmanager
def run_http_service(app, *, host: str = "127.0.0.1", port: int | None = None) -> Iterator[str]:
    chosen_port = int(port or _find_free_port())
    base_url = f"http://{host}:{chosen_port}"
    if app is http_service.app:
        http_service._JOB_CLIENT_CACHE.clear()
        try:
            http_service._job_client().warmup()
        except Exception:
            pass
    config = uvicorn.Config(app=app, host=host, port=chosen_port, log_level="warning")
    server = _ThreadedUvicornServer(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    session = build_requests_session()
    deadline = time.time() + 30.0
    last_error: Exception | None = None
    try:
        while time.time() < deadline:
            try:
                response = session.get(f"{base_url}/health", timeout=1.0)
                if response.status_code == 200:
                    yield base_url
                    return
            except requests.RequestException as exc:  # pragma: no cover - timing sensitive.
                last_error = exc
            time.sleep(0.2)
        raise AssertionError(f"HTTP service did not become ready: {last_error}")
    finally:
        server.should_exit = True
        thread.join(timeout=10.0)
        session.close()


class HttpJsonCaseRunner:
    def __init__(self, *, base_url: str, session: requests.Session, context: Dict[str, Any]):
        self.base_url = base_url.rstrip("/")
        self.session = session
        self.context = context

    def run_case(self, case: Dict[str, Any]) -> None:
        steps = case.get("steps")
        if not isinstance(steps, list) or not steps:
            raise ValueError("case must define non-empty steps list")
        self.context.setdefault("case_name", case.get("name", "unnamed_case"))
        for index, step in enumerate(steps):
            self._run_step(index=index, step=step)

    def _run_step(self, *, index: int, step: Dict[str, Any]) -> None:
        if "when" in step:
            should_run = render_case_value(step["when"], self.context)
            if not bool(should_run):
                return

        action = str(step.get("action", "request"))
        if action == "request":
            self._run_request_step(step)
            return
        if action == "request_expect_error":
            self._run_request_expect_error_step(step)
            return
        if action == "poll":
            self._run_poll_step(step)
            return
        if action == "sleep":
            seconds = float(render_case_value(step.get("seconds", 0.0), self.context))
            time.sleep(seconds)
            return
        if action == "assert_path_exists":
            rendered_path = render_case_value(step["path"], self.context)
            assert Path(str(rendered_path)).exists(), f"path does not exist: {rendered_path}"
            return
        raise ValueError(f"unsupported step action at index {index}: {action}")

    def _send_request(self, request_spec: Dict[str, Any]) -> requests.Response:
        rendered = render_case_value(request_spec, self.context)
        method = str(rendered.get("method", "GET")).upper()
        path = rendered.get("path")
        url = rendered.get("url") or f"{self.base_url}{path}"
        timeout = float(rendered.get("timeout", 120.0))
        kwargs: Dict[str, Any] = {}
        for key in ("params", "headers", "json", "data"):
            if key in rendered:
                kwargs[key] = rendered[key]
        return self.session.request(method, url, timeout=timeout, **kwargs)

    def _parse_json(self, response: requests.Response) -> Any:
        if not response.text.strip():
            return None
        content_type = response.headers.get("content-type", "")
        if "json" not in content_type.lower() and not response.text.lstrip().startswith(("{", "[")):
            return None
        return response.json()

    def _assert_expectations(self, response: requests.Response, response_json: Any, expect: Dict[str, Any]) -> None:
        rendered_expect = render_case_value(expect, self.context)

        if "status_code" in rendered_expect:
            assert response.status_code == int(rendered_expect["status_code"]), response.text

        if "text_contains" in rendered_expect:
            for text in rendered_expect["text_contains"]:
                assert str(text) in response.text, response.text

        if response_json is None:
            if any(key in rendered_expect for key in ("json_equals", "json_in", "json_gte", "exists", "absent")):
                raise AssertionError("response did not contain JSON content")
            return

        for path, expected in rendered_expect.get("json_equals", {}).items():
            actual = _lookup_path(response_json, path)
            assert actual is not _MISSING, f"json path missing: {path}"
            assert actual == expected, f"{path}: expected {expected!r}, got {actual!r}"

        for path, candidates in rendered_expect.get("json_in", {}).items():
            actual = _lookup_path(response_json, path)
            assert actual is not _MISSING, f"json path missing: {path}"
            assert actual in candidates, f"{path}: expected one of {candidates!r}, got {actual!r}"

        for path, minimum in rendered_expect.get("json_gte", {}).items():
            actual = _lookup_path(response_json, path)
            assert actual is not _MISSING, f"json path missing: {path}"
            assert float(actual) >= float(minimum), f"{path}: expected >= {minimum!r}, got {actual!r}"

        for path in rendered_expect.get("exists", []):
            actual = _lookup_path(response_json, path)
            assert actual is not _MISSING, f"json path missing: {path}"
            assert actual is not None, f"json path is null: {path}"

        for path in rendered_expect.get("absent", []):
            actual = _lookup_path(response_json, path)
            assert actual is _MISSING or actual is None, f"json path should be absent/null: {path}"

    def _apply_capture(self, response_json: Any, capture: Dict[str, str]) -> None:
        if response_json is None:
            raise AssertionError("capture requires JSON response")
        for name, path in capture.items():
            value = _lookup_path(response_json, path)
            assert value is not _MISSING, f"capture path missing: {path}"
            self.context[name] = copy.deepcopy(value)

    def _run_request_step(self, step: Dict[str, Any]) -> None:
        response = self._send_request(step["request"])
        response_json = self._parse_json(response)
        if "expect" in step:
            self._assert_expectations(response, response_json, step["expect"])
        if "capture" in step:
            self._apply_capture(response_json, step["capture"])

    def _run_request_expect_error_step(self, step: Dict[str, Any]) -> None:
        try:
            self._send_request(step["request"])
        except requests.RequestException as exc:
            self._assert_expected_error(exc, step.get("expect_error", {}))
            capture = step.get("capture", {})
            if isinstance(capture, dict):
                if capture.get("error_type"):
                    self.context[capture["error_type"]] = type(exc).__name__
                if capture.get("error_message"):
                    self.context[capture["error_message"]] = str(exc)
            return
        raise AssertionError("expected request exception but request completed successfully")

    def _assert_expected_error(self, exc: Exception, expect_error: Dict[str, Any]) -> None:
        rendered_expect = render_case_value(expect_error or {}, self.context)
        expected_type = rendered_expect.get("type")
        if expected_type:
            actual_type = type(exc).__name__
            assert actual_type == str(expected_type), f"expected error type {expected_type!r}, got {actual_type!r}"
        for text in rendered_expect.get("message_contains", []):
            assert str(text) in str(exc), f"expected error message to contain {text!r}, got {exc!r}"

    def _run_poll_step(self, step: Dict[str, Any]) -> None:
        request_spec = step["request"]
        until = render_case_value(step.get("until", {}), self.context)
        timeout = float(render_case_value(step.get("timeout", 30.0), self.context))
        interval = float(render_case_value(step.get("interval", 0.2), self.context))
        deadline = time.time() + timeout
        last_response: requests.Response | None = None
        last_json: Any = None

        while time.time() < deadline:
            last_response = self._send_request(request_spec)
            last_json = self._parse_json(last_response)
            if last_json is not None and self._poll_condition_satisfied(last_json, until):
                break
            time.sleep(interval)
        else:
            raise TimeoutError(f"poll step timed out after {timeout}s; last_response={getattr(last_response, 'text', None)}")

        if last_response is None:
            raise AssertionError("poll step did not execute request")
        if "expect" in step:
            self._assert_expectations(last_response, last_json, step["expect"])
        if "capture" in step:
            self._apply_capture(last_json, step["capture"])

    def _poll_condition_satisfied(self, response_json: Any, condition: Dict[str, Any]) -> bool:
        path = condition.get("path")
        if not isinstance(path, str):
            raise ValueError("poll condition requires string 'path'")
        actual = _lookup_path(response_json, path)
        if actual is _MISSING:
            return False
        if "equals" in condition:
            return actual == condition["equals"]
        if "in" in condition:
            return actual in condition["in"]
        raise ValueError("poll condition requires 'equals' or 'in'")
