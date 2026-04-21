from __future__ import annotations

import threading

import src.service.ray_jobs_api as ray_jobs_api
import src.service.ray_job_manager as ray_job_manager


def test_get_job_service_client_uses_jobs_api_backend_for_ray_client_addresses(monkeypatch):
    init_calls = []
    actor_calls = []
    jobs_api_calls = []

    class _DummyJobsClient:
        def __init__(self, *, ray_address, config=None):
            jobs_api_calls.append({"ray_address": ray_address, "config": config})
            self.ray_address = ray_address
            self.config = config
            self.uses_detached_manager = False

    monkeypatch.setattr(ray_job_manager.rm, "init_ray_connect", lambda **kwargs: init_calls.append(kwargs))
    monkeypatch.setattr(ray_job_manager, "_get_or_create_manager_actor", lambda **kwargs: actor_calls.append(kwargs))
    monkeypatch.setattr(ray_jobs_api, "RayJobsAPIClient", _DummyJobsClient)

    client = ray_job_manager.get_job_service_client(
        ray_address="ray://192.0.2.1:10001",
        config={"ray": {"address": "ray://192.0.2.1:10001"}},
    )

    assert isinstance(client, _DummyJobsClient)
    assert jobs_api_calls == [
        {
            "ray_address": "ray://192.0.2.1:10001",
            "config": {"ray": {"address": "ray://192.0.2.1:10001"}},
        }
    ]
    assert init_calls == []
    assert actor_calls == []


def test_get_job_service_client_preserves_context_manager_for_non_main_thread(monkeypatch):
    sentinel_manager = object()
    sentinel_context = object()

    monkeypatch.setattr(ray_job_manager.rm, "init_ray_connect", lambda **kwargs: sentinel_context)
    monkeypatch.setattr(ray_job_manager, "_get_or_create_manager_actor", lambda **kwargs: sentinel_manager)
    monkeypatch.setattr(threading, "current_thread", lambda: object())
    monkeypatch.setattr(threading, "main_thread", lambda: object())

    client = ray_job_manager.get_job_service_client(
        ray_address="192.0.2.1:6379",
        config={"ray": {"address": "192.0.2.1:6379"}},
    )

    assert client.manager is sentinel_manager
    assert client.ray_context is sentinel_context


def test_ray_jobs_api_client_derives_dashboard_url_from_ray_address():
    assert ray_jobs_api._derive_dashboard_url(
        "ray://192.0.2.1:10001",
        {"ray": {"address": "ray://192.0.2.1:10001"}},
    ) == "http://192.0.2.1:8265"


def test_ray_jobs_api_client_derives_dashboard_url_from_local_dashboard_config():
    assert ray_jobs_api._derive_dashboard_url(
        None,
        {
            "ray": {
                "local": {
                    "dashboard_host": "127.0.0.1",
                    "dashboard_port": 8265,
                }
            }
        },
    ) == "http://127.0.0.1:8265"


def test_get_job_service_client_uses_jobs_api_backend_for_local_dashboard_config(monkeypatch):
    init_calls = []
    actor_calls = []
    jobs_api_calls = []

    class _DummyJobsClient:
        def __init__(self, *, ray_address, config=None):
            jobs_api_calls.append({"ray_address": ray_address, "config": config})
            self.ray_address = ray_address
            self.config = config
            self.uses_detached_manager = False

    config = {
        "ray": {
            "address": None,
            "job_submission_backend": "jobs_api",
            "local": {
                "dashboard_host": "127.0.0.1",
                "dashboard_port": 8265,
            },
        }
    }

    monkeypatch.setattr(ray_job_manager.rm, "init_ray_connect", lambda **kwargs: init_calls.append(kwargs))
    monkeypatch.setattr(ray_job_manager, "_get_or_create_manager_actor", lambda **kwargs: actor_calls.append(kwargs))
    monkeypatch.setattr(ray_jobs_api, "RayJobsAPIClient", _DummyJobsClient)

    client = ray_job_manager.get_job_service_client(ray_address=None, config=config)

    assert isinstance(client, _DummyJobsClient)
    assert jobs_api_calls == [{"ray_address": "", "config": config}]
    assert init_calls == []
    assert actor_calls == []


def test_manager_connection_config_strips_runtime_specific_payloads():
    payload = ray_job_manager._manager_connection_config(
        {
            "ray": {"address": "ray://192.0.2.1:10001"},
            "artifact_storage": {"backend": "filesystem"},
            "job_store": {"backend": "filesystem"},
            "runtime_extensions": {"workspaces": [{"uri": "file:///tmp/project"}]},
            "__prepared_job_config__": {"runtime_extensions": {"resolved_workspaces": [{"local_path": "/tmp/cache"}]}},
            "training": {"algorithm": "PPO"},
        }
    )

    assert payload == {
        "ray": {"address": "ray://192.0.2.1:10001"},
        "artifact_storage": {"backend": "filesystem"},
        "job_store": {"backend": "filesystem"},
    }


def test_get_job_service_client_uses_stripped_manager_connection_config(monkeypatch):
    sentinel_manager = object()
    sentinel_context = object()
    recorded = {}

    def _fake_init_ray_connect(**kwargs):
        recorded["init"] = kwargs
        return sentinel_context

    def _fake_get_or_create_manager_actor(**kwargs):
        recorded["actor"] = kwargs
        return sentinel_manager

    monkeypatch.setattr(ray_job_manager.rm, "init_ray_connect", _fake_init_ray_connect)
    monkeypatch.setattr(ray_job_manager, "_get_or_create_manager_actor", _fake_get_or_create_manager_actor)

    full_config = {
        "ray": {"address": "192.0.2.1:6379"},
        "artifact_storage": {"backend": "filesystem"},
        "job_store": {"backend": "filesystem"},
        "runtime_extensions": {"workspaces": [{"uri": "file:///tmp/project"}]},
        "__prepared_job_config__": {"runtime_extensions": {"resolved_workspaces": [{"local_path": "/tmp/cache"}]}},
    }

    client = ray_job_manager.get_job_service_client(
        ray_address="192.0.2.1:6379",
        config=full_config,
    )

    expected_manager_config = {
        "ray": {"address": "192.0.2.1:6379"},
        "artifact_storage": {"backend": "filesystem"},
        "job_store": {"backend": "filesystem"},
    }
    assert client.manager is sentinel_manager
    assert recorded["init"]["config"] == expected_manager_config
    assert recorded["actor"]["config"] == expected_manager_config


def test_prepare_job_config_rematerializes_missing_resolved_workspace_paths(monkeypatch):
    submitted_config = {
        "task": "train",
        "runtime_extensions": {
            "workspaces": [
                {
                    "name": "demo",
                    "uri": "file:///tmp/demo-project",
                    "python_paths": ["src"],
                    "runtime_env": {"working_dir": True, "py_modules": False},
                }
            ]
        },
    }
    prepared_override = {
        "task": "train",
        "runtime_extensions": {
            "workspaces": [
                {
                    "name": "demo",
                    "uri": "file:///tmp/demo-project",
                    "python_paths": ["src"],
                    "runtime_env": {"working_dir": True, "py_modules": False},
                }
            ],
            "resolved_workspaces": [
                {
                    "name": "demo",
                    "local_path": "/nonexistent/client/workspace",
                    "python_paths": ["/nonexistent/client/workspace/src"],
                    "runtime_env": {"working_dir": True, "py_modules": False},
                }
            ],
        },
    }
    prepared_remote = {
        "task": "train",
        "job_id": "job-001",
        "runtime_extensions": {
            "resolved_workspaces": [
                {
                    "name": "demo",
                    "local_path": "/tmp/remote/workspace",
                    "python_paths": ["/tmp/remote/workspace/src"],
                    "runtime_env": {"working_dir": True, "py_modules": False},
                }
            ]
        },
    }

    monkeypatch.setattr(
        ray_job_manager,
        "_entry_service_api",
        lambda: {
            "prepare_runtime_config": lambda cfg: prepared_remote | {"job_id": cfg["job_id"]},
            "build_experiment_config_record": lambda submitted_config, prepared_config=None: {
                "submitted_config": submitted_config,
                "effective_config": prepared_config or {},
                "resolved_runtime": {},
            },
        },
    )

    normalized = ray_job_manager._prepare_job_config(
        submitted_config,
        "job-001",
        prepared_config=prepared_override,
    )

    assert normalized["job_id"] == "job-001"
    assert normalized["runtime_extensions"]["resolved_workspaces"][0]["local_path"] == "/tmp/remote/workspace"
