from __future__ import annotations

from pathlib import Path

import src.ray_manager as rm
import ray


def _project_root_path() -> str:
    return rm.PROJECT_ROOT.as_posix().rstrip("/")


def _runtime_env_has_project_root(items) -> bool:
    project_root = _project_root_path()
    return any(str(item).rstrip("/") == project_root for item in items)


def _path_matches_project_root(value: str) -> bool:
    return str(value).rstrip("/") == _project_root_path()


def test_ensure_ray_client_runtime_env_pin_compatibility_patches_packaging_aliases(monkeypatch):
    config = {
        "ray": {
            "address": "ray://192.0.2.1:10001",
        }
    }

    monkeypatch.setattr(rm, "_RAY_CLIENT_RUNTIME_ENV_PIN_PATCHED", False)

    original_packaging_pin = rm.ray_packaging.pin_runtime_env_uri
    original_packaging_private_pin = rm.ray_packaging._pin_runtime_env_uri

    import ray.experimental.internal_kv as internal_kv
    import ray.util.client.api as client_api
    import ray.util.client.worker as client_worker

    original_internal_pin = internal_kv._pin_runtime_env_uri
    original_client_api_pin = client_api._ClientAPI._pin_runtime_env_uri
    original_client_worker_pin = client_worker.Worker.pin_runtime_env_uri
    try:
        patched = rm.ensure_ray_client_runtime_env_pin_compatibility(
            ray_address="ray://192.0.2.1:10001",
            config=config,
        )

        assert patched is True
        assert rm.ray_packaging.pin_runtime_env_uri is not original_packaging_pin
        assert rm.ray_packaging._pin_runtime_env_uri is not original_packaging_private_pin
        assert internal_kv._pin_runtime_env_uri is rm.ray_packaging._pin_runtime_env_uri
        assert client_api._ClientAPI._pin_runtime_env_uri is rm.ray_packaging._pin_runtime_env_uri
        assert client_worker.Worker.pin_runtime_env_uri is rm.ray_packaging._pin_runtime_env_uri
        assert rm.ray_packaging.pin_runtime_env_uri("gcs://demo.zip") is None
        assert rm.ray_packaging._pin_runtime_env_uri("gcs://demo.zip", expiration_s=60) is None
        assert internal_kv._pin_runtime_env_uri("gcs://demo.zip", expiration_s=60) is None
        assert client_api._ClientAPI._pin_runtime_env_uri(None, "gcs://demo.zip", 60) is None
    finally:
        monkeypatch.setattr(rm.ray_packaging, "pin_runtime_env_uri", original_packaging_pin)
        monkeypatch.setattr(rm.ray_packaging, "_pin_runtime_env_uri", original_packaging_private_pin)
        monkeypatch.setattr(internal_kv, "_pin_runtime_env_uri", original_internal_pin)
        monkeypatch.setattr(client_api._ClientAPI, "_pin_runtime_env_uri", original_client_api_pin)
        monkeypatch.setattr(client_worker.Worker, "pin_runtime_env_uri", original_client_worker_pin)
        monkeypatch.setattr(rm, "_RAY_CLIENT_RUNTIME_ENV_PIN_PATCHED", False)


def test_init_ray_connect_sets_grpc_fork_env_for_remote_ray_client(monkeypatch):
    monkeypatch.delenv("GRPC_ENABLE_FORK_SUPPORT", raising=False)
    monkeypatch.setattr(rm.ray, "is_initialized", lambda: False)
    monkeypatch.setattr(rm, "_current_gcs_address", lambda: None)
    monkeypatch.setattr(rm, "build_connection_runtime_env", lambda config, include_pip=False: {})
    monkeypatch.setattr(rm, "_runtime_env_signature", lambda config, include_pip=False: "sig-remote")
    monkeypatch.setattr(rm, "ensure_ray_client_runtime_env_pin_compatibility", lambda *args, **kwargs: True)

    captured = {}

    def _fake_init(*, address=None, **kwargs):
        captured["address"] = address
        captured["env"] = __import__("os").environ.get("GRPC_ENABLE_FORK_SUPPORT")
        captured["kwargs"] = kwargs
        return None

    monkeypatch.setattr(rm.ray, "init", _fake_init)

    rm.init_ray_connect("ray://192.0.2.1:10001", config={"ray": {"address": "ray://192.0.2.1:10001"}})

    assert captured["address"] == "ray://192.0.2.1:10001"
    assert captured["env"] == "0"


def test_init_ray_connect_clears_ray_client_mode_for_remote_ray_client(monkeypatch):
    monkeypatch.setenv("RAY_CLIENT_MODE", "0")
    monkeypatch.setattr(rm.ray, "is_initialized", lambda: False)
    monkeypatch.setattr(rm, "_current_gcs_address", lambda: None)
    monkeypatch.setattr(rm, "build_connection_runtime_env", lambda config, include_pip=False: {})
    monkeypatch.setattr(rm, "_runtime_env_signature", lambda config, include_pip=False: "sig-remote")
    monkeypatch.setattr(rm, "ensure_ray_client_runtime_env_pin_compatibility", lambda *args, **kwargs: True)

    captured = {}

    def _fake_init(*, address=None, **kwargs):
        captured["address"] = address
        captured["ray_client_mode"] = __import__("os").environ.get("RAY_CLIENT_MODE")
        captured["kwargs"] = kwargs
        return None

    monkeypatch.setattr(rm.ray, "init", _fake_init)

    rm.init_ray_connect("ray://192.0.2.1:10001", config={"ray": {"address": "ray://192.0.2.1:10001"}})

    assert captured["address"] == "ray://192.0.2.1:10001"
    assert captured["ray_client_mode"] is None


def test_init_ray_connect_skips_runtime_env_for_jobs_api_in_cluster(monkeypatch):
    monkeypatch.setattr(rm.ray, "is_initialized", lambda: False)
    monkeypatch.setattr(rm, "_current_gcs_address", lambda: None)
    monkeypatch.setattr(rm, "ensure_ray_client_runtime_env_pin_compatibility", lambda *args, **kwargs: True)

    captured = {}

    def _fake_init(*, address=None, **kwargs):
        captured["address"] = address
        captured["kwargs"] = kwargs
        return None

    monkeypatch.setattr(rm.ray, "init", _fake_init)

    rm.init_ray_connect(
        "auto",
        config={"ray": {"address": "auto", "jobs_api_in_cluster": True}},
    )

    assert captured["address"] == "auto"
    assert captured["kwargs"]["runtime_env"] == {}


def test_build_runtime_env_keeps_connection_env_light_for_ray_client():
    config = {
        "ray": {
            "address": "ray://127.0.0.1:10001",
            "include_default_service_pip": False,
            "pip": ["gymnasium==1.2.3"],
            "runtime_env": {
                "env_vars": {"EXTRA_FLAG": "1"},
                "pip": ["astropy==5.3.4"],
            },
        }
    }

    connection_env = rm.build_runtime_env(config, include_pip=False)
    execution_env = rm.build_execution_runtime_env(config)

    assert "pip" not in connection_env
    assert connection_env["env_vars"]["EXTRA_FLAG"] == "1"
    assert _path_matches_project_root(connection_env["working_dir"])
    assert ".git" in connection_env["excludes"]
    assert "artifacts" in connection_env["excludes"]
    assert execution_env["pip"] == ["astropy==5.3.4", "gymnasium==1.2.3"]


def test_build_actor_runtime_env_includes_configured_pip_and_workspace_modules():
    config = {
        "ray": {
            "address": "ray://192.0.2.1:10001",
            "include_default_service_pip": False,
            "pip": ["gymnasium==1.2.3"],
            "runtime_env": {
                "working_dir": "/tmp/should_not_be_forwarded",
                "env_vars": {"EXTRA_FLAG": "1"},
                "pip": ["astropy==5.3.4"],
            },
        },
        "runtime_extensions": {
            "workspaces": [
                {
                    "uri": "file:///tmp/remote_workspace.zip",
                    "runtime_env": {"py_modules": True},
                }
            ]
        },
    }

    actor_env = rm.build_actor_runtime_env(config)

    assert "working_dir" not in actor_env
    assert actor_env["env_vars"]["EXTRA_FLAG"] == "1"
    assert actor_env["pip"] == ["astropy==5.3.4", "gymnasium==1.2.3"]
    assert actor_env["py_modules"] == ["file:///tmp/remote_workspace.zip"]


def test_build_actor_runtime_env_skips_file_directory_workspace_uris_for_remote_ray_client():
    config = {
        "ray": {
            "address": "ray://192.0.2.1:10001",
            "include_default_service_pip": False,
        },
        "runtime_extensions": {
            "workspaces": [
                {
                    "uri": "file:///tmp/project_workspace",
                    "python_paths": ["src"],
                    "runtime_env": {"py_modules": True},
                }
            ]
        },
    }

    actor_env = rm.build_actor_runtime_env(config)

    assert actor_env.get("py_modules") is None or actor_env.get("py_modules") == []


def test_build_task_runtime_env_strips_local_working_dir():
    config = {
        "ray": {
            "address": "ray://192.0.2.1:10001",
            "include_default_service_pip": False,
            "runtime_env": {
                "working_dir": "/tmp/should_not_be_forwarded",
                "pip": ["astropy==5.3.4"],
            }
        }
    }

    task_env = rm.build_task_runtime_env(config)

    assert "working_dir" not in task_env
    assert task_env["pip"] == ["astropy==5.3.4"]


def test_build_runtime_env_keeps_project_code_when_custom_working_dir_is_configured():
    config = {
        "ray": {
            "include_default_service_pip": False,
            "runtime_env": {
                "working_dir": "/tmp/runtime_bundle",
                "py_modules": ["/tmp/local_module", "https://example.com/remote_mod.zip"],
            },
        }
    }

    runtime_env = rm.build_runtime_env(config, include_pip=False)

    assert runtime_env["working_dir"] == "/tmp/runtime_bundle"
    assert _runtime_env_has_project_root(runtime_env["py_modules"])
    assert "/tmp/local_module" in runtime_env["py_modules"]
    assert "https://example.com/remote_mod.zip" in runtime_env["py_modules"]


def test_build_actor_runtime_env_filters_local_py_modules_but_keeps_remote_ones():
    config = {
        "ray": {
            "include_default_service_pip": False,
            "runtime_env": {
                "py_modules": [
                    "/tmp/local_module",
                    "https://example.com/remote_mod.zip",
                    "file:///tmp/local_bundle.whl",
                ],
            },
        }
    }

    actor_env = rm.build_actor_runtime_env(config)

    assert actor_env["py_modules"] == [
        "https://example.com/remote_mod.zip",
        "file:///tmp/local_bundle.whl",
    ]


def test_build_execution_runtime_env_supports_pip_dict_packages():
    config = {
        "ray": {
            "include_default_service_pip": False,
            "required_pip": ["numpy==1.26.4"],
            "runtime_env": {
                "pip": {
                    "packages": ["omegaconf==2.3.0"],
                    "pip_check": False,
                }
            },
        }
    }

    runtime_env = rm.build_execution_runtime_env(config)

    assert runtime_env["pip"]["packages"] == ["omegaconf==2.3.0", "numpy==1.26.4"]
    assert runtime_env["pip"]["pip_check"] is False


def test_build_actor_runtime_env_infers_project_dependencies_by_default():
    config = {
        "ray": {
            "address": "ray://192.0.2.1:10001",
            "dependency_strategy": "runtime_env",
            "required_pip": ["custom-extra==1.0.0"],
            "runtime_env": {
                "pip": ["omegaconf==2.3.0"],
            },
        },
        "training": {
            "module": "src.impl.rllib_rl",
            "name": "RLlibRL",
            "algorithm": "PPO",
        },
        "environment": {
            "module": "src.envs.ob_gym_multi",
            "class": "MultiAgentOrbitalEnv",
        },
    }

    actor_env = rm.build_actor_runtime_env(config)

    assert "numpy==1.26.4" in actor_env["pip"]
    assert "pyarrow==23.0.1" in actor_env["pip"]
    assert "redis==5.2.1" in actor_env["pip"]
    assert f"ray[rllib]=={ray.__version__}" in actor_env["pip"]
    assert "gymnasium==1.1.1" in actor_env["pip"]
    assert "astropy==5.3.4" in actor_env["pip"]
    assert "custom-extra==1.0.0" in actor_env["pip"]


def test_build_actor_runtime_env_supports_resolved_workspace_working_dir():
    config = {
        "ray": {
            "include_default_service_pip": False,
            "runtime_env": {
                "env_vars": {"EXTRA_FLAG": "1"},
            },
        },
        "runtime_extensions": {
            "resolved_workspaces": [
                {
                    "name": "remote_workspace",
                    "local_path": "/tmp/remote_workspace",
                    "python_paths": ["/tmp/remote_workspace"],
                    "python_path_entries": ["."],
                    "add_to_pythonpath": True,
                    "runtime_env": {
                        "working_dir": True,
                        "py_modules": False,
                    },
                }
            ]
        },
    }

    actor_env = rm.build_actor_runtime_env(config)

    assert actor_env["env_vars"]["EXTRA_FLAG"] == "1"
    assert "working_dir" not in actor_env

    execution_env = rm.build_runtime_env(config, include_pip=False)
    assert execution_env["working_dir"] == "/tmp/remote_workspace"
    assert _runtime_env_has_project_root(execution_env["py_modules"])


def test_build_runtime_env_uses_workspace_python_paths_for_py_modules():
    config = {
        "ray": {
            "include_default_service_pip": False,
        },
        "runtime_extensions": {
            "resolved_workspaces": [
                {
                    "name": "project_workspace",
                    "local_path": "/tmp/project_workspace",
                    "python_paths": ["/tmp/project_workspace/src"],
                    "python_path_entries": ["src"],
                    "runtime_env": {
                        "working_dir": True,
                        "py_modules": True,
                    },
                }
            ]
        },
    }

    runtime_env = rm.build_runtime_env(config, include_pip=False)

    assert runtime_env["working_dir"] == "/tmp/project_workspace"
    assert "/tmp/project_workspace/src" in runtime_env["py_modules"]


def test_build_manager_actor_runtime_env_defaults_to_lightweight_runtime_env():
    runtime_env = rm.build_manager_actor_runtime_env()

    assert "pip" not in runtime_env
    assert _path_matches_project_root(runtime_env["working_dir"])
    assert ".git" in runtime_env["excludes"]
    assert ".cache" in runtime_env["excludes"]
    assert "logs" in runtime_env["excludes"]


def test_build_manager_actor_runtime_env_packages_default_project_code(monkeypatch):
    monkeypatch.setattr(
        rm,
        "_package_local_runtime_env_path",
        lambda path, excludes=None: f"pkg::{path}",
    )

    runtime_env = rm.build_manager_actor_runtime_env()

    assert runtime_env["working_dir"].startswith("pkg::")


def test_build_actor_runtime_env_can_disable_auto_required_pip_inference():
    config = {
        "ray": {
            "address": "ray://192.0.2.1:10001",
            "include_default_service_pip": False,
            "auto_required_pip": False,
            "required_pip": ["custom-extra==1.0.0"],
            "runtime_env": {
                "pip": ["omegaconf==2.3.0"],
            },
        },
        "training": {
            "module": "src.impl.rllib_rl",
            "name": "RLlibRL",
            "algorithm": "PPO",
        },
        "environment": {
            "module": "src.envs.ob_gym_multi_satellite",
            "class": "MultiAgentOrbitalSatelliteGraphEnv",
        },
    }

    actor_env = rm.build_actor_runtime_env(config)

    assert actor_env["pip"] == ["omegaconf==2.3.0", "custom-extra==1.0.0"]


def test_build_actor_runtime_env_remote_default_uses_cluster_preinstalled_dependencies():
    config = {
        "ray": {
            "address": "ray://192.0.2.1:10001",
            "required_pip": ["custom-extra==1.0.0"],
            "runtime_env": {
                "pip": ["omegaconf==2.3.0"],
            },
        },
        "training": {
            "module": "src.impl.rllib_rl",
            "name": "RLlibRL",
            "algorithm": "PPO",
        },
        "environment": {
            "module": "src.envs.ob_gym_multi_satellite",
            "class": "MultiAgentOrbitalSatelliteGraphEnv",
        },
    }

    actor_env = rm.build_actor_runtime_env(config)

    assert actor_env["pip"] == ["omegaconf==2.3.0", "custom-extra==1.0.0"]
    assert f"ray[rllib]=={ray.__version__}" not in actor_env["pip"]
    assert "astropy==5.3.4" not in actor_env["pip"]
    assert "numpy==1.26.4" not in actor_env["pip"]


def test_build_manager_actor_runtime_env_remote_cluster_preinstalled_skips_pip():
    config = {
        "ray": {
            "address": "ray://192.0.2.1:10001",
            "dependency_strategy": "cluster_preinstalled",
            "required_pip": ["custom-extra==1.0.0"],
            "runtime_env": {
                "pip": ["omegaconf==2.3.0"],
                "env_vars": {"EXTRA_FLAG": "1"},
            },
        },
    }

    runtime_env = rm.build_manager_actor_runtime_env(config)

    assert runtime_env["env_vars"]["EXTRA_FLAG"] == "1"
    assert "pip" not in runtime_env


def test_build_runtime_env_prefers_prepared_job_config():
    config = {
        "ray": {
            "address": "ray://192.0.2.1:10001",
            "dependency_strategy": "cluster_preinstalled",
        },
        "__prepared_job_config__": {
            "ray": {
                "address": "ray://192.0.2.1:10001",
                "dependency_strategy": "cluster_preinstalled",
            },
            "runtime_extensions": {
                "resolved_workspaces": [
                    {
                        "local_path": "/tmp/project_workspace",
                        "python_paths": ["/tmp/project_workspace/src"],
                        "runtime_env": {
                            "working_dir": True,
                            "py_modules": True,
                        },
                    }
                ]
            },
        },
    }

    runtime_env = rm.build_runtime_env(config, include_pip=False)

    assert runtime_env["working_dir"] == "/tmp/project_workspace"
    assert "/tmp/project_workspace/src" in runtime_env["py_modules"]
    assert "pip" not in runtime_env


def test_build_actor_runtime_env_skips_pip_for_local_execution():
    config = {
        "ray": {
            "address": None,
            "runtime_env": {
                "pip": ["omegaconf==2.3.0"],
            },
        },
        "training": {
            "module": "src.impl.rllib_rl",
            "name": "RLlibRL",
            "algorithm": "PPO",
        },
    }

    actor_env = rm.build_actor_runtime_env(config)

    assert "pip" not in actor_env


def test_init_ray_connect_retries_local_startup_timeout_once(monkeypatch):
    calls = []
    monkeypatch.setattr(rm.ray, "is_initialized", lambda: False)
    monkeypatch.setattr(rm, "_current_gcs_address", lambda: None)
    monkeypatch.setattr(rm, "build_runtime_env", lambda config, include_pip=False: {"env_vars": {"A": "1"}})
    monkeypatch.setattr(rm, "_runtime_env_signature", lambda config, include_pip=False: "sig-local")
    monkeypatch.setattr(rm.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(rm.ray, "shutdown", lambda: calls.append(("shutdown",)))

    def _fake_init(**kwargs):
        calls.append(("init", kwargs))
        if len([item for item in calls if item[0] == "init"]) == 1:
            raise Exception(
                "The current node timed out during startup. This could happen because some of the raylet failed to startup."
            )
        return None

    monkeypatch.setattr(rm.ray, "init", _fake_init)

    rm.init_ray_connect(ray_address=None, config={})

    init_calls = [item for item in calls if item[0] == "init"]
    assert len(init_calls) == 2
    assert init_calls[0][1]["include_dashboard"] is False
    assert init_calls[0][1]["address"] == "local"
    assert ("shutdown",) in calls
    assert rm._CURRENT_RUNTIME_ENV_SIGNATURE == "sig-local"


def test_init_ray_connect_remote_ray_client_uploads_project_code_at_connection_level(monkeypatch):
    calls = []
    monkeypatch.setattr(rm.ray, "is_initialized", lambda: False)
    monkeypatch.setattr(rm, "_current_gcs_address", lambda: None)

    def _fake_init(*, address=None, **kwargs):
        calls.append({"address": address, **kwargs})
        return None

    monkeypatch.setattr(rm.ray, "init", _fake_init)

    config = {
        "ray": {
            "address": "ray://192.0.2.1:10001",
            "include_default_service_pip": False,
            "runtime_env": {
                "env_vars": {"EXTRA_FLAG": "1"},
                "pip": ["astropy==5.3.4"],
            },
        },
        "runtime_extensions": {
            "workspaces": [
                {
                    "uri": "file:///tmp/project_workspace",
                    "python_paths": ["src"],
                    "runtime_env": {"py_modules": True},
                }
            ]
        },
    }

    rm.init_ray_connect("ray://192.0.2.1:10001", config=config)

    assert len(calls) == 1
    runtime_env = calls[0]["runtime_env"]
    assert calls[0]["address"] == "ray://192.0.2.1:10001"
    assert "pip" not in runtime_env
    assert runtime_env["env_vars"]["EXTRA_FLAG"] == "1"
    assert _path_matches_project_root(runtime_env["working_dir"])


def test_build_connection_runtime_env_publishes_local_paths_to_http_file_server(monkeypatch, tmp_path):
    workdir = tmp_path / "workspace"
    module_dir = tmp_path / "custom_module"
    workdir.mkdir()
    module_dir.mkdir()

    published: list[tuple[str, dict]] = []

    def _fake_publish(path, *, storage_cfg):
        published.append((str(path), dict(storage_cfg)))
        name = Path(str(path).replace("file://", "").rstrip("/")).name or "bundle"
        return f"https://bundle.example/{name}.zip"

    monkeypatch.setattr(rm, "_publish_runtime_env_local_path", _fake_publish)

    config = {
        "ray": {
            "address": "ray://192.0.2.1:10001",
            "include_default_service_pip": False,
            "runtime_env": {
                "working_dir": workdir.as_posix(),
                "py_modules": [
                    module_dir.as_posix(),
                    "file:///tmp/local_bundle.whl",
                    "https://example.com/remote_mod.zip",
                ],
            },
            "client_runtime_env": {
                "enabled": True,
                "storage": {
                    "backend": "http_file_server",
                    "root_dir": "runtime-env",
                    "file_server": {"base_url": "https://files.example/runtime-env"},
                },
            },
        }
    }

    runtime_env = rm.build_connection_runtime_env(config, include_pip=False)

    assert "working_dir" not in runtime_env
    assert "https://bundle.example/workspace.zip" in runtime_env["py_modules"]
    assert "https://bundle.example/custom_module.zip" in runtime_env["py_modules"]
    assert "https://bundle.example/local_bundle.whl.zip" in runtime_env["py_modules"]
    assert "https://example.com/remote_mod.zip" in runtime_env["py_modules"]
    assert all(item[1]["backend"] == "http_file_server" for item in published)
    assert any(_path_matches_project_root(item[0]) for item in published)
    assert any(item[0].endswith("workspace") for item in published)
    assert any(item[0].endswith("custom_module") for item in published)


def test_build_connection_runtime_env_keeps_native_upload_paths_for_object_storage_backend(monkeypatch, tmp_path):
    workdir = tmp_path / "workspace"
    module_dir = tmp_path / "custom_module"
    workdir.mkdir()
    module_dir.mkdir()

    def _unexpected_publish(path, *, storage_cfg):
        raise AssertionError(f"unexpected remote publish for {path} with {storage_cfg}")

    monkeypatch.setattr(rm, "_publish_runtime_env_local_path", _unexpected_publish)

    config = {
        "ray": {
            "address": "ray://192.0.2.1:10001",
            "include_default_service_pip": False,
            "runtime_env": {
                "working_dir": workdir.as_posix(),
                "py_modules": [module_dir.as_posix()],
            },
            "client_runtime_env": {
                "enabled": True,
                "storage": {
                    "backend": "minio",
                    "bucket": "demo-bucket",
                    "root_dir": "runtime-env",
                    "s3": {"endpoint_url": "http://minio.example:9000"},
                },
            },
        }
    }

    runtime_env = rm.build_connection_runtime_env(config, include_pip=False)

    assert runtime_env["working_dir"] == workdir.as_posix()
    assert module_dir.as_posix() in runtime_env["py_modules"]
