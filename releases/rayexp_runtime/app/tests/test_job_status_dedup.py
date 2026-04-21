from __future__ import annotations

import copy
from pathlib import Path

import src.ray_manager as rm
import src.service.ray_job_manager as ray_job_manager
from src.service.ray_job_manager import RayJobManagerActor
from tests.framework import build_tiny_training_config


class _FakeStartHandle:
    def __init__(self, snapshot):
        self.snapshot = snapshot


class _FakeActorMethod:
    def __init__(self, snapshot):
        self.snapshot = snapshot

    def remote(self):
        return _FakeStartHandle(copy.deepcopy(self.snapshot))


class _FakeActorInstance:
    def __init__(self, snapshot):
        self.start = _FakeActorMethod(snapshot)


class _FakeRemoteActorClass:
    def __init__(self, snapshot):
        self.snapshot = snapshot
        self.options_kwargs = None
        self.last_remote_config = None
        self.last_remote_job_id = None

    def options(self, **kwargs):
        self.options_kwargs = kwargs
        return self

    def remote(self, job_id, config):
        self.last_remote_job_id = job_id
        self.last_remote_config = copy.deepcopy(config)
        return _FakeActorInstance(self.snapshot)


def test_manager_does_not_publish_duplicate_submitted_or_running_status(monkeypatch, tmp_workspace: Path):
    manager = RayJobManagerActor()
    config = build_tiny_training_config(tmp_workspace / "job_status_dedup")

    published_reasons = []
    monkeypatch.setattr(manager, "_ensure_job_start_thread", lambda job_id: None)
    monkeypatch.setattr(
        manager,
        "_publish_record_status",
        lambda record, reason: published_reasons.append((reason, str(record["snapshot"].get("status", "")))),
    )

    submission = manager.submit_job(config)
    job_id = submission["job_id"]
    assert published_reasons == [("submitted", "submitted")]

    running_snapshot = copy.deepcopy(manager.jobs[job_id]["snapshot"])
    running_snapshot["status"] = "running"
    running_snapshot["message"] = "job running"

    fake_remote_cls = _FakeRemoteActorClass(running_snapshot)
    monkeypatch.setattr(rm, "init_ray_connect", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        rm,
        "describe_actor_resource_policy",
        lambda config: {"effective_num_cpus": 1.0, "effective_num_gpus": 0.0, "placement_resources": {}},
    )
    monkeypatch.setattr(rm, "build_packaged_actor_runtime_env", lambda config, include_pip=False: {})
    monkeypatch.setattr(ray_job_manager.ray, "remote", lambda cls: fake_remote_cls)
    monkeypatch.setattr(
        ray_job_manager.ray,
        "get",
        lambda ref, timeout=None: copy.deepcopy(ref.snapshot) if isinstance(ref, _FakeStartHandle) else ref,
    )
    monkeypatch.setattr(ray_job_manager.ray, "kill", lambda actor, no_restart=True: None)

    manager._start_job_actor_async(job_id)

    assert published_reasons == [("submitted", "submitted")]
    assert manager.jobs[job_id]["snapshot"]["status"] == "running"


def test_manager_actor_start_skips_reinit_when_ray_is_already_initialized(monkeypatch, tmp_workspace: Path):
    manager = RayJobManagerActor()
    config = build_tiny_training_config(tmp_workspace / "job_status_no_reinit")

    monkeypatch.setattr(manager, "_ensure_job_start_thread", lambda job_id: None)
    monkeypatch.setattr(manager, "_publish_record_status", lambda record, reason: None)
    submission = manager.submit_job(config)
    job_id = submission["job_id"]

    running_snapshot = copy.deepcopy(manager.jobs[job_id]["snapshot"])
    running_snapshot["status"] = "running"
    running_snapshot["message"] = "job running"

    fake_remote_cls = _FakeRemoteActorClass(running_snapshot)
    init_calls = []
    monkeypatch.setattr(ray_job_manager.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(rm, "init_ray_connect", lambda *args, **kwargs: init_calls.append((args, kwargs)))
    monkeypatch.setattr(
        rm,
        "describe_actor_resource_policy",
        lambda config: {"effective_num_cpus": 1.0, "effective_num_gpus": 0.0, "placement_resources": {}},
    )
    monkeypatch.setattr(rm, "build_packaged_actor_runtime_env", lambda config, include_pip=False: {})
    monkeypatch.setattr(ray_job_manager.ray, "remote", lambda cls: fake_remote_cls)
    monkeypatch.setattr(
        ray_job_manager.ray,
        "get",
        lambda ref, timeout=None: copy.deepcopy(ref.snapshot) if isinstance(ref, _FakeStartHandle) else ref,
    )
    monkeypatch.setattr(ray_job_manager.ray, "kill", lambda actor, no_restart=True: None)

    manager._start_job_actor_async(job_id)

    assert init_calls == []


def test_manager_actor_start_passes_prepared_config_override_to_remote_actor(monkeypatch, tmp_workspace: Path):
    manager = RayJobManagerActor()
    config = build_tiny_training_config(tmp_workspace / "job_status_prepared_override")

    monkeypatch.setattr(manager, "_ensure_job_start_thread", lambda job_id: None)
    monkeypatch.setattr(manager, "_publish_record_status", lambda record, reason: None)
    submission = manager.submit_job(config)
    job_id = submission["job_id"]

    prepared_config = {
        "task": "train",
        "runtime_extensions": {
            "resolved_workspaces": [
                {
                    "uri": (tmp_workspace / "workspace").as_uri(),
                    "python_paths": [str((tmp_workspace / "workspace" / "src").resolve())],
                }
            ]
        },
    }
    manager.jobs[job_id]["prepared_config"] = copy.deepcopy(prepared_config)

    running_snapshot = copy.deepcopy(manager.jobs[job_id]["snapshot"])
    running_snapshot["status"] = "running"
    running_snapshot["message"] = "job running"

    fake_remote_cls = _FakeRemoteActorClass(running_snapshot)
    monkeypatch.setattr(rm, "init_ray_connect", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        rm,
        "describe_actor_resource_policy",
        lambda config: {"effective_num_cpus": 1.0, "effective_num_gpus": 0.0, "placement_resources": {}},
    )
    monkeypatch.setattr(rm, "build_packaged_actor_runtime_env", lambda config, include_pip=False: {})
    monkeypatch.setattr(ray_job_manager.ray, "remote", lambda cls: fake_remote_cls)
    monkeypatch.setattr(
        ray_job_manager.ray,
        "get",
        lambda ref, timeout=None: copy.deepcopy(ref.snapshot) if isinstance(ref, _FakeStartHandle) else ref,
    )
    monkeypatch.setattr(ray_job_manager.ray, "kill", lambda actor, no_restart=True: None)

    manager._start_job_actor_async(job_id)

    assert fake_remote_cls.last_remote_job_id == job_id
    assert fake_remote_cls.last_remote_config["__prepared_job_config__"] == prepared_config


def test_manager_actor_start_allows_remote_cluster_job_actor_to_inherit_manager_runtime_env_when_actor_env_is_empty(
    monkeypatch, tmp_workspace: Path
):
    manager = RayJobManagerActor()
    config = build_tiny_training_config(tmp_workspace / "job_status_remote_empty_runtime_env")
    config["ray"] = {"address": "ray://192.0.2.1:10001"}

    monkeypatch.setattr(manager, "_ensure_job_start_thread", lambda job_id: None)
    monkeypatch.setattr(manager, "_publish_record_status", lambda record, reason: None)
    submission = manager.submit_job(config)
    job_id = submission["job_id"]

    running_snapshot = copy.deepcopy(manager.jobs[job_id]["snapshot"])
    running_snapshot["status"] = "running"
    running_snapshot["message"] = "job running"

    fake_remote_cls = _FakeRemoteActorClass(running_snapshot)
    monkeypatch.setattr(rm, "init_ray_connect", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        rm,
        "describe_actor_resource_policy",
        lambda config: {"effective_num_cpus": 1.0, "effective_num_gpus": 0.0, "placement_resources": {}},
    )
    monkeypatch.setattr(rm, "build_packaged_actor_runtime_env", lambda config, include_pip=False: {})
    monkeypatch.setattr(ray_job_manager.ray, "remote", lambda cls: fake_remote_cls)
    monkeypatch.setattr(
        ray_job_manager.ray,
        "get",
        lambda ref, timeout=None: copy.deepcopy(ref.snapshot) if isinstance(ref, _FakeStartHandle) else ref,
    )
    monkeypatch.setattr(ray_job_manager.ray, "kill", lambda actor, no_restart=True: None)

    manager._start_job_actor_async(job_id)

    assert "runtime_env" not in fake_remote_cls.options_kwargs


def test_manager_actor_start_still_sets_actor_runtime_env_when_explicit_actor_env_is_available(
    monkeypatch, tmp_workspace: Path
):
    manager = RayJobManagerActor()
    config = build_tiny_training_config(tmp_workspace / "job_status_remote_prepared_runtime_env")
    config["ray"] = {"address": "ray://192.0.2.1:10001"}

    monkeypatch.setattr(manager, "_ensure_job_start_thread", lambda job_id: None)
    monkeypatch.setattr(manager, "_publish_record_status", lambda record, reason: None)
    submission = manager.submit_job(config)
    job_id = submission["job_id"]

    running_snapshot = copy.deepcopy(manager.jobs[job_id]["snapshot"])
    running_snapshot["status"] = "running"
    running_snapshot["message"] = "job running"

    fake_remote_cls = _FakeRemoteActorClass(running_snapshot)
    monkeypatch.setattr(rm, "init_ray_connect", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        rm,
        "describe_actor_resource_policy",
        lambda config: {"effective_num_cpus": 1.0, "effective_num_gpus": 0.0, "placement_resources": {}},
    )
    monkeypatch.setattr(
        rm,
        "build_packaged_actor_runtime_env",
        lambda config, include_pip=False: {"py_modules": ["https://example.com/runtime-bundle.zip"]},
    )
    monkeypatch.setattr(ray_job_manager.ray, "remote", lambda cls: fake_remote_cls)
    monkeypatch.setattr(
        ray_job_manager.ray,
        "get",
        lambda ref, timeout=None: copy.deepcopy(ref.snapshot) if isinstance(ref, _FakeStartHandle) else ref,
    )
    monkeypatch.setattr(ray_job_manager.ray, "kill", lambda actor, no_restart=True: None)

    manager._start_job_actor_async(job_id)

    assert fake_remote_cls.options_kwargs["runtime_env"] == {
        "py_modules": ["https://example.com/runtime-bundle.zip"],
    }
