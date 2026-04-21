from __future__ import annotations

import os
from pathlib import Path

import pytest

import src.entry_service as entry_service
import src.http_service as http_service
import src.ray_manager as rm
import src.service.ray_job_manager as ray_job_manager
from src.service import get_job_service_client
from tests.framework import close_all_service_http_clients


@pytest.fixture()
def job_client():
    rm.close_ray()
    client = get_job_service_client(ray_address=None)
    try:
        client.reset()
    except Exception:
        pass
    yield client
    try:
        client.reset()
    except Exception:
        pass
    try:
        rm.close_ray()
    except Exception:
        pass


@pytest.fixture()
def tmp_workspace(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture()
def remote_ray_address() -> str:
    address = str(os.environ.get("RAYEXP_REMOTE_RAY_ADDRESS", "")).strip()
    if not address:
        pytest.skip("remote Ray cluster tests require RAYEXP_REMOTE_RAY_ADDRESS")
    return address


@pytest.fixture(autouse=True)
def cleanup_test_runtime():
    try:
        close_all_service_http_clients()
    except Exception:
        pass
    yield
    try:
        close_all_service_http_clients()
    except Exception:
        pass
    try:
        http_service._JOB_CLIENT_CACHE.clear()
    except Exception:
        pass
    try:
        http_service._LAST_KNOWN_RAY_ADDRESS = None
    except Exception:
        pass
    for name in (
        "RAYRL_WARMUP_RAY_ADDRESS",
        "RAY_ADDRESS",
        "RAYRL_WARMUP_ON_START",
        "RAYRL_WARMUP_BACKGROUND",
        "RAYRL_RESET_MANAGER_ON_START",
        "RAYRL_RESET_MANAGER_RAY_ADDRESS",
    ):
        os.environ.pop(name, None)
    try:
        http_service._STARTUP_STATE["manager_cleanup"] = {"enabled": False}
        http_service._STARTUP_STATE["ray_warmup"] = {"enabled": False}
    except Exception:
        pass
    try:
        entry_service._RAY_INITIALIZED = False
        entry_service._RAY_ADDRESS = None
    except Exception:
        pass
    try:
        with ray_job_manager._LOCAL_MANAGER_LOCK:
            manager = ray_job_manager._LOCAL_MANAGER_INSTANCE
            ray_job_manager._LOCAL_MANAGER_INSTANCE = None
        if manager is not None:
            try:
                manager.reset()
            except Exception:
                pass
    except Exception:
        pass
    try:
        rm.close_ray()
    except Exception:
        pass
