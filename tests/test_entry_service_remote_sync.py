from __future__ import annotations

import threading

from src.entry_service import _should_delegate_remote_sync_task, _should_delegate_sync_task


def test_remote_ray_sync_tasks_delegate_by_default_without_explicit_runtime_env():
    config = {
        "ray": {
            "address": "ray://127.0.0.1:10001",
        },
        "service": {},
    }

    assert _should_delegate_remote_sync_task(config) is True


def test_remote_ray_sync_tasks_respect_explicit_delegate_override():
    config = {
        "ray": {
            "address": "ray://127.0.0.1:10001",
        },
        "service": {
            "delegate_remote_sync_task": False,
        },
    }

    assert _should_delegate_remote_sync_task(config) is False


def test_local_sync_tasks_do_not_delegate():
    config = {
        "ray": {
            "address": "local",
        },
        "service": {},
    }

    assert _should_delegate_remote_sync_task(config) is False


def test_local_threaded_sync_tasks_do_not_delegate(monkeypatch):
    config = {
        "ray": {
            "address": None,
        },
        "service": {},
    }

    monkeypatch.setattr(threading, "current_thread", lambda: object())
    monkeypatch.setattr(threading, "main_thread", lambda: object())

    assert _should_delegate_sync_task(config) is False
