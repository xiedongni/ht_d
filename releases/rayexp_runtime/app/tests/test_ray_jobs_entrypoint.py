from __future__ import annotations

import json
from pathlib import Path

from src.service.ray_jobs_entrypoint import _load_config


def test_load_config_rebinds_working_dir_workspace_to_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    payload_path = tmp_path / "job.json"
    payload_path.write_text(
        json.dumps(
            {
                "__prepared_job_config__": {
                    "runtime_extensions": {
                        "resolved_workspaces": [
                            {
                                "local_path": "/stale/workspace",
                                "python_paths": ["/stale/workspace/src"],
                                "python_path_entries": ["src"],
                                "runtime_env": {"working_dir": True, "py_modules": False},
                            }
                        ]
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    loaded = _load_config(payload_path.as_posix())

    workspace = loaded["__prepared_job_config__"]["runtime_extensions"]["resolved_workspaces"][0]
    assert workspace["local_path"] == tmp_path.resolve().as_posix()
    assert workspace["python_paths"] == [(tmp_path / "src").resolve().as_posix()]


def test_load_config_rewrites_ray_client_address_for_in_cluster_job(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    payload_path = tmp_path / "job.json"
    payload_path.write_text(
        json.dumps(
            {
                "ray": {"address": "ray://192.168.99.242:10001"},
                "__prepared_job_config__": {
                    "ray": {"address": "ray://192.168.99.242:10001"},
                },
            }
        ),
        encoding="utf-8",
    )

    loaded = _load_config(payload_path.as_posix())

    assert loaded["ray"]["address"] == "auto"
    assert loaded["ray"]["jobs_api_original_address"] == "ray://192.168.99.242:10001"
    assert loaded["ray"]["jobs_api_in_cluster"] is True
    assert loaded["__prepared_job_config__"]["ray"]["address"] == "auto"
