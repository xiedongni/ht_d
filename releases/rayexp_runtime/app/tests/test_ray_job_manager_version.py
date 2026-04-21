from __future__ import annotations

from pathlib import Path

from src.service.ray_job_manager import _fingerprint_code_version


def test_fingerprint_code_version_is_stable_across_different_root_paths(tmp_path: Path):
    root_a = tmp_path / "workspace_a"
    root_b = tmp_path / "workspace_b"
    rel_paths = [
        Path("src/service/ray_job_manager.py"),
        Path("src/entry_service.py"),
        Path("src/runtime_extensions.py"),
    ]

    for root in (root_a, root_b):
        for rel_path in rel_paths:
            target = root / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(f"payload::{rel_path.as_posix()}\n", encoding="utf-8")

    version_a = _fingerprint_code_version([(path.as_posix(), root_a / path) for path in rel_paths])
    version_b = _fingerprint_code_version([(path.as_posix(), root_b / path) for path in rel_paths])

    assert version_a == version_b
