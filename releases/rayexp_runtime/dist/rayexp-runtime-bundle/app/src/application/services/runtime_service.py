from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List

from src.application.services.project_service import ProjectService

REPO_ROOT = Path(__file__).resolve().parents[3]


def _sorted_file_entries(root: Path) -> List[Dict[str, str]]:
    if not root.exists():
        return []
    return [{"path": path.resolve().as_posix()} for path in sorted(root.rglob("*")) if path.is_file()]


class RuntimeService:
    def preview_bundle(self, project_dir: Any) -> Dict[str, Any]:
        project = ProjectService().open_project(project_dir)
        root_dir = Path(project["root_dir"])
        src_dir = root_dir / "src"

        python_sources: List[Dict[str, str]] = []
        if src_dir.is_dir():
            python_sources.append({"path": src_dir.resolve().as_posix()})

        native_assets = _sorted_file_entries(root_dir / "resources" / "bin")
        native_assets.extend(_sorted_file_entries(root_dir / "resources" / "lib"))

        data_assets = _sorted_file_entries(root_dir / "resources" / "data")
        data_assets.extend(_sorted_file_entries(root_dir / "resources" / "models"))

        runtime_env_plan = {
            "py_modules": [item["path"] for item in python_sources],
        }

        return {
            "workspace_root": root_dir.resolve().as_posix(),
            "python_sources": python_sources,
            "native_assets": native_assets,
            "data_assets": data_assets,
            "runtime_env_plan": runtime_env_plan,
            "workspace_descriptor": self.build_workspace_descriptor(project_dir),
        }

    def build_workspace_descriptor(self, project_dir: Any) -> Dict[str, Any]:
        project = ProjectService().open_project(project_dir)
        root_dir = Path(project["root_dir"]).resolve()
        src_dir = root_dir / "src"
        python_paths = ["src"] if src_dir.is_dir() else ["."]
        descriptor = {
            "name": root_dir.name,
            "uri": root_dir.as_uri(),
            "format": "auto",
            "python_paths": python_paths,
            "add_to_pythonpath": True,
            "exclude_patterns": [
                ".git",
                ".venv",
                "__pycache__",
                ".pytest_cache",
                "artifacts",
                "outputs",
                ".rayexp/runtime",
            ],
            "runtime_env": {
                "working_dir": True,
                # When the whole project workspace is already mounted as the
                # working_dir, re-adding `src` as a py_module can shadow the
                # repo-level `src.*` package layout on remote Ray workers.
                "py_modules": False,
            },
        }
        try:
            descriptor["repo_relative_path"] = root_dir.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            pass
        return descriptor

    def activate_project_sources(self, project_dir: Any) -> Dict[str, Any]:
        preview = self.preview_bundle(project_dir)
        added_paths: List[str] = []
        for entry in preview["python_sources"]:
            path = str(entry["path"])
            if path not in sys.path:
                sys.path.insert(0, path)
                added_paths.append(path)

        if added_paths:
            current = os.environ.get("PYTHONPATH", "")
            merged = ":".join(added_paths + ([current] if current else []))
            os.environ["PYTHONPATH"] = merged

        return {
            "activated": added_paths,
            "workspace_root": preview["workspace_root"],
        }
