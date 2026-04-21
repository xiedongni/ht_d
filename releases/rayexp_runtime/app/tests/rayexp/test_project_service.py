from __future__ import annotations

from pathlib import Path

import pytest


def test_open_project_finds_project_root_from_nested_directory(rayexp_project: Path):
    from src.application.services.project_service import ProjectService

    nested_dir = rayexp_project / "src" / "demo_pkg"
    project = ProjectService().open_project(nested_dir)

    assert project["root_dir"] == rayexp_project.resolve().as_posix()
    assert project["config_dir"] == (rayexp_project / "configs").resolve().as_posix()
    assert project["experiments_dir"] == (rayexp_project / "experiments").resolve().as_posix()
    assert project["system_config_path"] == (rayexp_project / ".rayexp" / "project.yaml").resolve().as_posix()


def test_open_project_rejects_directory_without_project_metadata(tmp_path: Path):
    from src.application.services.project_service import ProjectService

    missing_project_dir = tmp_path / "not_a_project"
    missing_project_dir.mkdir(parents=True, exist_ok=True)

    with pytest.raises(FileNotFoundError):
        ProjectService().open_project(missing_project_dir)


def test_open_project_prefers_default_config_directory_for_new_projects(tmp_path: Path):
    from src.application.services.project_service import ProjectService

    project_dir = tmp_path / "new_project"
    service = ProjectService()
    service.init_project(project_dir, name="new-project")

    project = service.open_project(project_dir)

    assert project["config_dir"] == (project_dir / "resources" / "default_config").resolve().as_posix()
