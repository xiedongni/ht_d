from __future__ import annotations

from pathlib import Path


def test_preview_bundle_classifies_python_sources_native_assets_and_data_assets(rayexp_project: Path):
    from src.application.services.runtime_service import RuntimeService

    preview = RuntimeService().preview_bundle(rayexp_project)

    assert preview["workspace_root"] == rayexp_project.resolve().as_posix()

    python_sources = {item["path"] for item in preview["python_sources"]}
    native_assets = {item["path"] for item in preview["native_assets"]}
    data_assets = {item["path"] for item in preview["data_assets"]}

    assert (rayexp_project / "src").resolve().as_posix() in python_sources
    assert (rayexp_project / "resources" / "bin" / "demo_tool.sh").resolve().as_posix() in native_assets
    assert (rayexp_project / "resources" / "lib" / "demo.dll").resolve().as_posix() in native_assets
    assert (rayexp_project / "resources" / "data" / "scenario.json").resolve().as_posix() in data_assets
    assert (rayexp_project / "resources" / "models" / "baseline.zip").resolve().as_posix() in data_assets

    runtime_env_plan = preview["runtime_env_plan"]
    assert (rayexp_project / "src").resolve().as_posix() in runtime_env_plan["py_modules"]
    workspace_descriptor = preview["workspace_descriptor"]
    assert workspace_descriptor["uri"] == rayexp_project.resolve().as_uri()
    assert workspace_descriptor["python_paths"] == ["src"]
    assert workspace_descriptor["runtime_env"]["working_dir"] is True
    assert workspace_descriptor["runtime_env"]["py_modules"] is False
