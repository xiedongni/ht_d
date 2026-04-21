from __future__ import annotations

from pathlib import Path


def test_build_artifact_plan_supports_local_cache_and_remote_persist(rayexp_project: Path):
    from src.application.services.artifact_service import ArtifactService
    from src.application.services.config_service import ConfigService

    rendered = ConfigService().render_experiment(
        rayexp_project,
        rayexp_project / "experiments" / "train_demo.yaml",
    )
    plan = ArtifactService().build_artifact_plan(rayexp_project, rendered)

    assert plan["policy"] == "local_cache_and_remote_persist"
    assert plan["local_paths"]["outputs_dir"] == (rayexp_project / "outputs").resolve().as_posix()
    assert plan["local_paths"]["artifacts_dir"] == (rayexp_project / "artifacts").resolve().as_posix()
    assert plan["local_paths"]["logs_dir"] == (rayexp_project / "logs").resolve().as_posix()
    assert plan["local_paths"]["checkpoint_dir"] == (rayexp_project / "outputs" / "checkpoints").resolve().as_posix()

    assert plan["remote_paths"]["root_dir"] == "./artifacts/persisted"
    assert plan["remote_paths"]["backend"] == "filesystem"

