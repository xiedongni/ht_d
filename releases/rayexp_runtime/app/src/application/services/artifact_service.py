from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict

from src.application.services.project_service import ProjectService
from src.util.yaml_util import load_config_to_dict


class ArtifactService:
    def build_artifact_plan(self, project_dir: Any, rendered_experiment: Dict[str, Any]) -> Dict[str, Any]:
        project = ProjectService().open_project(project_dir)
        project_root = Path(project["root_dir"])
        system_config = load_config_to_dict(project["system_config_path"]) or {}
        system = system_config.get("system", {}) if isinstance(system_config, dict) else {}

        artifact_storage = system.get("artifact_storage", {}) if isinstance(system.get("artifact_storage"), dict) else {}
        artifact_policy = system.get("artifact_policy", {}) if isinstance(system.get("artifact_policy"), dict) else {}
        submitted = rendered_experiment.get("submitted_config", {}) if isinstance(rendered_experiment, dict) else {}
        training_cfg = submitted.get("training", {}) if isinstance(submitted.get("training"), dict) else {}

        checkpoint_dir_raw = str(training_cfg.get("checkpoint_dir") or "./outputs/checkpoints")
        checkpoint_dir = (project_root / checkpoint_dir_raw).resolve() if not Path(checkpoint_dir_raw).is_absolute() else Path(checkpoint_dir_raw).resolve()

        return {
            "policy": str(artifact_policy.get("mode", "local_only")),
            "local_paths": {
                "outputs_dir": (project_root / "outputs").resolve().as_posix(),
                "artifacts_dir": (project_root / "artifacts").resolve().as_posix(),
                "logs_dir": (project_root / "logs").resolve().as_posix(),
                "checkpoint_dir": checkpoint_dir.as_posix(),
            },
            "remote_paths": {
                "backend": artifact_storage.get("backend"),
                "root_dir": artifact_storage.get("root_dir"),
            },
            "storage": copy.deepcopy(artifact_storage),
        }

