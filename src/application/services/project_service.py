from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from src.util.yaml_util import load_config_to_dict


class ProjectService:
    _PROJECT_PROFILES = {"cli", "http"}
    _TOP_LEVEL_DIRS = [
        "experiments",
        "src",
        "resources",
        "outputs",
        "artifacts",
        "logs",
    ]
    _CONFIG_GROUPS = [
        "systems",
        "simulations",
        "environments",
        "blue_policies",
        "tasks",
        "algorithms",
        "storages",
        "hooks",
    ]
    _DEFAULT_CONFIG_ROOT = "resources/default_config"
    _LEGACY_CONFIG_ROOT = "configs"

    def find_project_root(self, start_path: Any) -> Path:
        candidate = Path(start_path).expanduser().resolve()
        if candidate.is_file():
            candidate = candidate.parent

        for current in [candidate, *candidate.parents]:
            if (current / ".rayexp" / "project.yaml").is_file():
                return current
        raise FileNotFoundError(f"rayexp project metadata not found from: {candidate}")

    def open_project(self, start_path: Any) -> Dict[str, Any]:
        root_dir = self.find_project_root(start_path)
        system_config_path = root_dir / ".rayexp" / "project.yaml"
        system_config = load_config_to_dict(system_config_path.as_posix()) or {}
        project_section = system_config.get("project", {}) if isinstance(system_config, dict) else {}
        config_root = self._resolve_config_root(root_dir)
        return {
            "name": project_section.get("name"),
            "root_dir": root_dir.resolve().as_posix(),
            "config_dir": config_root.resolve().as_posix(),
            "experiments_dir": (root_dir / "experiments").resolve().as_posix(),
            "system_config_path": system_config_path.resolve().as_posix(),
        }

    def inspect_project(self, start_path: Any) -> Dict[str, Any]:
        project = self.open_project(start_path)
        root_dir = Path(project["root_dir"])
        return {
            "project": project,
            "layout": {
                "root_dir": root_dir.resolve().as_posix(),
                "system_config_path": (root_dir / ".rayexp" / "project.yaml").resolve().as_posix(),
                "top_level_dirs": [path for path in self._TOP_LEVEL_DIRS if (root_dir / path).exists()],
                "module_dirs": self._existing_module_dirs(root_dir),
            },
        }

    def doctor_project(self, start_path: Any) -> Dict[str, Any]:
        try:
            project = self.open_project(start_path)
        except FileNotFoundError as exc:
            return {
                "ok": False,
                "checks": {
                    "project_metadata": {"ok": False, "message": str(exc)},
                    "system_config": {"ok": False, "message": "project metadata missing"},
                    "workspace_dirs": {"ok": False, "message": "project metadata missing"},
                },
            }

        root_dir = Path(project["root_dir"])
        project_metadata_ok = (root_dir / ".rayexp" / "project.yaml").is_file()
        system_config_ok = project_metadata_ok
        workspace_dirs_ok = all((root_dir / path).exists() for path in ["experiments", "src", "resources"])
        checks = {
            "project_metadata": {"ok": project_metadata_ok, "message": "project metadata found"},
            "system_config": {"ok": system_config_ok, "message": "system config readable"},
            "workspace_dirs": {"ok": workspace_dirs_ok, "message": "core workspace directories exist"},
        }
        return {
            "ok": all(item["ok"] for item in checks.values()),
            "checks": checks,
        }

    def init_project(
        self,
        project_dir: Any,
        *,
        name: Optional[str] = None,
        profile: str = "cli",
        mode: Optional[str] = None,
        ray_address: Optional[str] = None,
        service_base_url: Optional[str] = None,
        python_executable: Optional[str] = None,
        python_conda_env: Optional[str] = None,
    ) -> Dict[str, Any]:
        root_dir = Path(project_dir).expanduser().resolve()
        root_dir.mkdir(parents=True, exist_ok=True)
        self._bootstrap_project_layout(
            root_dir,
            name=name or root_dir.name,
            profile=profile,
            mode=mode,
            ray_address=ray_address,
            service_base_url=service_base_url,
            python_executable=python_executable,
            python_conda_env=python_conda_env,
            include_default_config_templates=True,
        )
        return self.open_project(root_dir)

    def adopt_project(
        self,
        project_dir: Any,
        *,
        name: Optional[str] = None,
        profile: str = "cli",
        mode: Optional[str] = None,
        ray_address: Optional[str] = None,
        service_base_url: Optional[str] = None,
        python_executable: Optional[str] = None,
        python_conda_env: Optional[str] = None,
    ) -> Dict[str, Any]:
        root_dir = Path(project_dir).expanduser().resolve()
        root_dir.mkdir(parents=True, exist_ok=True)
        self._bootstrap_project_layout(
            root_dir,
            name=name or root_dir.name,
            profile=profile,
            mode=mode,
            ray_address=ray_address,
            service_base_url=service_base_url,
            python_executable=python_executable,
            python_conda_env=python_conda_env,
            include_default_config_templates=False,
        )
        return self.open_project(root_dir)

    def _bootstrap_project_layout(
        self,
        root_dir: Path,
        *,
        name: str,
        profile: str,
        mode: Optional[str],
        ray_address: Optional[str],
        service_base_url: Optional[str],
        python_executable: Optional[str],
        python_conda_env: Optional[str],
        include_default_config_templates: bool,
    ) -> None:
        relative_paths = [".rayexp", ".rayexp/cache", *self._TOP_LEVEL_DIRS]
        if include_default_config_templates:
            relative_paths.extend(
                f"{self._DEFAULT_CONFIG_ROOT}/{group_name}" for group_name in self._CONFIG_GROUPS
            )
        for relative_path in relative_paths:
            (root_dir / relative_path).mkdir(parents=True, exist_ok=True)

        project_yaml = self._build_project_yaml(
            name=name,
            profile=profile,
            mode=mode,
            ray_address=ray_address,
            service_base_url=service_base_url,
            python_executable=python_executable,
            python_conda_env=python_conda_env,
        )
        (root_dir / ".rayexp" / "project.yaml").write_text(project_yaml, encoding="utf-8")

        state_yaml_path = root_dir / ".rayexp" / "state.yaml"
        if not state_yaml_path.exists():
            state_yaml_path.write_text("state:\n  initialized: true\n", encoding="utf-8")

    def _resolve_config_root(self, root_dir: Path) -> Path:
        primary_root = root_dir / self._DEFAULT_CONFIG_ROOT
        legacy_root = root_dir / self._LEGACY_CONFIG_ROOT
        if primary_root.exists():
            return primary_root
        if legacy_root.exists():
            return legacy_root
        return primary_root

    def _existing_module_dirs(self, root_dir: Path) -> list[str]:
        module_dirs: list[str] = []
        for config_root in [self._DEFAULT_CONFIG_ROOT, self._LEGACY_CONFIG_ROOT]:
            for group_name in self._CONFIG_GROUPS:
                relative_path = f"{config_root}/{group_name}"
                if (root_dir / relative_path).exists():
                    module_dirs.append(relative_path)
        return module_dirs

    def _normalize_project_profile(self, profile: Optional[str]) -> str:
        profile_name = str(profile or "cli").strip().lower() or "cli"
        if profile_name not in self._PROJECT_PROFILES:
            raise ValueError(
                f"unsupported project profile '{profile_name}', expected one of: {', '.join(sorted(self._PROJECT_PROFILES))}"
            )
        return profile_name

    def _resolve_profile_defaults(
        self,
        *,
        profile: str,
        mode: Optional[str],
        service_base_url: Optional[str],
    ) -> tuple[str, Optional[str]]:
        normalized_profile = self._normalize_project_profile(profile)
        resolved_mode = str(mode).strip().lower() if mode is not None else ""
        if not resolved_mode:
            resolved_mode = "service" if normalized_profile == "http" else "direct"
        if resolved_mode not in {"direct", "service"}:
            raise ValueError(f"unsupported execution mode '{resolved_mode}', expected 'direct' or 'service'")

        resolved_service_base_url = str(service_base_url).strip() if service_base_url is not None else ""
        if not resolved_service_base_url and normalized_profile == "http":
            resolved_service_base_url = "http://127.0.0.1:18083"
        return resolved_mode, (resolved_service_base_url or None)

    def _build_project_yaml(
        self,
        *,
        name: str,
        profile: str,
        mode: Optional[str],
        ray_address: Optional[str],
        service_base_url: Optional[str],
        python_executable: Optional[str],
        python_conda_env: Optional[str],
    ) -> str:
        normalized_profile = self._normalize_project_profile(profile)
        resolved_mode, resolved_service_base_url = self._resolve_profile_defaults(
            profile=normalized_profile,
            mode=mode,
            service_base_url=service_base_url,
        )
        daemon_enabled = resolved_mode == "direct"
        persistent_client = resolved_mode == "direct"
        lines = [
            "project:",
            f"  name: {name}",
            f"  profile: {normalized_profile}",
            "",
            "system:",
            "  execution:",
            f"    mode: {resolved_mode}",
            "    direct:",
            f"      persistent_client: {'true' if persistent_client else 'false'}",
            "    daemon:",
            f"      enabled: {'true' if daemon_enabled else 'false'}",
            "      auto_start: true",
            "      host: 0.0.0.0",
            "      port: 18084",
        ]
        if resolved_service_base_url:
            lines.extend(
                [
                    "    service:",
                    f"      base_url: {resolved_service_base_url}",
                ]
            )
        lines.extend(
            [
                "  python:",
                f"    executable: {python_executable or ''}",
                f"    conda_env: {python_conda_env or ''}",
                "  ray:",
                "    mode: remote",
                f"    address: {ray_address or ''}",
                "  job_store:",
                "    enabled: true",
                "    backend: filesystem",
                "    root_dir: ./artifacts/job_store",
                "    index:",
                "      root_dir: ./artifacts/job_store/index",
                "      shard_count: 256",
                "      authoritative: true",
                "  artifact_storage:",
                "    enabled: true",
                "    backend: filesystem",
                "    root_dir: ./artifacts/persisted",
                "  artifact_policy:",
                "    mode: local_cache_and_remote_persist",
            ]
        )
        return "\n".join(lines) + "\n"
