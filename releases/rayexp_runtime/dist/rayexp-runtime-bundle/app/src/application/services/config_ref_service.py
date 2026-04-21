from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from src.http_file_storage import is_http_url, materialize_http_artifact
from src.object_storage import is_object_storage_backend, is_object_storage_uri, materialize_object_storage_artifact


class ConfigRefService:
    def _project_root(self, project: Dict[str, Any]) -> Path:
        return Path(str(project["root_dir"])).expanduser().resolve()

    def _cache_root(self, project: Dict[str, Any]) -> Path:
        return (self._project_root(project) / ".rayexp" / "cache" / "config_refs").resolve()

    def _is_path_like(self, value: Any) -> bool:
        text = str(value or "").strip()
        if not text:
            return False
        candidate = Path(text)
        return (
            candidate.is_absolute()
            or text.startswith(".")
            or "/" in text
            or "\\" in text
            or candidate.suffix.lower() in {".yaml", ".yml", ".json"}
        )

    def _iter_object_storage_candidates(self, project: Dict[str, Any], system_config: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
        yielded: List[str] = []

        def _emit(candidate: Any) -> Iterable[Dict[str, Any]]:
            if not isinstance(candidate, dict):
                return []
            backend = str(candidate.get("backend") or "").strip().lower()
            if not is_object_storage_backend(backend):
                return []
            normalized = copy.deepcopy(candidate)
            signature = repr(normalized)
            if signature in yielded:
                return []
            yielded.append(signature)
            return [normalized]

        system = system_config.get("system", {}) if isinstance(system_config.get("system"), dict) else {}
        for key in ["artifact_storage", "job_store"]:
            for item in _emit(system.get(key)):
                yield item

        execution_cfg = system.get("execution", {}) if isinstance(system.get("execution"), dict) else {}
        ray_cfg = execution_cfg.get("ray", {}) if isinstance(execution_cfg.get("ray"), dict) else {}
        runtime_env_cfg = ray_cfg.get("client_runtime_env", {}) if isinstance(ray_cfg.get("client_runtime_env"), dict) else {}
        for item in _emit(runtime_env_cfg.get("storage")):
            yield item

        config_dir = Path(str(project.get("config_dir") or "")).expanduser().resolve()
        storages_dir = config_dir / "storages"
        if storages_dir.is_dir():
            from src.util.yaml_util import load_config_to_dict

            for path in sorted(storages_dir.glob("*.yaml")):
                try:
                    document = load_config_to_dict(path.as_posix()) or {}
                except Exception:
                    continue
                storage_cfg = document.get("storage") if isinstance(document.get("storage"), dict) else None
                for item in _emit(storage_cfg):
                    yield item

    def resolve_config_source(
        self,
        project: Dict[str, Any],
        system_config: Dict[str, Any],
        source: Any,
        *,
        default_dir: Any = None,
    ) -> Path:
        text = str(source or "").strip()
        if not text:
            raise ValueError("config ref is empty")

        cache_root = self._cache_root(project)
        cache_root.mkdir(parents=True, exist_ok=True)

        if is_http_url(text):
            return Path(materialize_http_artifact(text, cache_dir=cache_root)).expanduser().resolve()

        if is_object_storage_uri(text):
            last_error: Optional[Exception] = None
            for candidate in self._iter_object_storage_candidates(project, system_config):
                try:
                    return Path(
                        materialize_object_storage_artifact(text, storage_cfg=candidate, cache_dir=cache_root)
                    ).expanduser().resolve()
                except Exception as exc:  # pragma: no cover - exercised via integration.
                    last_error = exc
            if last_error is not None:
                raise RuntimeError(f"failed to materialize object storage config ref '{text}': {last_error}") from last_error
            raise RuntimeError(
                f"failed to materialize object storage config ref '{text}': no usable object storage credentials found"
            )

        default_root = Path(str(default_dir)).expanduser().resolve() if default_dir else self._project_root(project)
        candidate = Path(text).expanduser()
        if candidate.is_absolute():
            return candidate.resolve()

        if self._is_path_like(text):
            resolved = (default_root / candidate).resolve()
            return resolved

        yaml_candidate = (default_root / f"{text}.yaml").resolve()
        if yaml_candidate.exists():
            return yaml_candidate
        yml_candidate = (default_root / f"{text}.yml").resolve()
        if yml_candidate.exists():
            return yml_candidate
        return (default_root / candidate).resolve()

    def materialize_inline_document(
        self,
        project: Dict[str, Any],
        *,
        plan_path: Any,
        step_id: str,
        payload: Dict[str, Any],
    ) -> Path:
        import yaml

        cache_root = (self._cache_root(project) / "inline_experiments").resolve()
        cache_root.mkdir(parents=True, exist_ok=True)
        fingerprint = hashlib.sha1(
            f"{Path(str(plan_path)).expanduser().resolve().as_posix()}::{step_id}".encode("utf-8")
        ).hexdigest()[:16]
        target = (cache_root / f"{fingerprint}_{step_id}.yaml").resolve()
        target.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=False), encoding="utf-8")
        return target
