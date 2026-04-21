"""Build manifest of sweep evaluate jobs from stable_v2_remote."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

# Six jobs from eval_default_blue_policy_sweep_results_20260412.md
DEFAULT_SYNC_EVALUATE_FOLDERS = (
    "sync-evaluate-67b9eb19cd28",
    "sync-evaluate-0eda364d9036",
    "sync-evaluate-83c58c4102d7",
    "sync-evaluate-e7a3757e9a94",
    "sync-evaluate-305f83fa4d84",
    "sync-evaluate-e0de87f7783e",
)


def _first_blue_policy_ref(obj: Any) -> str | None:
    if isinstance(obj, dict):
        v = obj.get("blue_policy_ref")
        if isinstance(v, str) and v.strip():
            return v.strip()
        for child in obj.values():
            r = _first_blue_policy_ref(child)
            if r:
                return r
    elif isinstance(obj, list):
        for item in obj:
            r = _first_blue_policy_ref(item)
            if r:
                return r
    return None


def build_manifest(
    jobs_root: Path,
    sync_folders: Iterable[str] = DEFAULT_SYNC_EVALUATE_FOLDERS,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for folder in sync_folders:
        job_dir = jobs_root / folder
        if not job_dir.is_dir():
            raise FileNotFoundError(f"Missing job directory: {job_dir}")
        art = job_dir / "evaluate" / "artifact_index.json"
        if not art.is_file():
            raise FileNotFoundError(f"Missing artifact_index: {art}")
        with art.open(encoding="utf-8") as f:
            data = json.load(f)
        policy = _first_blue_policy_ref(data)
        if not policy:
            raise ValueError(f"Could not find blue_policy_ref in {art}")
        job_id = str(data.get("jobId") or data.get("job_id") or "").strip() or folder
        eval_dir = job_dir / "evaluate" / "evaluation"
        results = eval_dir / "evaluation_results.json"
        steps = eval_dir / "evaluation_steps.jsonl"
        if not results.is_file():
            raise FileNotFoundError(f"Missing {results}")
        if not steps.is_file():
            raise FileNotFoundError(f"Missing {steps}")
        rows.append(
            {
                "sync_folder": folder,
                "job_id": job_id,
                "blue_policy_ref": policy,
                "artifact_index_path": str(art.resolve()),
                "evaluation_results_path": str(results.resolve()),
                "evaluation_steps_path": str(steps.resolve()),
            }
        )
    return rows


def write_manifest_csv(rows: list[dict[str, str]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
