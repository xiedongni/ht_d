from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List


DEFAULT_DATA_DIR = "策略800_nosum"
DEFAULT_CLUSTER_DIR = "多样性评估/policy800_cluster_eval_copy"
DEFAULT_FRONTEND_DIR = "多样性评估/frontend_bundle/policy800_frontend"
DEFAULT_SCRIPT_DIR = "多样性评估/scripts"
METHODS = {"kmeans", "gmm", "agglomerative", "spectral"}


def _resolve(project_dir: str, maybe_relative: str) -> Path:
    path = Path(maybe_relative)
    if path.is_absolute():
        return path
    return (Path(project_dir) / path).resolve()


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _read_policy_summary(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    "policy": row.get("policy", ""),
                    "实验数": int(float(row.get("episodes", 0) or 0)),
                    "胜率": float(row.get("success_rate", 0) or 0),
                    "平均步长": float(row.get("mean_len", 0) or 0),
                    "蓝方燃料平均消耗": float(row.get("mean_blue_fuel_used", 0) or 0),
                    "红方燃料平均消耗": float(row.get("mean_red_fuel_used", 0) or 0),
                }
            )
    return rows


def _run_step(cmd: List[str], cwd: Path) -> Dict[str, Any]:
    result = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, check=True)
    return {
        "command": " ".join(cmd),
        "returncode": result.returncode,
        "stdout_tail": (result.stdout or "")[-1500:],
        "stderr_tail": (result.stderr or "")[-1500:],
    }


def get_diversity_overview(
    *,
    project_dir: str = ".",
    cluster_dir: str = DEFAULT_CLUSTER_DIR,
    method: str = "kmeans",
) -> Dict[str, Any]:
    """
    读取多样性评估总览，供前端总览页直接消费。
    """
    method_text = str(method).strip().lower()
    if method_text not in METHODS:
        raise ValueError(f"unsupported method: {method_text}, expected one of {sorted(METHODS)}")

    cluster_path = _resolve(project_dir, cluster_dir)
    score_path = cluster_path / "diversity_score_breakdown.json"
    summary_path = cluster_path / "policy_summary_metrics.csv"
    figure_path = cluster_path / "figures" / f"{method_text}_policy_cluster_mix.png"

    if not score_path.exists():
        raise FileNotFoundError(f"missing score file: {score_path}")
    if not summary_path.exists():
        raise FileNotFoundError(f"missing policy summary file: {summary_path}")

    score = _read_json(score_path)
    summary_table = _read_policy_summary(summary_path)
    dims = score.get("dimension_scores_0_100", {})

    return {
        "cluster_dir": str(cluster_path),
        "method": method_text,
        "score": {
            "total_score_0_100": float(score.get("total_score_0_100", 0)),
            "level": score.get("level", ""),
            "A_behavior_separation": float(dims.get("A_behavior_separation", 0)),
            "B_coverage_balance": float(dims.get("B_coverage_balance", 0)),
            "C_efficiency_discriminability": float(dims.get("C_efficiency_discriminability", 0)),
            "D_action_distribution_diversity": float(dims.get("D_action_distribution_diversity", 0)),
            "formula": "Score = 100 * (0.30*A + 0.25*B + 0.25*C + 0.20*D)",
        },
        "policy_metrics": summary_table,
        "cluster_figure": {
            "exists": figure_path.exists(),
            "path": str(figure_path),
        },
    }


def build_diversity_frontend_data(
    *,
    project_dir: str = ".",
    data_dir: str = DEFAULT_DATA_DIR,
    cluster_dir: str = DEFAULT_CLUSTER_DIR,
    frontend_dir: str = DEFAULT_FRONTEND_DIR,
    method: str = "kmeans",
    run_cluster_eval: bool = True,
    run_diversity_score: bool = True,
    run_frontend_export: bool = True,
    python_bin: str = "python3",
) -> Dict[str, Any]:
    """
    一次性生成多样性前端数据包，并返回可直接渲染的总览结构。
    适合通过 POST /functions/call 触发。
    """
    project_root = _resolve(project_dir, ".")
    script_dir = _resolve(str(project_root), DEFAULT_SCRIPT_DIR)
    data_path = _resolve(str(project_root), data_dir)
    cluster_path = _resolve(str(project_root), cluster_dir)
    frontend_path = _resolve(str(project_root), frontend_dir)

    if not script_dir.exists():
        raise FileNotFoundError(f"script dir not found: {script_dir}")
    if not data_path.exists():
        raise FileNotFoundError(f"data dir not found: {data_path}")

    cluster_path.mkdir(parents=True, exist_ok=True)
    frontend_path.mkdir(parents=True, exist_ok=True)

    steps: List[Dict[str, Any]] = []
    if run_cluster_eval:
        steps.append(
            _run_step(
                [
                    python_bin,
                    str(script_dir / "run_policy800_cluster_eval.py"),
                    "--data-dir",
                    str(data_path),
                    "--out-dir",
                    str(cluster_path),
                    "--kmin",
                    "2",
                    "--kmax",
                    "8",
                    "--stability_rounds",
                    "20",
                ],
                cwd=project_root,
            )
        )
    if run_diversity_score:
        steps.append(
            _run_step(
                [
                    python_bin,
                    str(script_dir / "run_policy800_diversity_score.py"),
                    "--cluster-dir",
                    str(cluster_path),
                    "--data-dir",
                    str(data_path),
                ],
                cwd=project_root,
            )
        )
    if run_frontend_export:
        steps.append(
            _run_step(
                [
                    python_bin,
                    str(script_dir / "run_policy800_frontend_export.py"),
                    "--cluster-dir",
                    str(cluster_path),
                    "--data-dir",
                    str(data_path),
                    "--frontend-dir",
                    str(frontend_path),
                ],
                cwd=project_root,
            )
        )

    overview = get_diversity_overview(project_dir=str(project_root), cluster_dir=str(cluster_path), method=method)
    return {
        "project_dir": str(project_root),
        "data_dir": str(data_path),
        "cluster_dir": str(cluster_path),
        "frontend_dir": str(frontend_path),
        "steps": steps,
        "overview": overview,
    }
