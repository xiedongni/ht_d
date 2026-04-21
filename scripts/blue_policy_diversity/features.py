"""Stream evaluation_steps.jsonl and aggregate per-episode blue-side features."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _safe_float(x: Any) -> float | None:
    if x is None:
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _vec_norm3(v: Any) -> float | None:
    if not isinstance(v, (list, tuple)) or len(v) < 3:
        return None
    try:
        a, b, c = float(v[0]), float(v[1]), float(v[2])
        return math.sqrt(a * a + b * b + c * c)
    except (TypeError, ValueError):
        return None


def aggregate_episodes_from_jsonl(jsonl_path: Path) -> dict[int, dict[str, float]]:
    """Return mapping episode_index -> feature dict from step traces only."""
    # lists per episode for streaming stats
    actions: dict[int, list[list[float]]] = defaultdict(list)
    dv_norms: dict[int, list[float]] = defaultdict(list)
    thrusts: dict[int, list[float]] = defaultdict(list)
    fuels: dict[int, list[float]] = defaultdict(list)
    rel_speeds: dict[int, list[float]] = defaultdict(list)
    align_combined: dict[int, list[float]] = defaultdict(list)

    with jsonl_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            ep = row.get("episode")
            if ep is None:
                continue
            try:
                ep_i = int(ep)
            except (TypeError, ValueError):
                continue

            act = row.get("action")
            if isinstance(act, (list, tuple)) and len(act) >= 3:
                try:
                    actions[ep_i].append([float(act[0]), float(act[1]), float(act[2])])
                except (TypeError, ValueError):
                    pass

            info = row.get("info") or {}
            thr = (info.get("thruster_execution_map") or {}).get("blue_0") or {}
            dv = thr.get("actual_delta_v_m_s")
            n = _vec_norm3(dv)
            if n is not None:
                dv_norms[ep_i].append(n)
            t = _safe_float(thr.get("commanded_total_thrust_n"))
            if t is not None:
                thrusts[ep_i].append(t)

            fuel = (info.get("fuel_remaining_dv_map") or {}).get("blue_0")
            fv = _safe_float(fuel)
            if fv is not None:
                fuels[ep_i].append(fv)

            crs = (info.get("capture_relative_speed") or {}).get("blue_0") or {}
            if isinstance(crs, dict):
                for _k, val in crs.items():
                    sv = _safe_float(val)
                    if sv is not None:
                        rel_speeds[ep_i].append(sv)
                        break
            else:
                sv = _safe_float(crs)
                if sv is not None:
                    rel_speeds[ep_i].append(sv)

            tca = (info.get("team_capture_alignment") or {}).get("blue_0") or {}
            if isinstance(tca, dict):
                cv = _safe_float(tca.get("combined"))
                if cv is not None:
                    align_combined[ep_i].append(cv)

    out: dict[int, dict[str, float]] = {}
    all_eps = set(actions) | set(dv_norms) | set(thrusts) | set(fuels)
    for ep_i in sorted(all_eps):
        feats: dict[str, float] = {}
        A = actions.get(ep_i, [])
        if A:
            arr = np.array(A, dtype=np.float64)
            feats["action_mean_0"] = float(arr[:, 0].mean())
            feats["action_mean_1"] = float(arr[:, 1].mean())
            feats["action_mean_2"] = float(arr[:, 2].mean())
            feats["action_std_0"] = float(arr[:, 0].std(ddof=0))
            feats["action_std_1"] = float(arr[:, 1].std(ddof=0))
            feats["action_std_2"] = float(arr[:, 2].std(ddof=0))
            mags = np.linalg.norm(arr, axis=1)
            feats["action_mag_mean"] = float(mags.mean())
            feats["action_mag_max"] = float(mags.max())
            feats["action_nonzero_frac"] = float((mags > 1e-6).mean())
        else:
            for k in (
                "action_mean_0",
                "action_mean_1",
                "action_mean_2",
                "action_std_0",
                "action_std_1",
                "action_std_2",
                "action_mag_mean",
                "action_mag_max",
                "action_nonzero_frac",
            ):
                feats[k] = 0.0

        dvs = dv_norms.get(ep_i, [])
        if dvs:
            dva = np.array(dvs, dtype=np.float64)
            feats["blue_dv_norm_mean"] = float(dva.mean())
            feats["blue_dv_norm_sum"] = float(dva.sum())
            feats["blue_dv_norm_std"] = float(dva.std(ddof=0))
        else:
            feats["blue_dv_norm_mean"] = 0.0
            feats["blue_dv_norm_sum"] = 0.0
            feats["blue_dv_norm_std"] = 0.0

        th = thrusts.get(ep_i, [])
        if th:
            tha = np.array(th, dtype=np.float64)
            feats["blue_thrust_n_mean"] = float(tha.mean())
            feats["blue_thrust_n_std"] = float(tha.std(ddof=0))
        else:
            feats["blue_thrust_n_mean"] = 0.0
            feats["blue_thrust_n_std"] = 0.0

        fl = fuels.get(ep_i, [])
        if fl:
            feats["fuel_remaining_first"] = float(fl[0])
            feats["fuel_remaining_last"] = float(fl[-1])
            feats["fuel_delta"] = float(fl[0] - fl[-1])
        else:
            feats["fuel_remaining_first"] = float("nan")
            feats["fuel_remaining_last"] = float("nan")
            feats["fuel_delta"] = float("nan")

        rs = rel_speeds.get(ep_i, [])
        if rs:
            feats["rel_speed_mean"] = float(np.mean(rs))
        else:
            feats["rel_speed_mean"] = float("nan")

        ac = align_combined.get(ep_i, [])
        if ac:
            feats["align_combined_mean"] = float(np.mean(ac))
        else:
            feats["align_combined_mean"] = float("nan")

        feats["n_steps"] = float(len(A) if A else max(len(dvs), len(th), len(fl), 1))
        out[ep_i] = feats
    return out


def load_evaluation_results_per_episode(results_path: Path) -> dict[int, dict[str, float]]:
    with results_path.open(encoding="utf-8") as f:
        data = json.load(f)
    raw = data.get("raw") or data
    rewards = raw.get("episode_rewards") or data.get("episode_rewards") or []
    lengths = raw.get("episode_lengths") or data.get("episode_lengths") or []
    succ = raw.get("episode_successes") or data.get("episode_successes") or []
    out: dict[int, dict[str, float]] = {}
    n = max(len(rewards), len(lengths), len(succ))
    for i in range(n):
        row: dict[str, float] = {}
        if i < len(rewards):
            row["episode_reward"] = float(rewards[i])
        else:
            row["episode_reward"] = float("nan")
        if i < len(lengths):
            row["episode_length"] = float(lengths[i])
        else:
            row["episode_length"] = float("nan")
        if i < len(succ):
            row["episode_success"] = 1.0 if bool(succ[i]) else 0.0
        else:
            row["episode_success"] = float("nan")
        out[i] = row
    return out


def build_episode_table_for_job(
    *,
    sync_folder: str,
    job_id: str,
    blue_policy_ref: str,
    evaluation_results_path: Path,
    evaluation_steps_path: Path,
) -> pd.DataFrame:
    trace_feats = aggregate_episodes_from_jsonl(evaluation_steps_path)
    eval_feats = load_evaluation_results_per_episode(evaluation_results_path)
    all_eps = sorted(set(trace_feats) | set(eval_feats))
    rows = []
    for ep in all_eps:
        t = trace_feats.get(ep, {})
        e = eval_feats.get(ep, {})
        row = {
            "sync_folder": sync_folder,
            "job_id": job_id,
            "blue_policy_ref": blue_policy_ref,
            "episode": ep,
            **t,
            **e,
        }
        rows.append(row)
    return pd.DataFrame(rows)


def build_episode_features_dataframe(manifest_rows: list[dict[str, str]]) -> pd.DataFrame:
    parts = []
    for m in manifest_rows:
        df = build_episode_table_for_job(
            sync_folder=m["sync_folder"],
            job_id=m["job_id"],
            blue_policy_ref=m["blue_policy_ref"],
            evaluation_results_path=Path(m["evaluation_results_path"]),
            evaluation_steps_path=Path(m["evaluation_steps_path"]),
        )
        parts.append(df)
    return pd.concat(parts, ignore_index=True)
