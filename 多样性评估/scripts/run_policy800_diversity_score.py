#!/usr/bin/env python3
"""
基于 policy800_cluster_eval 产物计算“策略多样性百分制”。
当前标准（四维）：
Score = 100 * (0.30*A + 0.25*B + 0.25*C + 0.20*D)
A 行为分离度（聚类是否分得开）
B 覆盖与均衡度（策略是否覆盖多类行为、且不塌缩）
C 结果可辨性（不同簇在胜率/步长/燃料上是否有区分）
D 动作分布多样性（动作强度/方向/时序是否不同）
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
BASE_DIR = os.environ.get("POLICY800_CLUSTER_DIR", os.path.join(ROOT_DIR, "policy800_cluster_eval_copy"))
DATA_DIR = os.environ.get("POLICY800_DATA_DIR", os.path.join(ROOT_DIR, "..", "策略800_nosum"))
FIG_DIR = os.path.join(BASE_DIR, "figures")

METHOD_WEIGHTS = {
    "kmeans": 0.30,
    "gmm": 0.30,
    "agglomerative": 0.20,
    "spectral": 0.20,
}

DIM_WEIGHTS = {
    "A_behavior_separation": 0.30,
    "B_coverage_balance": 0.25,
    "C_efficiency_discriminability": 0.25,
    "D_action_distribution_diversity": 0.20,
}


@dataclass
class MethodArtifacts:
    method: str
    k_search: str
    labels: str
    metrics: str


ARTIFACTS: List[MethodArtifacts] = [
    MethodArtifacts("kmeans", "kmeans_k_search_scores.csv", "kmeans_cluster_labels.csv", "kmeans_cluster_metrics.csv"),
    MethodArtifacts("gmm", "gmm_k_search_scores.csv", "gmm_cluster_labels.csv", "gmm_cluster_metrics.csv"),
    MethodArtifacts("agglomerative", "agglomerative_k_search_scores.csv", "agglomerative_cluster_labels.csv", "agglomerative_cluster_metrics.csv"),
    MethodArtifacts("spectral", "spectral_k_search_scores.csv", "spectral_cluster_labels.csv", "spectral_cluster_metrics.csv"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="计算 policy800 多样性百分制（四维标准）")
    p.add_argument("--cluster-dir", type=str, default=BASE_DIR, help="policy800_cluster_eval 目录")
    p.add_argument("--data-dir", type=str, default=DATA_DIR, help="策略评估数据目录（含 */evaluation_steps.jsonl）")
    return p.parse_args()


def clip01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def weighted_mean(values: Dict[str, float], weights: Dict[str, float]) -> float:
    num = 0.0
    den = 0.0
    for k, v in values.items():
        if np.isnan(v):
            continue
        w = float(weights.get(k, 0.0))
        num += w * float(v)
        den += w
    return float(num / den) if den > 0 else float("nan")


def ensure_dir() -> None:
    os.makedirs(BASE_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)


def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(BASE_DIR, name))


# ===================== A: behavior separation =====================
def compute_A(method_best_rows: Dict[str, pd.Series]) -> Dict[str, float]:
    silhouettes = {m: float(r["silhouette"]) for m, r in method_best_rows.items()}
    dbs = {m: float(r["davies_bouldin"]) for m, r in method_best_rows.items()}
    sil_vals = np.array(list(silhouettes.values()), dtype=float)
    db_vals = np.array(list(dbs.values()), dtype=float)
    sil_min, sil_max = float(sil_vals.min()), float(sil_vals.max())
    db_min, db_max = float(db_vals.min()), float(db_vals.max())

    out = {}
    for m in silhouettes:
        sil_norm = 1.0 if math.isclose(sil_min, sil_max) else (silhouettes[m] - sil_min) / (sil_max - sil_min)
        db_inv = 1.0 if math.isclose(db_min, db_max) else (db_max - dbs[m]) / (db_max - db_min)
        out[m] = clip01(0.70 * sil_norm + 0.30 * db_inv)
    return out


# ===================== B: coverage & balance =====================
def normalized_entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    if len(p) <= 1:
        return 0.0
    h = -np.sum(p * np.log(p))
    return float(h / np.log(len(p)))


def compute_B_policy_scores(labels_df: pd.DataFrame, cluster_col: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    all_clusters = sorted(labels_df[cluster_col].unique().tolist())
    k = max(1, len(all_clusters))
    for policy, g in labels_df.groupby("policy"):
        counts = g[cluster_col].value_counts().reindex(all_clusters, fill_value=0)
        p = (counts / max(1, counts.sum())).values.astype(float)
        coverage = float((counts > 0).sum() / k)
        entropy = normalized_entropy(p)
        out[str(policy)] = clip01(0.5 * coverage + 0.5 * entropy)
    return out


# ===================== C: efficiency discriminability =====================
def diff_score_from_metric(x: np.ndarray) -> float:
    eps = 1e-8
    mu = float(np.mean(x))
    sd = float(np.std(x))
    span = float(np.max(x) - np.min(x))
    cv = sd / (abs(mu) + eps)
    span_norm = span / (abs(mu) + eps)
    cv_scaled = clip01(cv / 1.0)
    span_scaled = clip01(span_norm / 2.0)
    return clip01(0.5 * cv_scaled + 0.5 * span_scaled)


def compute_C(metrics_df: pd.DataFrame) -> float:
    fields = ["success_rate", "mean_len", "mean_blue_fuel_used", "mean_red_fuel_used"]
    vals = []
    for f in fields:
        vals.append(diff_score_from_metric(metrics_df[f].values.astype(float)))
    return float(np.mean(vals))


# ===================== D: action distribution diversity =====================
def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    eps = 1e-12
    p = np.asarray(p, dtype=float) + eps
    q = np.asarray(q, dtype=float) + eps
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log2(p / m)))
    kl_qm = float(np.sum(q * np.log2(q / m)))
    return float(max(0.0, min(1.0, 0.5 * (kl_pm + kl_qm))))


def hist_prob(x: np.ndarray, bins: np.ndarray) -> np.ndarray:
    if x.size == 0:
        out = np.ones(len(bins) - 1, dtype=float)
        return out / out.sum()
    h, _ = np.histogram(x, bins=bins)
    h = h.astype(float)
    if h.sum() <= 0:
        h = np.ones_like(h)
    return h / h.sum()


def parse_policy_actions(data_dir: str) -> Dict[str, Dict[str, np.ndarray]]:
    """从 */evaluation_steps.jsonl 读取动作三元组与每回合 action_mag 变化特征。"""
    policy_stats: Dict[str, Dict[str, List[float]]] = {}

    for policy in sorted(os.listdir(data_dir)):
        pdir = os.path.join(data_dir, policy)
        if not os.path.isdir(pdir):
            continue
        step_file = os.path.join(pdir, "evaluation_steps.jsonl")
        if not os.path.exists(step_file):
            continue

        mags: List[float] = []
        thetas: List[float] = []
        phis: List[float] = []
        ep_mag_seq: Dict[int, List[float]] = {}

        with open(step_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    j = json.loads(line)
                except Exception:
                    continue
                act = j.get("action")
                if not isinstance(act, list) or len(act) < 3:
                    continue
                try:
                    mag = float(act[0])
                    theta = float(act[1])
                    phi = float(act[2])
                except Exception:
                    continue
                mags.append(mag)
                thetas.append(theta)
                phis.append(phi)

                ep = j.get("episode")
                if isinstance(ep, int):
                    ep_mag_seq.setdefault(ep, []).append(mag)

        mag_diff: List[float] = []
        for seq in ep_mag_seq.values():
            if len(seq) <= 1:
                continue
            arr = np.asarray(seq, dtype=float)
            mad = float(np.mean(np.abs(np.diff(arr))))
            mag_diff.append(mad)

        policy_stats[policy] = {
            "mag": np.asarray(mags, dtype=float),
            "theta": np.asarray(thetas, dtype=float),
            "phi": np.asarray(phis, dtype=float),
            "mag_diff": np.asarray(mag_diff if mag_diff else [0.0], dtype=float),
        }

    return policy_stats


def compute_D_action_diversity(data_dir: str) -> Tuple[float, Dict[str, float]]:
    """返回 fused D 分数 [0,1] 及子项。"""
    policy_stats = parse_policy_actions(data_dir)
    policies = sorted(policy_stats.keys())
    if len(policies) <= 1:
        return 0.0, {"mag_jsd": 0.0, "dir_jsd": 0.0, "temporal_jsd": 0.0}

    all_mag = np.concatenate([policy_stats[p]["mag"] for p in policies if policy_stats[p]["mag"].size > 0])
    all_theta = np.concatenate([policy_stats[p]["theta"] for p in policies if policy_stats[p]["theta"].size > 0])
    all_phi = np.concatenate([policy_stats[p]["phi"] for p in policies if policy_stats[p]["phi"].size > 0])
    all_diff = np.concatenate([policy_stats[p]["mag_diff"] for p in policies if policy_stats[p]["mag_diff"].size > 0])

    def safe_bins(x: np.ndarray, n: int = 20) -> np.ndarray:
        if x.size == 0:
            return np.linspace(0.0, 1.0, n + 1)
        lo, hi = float(np.percentile(x, 1)), float(np.percentile(x, 99))
        if math.isclose(lo, hi):
            lo -= 1e-6
            hi += 1e-6
        return np.linspace(lo, hi, n + 1)

    mag_bins = safe_bins(all_mag, 20)
    theta_bins = safe_bins(all_theta, 24)
    phi_bins = safe_bins(all_phi, 24)
    diff_bins = safe_bins(all_diff, 20)

    pair_mag = []
    pair_dir = []
    pair_temporal = []
    for a, b in itertools.combinations(policies, 2):
        pa, pb = policy_stats[a], policy_stats[b]

        p_mag = hist_prob(pa["mag"], mag_bins)
        q_mag = hist_prob(pb["mag"], mag_bins)
        pair_mag.append(js_divergence(p_mag, q_mag))

        p_theta = hist_prob(pa["theta"], theta_bins)
        q_theta = hist_prob(pb["theta"], theta_bins)
        p_phi = hist_prob(pa["phi"], phi_bins)
        q_phi = hist_prob(pb["phi"], phi_bins)
        pair_dir.append(0.5 * js_divergence(p_theta, q_theta) + 0.5 * js_divergence(p_phi, q_phi))

        p_diff = hist_prob(pa["mag_diff"], diff_bins)
        q_diff = hist_prob(pb["mag_diff"], diff_bins)
        pair_temporal.append(js_divergence(p_diff, q_diff))

    mag_jsd = float(np.mean(pair_mag)) if pair_mag else 0.0
    dir_jsd = float(np.mean(pair_dir)) if pair_dir else 0.0
    temporal_jsd = float(np.mean(pair_temporal)) if pair_temporal else 0.0

    # 经验标定：动作分布 JSD 在本任务常见落点较低，扩大到 [0,1] 量纲
    mag_scaled = clip01(mag_jsd / 0.08)
    dir_scaled = clip01(dir_jsd / 0.08)
    temporal_scaled = clip01(temporal_jsd / 0.08)

    d = clip01(0.5 * mag_scaled + 0.3 * dir_scaled + 0.2 * temporal_scaled)
    detail = {
        "mag_jsd": mag_jsd,
        "dir_jsd": dir_jsd,
        "temporal_jsd": temporal_jsd,
    }
    return d, detail


def render_component_plot(dim_scores: Dict[str, float]) -> None:
    vals = [100.0 * dim_scores[k] for k in DIM_WEIGHTS]
    labels = ["A Separation", "B CoverageBalance", "C EfficiencyDiff", "D ActionDiversity"]
    plt.figure(figsize=(8, 4.2))
    bars = plt.bar(labels, vals)
    plt.ylim(0, 100)
    plt.ylabel("Subscore (0-100)")
    plt.title("Diversity Score Components")
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "diversity_score_components.png"), dpi=220)
    plt.close()


def render_waterfall(dim_scores: Dict[str, float], total_score: float) -> None:
    labels = ["A", "B", "C", "D", "Total"]
    contrib = [100.0 * DIM_WEIGHTS[k] * dim_scores[k] for k in DIM_WEIGHTS]
    cum = np.cumsum([0.0] + contrib[:-1]).tolist()
    plt.figure(figsize=(8, 4.2))
    for i, (c, btm) in enumerate(zip(contrib, cum)):
        plt.bar(i, c, bottom=btm)
        plt.text(i, btm + c + 0.5, f"+{c:.1f}", ha="center", va="bottom", fontsize=9)
    plt.bar(len(contrib), total_score)
    plt.text(len(contrib), total_score + 0.5, f"{total_score:.1f}", ha="center", va="bottom", fontsize=9)
    plt.xticks(range(len(labels)), labels)
    plt.ylabel("Score Contribution")
    plt.title("Diversity Score Waterfall")
    plt.ylim(0, 100)
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "diversity_score_waterfall.png"), dpi=220)
    plt.close()


def main() -> None:
    global BASE_DIR, DATA_DIR, FIG_DIR
    args = parse_args()
    BASE_DIR = os.path.abspath(args.cluster_dir)
    DATA_DIR = os.path.abspath(args.data_dir)
    FIG_DIR = os.path.join(BASE_DIR, "figures")

    ensure_dir()

    method_best_rows: Dict[str, pd.Series] = {}
    method_B_policy_scores: Dict[str, Dict[str, float]] = {}
    method_C: Dict[str, float] = {}
    mapping_rows: List[Dict[str, str]] = []

    for a in ARTIFACTS:
        kdf = load_csv(a.k_search)
        idx = int(kdf["silhouette"].idxmax())
        best = kdf.loc[idx]
        method_best_rows[a.method] = best

        ldf = load_csv(a.labels)
        cluster_col = [c for c in ldf.columns if c.endswith("_cluster")][0]
        method_B_policy_scores[a.method] = compute_B_policy_scores(ldf, cluster_col)

        mdf = load_csv(a.metrics)
        method_C[a.method] = compute_C(mdf)

        mapping_rows.extend(
            [
                {"subscore": "A", "method": a.method, "input_file": a.k_search, "fields": "silhouette,davies_bouldin"},
                {"subscore": "B", "method": a.method, "input_file": a.labels, "fields": f"policy,{cluster_col}"},
                {
                    "subscore": "C",
                    "method": a.method,
                    "input_file": a.metrics,
                    "fields": "success_rate,mean_len,mean_blue_fuel_used,mean_red_fuel_used",
                },
            ]
        )

    A_method = compute_A(method_best_rows)
    B_method = {m: float(np.mean(list(p.values()))) for m, p in method_B_policy_scores.items()}
    C_method = method_C
    D_global, D_detail = compute_D_action_diversity(DATA_DIR)

    dim_scores = {
        "A_behavior_separation": weighted_mean(A_method, METHOD_WEIGHTS),
        "B_coverage_balance": weighted_mean(B_method, METHOD_WEIGHTS),
        "C_efficiency_discriminability": weighted_mean(C_method, METHOD_WEIGHTS),
        "D_action_distribution_diversity": D_global,
    }

    total_score = 100.0 * sum(DIM_WEIGHTS[k] * dim_scores[k] for k in DIM_WEIGHTS)
    total_score = float(max(0.0, min(100.0, round(total_score, 1))))

    if total_score >= 85:
        level = "高多样性"
    elif total_score >= 70:
        level = "较高多样性"
    elif total_score >= 55:
        level = "中等多样性"
    else:
        level = "多样性不足"

    method_detail_rows = []
    for m in METHOD_WEIGHTS:
        method_detail_rows.append(
            {
                "method": m,
                "weight": METHOD_WEIGHTS[m],
                "A_behavior_separation": round(100.0 * A_method[m], 2),
                "B_coverage_balance": round(100.0 * B_method[m], 2),
                "C_efficiency_discriminability": round(100.0 * C_method[m], 2),
                "D_action_distribution_diversity": round(100.0 * D_global, 2),
            }
        )

    score_rows = []
    for k in DIM_WEIGHTS:
        score_rows.append(
            {
                "dimension": k,
                "raw_0_1": round(float(dim_scores[k]), 6),
                "score_0_100": round(float(100.0 * dim_scores[k]), 2),
                "weight": DIM_WEIGHTS[k],
                "weighted_contribution": round(float(100.0 * DIM_WEIGHTS[k] * dim_scores[k]), 2),
            }
        )
    score_rows.append(
        {
            "dimension": "TOTAL",
            "raw_0_1": round(total_score / 100.0, 6),
            "score_0_100": total_score,
            "weight": 1.0,
            "weighted_contribution": total_score,
        }
    )
    pd.DataFrame(score_rows).to_csv(os.path.join(BASE_DIR, "diversity_score_breakdown.csv"), index=False)

    all_policies = sorted({p for d in method_B_policy_scores.values() for p in d.keys()})
    policy_rows = []
    for p in all_policies:
        row = {"policy": p}
        vals = {}
        for m in METHOD_WEIGHTS:
            v = method_B_policy_scores[m].get(p, float("nan"))
            row[f"{m}_B"] = round(100.0 * v, 2) if not np.isnan(v) else None
            vals[m] = v
        fused = 100.0 * weighted_mean(vals, METHOD_WEIGHTS)
        row["B_fused_score_0_100"] = round(fused, 2)
        policy_rows.append(row)
    pd.DataFrame(policy_rows).to_csv(os.path.join(BASE_DIR, "diversity_score_policy_subscores.csv"), index=False)

    mapping_rows.append(
        {
            "subscore": "D",
            "method": "global",
            "input_file": "策略数据目录/*/evaluation_steps.jsonl",
            "fields": "action[mag,theta,phi],episode-temporal-action_mag",
        }
    )
    pd.DataFrame(mapping_rows).to_csv(os.path.join(BASE_DIR, "diversity_score_input_mapping.csv"), index=False)

    method_detail_df = pd.DataFrame(method_detail_rows)
    method_detail_df.to_csv(os.path.join(BASE_DIR, "diversity_score_method_details.csv"), index=False)

    payload = {
        "total_score_0_100": total_score,
        "level": level,
        "dimension_scores_0_100": {k: round(100.0 * v, 2) for k, v in dim_scores.items()},
        "dimension_weights": DIM_WEIGHTS,
        "method_weights": METHOD_WEIGHTS,
        "method_dimension_scores_0_100": method_detail_rows,
        "D_action_detail": {
            "raw_jsd": D_detail,
            "scaled_formula": "D = 0.5*clip(mag_jsd/0.08)+0.3*clip(dir_jsd/0.08)+0.2*clip(temporal_jsd/0.08)",
            "data_dir": DATA_DIR,
        },
    }
    with open(os.path.join(BASE_DIR, "diversity_score_breakdown.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    lines = [
        "# 策略多样性百分制评分标准",
        "",
        "## 1. 评分目标",
        "在 `policy800_cluster_eval` 现有产物基础上，建立 0-100 的可复现评分，用于衡量策略集合的行为多样性。",
        "",
        "## 2. 总分公式",
        "- 总分：`Score = 100 * (0.30*A + 0.25*B + 0.25*C + 0.20*D)`",
        "- 子分均归一到 `[0,1]`，最终保留 1 位小数并截断到 `[0,100]`。",
        "",
        "## 3. 子分定义与输入",
        "- `A 行为分离度`：来自 `*_k_search_scores.csv` 的最优 `silhouette` 与 `davies_bouldin`（反向），跨算法加权融合。",
        "- `B 覆盖与均衡度`：来自 `*_cluster_labels.csv` 的策略-簇分布，计算覆盖度与归一化熵后融合。",
        "- `C 结果可辨性`：来自 `*_cluster_metrics.csv` 的簇间差异（success/长度/蓝方燃料/红方燃料）。",
        "- `D 动作分布多样性`：来自 `策略数据目录/*/evaluation_steps.jsonl` 的 `action=[mag,theta,phi]` 及回合内 `action_mag` 时序变化。",
        "",
        "## 4. 归一化与融合规则",
        "- `A` 在方法间做 min-max（silhouette 正向、DBI 反向），单方法内 `0.7*sil + 0.3*dbi_inv`。",
        "- `B` 单策略内 `0.5*coverage + 0.5*entropy_norm`，再对策略求均值；最后跨方法加权。",
        "- `C` 对四类业务指标计算簇间离散度（CV 与跨度融合），再跨指标/方法求平均。",
        "- `D` 取策略两两动作分布 JSD（强度/方向/时序）融合：`0.5*mag + 0.3*dir + 0.2*temporal`，并做经验标定。",
        "",
        "## 5. 等级阈值",
        "- `85-100`：高多样性",
        "- `70-84`：较高多样性",
        "- `55-69`：中等多样性",
        "- `<55`：多样性不足",
        "",
        "## 6. 本次计算结果",
        f"- 总分：`{total_score}` / 100",
        f"- 等级：`{level}`",
        "- 分项分见 `diversity_score_breakdown.csv`，策略级子分见 `diversity_score_policy_subscores.csv`。",
    ]
    with open(os.path.join(BASE_DIR, "diversity_score_standard.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    render_component_plot(dim_scores)
    render_waterfall(dim_scores, total_score)

    print(f"diversity score done: {total_score} ({level})")


if __name__ == "__main__":
    main()
