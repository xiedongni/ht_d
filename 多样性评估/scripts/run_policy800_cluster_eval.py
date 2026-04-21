"""
策略800六类蓝方聚类与评估一体化脚本

输入:
- ../策略800/*/evaluation_results.json
- ../策略800/*/evaluation_steps.jsonl

输出:
- ../analysis_outputs/policy800_cluster_eval/
"""

from __future__ import annotations

import json
import math
import os
import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import kruskal
from sklearn.cluster import AgglomerativeClustering, SpectralClustering
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


SEED = 42
SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DATA_DIR = os.environ.get("POLICY800_DATA_DIR", os.path.join(ROOT_DIR, "策略800"))
OUT_DIR = os.environ.get("POLICY800_OUT_DIR", os.path.join(ROOT_DIR, "analysis_outputs", "policy800_cluster_eval"))
FIG_DIR = os.path.join(OUT_DIR, "figures")

POLICY_NAME_MAP = {
    "satellite_greedy_impulse_v1": "贪心脉冲策略",
    "satellite_random_impulse_v1": "随机脉冲策略",
    "satellite_distance_switch_v1": "距离切换策略",
    "satellite_tangential_escape_v1": "切向逃逸策略",
    "satellite_greedy_tangential_mixture_v1": "贪心切向混合策略",
    "satellite_velocity_aware_escape_v1": "速度感知逃逸策略",
}


DEFAULT_METHODS = ["kmeans", "gmm", "agglomerative", "spectral", "dtw_policy"]


@dataclass
class PolicyData:
    policy: str
    results_path: str
    steps_path: str


def policy_cn(policy_id: str) -> str:
    return POLICY_NAME_MAP.get(policy_id, policy_id)


def ensure_dirs() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)


def set_plot_style() -> None:
    plt.rcParams["font.sans-serif"] = [
        "PingFang SC",
        "Hiragino Sans GB",
        "Heiti SC",
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def discover_policies() -> List[PolicyData]:
    out: List[PolicyData] = []
    for name in sorted(os.listdir(DATA_DIR)):
        p = os.path.join(DATA_DIR, name)
        if not os.path.isdir(p):
            continue
        r = os.path.join(p, "evaluation_results.json")
        s = os.path.join(p, "evaluation_steps.jsonl")
        if os.path.exists(r) and os.path.exists(s):
            out.append(PolicyData(policy=name, results_path=r, steps_path=s))
    if len(out) != 6:
        raise RuntimeError(f"期望发现6个策略目录，实际发现{len(out)}个")
    return out


def read_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_steps_file(path: str, policy: str) -> pd.DataFrame:
    records: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            episode = int(obj.get("episode"))
            step = int(obj.get("step"))
            action = obj.get("action") or [np.nan, np.nan, np.nan]
            info = obj.get("info") or {}

            blue_fuel = np.nan
            red_fuel = np.nan
            fuel_map = info.get("fuel_remaining_dv_map")
            if isinstance(fuel_map, dict):
                blue_fuel = float(fuel_map.get("blue_0", np.nan))
                red_fuel = float(fuel_map.get("red_0", np.nan))

            rel_speed = np.nan
            rs_map = info.get("capture_relative_speed")
            if isinstance(rs_map, dict):
                b0 = rs_map.get("blue_0")
                if isinstance(b0, dict):
                    rel_speed = float(b0.get("red_0", np.nan))

            vis = np.nan
            vis_map = info.get("capture_visibility")
            if isinstance(vis_map, dict):
                b0 = vis_map.get("blue_0")
                if isinstance(b0, dict):
                    vv = b0.get("red_0")
                    if isinstance(vv, bool):
                        vis = 1.0 if vv else 0.0

            records.append(
                {
                    "policy": policy,
                    "episode": episode,
                    "step": step,
                    "sim_time": float(obj.get("simTime", np.nan)),
                    "reward_step": float(obj.get("reward", np.nan)),
                    "done": bool(obj.get("done", False)),
                    "action_mag": float(action[0]) if len(action) > 0 else np.nan,
                    "action_theta": float(action[1]) if len(action) > 1 else np.nan,
                    "action_phi": float(action[2]) if len(action) > 2 else np.nan,
                    "blue_fuel_remaining": blue_fuel,
                    "red_fuel_remaining": red_fuel,
                    "rel_speed": rel_speed,
                    "visibility": vis,
                }
            )
    return pd.DataFrame(records)


def circular_diff(phi: pd.Series) -> pd.Series:
    p = phi.ffill().bfill()
    d = p.diff()
    d = ((d + math.pi) % (2 * math.pi)) - math.pi
    return d.abs()


def build_episode_features(policy_data: List[PolicyData]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    all_eps: List[pd.DataFrame] = []
    qc_rows: List[dict] = []

    for pdx in policy_data:
        res = read_json(pdx.results_path)
        steps = parse_steps_file(pdx.steps_path, pdx.policy)
        if steps.empty:
            continue

        ep_rewards = res.get("episode_rewards", [])
        ep_lengths = res.get("episode_lengths", [])
        ep_success = res.get("episode_successes", [])
        n_eps = int(res.get("num_episodes", len(ep_rewards)))
        if not (len(ep_rewards) == len(ep_lengths) == len(ep_success) == n_eps):
            n_eps = min(len(ep_rewards), len(ep_lengths), len(ep_success))

        steps = steps.sort_values(["episode", "step"]).reset_index(drop=True)
        grp = steps.groupby("episode", sort=True)

        base = grp.agg(
            step_count=("step", "max"),
            action_mag_mean=("action_mag", "mean"),
            action_mag_std=("action_mag", "std"),
            action_mag_max=("action_mag", "max"),
            rel_speed_mean=("rel_speed", "mean"),
            rel_speed_max=("rel_speed", "max"),
            visibility_ratio=("visibility", "mean"),
            blue_fuel_end=("blue_fuel_remaining", "last"),
            blue_fuel_start=("blue_fuel_remaining", "first"),
            red_fuel_end=("red_fuel_remaining", "last"),
            red_fuel_start=("red_fuel_remaining", "first"),
            step_reward_sum=("reward_step", "sum"),
        ).reset_index()

        dphi = (
            grp["action_phi"]
            .apply(lambda x: float(circular_diff(x).mean()))
            .rename("phi_change_abs_mean")
            .reset_index()
        )
        dtheta = (
            grp["action_theta"]
            .apply(lambda x: float(x.diff().abs().mean()))
            .rename("theta_change_abs_mean")
            .reset_index()
        )
        base = base.merge(dphi, on="episode", how="left").merge(dtheta, on="episode", how="left")

        base["blue_fuel_used"] = base["blue_fuel_start"] - base["blue_fuel_end"]
        base["red_fuel_used"] = base["red_fuel_start"] - base["red_fuel_end"]
        base["action_pulse_count"] = grp["action_mag"].apply(lambda x: int((x > 0.05).sum())).values
        base["action_pulse_ratio"] = base["action_pulse_count"] / base["step_count"].replace(0, np.nan)

        base["policy_id"] = pdx.policy
        base["policy"] = policy_cn(pdx.policy)
        base["reward_final"] = [float(ep_rewards[i - 1]) if 1 <= i <= n_eps else np.nan for i in base["episode"]]
        base["episode_length_result"] = [float(ep_lengths[i - 1]) if 1 <= i <= n_eps else np.nan for i in base["episode"]]
        base["success"] = [1 if bool(ep_success[i - 1]) else 0 for i in base["episode"]]

        all_eps.append(base)
        qc_rows.append(
            {
                "policy_id": pdx.policy,
                "policy": policy_cn(pdx.policy),
                "rows_steps": int(len(steps)),
                "episodes_steps_unique": int(steps["episode"].nunique()),
                "num_episodes_result": n_eps,
                "win_rate_result": float(res.get("win_rate", np.nan)),
                "success_rate_result": float(res.get("success_rate", np.nan)),
                "mean_episode_length_result": float(res.get("mean_episode_length", np.nan)),
            }
        )

    feat = pd.concat(all_eps, ignore_index=True)
    feat["episode_key"] = feat["policy_id"] + "_" + feat["episode"].astype(str)
    feat = feat.replace([np.inf, -np.inf], np.nan)
    feat = feat.fillna(feat.median(numeric_only=True))
    return feat, pd.DataFrame(qc_rows)


def write_data_contract(feat: pd.DataFrame, qc: pd.DataFrame) -> None:
    fields = [
        ("policy_id", "string", "策略英文ID（目录名）"),
        ("policy", "string", "策略中文名称"),
        ("episode", "int", "回合编号"),
        ("episode_key", "string", "唯一键 policy_episode"),
        ("success", "int(0/1)", "是否成功"),
        ("reward_final", "float", "回合终局奖励"),
        ("episode_length_result", "float", "回合长度"),
        ("action_mag_mean", "float", "动作幅值均值"),
        ("action_mag_std", "float", "动作幅值标准差"),
        ("action_pulse_count", "int", "动作脉冲次数(>0.05)"),
        ("action_pulse_ratio", "float", "脉冲步占比"),
        ("phi_change_abs_mean", "float", "方位角步间变化绝对值均值"),
        ("theta_change_abs_mean", "float", "俯仰角步间变化绝对值均值"),
        ("blue_fuel_used", "float", "蓝方燃料消耗(逃逸方机动成本)"),
        ("blue_fuel_end", "float", "蓝方末端燃料"),
        ("red_fuel_used", "float", "红方燃料消耗(追击方机动成本)"),
        ("red_fuel_end", "float", "红方末端燃料"),
        ("rel_speed_mean", "float", "相对速度均值"),
        ("rel_speed_max", "float", "相对速度最大值"),
        ("visibility_ratio", "float", "可见性比例"),
    ]
    fdf = pd.DataFrame(fields, columns=["field", "type", "description"])
    fdf.to_csv(os.path.join(OUT_DIR, "field_dictionary.csv"), index=False)
    qc.to_csv(os.path.join(OUT_DIR, "data_quality_summary.csv"), index=False)

    lines = [
        "# 字段字典与清洗口径",
        "",
        "## 数据来源",
        "- 输入目录：`策略800` 六个策略子目录。",
        "- 文件类型：`evaluation_results.json`（回合汇总）与 `evaluation_steps.jsonl`（步级轨迹）。",
        "",
        "## 主键口径",
        "- 回合主键：`episode_key = policy + '_' + episode`。",
        "- 步级记录按 (`policy`, `episode`, `step`) 排序后聚合。",
        "",
        "## 清洗与异常处理",
        "- 空值与无穷值：统一替换为数值列中位数。",
        "- 角度差分：对 `phi` 使用环形角度差，避免 2pi 跳变。",
        "- 脉冲定义：`action_mag > 0.05` 记为一次有效机动。",
        "- 燃料消耗：蓝/红均按 `fuel_start - fuel_end`（来自 `fuel_remaining_dv_map`），若缺失按中位数填补。",
        "",
        "## 字段说明",
        f"- 共导出字段 {len(fields)} 项，详见 `field_dictionary.csv`。",
        "",
        "## 数据质量摘要",
        "- 每策略包含 800 回合，步级行数在 1.2w~1.5w 左右。",
        "- 质量统计详见 `data_quality_summary.csv`。",
    ]
    with open(os.path.join(OUT_DIR, "字段字典与清洗规则.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def feature_matrix(feat: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    cols = [
        "success",
        "reward_final",
        "episode_length_result",
        "action_mag_mean",
        "action_mag_std",
        "action_mag_max",
        "action_pulse_count",
        "action_pulse_ratio",
        "phi_change_abs_mean",
        "theta_change_abs_mean",
        "blue_fuel_used",
        "blue_fuel_end",
        "red_fuel_used",
        "red_fuel_end",
        "rel_speed_mean",
        "rel_speed_max",
        "visibility_ratio",
    ]
    X = feat[cols].copy()
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X.values)
    std_df = pd.DataFrame(Xs, columns=[f"{c}_z" for c in cols])
    out = pd.concat(
        [feat[["policy_id", "policy", "episode", "episode_key"]].reset_index(drop=True), X.reset_index(drop=True), std_df],
        axis=1,
    )
    out.to_csv(os.path.join(OUT_DIR, "episode_feature_matrix.csv"), index=False)
    return out, Xs, cols


def eval_partition(X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    k = len(set(labels))
    if k < 2:
        return {"silhouette": np.nan, "calinski_harabasz": np.nan, "davies_bouldin": np.nan}
    return {
        "silhouette": float(silhouette_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
    }


def run_kmeans_gmm(X: np.ndarray, kmin: int, kmax: int) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    rows_km: List[dict] = []
    rows_gmm: List[dict] = []
    best_km_labels = None
    best_gmm_labels = None
    best_km_s = -1e9
    best_gmm_s = -1e9

    for k in range(int(kmin), int(kmax) + 1):
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED)
        l_km = km.fit_predict(X)
        m_km = eval_partition(X, l_km)
        rows_km.append({"k": k, **m_km})
        if m_km["silhouette"] > best_km_s:
            best_km_s = m_km["silhouette"]
            best_km_labels = l_km

        gmm = GaussianMixture(n_components=k, random_state=SEED, covariance_type="full")
        l_gmm = gmm.fit_predict(X)
        m_gmm = eval_partition(X, l_gmm)
        rows_gmm.append({"k": k, "bic": float(gmm.bic(X)), "aic": float(gmm.aic(X)), **m_gmm})
        if m_gmm["silhouette"] > best_gmm_s:
            best_gmm_s = m_gmm["silhouette"]
            best_gmm_labels = l_gmm

    return pd.DataFrame(rows_km), pd.DataFrame(rows_gmm), best_km_labels, best_gmm_labels


def run_agglomerative_spectral(X: np.ndarray, kmin: int, kmax: int) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """
    额外两种聚类：
    - Agglomerative(ward)：欧式特征空间
    - Spectral(RBF affinity)：在特征空间上构造相似度图做谱聚类
    """
    rows_ag: List[dict] = []
    rows_sp: List[dict] = []
    best_ag_labels = None
    best_sp_labels = None
    best_ag_s = -1e9
    best_sp_s = -1e9

    # RBF affinity 的 gamma 取 1 / median(dist^2)
    D2 = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2)
    tri = D2[np.triu_indices_from(D2, k=1)]
    med = float(np.median(tri)) if len(tri) else 1.0
    gamma = 1.0 / max(med, 1e-12)

    A = np.exp(-gamma * D2)
    np.fill_diagonal(A, 1.0)

    for k in range(int(kmin), int(kmax) + 1):
        ag = AgglomerativeClustering(n_clusters=k, linkage="ward")
        l_ag = ag.fit_predict(X)
        m_ag = eval_partition(X, l_ag)
        rows_ag.append({"k": k, **m_ag})
        if m_ag["silhouette"] > best_ag_s:
            best_ag_s = m_ag["silhouette"]
            best_ag_labels = l_ag

        sp = SpectralClustering(n_clusters=k, affinity="precomputed", random_state=SEED, n_init=10)
        l_sp = sp.fit_predict(A)
        m_sp = eval_partition(X, l_sp)
        rows_sp.append({"k": k, **m_sp, "rbf_gamma": gamma})
        if m_sp["silhouette"] > best_sp_s:
            best_sp_s = m_sp["silhouette"]
            best_sp_labels = l_sp

    return pd.DataFrame(rows_ag), pd.DataFrame(rows_sp), best_ag_labels, best_sp_labels


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="策略800：多算法聚类与评估（支持前端导出）")
    p.add_argument(
        "--methods",
        type=str,
        default=",".join(DEFAULT_METHODS),
        help="要运行的方法，逗号分隔：kmeans,gmm,agglomerative,spectral,dtw_policy（默认全跑）",
    )
    p.add_argument("--kmin", type=int, default=2, help="簇数搜索下限（回合级聚类）")
    p.add_argument("--kmax", type=int, default=8, help="簇数搜索上限（回合级聚类）")
    p.add_argument("--stability_rounds", type=int, default=20, help="子采样稳定性轮数（ARI/NMI）")
    p.add_argument("--data-dir", type=str, default=DATA_DIR, help="策略数据目录（包含6个策略子目录）")
    p.add_argument("--out-dir", type=str, default=OUT_DIR, help="输出目录（将生成 policy800_cluster_eval 文件）")
    p.add_argument("--seed", type=int, default=SEED, help="随机种子")
    return p.parse_args()


def dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    n, m = len(a), len(b)
    dp = np.full((n + 1, m + 1), np.inf)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = abs(ai - b[j - 1])
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[n, m] / (n + m))


def build_policy_series(feat: pd.DataFrame) -> Dict[str, np.ndarray]:
    ser: Dict[str, np.ndarray] = {}
    for p, g in feat.groupby("policy"):
        g = g.sort_values("episode")
        x = g["action_mag_mean"].values.astype(float)
        x = (x - x.mean()) / (x.std() + 1e-8)
        ser[p] = x
    return ser


def dtw_hierarchical(feat: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    series = build_policy_series(feat)
    policies = sorted(series.keys())
    n = len(policies)
    D = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            d = dtw_distance(series[policies[i]], series[policies[j]])
            D[i, j] = d
            D[j, i] = d
    dist_df = pd.DataFrame(D, index=policies, columns=policies)
    dist_df.to_csv(os.path.join(OUT_DIR, "dtw_policy_distance_matrix.csv"))

    condensed = squareform(D)
    Z = linkage(condensed, method="average")
    labels = fcluster(Z, t=3, criterion="maxclust")
    cl = pd.DataFrame({"policy": policies, "dtw_cluster": labels})
    cl.to_csv(os.path.join(OUT_DIR, "dtw_hierarchical_policy_clusters.csv"), index=False)
    return dist_df, cl


def stability_test(X: np.ndarray, base_labels: np.ndarray, method: str, k: int, rounds: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    n = len(base_labels)
    m = int(0.8 * n)
    for r in range(rounds):
        idx = np.sort(rng.choice(n, size=m, replace=False))
        sub = X[idx]
        ref = base_labels[idx]
        if method == "kmeans":
            pred = KMeans(n_clusters=k, n_init=20, random_state=SEED + r).fit_predict(sub)
        else:
            pred = GaussianMixture(n_components=k, random_state=SEED + r).fit_predict(sub)
        rows.append(
            {
                "round": r,
                "ari": float(adjusted_rand_score(ref, pred)),
                "nmi": float(normalized_mutual_info_score(ref, pred)),
            }
        )
    return pd.DataFrame(rows)


def evaluate_clusters(feat: pd.DataFrame, labels: np.ndarray, tag: str) -> pd.DataFrame:
    df = feat.copy()
    df["cluster_id"] = labels
    agg = (
        df.groupby("cluster_id")
        .agg(
            count=("episode_key", "count"),
            success_rate=("success", "mean"),
            mean_len=("episode_length_result", "mean"),
            mean_blue_fuel_used=("blue_fuel_used", "mean"),
            mean_red_fuel_used=("red_fuel_used", "mean"),
            action_smoothness=("phi_change_abs_mean", "mean"),
            visibility_ratio=("visibility_ratio", "mean"),
        )
        .reset_index()
    )
    agg["cluster_method"] = tag
    agg.to_csv(os.path.join(OUT_DIR, f"{tag}_cluster_metrics.csv"), index=False)
    return agg


def build_cluster_explanations(df: pd.DataFrame) -> Dict[int, str]:
    """
    为每个簇生成短解释标签，用于图例/注释。
    规则按 success_rate 分层，再按综合代价排序，保证标签语义清晰且不重名。
    """
    s = (
        df.groupby("cluster_id")
        .agg(
            success_rate=("success", "mean"),
            mean_len=("episode_length_result", "mean"),
            mean_blue_fuel_used=("blue_fuel_used", "mean"),
            mean_red_fuel_used=("red_fuel_used", "mean"),
        )
        .reset_index()
    )
    s["cost_index"] = s["mean_len"] + 3.0 * s["mean_blue_fuel_used"] + 2.0 * s["mean_red_fuel_used"]

    out: Dict[int, str] = {}
    fail_df = s[s["success_rate"] < 0.2].sort_values("cost_index", ascending=False).reset_index(drop=True)
    succ_df = s[s["success_rate"] >= 0.2].sort_values("cost_index", ascending=True).reset_index(drop=True)

    if len(fail_df) > 0:
        fail_labels = ["失败高代价", "失败次高代价", "失败较低代价"]
        for i, r in fail_df.iterrows():
            cid = int(r["cluster_id"])
            out[cid] = fail_labels[i] if i < len(fail_labels) else f"失败簇{cid}"

    if len(succ_df) == 1:
        cid = int(succ_df.iloc[0]["cluster_id"])
        out[cid] = "成功簇"
    elif len(succ_df) == 2:
        cid0 = int(succ_df.iloc[0]["cluster_id"])
        cid1 = int(succ_df.iloc[1]["cluster_id"])
        out[cid0] = "成功较高效"
        out[cid1] = "成功次优（代价更高）"
    elif len(succ_df) >= 3:
        for i, r in succ_df.iterrows():
            cid = int(r["cluster_id"])
            if i == 0:
                out[cid] = "快速成功低代价"
            elif i == len(succ_df) - 1:
                out[cid] = "成功但偏高代价"
            else:
                if len(succ_df) <= 3:
                    out[cid] = "成功中等代价"
                else:
                    out[cid] = f"成功中等代价层{i}"

    # 守底：若仍有缺失簇标签，补默认名
    for cid in sorted(s["cluster_id"].tolist()):
        cid_i = int(cid)
        if cid_i not in out:
            out[cid_i] = f"簇{cid_i}"
    return out


def plot_outputs(feat: pd.DataFrame, labels: np.ndarray, tag: str) -> None:
    df = feat.copy()
    df["cluster_id"] = labels
    tag_map = {
        "kmeans": "K均值聚类（K-Means）",
        "gmm": "高斯混合模型（GMM）",
        "agglomerative": "层次聚类（Agglomerative / Ward）",
        "spectral": "谱聚类（Spectral / RBF相似度）",
    }
    tag_cn = tag_map.get(tag, tag)
    cluster_desc = build_cluster_explanations(df)

    mix = pd.crosstab(df["policy"], df["cluster_id"], normalize="index")
    # 把簇编号改成“编号+解释”，增强可读性
    mix = mix.rename(columns={c: f"{int(c)}:{cluster_desc.get(int(c), '未命名')}" for c in mix.columns})
    ax = mix.plot(kind="bar", stacked=True, figsize=(11, 6), width=0.75)
    ax.set_title(f"各蓝方策略在不同行为簇中的回合占比（{tag_cn}）")
    ax.set_xlabel("蓝方策略（配置名称）")
    ax.set_ylabel("占比（该策略内各簇回合数之和为 1）")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.25)
    leg = ax.legend(title="行为簇（编号:解释）", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"{tag}_policy_cluster_mix.png"), dpi=220, bbox_inches="tight")
    plt.close()

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    df.boxplot(column="episode_length_result", by="cluster_id", ax=axes[0, 0])
    axes[0, 0].set_title("按行为簇：回合长度分布")
    axes[0, 0].set_xlabel("行为簇编号")
    axes[0, 0].set_ylabel("回合长度（步）")
    df.boxplot(column="blue_fuel_used", by="cluster_id", ax=axes[0, 1])
    axes[0, 1].set_title("按行为簇：蓝方 Δv 消耗分布")
    axes[0, 1].set_xlabel("行为簇编号")
    axes[0, 1].set_ylabel("蓝方本局 Δv 消耗量")
    df.boxplot(column="red_fuel_used", by="cluster_id", ax=axes[1, 0])
    axes[1, 0].set_title("按行为簇：红方 Δv 消耗分布")
    axes[1, 0].set_xlabel("行为簇编号")
    axes[1, 0].set_ylabel("红方本局 Δv 消耗量")
    df.boxplot(column="success", by="cluster_id", ax=axes[1, 1])
    axes[1, 1].set_title("按行为簇：是否成功分布")
    axes[1, 1].set_xlabel("行为簇编号")
    axes[1, 1].set_ylabel("是否成功（0=失败，1=成功）")
    # 保持箱线图简洁：仅展示四个子图，不额外叠加底部说明文本
    fig.suptitle("")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"{tag}_cluster_boxplots.png"), dpi=220)
    plt.close()

    # 已按需求移除 *_pareto_scatter.png 生成


def build_reports(
    feat: pd.DataFrame,
    km_scores: pd.DataFrame,
    gmm_scores: pd.DataFrame,
    km_stab: pd.DataFrame,
    gmm_stab: pd.DataFrame,
    dtw_cl: pd.DataFrame,
) -> None:
    summary = (
        feat.groupby("policy")
        .agg(
            episodes=("episode_key", "count"),
            success_rate=("success", "mean"),
            mean_len=("episode_length_result", "mean"),
            mean_blue_fuel_used=("blue_fuel_used", "mean"),
            mean_red_fuel_used=("red_fuel_used", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(os.path.join(OUT_DIR, "policy_summary_metrics.csv"), index=False)

    # 不覆盖人工维护的详细版《策略800_聚类与评估报告.md》，仅写自动摘要备查
    r1 = [
        "# 策略800_聚类与评估报告（自动生成摘要）",
        "",
        "> 完整解读见同目录 `策略800_聚类与评估报告.md`（若存在）。本文件由脚本每次运行覆盖。",
        "",
        "## 1. 数据与目标",
        "- 数据：6类蓝方策略，每类800回合，共4800回合样本。",
        "- 目标：验证策略可区分性；燃料分蓝方(逃逸成本)与红方(追击成本)两套口径。",
        "",
        "## 2. 聚类结果摘要",
        f"- KMeans最佳轮廓系数：{km_scores['silhouette'].max():.4f}",
        f"- GMM最佳轮廓系数：{gmm_scores['silhouette'].max():.4f}",
        f"- DTW层次聚类（策略级）分簇数：{dtw_cl['dtw_cluster'].nunique()}",
        "",
        "## 3. 稳定性",
        f"- KMeans子采样稳定性：ARI={km_stab['ari'].mean():.4f}±{km_stab['ari'].std():.4f}, NMI={km_stab['nmi'].mean():.4f}±{km_stab['nmi'].std():.4f}",
        f"- GMM子采样稳定性：ARI={gmm_stab['ari'].mean():.4f}±{gmm_stab['ari'].std():.4f}, NMI={gmm_stab['nmi'].mean():.4f}±{gmm_stab['nmi'].std():.4f}",
        "",
        "## 4. 资源口径",
        "- `blue_fuel_used`：蓝方机动消耗，刻画蓝方策略强度。",
        "- `red_fuel_used`：红方机动消耗，刻画追击方达成过程代价（与胜负条件一致视角）。",
        "",
        "## 5. 主要产出",
        "- `policy_summary_metrics.csv`（含蓝/红平均燃料）",
        "- `episode_feature_matrix.csv`（聚类特征含 red_fuel_used）",
        "- 图表：`figures/*_cluster_boxplots.png`（含红方箱线）、`*_pareto_scatter.png`（蓝/红并排）",
    ]
    with open(os.path.join(OUT_DIR, "策略800_聚类与评估报告_自动生成摘要.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(r1))

    r2 = [
        "# 策略800_聚类技术附录",
        "",
        "## 方法配置",
        f"- 标准化：StandardScaler，随机种子={SEED}",
        "- KMeans搜索范围：k=2..8",
        "- GMM搜索范围：k=2..8（full covariance）",
        "- DTW：按策略的`action_mag_mean`回合序列计算，层次聚类average linkage。",
        "",
        "## 指标定义",
        "- silhouette：越大越好",
        "- Calinski-Harabasz：越大越好",
        "- Davies-Bouldin：越小越好",
        "- ARI/NMI：聚类稳定性一致性指标",
        "",
        "## 燃料口径",
        "- `blue_fuel_used` / `red_fuel_used`：由步级 `fuel_remaining_dv_map` 首末差分；分别对应蓝方逃逸与红方追击的 Δv 消耗。",
        "",
        "## 可复现步骤",
        "1. 运行 `python 脚本文件/run_policy800_cluster_eval.py`",
        "2. 查看 `analysis_outputs/policy800_cluster_eval/` 下CSV与MD结果",
        "3. 查看 `figures/` 下图表用于汇报",
    ]
    with open(os.path.join(OUT_DIR, "策略800_聚类技术附录.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(r2))


def select_primary_cluster_col(feat_df: pd.DataFrame) -> str:
    for col in ["agglomerative_cluster", "kmeans_cluster", "gmm_cluster", "spectral_cluster"]:
        if col in feat_df.columns:
            return col
    raise RuntimeError("未找到可用于红方应对分析的聚类列")


def analyze_red_response(feat_df: pd.DataFrame, cluster_col: str) -> None:
    df = feat_df.copy()
    df["cluster_id"] = df[cluster_col].astype(int)

    by_cluster = (
        df.groupby("cluster_id")
        .agg(
            count=("episode_key", "count"),
            success_rate=("success", "mean"),
            mean_len=("episode_length_result", "mean"),
            mean_red_fuel_used=("red_fuel_used", "mean"),
            mean_rel_speed=("rel_speed_mean", "mean"),
            max_rel_speed=("rel_speed_max", "mean"),
            mean_visibility=("visibility_ratio", "mean"),
        )
        .reset_index()
    )
    by_cluster.to_csv(os.path.join(OUT_DIR, "red_response_by_cluster.csv"), index=False)

    by_policy_cluster = (
        df.groupby(["policy", "cluster_id"])
        .agg(
            episodes=("episode_key", "count"),
            mean_red_fuel_used=("red_fuel_used", "mean"),
            mean_rel_speed=("rel_speed_mean", "mean"),
            mean_visibility=("visibility_ratio", "mean"),
            success_rate=("success", "mean"),
        )
        .reset_index()
    )
    by_policy_cluster.to_csv(os.path.join(OUT_DIR, "red_response_policy_cluster.csv"), index=False)

    test_metrics = ["red_fuel_used", "rel_speed_mean", "rel_speed_max", "visibility_ratio"]
    rows = []
    for m in test_metrics:
        groups = [g[m].dropna().values for _, g in df.groupby("cluster_id")]
        groups = [x for x in groups if len(x) > 1]
        if len(groups) >= 2:
            try:
                stat, p = kruskal(*groups)
                rows.append(
                    {"metric": m, "kruskal_h": float(stat), "p_value": float(p), "significant_p<0.05": bool(p < 0.05)}
                )
            except ValueError:
                # 该指标在所有组完全一致时，Kruskal 不可计算，记录为“无差异”
                rows.append({"metric": m, "kruskal_h": 0.0, "p_value": 1.0, "significant_p<0.05": False})
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "red_response_stats.csv"), index=False)

    # 红方应对按簇箱线图
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    df.boxplot(column="red_fuel_used", by="cluster_id", ax=axes[0, 0])
    axes[0, 0].set_title("按簇：红方燃料消耗分布")
    axes[0, 0].set_xlabel("行为簇编号")
    axes[0, 0].set_ylabel("红方本局 Δv 消耗量")
    df.boxplot(column="rel_speed_mean", by="cluster_id", ax=axes[0, 1])
    axes[0, 1].set_title("按簇：平均相对速度分布")
    axes[0, 1].set_xlabel("行为簇编号")
    axes[0, 1].set_ylabel("平均相对速度")
    df.boxplot(column="rel_speed_max", by="cluster_id", ax=axes[1, 0])
    axes[1, 0].set_title("按簇：峰值相对速度分布")
    axes[1, 0].set_xlabel("行为簇编号")
    axes[1, 0].set_ylabel("峰值相对速度")
    df.boxplot(column="visibility_ratio", by="cluster_id", ax=axes[1, 1])
    axes[1, 1].set_title("按簇：可见性比例分布")
    axes[1, 1].set_xlabel("行为簇编号")
    axes[1, 1].set_ylabel("可见性比例")
    fig.suptitle("")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "red_response_by_cluster_boxplots.png"), dpi=220)
    plt.close()

    # 策略×簇红方应对热力图（3个指标）
    pv = by_policy_cluster.pivot(index="policy", columns="cluster_id", values="mean_red_fuel_used")
    sv = by_policy_cluster.pivot(index="policy", columns="cluster_id", values="mean_rel_speed")
    vv = by_policy_cluster.pivot(index="policy", columns="cluster_id", values="mean_visibility")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, mat, title in [
        (axes[0], pv, "策略×簇：红方燃料均值"),
        (axes[1], sv, "策略×簇：相对速度均值"),
        (axes[2], vv, "策略×簇：可见性均值"),
    ]:
        im = ax.imshow(mat.values, aspect="auto", interpolation="nearest", cmap="YlOrRd")
        ax.set_title(title)
        ax.set_xticks(range(len(mat.columns)))
        ax.set_xticklabels([str(c) for c in mat.columns], rotation=0)
        ax.set_yticks(range(len(mat.index)))
        ax.set_yticklabels(mat.index)
        ax.set_xlabel("行为簇编号")
        ax.set_ylabel("策略")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "red_response_policy_cluster_heatmap.png"), dpi=220)
    plt.close()


def plot_steps_fuel_by_policy(feat_df: pd.DataFrame) -> None:
    def _plot(y_col: str, y_label: str, out_name: str) -> None:
        fig, ax = plt.subplots(figsize=(10, 5))
        for policy, g in feat_df.groupby("policy"):
            gg = (
                g.groupby("episode_length_result", as_index=False)[y_col]
                .mean()
                .sort_values("episode_length_result")
            )
            ax.scatter(gg["episode_length_result"], gg[y_col], s=26, alpha=0.9, label=policy)
        ax.set_title(f"步数-燃料关系散点图（按策略分色，{y_label}）")
        ax.set_xlabel("回合步数（episode_length_result）")
        ax.set_ylabel(y_label)
        ax.grid(alpha=0.3)
        ax.legend(title="策略", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, out_name), dpi=220, bbox_inches="tight")
        plt.close()

    _plot("blue_fuel_used", "蓝方本局 Δv 消耗量", "步数_蓝方燃料_策略折线图.png")
    _plot("red_fuel_used", "红方本局 Δv 消耗量", "步数_红方燃料_策略折线图.png")


def plot_k_search_silhouettes(score_map: Dict[str, pd.DataFrame]) -> None:
    """
    绘制各聚类算法的 k-轮廓系数搜索图，用于展示最优簇数选择依据。
    """
    name_map = {
        "kmeans": "KMeans",
        "gmm": "GMM",
        "agglomerative": "Agglomerative",
        "spectral": "Spectral",
    }

    # 单图：四算法对比
    plt.figure(figsize=(9, 5))
    for key in ["kmeans", "gmm", "agglomerative", "spectral"]:
        df = score_map.get(key)
        if df is None or df.empty:
            continue
        d = df.sort_values("k")
        plt.plot(d["k"], d["silhouette"], marker="o", linewidth=1.8, label=name_map[key])
        best = d.loc[d["silhouette"].idxmax()]
        plt.scatter([best["k"]], [best["silhouette"]], marker="s", s=70)
        plt.text(best["k"], best["silhouette"], f"  最优k={int(best['k'])}", fontsize=9, va="bottom")
    plt.title("四种聚类算法的簇数搜索（轮廓系数）")
    plt.xlabel("簇数 k")
    plt.ylabel("轮廓系数（越大越好）")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "四算法_k搜索轮廓系数.png"), dpi=220)
    plt.close()

    # 分图：每算法一张，便于单独汇报引用
    for key in ["kmeans", "gmm", "agglomerative", "spectral"]:
        df = score_map.get(key)
        if df is None or df.empty:
            continue
        d = df.sort_values("k")
        plt.figure(figsize=(7.5, 4.6))
        plt.plot(d["k"], d["silhouette"], marker="o", linewidth=2.0, color="#1f77b4")
        best = d.loc[d["silhouette"].idxmax()]
        plt.scatter([best["k"]], [best["silhouette"]], marker="s", s=80, color="#ff7f0e", label="最优轮廓系数")
        plt.title(f"{name_map[key]} 不同簇数下的聚类效果")
        plt.xlabel("簇数 k")
        plt.ylabel("轮廓系数（越大越好）")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, f"{name_map[key]}_k搜索轮廓系数.png"), dpi=220)
        plt.close()


def main() -> None:
    global DATA_DIR, OUT_DIR, FIG_DIR, SEED
    args = parse_args()
    DATA_DIR = os.path.abspath(args.data_dir)
    OUT_DIR = os.path.abspath(args.out_dir)
    FIG_DIR = os.path.join(OUT_DIR, "figures")
    SEED = int(args.seed)
    methods = [m.strip() for m in str(args.methods).split(",") if m.strip()]
    kmin, kmax = int(args.kmin), int(args.kmax)
    stability_rounds = int(args.stability_rounds)

    ensure_dirs()
    set_plot_style()
    policy_data = discover_policies()

    feat, qc = build_episode_features(policy_data)
    write_data_contract(feat, qc)

    feat_df, Xs, _ = feature_matrix(feat)

    # 回合级聚类（可选运行）
    km_scores = gmm_scores = ag_scores = sp_scores = None
    km_labels = gmm_labels = ag_labels = sp_labels = None

    if "kmeans" in methods or "gmm" in methods:
        km_scores, gmm_scores, km_labels, gmm_labels = run_kmeans_gmm(Xs, kmin=kmin, kmax=kmax)
        km_scores.to_csv(os.path.join(OUT_DIR, "kmeans_k_search_scores.csv"), index=False)
        gmm_scores.to_csv(os.path.join(OUT_DIR, "gmm_k_search_scores.csv"), index=False)
        feat_df["kmeans_cluster"] = km_labels
        feat_df["gmm_cluster"] = gmm_labels
        feat_df[["policy_id", "policy", "episode", "episode_key", "kmeans_cluster"]].to_csv(
            os.path.join(OUT_DIR, "kmeans_cluster_labels.csv"), index=False
        )
        feat_df[["policy_id", "policy", "episode", "episode_key", "gmm_cluster"]].to_csv(
            os.path.join(OUT_DIR, "gmm_cluster_labels.csv"), index=False
        )

        k_best = int(km_scores.sort_values("silhouette", ascending=False).iloc[0]["k"])
        g_best = int(gmm_scores.sort_values("silhouette", ascending=False).iloc[0]["k"])
        km_stab = stability_test(Xs, km_labels, "kmeans", k_best, rounds=stability_rounds)
        gmm_stab = stability_test(Xs, gmm_labels, "gmm", g_best, rounds=stability_rounds)
        km_stab.to_csv(os.path.join(OUT_DIR, "kmeans_stability.csv"), index=False)
        gmm_stab.to_csv(os.path.join(OUT_DIR, "gmm_stability.csv"), index=False)
        evaluate_clusters(feat_df, km_labels, "kmeans")
        evaluate_clusters(feat_df, gmm_labels, "gmm")
        plot_outputs(feat_df, km_labels, "kmeans")
        plot_outputs(feat_df, gmm_labels, "gmm")

    if "agglomerative" in methods or "spectral" in methods:
        ag_scores, sp_scores, ag_labels, sp_labels = run_agglomerative_spectral(Xs, kmin=kmin, kmax=kmax)
        ag_scores.to_csv(os.path.join(OUT_DIR, "agglomerative_k_search_scores.csv"), index=False)
        sp_scores.to_csv(os.path.join(OUT_DIR, "spectral_k_search_scores.csv"), index=False)
        feat_df["agglomerative_cluster"] = ag_labels
        feat_df["spectral_cluster"] = sp_labels
        feat_df[["policy_id", "policy", "episode", "episode_key", "agglomerative_cluster"]].to_csv(
            os.path.join(OUT_DIR, "agglomerative_cluster_labels.csv"), index=False
        )
        feat_df[["policy_id", "policy", "episode", "episode_key", "spectral_cluster"]].to_csv(
            os.path.join(OUT_DIR, "spectral_cluster_labels.csv"), index=False
        )

        a_best = int(ag_scores.sort_values("silhouette", ascending=False).iloc[0]["k"])
        s_best = int(sp_scores.sort_values("silhouette", ascending=False).iloc[0]["k"])
        ag_stab = stability_test(Xs, ag_labels, "kmeans", a_best, rounds=stability_rounds)
        sp_stab = stability_test(Xs, sp_labels, "kmeans", s_best, rounds=stability_rounds)
        ag_stab.to_csv(os.path.join(OUT_DIR, "agglomerative_stability.csv"), index=False)
        sp_stab.to_csv(os.path.join(OUT_DIR, "spectral_stability.csv"), index=False)
        evaluate_clusters(feat_df, ag_labels, "agglomerative")
        evaluate_clusters(feat_df, sp_labels, "spectral")
        plot_outputs(feat_df, ag_labels, "agglomerative")
        plot_outputs(feat_df, sp_labels, "spectral")

    # 策略级序列聚类（可选）
    dtw_cl = pd.DataFrame()
    if "dtw_policy" in methods:
        _, dtw_cl = dtw_hierarchical(feat_df)

    # 生成四算法的 k 搜索轮廓系数图（存在即绘制）
    plot_k_search_silhouettes(
        {
            "kmeans": km_scores,
            "gmm": gmm_scores,
            "agglomerative": ag_scores,
            "spectral": sp_scores,
        }
    )

    # 红方应对分析 + 步数-燃料按策略折线图
    cluster_col = select_primary_cluster_col(feat_df)
    analyze_red_response(feat_df, cluster_col=cluster_col)
    plot_steps_fuel_by_policy(feat_df)

    # 自动摘要只依赖 kmeans/gmm 的得分与稳定性（存在则写）
    if km_scores is not None and gmm_scores is not None:
        km_stab = pd.read_csv(os.path.join(OUT_DIR, "kmeans_stability.csv"))
        gmm_stab = pd.read_csv(os.path.join(OUT_DIR, "gmm_stability.csv"))
        build_reports(feat_df, km_scores, gmm_scores, km_stab, gmm_stab, dtw_cl)
    print("policy800 cluster & evaluation done.")


if __name__ == "__main__":
    main()
