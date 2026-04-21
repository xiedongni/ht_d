"""
将策略800分析结果导出为前端对接包：定量检验、聚类热力图数据、散点/象限数据、轨迹样例。

依赖：已运行 run_policy800_cluster_eval.py（生成 episode_feature_matrix 与聚类标签）。

输出：../前端对接/policy800_frontend/（与仓库内前端静态资源目录一致）
"""

from __future__ import annotations

import json
import math
import os
import shutil
import argparse
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal

SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
CLUSTER_DIR = os.environ.get("POLICY800_CLUSTER_DIR", os.path.join(ROOT_DIR, "policy800_cluster_eval_copy"))
DATA_DIR = os.environ.get("POLICY800_DATA_DIR", os.path.join(ROOT_DIR, "..", "策略800_nosum"))
FRONTEND_DIR = os.environ.get("POLICY800_FRONTEND_DIR", os.path.join(ROOT_DIR, "frontend_bundle", "policy800_frontend"))
TRAJ_DIR = os.path.join(FRONTEND_DIR, "trajectories")
FIG_SRC = os.path.join(CLUSTER_DIR, "figures")
FIG_DST = os.path.join(FRONTEND_DIR, "figures")

POLICY_NAME_MAP = {
    "satellite_greedy_impulse_v1": "贪心脉冲策略",
    "satellite_random_impulse_v1": "随机脉冲策略",
    "satellite_distance_switch_v1": "距离切换策略",
    "satellite_tangential_escape_v1": "切向逃逸策略",
    "satellite_greedy_tangential_mixture_v1": "贪心切向混合策略",
    "satellite_velocity_aware_escape_v1": "速度感知逃逸策略",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="导出 policy800 前端对接数据包")
    p.add_argument("--cluster-dir", type=str, default=CLUSTER_DIR, help="聚类结果目录")
    p.add_argument("--data-dir", type=str, default=DATA_DIR, help="策略800数据目录")
    p.add_argument("--frontend-dir", type=str, default=FRONTEND_DIR, help="前端包输出目录")
    return p.parse_args()


def wilson_ci(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(max(0.0, p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return float(center - half), float(center + half)


def bootstrap_mean_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    means = [float(rng.choice(x, size=len(x), replace=True).mean()) for _ in range(n_boot)]
    return float(np.mean(x)), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def kruskal_epsilon_squared(H: float, n: int, k: int) -> float:
    """Kruskal–Wallis effect size (epsilon-squared)."""
    if n <= k:
        return float("nan")
    return max(0.0, float((H - k + 1) / (n - k)))


def load_merged_episodes() -> pd.DataFrame:
    feat_path = os.path.join(CLUSTER_DIR, "episode_feature_matrix.csv")
    if not os.path.exists(feat_path):
        raise FileNotFoundError(f"请先运行 run_policy800_cluster_eval.py，缺少 {feat_path}")
    df = pd.read_csv(feat_path)
    km = pd.read_csv(os.path.join(CLUSTER_DIR, "kmeans_cluster_labels.csv"))
    gm = pd.read_csv(os.path.join(CLUSTER_DIR, "gmm_cluster_labels.csv"))
    out = df.merge(km[["episode_key", "kmeans_cluster"]], on="episode_key", how="left")
    out = out.merge(gm[["episode_key", "gmm_cluster"]], on="episode_key", how="left")

    # 可选：新增算法标签（若存在）
    p_ag = os.path.join(CLUSTER_DIR, "agglomerative_cluster_labels.csv")
    p_sp = os.path.join(CLUSTER_DIR, "spectral_cluster_labels.csv")
    if os.path.exists(p_ag):
        ag = pd.read_csv(p_ag)
        out = out.merge(ag[["episode_key", "agglomerative_cluster"]], on="episode_key", how="left")
    if os.path.exists(p_sp):
        sp = pd.read_csv(p_sp)
        out = out.merge(sp[["episode_key", "spectral_cluster"]], on="episode_key", how="left")
    if "policy_id" not in out.columns:
        out["policy_id"] = out["policy"]
    out["policy"] = out["policy_id"].map(POLICY_NAME_MAP).fillna(out["policy"])
    return out


def run_quantitative_tests(df: pd.DataFrame, policies: List[str]) -> Dict[str, Any]:
    rows_ci = []
    for p in policies:
        sub = df[df["policy"] == p]
        n = len(sub)
        s = int(sub["success"].sum())
        p_hat = s / n if n else float("nan")
        lo, hi = wilson_ci(s, n)
        L = sub["episode_length_result"].values
        B = sub["blue_fuel_used"].values
        R = sub["red_fuel_used"].values
        mL, loL, hiL = bootstrap_mean_ci(L)
        mB, loB, hiB = bootstrap_mean_ci(B)
        mR, loR, hiR = bootstrap_mean_ci(R)
        rows_ci.append(
            {
                "policy": p,
                "n_episodes": n,
                "success_count": s,
                "success_rate": round(p_hat, 6),
                "success_rate_wilson_lo": round(lo, 6),
                "success_rate_wilson_hi": round(hi, 6),
                "mean_episode_length": round(mL, 6),
                "mean_episode_length_boot_ci_lo": round(loL, 6),
                "mean_episode_length_boot_ci_hi": round(hiL, 6),
                "mean_blue_fuel_used": round(mB, 6),
                "mean_blue_fuel_boot_ci_lo": round(loB, 6),
                "mean_blue_fuel_boot_ci_hi": round(hiB, 6),
                "mean_red_fuel_used": round(mR, 6),
                "mean_red_fuel_boot_ci_lo": round(loR, 6),
                "mean_red_fuel_boot_ci_hi": round(hiR, 6),
            }
        )

    ct = pd.crosstab(df["policy"], df["success"])
    ct = ct.reindex(policies, fill_value=0)
    chi2, p_chi, dof, _ = chi2_contingency(ct.values)

    def kw(col: str) -> Dict[str, Any]:
        groups = [df.loc[df["policy"] == p, col].values for p in policies]
        groups = [g[np.isfinite(g)] for g in groups]
        if any(len(g) < 1 for g in groups):
            return {"statistic": None, "pvalue": None, "epsilon_squared": None}
        H, p = kruskal(*groups)
        n = len(df)
        k = len(policies)
        return {
            "statistic": float(H),
            "pvalue": float(p),
            "epsilon_squared": round(kruskal_epsilon_squared(H, n, k), 6),
        }

    out = {
        "policy_level_table": rows_ci,
        "tests": {
            "chi2_policy_vs_success": {
                "statistic_chi2": float(chi2),
                "pvalue": float(p_chi),
                "dof": int(dof),
                "note": "六策略成功率是否同质（列联表检验）。p 小表示策略与成功/失败相关。",
            },
            "kruskal_episode_length": {
                **kw("episode_length_result"),
                "note": "六策略回合长度分布是否相同（非参数）。",
            },
            "kruskal_blue_fuel_used": {**kw("blue_fuel_used"), "note": "六策略蓝方燃料消耗分布是否相同。"},
            "kruskal_red_fuel_used": {**kw("red_fuel_used"), "note": "六策略红方燃料消耗分布是否相同。"},
        },
    }
    return out


def heatmap_json(df: pd.DataFrame, cluster_col: str, policies: List[str]) -> Dict[str, Any]:
    ct = pd.crosstab(df["policy"], df[cluster_col])
    ct = ct.reindex(policies, fill_value=0)
    counts = ct.values.astype(int).tolist()
    prop = ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    proportions = np.round(prop.values, 6).tolist()
    cluster_ids = [int(x) for x in ct.columns.tolist()]
    return {
        "row_labels": policies,
        "column_labels": cluster_ids,
        "counts": counts,
        "row_normalized_proportions": proportions,
        "description": "行=策略，列=簇编号；row_normalized_proportions 每行和为1，用于热力图着色。",
    }


def policy_centroids(df: pd.DataFrame, policies: List[str]) -> List[Dict[str, Any]]:
    out = []
    for p in policies:
        sub = df[df["policy"] == p]
        out.append(
            {
                "policy": p,
                "policy_id": str(sub["policy_id"].iloc[0]) if len(sub) and "policy_id" in sub.columns else p,
                "n": int(len(sub)),
                "success_rate": float(sub["success"].mean()),
                "mean_episode_length": float(sub["episode_length_result"].mean()),
                "mean_blue_fuel_used": float(sub["blue_fuel_used"].mean()),
                "mean_red_fuel_used": float(sub["red_fuel_used"].mean()),
            }
        )
    return out


def quadrant_success_vs_length(centroids: List[Dict[str, Any]]) -> Dict[str, Any]:
    """策略级象限：成功率 vs 平均回合长度（短回合 / 长回合 × 高/低成功）。"""
    sr = np.array([c["success_rate"] for c in centroids])
    ln = np.array([c["mean_episode_length"] for c in centroids])
    med_sr = float(np.median(sr))
    med_ln = float(np.median(ln))
    pts = []
    for c in centroids:
        hi_sr = c["success_rate"] >= med_sr
        short = c["mean_episode_length"] <= med_ln
        if hi_sr and short:
            q = "Q1_高成功_短回合"
        elif hi_sr and not short:
            q = "Q2_高成功_长回合"
        elif not hi_sr and short:
            q = "Q3_低成功_短回合"
        else:
            q = "Q4_低成功_长回合"
        pts.append(
            {
                **c,
                "quadrant": q,
                "split_median_success_rate": med_sr,
                "split_median_mean_episode_length": med_ln,
            }
        )
    return {
        "x_axis": "mean_episode_length",
        "y_axis": "success_rate",
        "split": {"median_success_rate": med_sr, "median_mean_episode_length": med_ln},
        "points": pts,
        "note": "左下角理想区：短回合且高成功（相对中位数）。",
    }


def quadrant_payload(centroids: List[Dict[str, Any]]) -> Dict[str, Any]:
    """策略级象限：以全体策略的中位数为轴，划分「高/低成功率」与「高/低蓝方燃料」。"""
    sr = np.array([c["success_rate"] for c in centroids])
    bf = np.array([c["mean_blue_fuel_used"] for c in centroids])
    med_sr = float(np.median(sr))
    med_bf = float(np.median(bf))
    pts = []
    for c in centroids:
        hi_sr = c["success_rate"] >= med_sr
        lo_fuel = c["mean_blue_fuel_used"] <= med_bf
        if hi_sr and lo_fuel:
            q = "Q1_高成功_省蓝方燃料"
        elif hi_sr and not lo_fuel:
            q = "Q2_高成功_耗蓝方燃料"
        elif not hi_sr and lo_fuel:
            q = "Q3_低成功_省蓝方燃料"
        else:
            q = "Q4_低成功_耗蓝方燃料"
        pts.append(
            {
                **c,
                "quadrant": q,
                "split_median_success_rate": med_sr,
                "split_median_mean_blue_fuel": med_bf,
            }
        )
    return {
        "x_axis": "mean_blue_fuel_used",
        "y_axis": "success_rate",
        "split": {"median_success_rate": med_sr, "median_mean_blue_fuel": med_bf},
        "points": pts,
        "note": "前端可用 split 画十字参考线；点大小可映射 n 或 mean_episode_length。",
    }


def extract_episode_series(steps_path: str, episode: int) -> List[Dict[str, Any]]:
    series: List[Dict[str, Any]] = []
    with open(steps_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            if int(o.get("episode", -1)) != episode:
                continue
            action = o.get("action") or [0, 0, 0]
            info = o.get("info") or {}
            bf = np.nan
            rf = np.nan
            fm = info.get("fuel_remaining_dv_map")
            if isinstance(fm, dict):
                bf = float(fm.get("blue_0", np.nan))
                rf = float(fm.get("red_0", np.nan))
            rs = np.nan
            cr = info.get("capture_relative_speed")
            if isinstance(cr, dict):
                b0 = cr.get("blue_0")
                if isinstance(b0, dict):
                    rs = float(b0.get("red_0", np.nan))
            vis = None
            cv = info.get("capture_visibility")
            if isinstance(cv, dict):
                b0 = cv.get("blue_0")
                if isinstance(b0, dict):
                    v = b0.get("red_0")
                    if isinstance(v, bool):
                        vis = v
            series.append(
                {
                    "step": int(o.get("step", 0)),
                    "sim_time": float(o.get("simTime", np.nan)),
                    "action_mag": float(action[0]) if len(action) > 0 else np.nan,
                    "action_theta": float(action[1]) if len(action) > 1 else np.nan,
                    "action_phi": float(action[2]) if len(action) > 2 else np.nan,
                    "blue_fuel_remaining": bf,
                    "red_fuel_remaining": rf,
                    "rel_speed": rs,
                    "visibility": vis,
                    "done": bool(o.get("done", False)),
                }
            )
    series.sort(key=lambda r: r["step"])
    return series


def pick_global_sample_episodes(df: pd.DataFrame, reference_policy: str) -> Dict[str, int]:
    """
    全策略统一选同一批 episode 编号，保证“相同初始条件/相同场景”可对比：
    - 从 reference_policy 的成功局里选一局：长度接近成功中位数
    - 从 reference_policy 的失败局里选一局：失败里最长（通常最能体现差异）
    """
    sub = df[df["policy"] == reference_policy]
    succ = sub[sub["success"] == 1]
    fail = sub[sub["success"] == 0]
    out: Dict[str, int] = {}
    if len(succ) > 0:
        med = succ["episode_length_result"].median()
        idx = (succ["episode_length_result"] - med).abs().idxmin()
        out["success_near_median_length"] = int(succ.loc[idx, "episode"])
    if len(fail) > 0:
        idx = fail["episode_length_result"].idxmax()
        out["fail_long"] = int(fail.loc[idx, "episode"])
    return out


def policy_steps_path(policy_id: str) -> str:
    return os.path.join(DATA_DIR, policy_id, "evaluation_steps.jsonl")


def write_readme() -> None:
    content = """# 策略800 前端对接包（policy800_frontend）

本目录由 `脚本文件/run_policy800_frontend_export.py` 生成，对应会议材料中的四层叙事：**先定量 → 再聚类 → 再可视化 → 轨迹层**。

---

## 一、前端需要准备的输入（若不做后端，可直接静态托管本目录）

| 类型 | 路径/说明 |
|------|-----------|
| 回合级特征+聚类标签 | `scatter_episodes.csv`（已合并 kmeans/gmm 簇） |
| 策略级汇总+检验 | `quantitative_policy_table.csv`、`quantitative_tests.json` |
| 热力图矩阵 | `heatmap_kmeans.json`、`heatmap_gmm.json`、`heatmap_agglomerative.json`、`heatmap_spectral.json` |
| 象限图 | `quadrant_policies.json` |
| 轨迹时间序列 | `trajectories/*.json` + `trajectories_index.json` |
| 后端预渲染图（可选） | `figures/*.png`（与聚类脚本一致，便于直接 `<img>` 展示） |

**原始仿真数据（可选，仅当要重算或增量）**：项目内 `策略800/<policy>/evaluation_steps.jsonl` 与 `evaluation_results.json`。

---

## 二、`figures/` 预渲染图说明（横纵轴均为中文）

以下 6 张图由 `run_policy800_cluster_eval.py` 生成，经本脚本复制到本目录。单位与数据字段一致：`Δv` 来自步级 `fuel_remaining_dv_map` 的首末差分；**回合长度**为仿真步数。

| 文件名 | 含义 | 横轴 | 纵轴 |
|--------|------|------|------|
| `kmeans_policy_cluster_mix.png` | **聚类组成**：六种蓝方策略下，各「行为簇」所占回合比例（K-Means） | 蓝方策略（配置名称） | 占比（该策略内各簇之和为 1） |
| `gmm_policy_cluster_mix.png` | 同上，算法为 **GMM** | 同上 | 同上 |
| `kmeans_cluster_boxplots.png` | **簇画像**：K-Means 各簇在长度、双燃料、成功上的分布（2×2 箱线图） | 行为簇编号 | 左上：回合长度（步）；右上：蓝方本局 Δv；左下：红方本局 Δv；右下：是否成功（0/1） |
| `gmm_cluster_boxplots.png` | 同上，算法为 **GMM** | 同上 | 同上 |
| `kmeans_pareto_scatter.png` | **资源—时长权衡**（K-Means 着色与聚类无关，仅展示全量回合点） | 左图：蓝方本局 Δv；右图：红方本局 Δv | 两图纵轴均为：回合长度（步）；颜色：是否成功（0/1） |
| `gmm_pareto_scatter.png` | 同上，标题标注 GMM（散点数据相同，便于报告成对展示） | 同上 | 同上 |

图例与色条：`policy_cluster_mix` 堆叠条图例为 **行为簇编号**；散点图色条为 **是否成功（0=失败，1=成功）**。

---

## 三、各文件输出含义（给前端/接口文档用）

### 1. 定量层：`quantitative_policy_table.csv` + `quantitative_tests.json`

- **CSV**：六策略每行，`success_rate` 及 **Wilson 95% 区间**；`mean_episode_length`、`mean_blue_fuel_used`、`mean_red_fuel_used` 及 **bootstrap 95% 区间**（重采样 2000 次）。
- **JSON**：`chi2_policy_vs_success`（策略×成功列联表）；`kruskal_*`（六组分布是否相同）及 `epsilon_squared` 效应量简述。

前端可做：附表 + “差异有统计学依据”的一句话（看 p 值）。

### 2. 聚类层：`heatmap_*.json`

- `row_labels`：六策略  
- `column_labels`：簇 id  
- `counts`：原始计数矩阵  
- `row_normalized_proportions`：按行归一化比例（热力图着色推荐）

### 3. 可视化层

- **`scatter_episodes.csv`**：每回合一行，`episode_key, policy, success, episode_length_result, blue_fuel_used, red_fuel_used, kmeans_cluster, gmm_cluster` —— 用于散点/Pareto（可过滤 `policy` 上色）。
- **`scatter_policy_centroids.json`**：六策略均值点（散点图中心标注或策略级气泡图）。
- **`quadrant_policies.json`**：策略级 `success_rate` vs `mean_blue_fuel_used`（省蓝方燃料 vs 高成功）。
- **`quadrant_success_vs_length.json`**：策略级 `success_rate` vs `mean_episode_length`（短回合 vs 高成功）。

### 4. 轨迹层：`trajectories/*.json` + `trajectories_index.json`

- 每文件一条示例回合的时间序列：`step, sim_time, action_*, *_fuel_remaining, rel_speed, visibility, done`。
- 索引文件列出 `policy、episode、sample_role、file` 供列表加载。

**说明**：当前数据在 `evaluation_steps` 中未包含轨道位置；轨迹层用 **动作 + 相对速度 + 燃料 + 可见性** 展示机动风格。若后续打开 `include_frame` 或导出位置，可在同结构下增加字段。

---

## 四、建议前端页面映射

1. **Tab1定量**：表格绑定 `quantitative_policy_table.csv`，脚注展示 `quantitative_tests.json` 中 p 值。
2. **Tab2 聚类**：ECharts heatmap 绑定 `heatmap_kmeans.json`（可切换 gmm）。
3. **Tab3 散点/象限**：ECharts scatter 用 `scatter_episodes.csv`；小 multiples 或 overlay `scatter_policy_centroids.json`；象限页用 `quadrant_policies.json`。
4. **Tab4 轨迹**：下拉选择 `trajectories_index.json` 中项，折线图绑定对应 JSON 的 `series` 数组。

---

## 五、重新生成

```bash
python3 脚本文件/run_policy800_cluster_eval.py
python3 脚本文件/run_policy800_frontend_export.py
```
"""
    with open(os.path.join(FRONTEND_DIR, "FRONTEND_README.md"), "w", encoding="utf-8") as f:
        f.write(content)

    schema = {
        "version": "1.0",
        "source_analysis_dir": "analysis_outputs/policy800_cluster_eval",
        "frontend_bundle_dir": "前端对接/policy800_frontend",
        "inputs_required_for_regeneration": [
            "策略800/*/evaluation_steps.jsonl",
            "策略800/*/evaluation_results.json",
        ],
        "outputs": {
            "quantitative_policy_table_csv": "quantitative_policy_table.csv",
            "quantitative_tests_json": "quantitative_tests.json",
            "heatmap_kmeans_json": "heatmap_kmeans.json",
            "heatmap_gmm_json": "heatmap_gmm.json",
            "heatmap_agglomerative_json": "heatmap_agglomerative.json",
            "heatmap_spectral_json": "heatmap_spectral.json",
            "scatter_episodes_csv": "scatter_episodes.csv",
            "scatter_policy_centroids_json": "scatter_policy_centroids.json",
            "quadrant_policies_json": "quadrant_policies.json",
            "quadrant_success_vs_length_json": "quadrant_success_vs_length.json",
            "trajectories_index_json": "trajectories_index.json",
            "trajectories_glob": "trajectories/*.json",
            "figures_png_glob": "figures/*.png",
        },
    }
    with open(os.path.join(FRONTEND_DIR, "schema_input_output.json"), "w", encoding="utf-8") as f:
        json.dump(schema, f, ensure_ascii=False, indent=2)


def main() -> None:
    global CLUSTER_DIR, DATA_DIR, FRONTEND_DIR, TRAJ_DIR, FIG_SRC, FIG_DST
    args = parse_args()
    CLUSTER_DIR = os.path.abspath(args.cluster_dir)
    DATA_DIR = os.path.abspath(args.data_dir)
    FRONTEND_DIR = os.path.abspath(args.frontend_dir)
    TRAJ_DIR = os.path.join(FRONTEND_DIR, "trajectories")
    FIG_SRC = os.path.join(CLUSTER_DIR, "figures")
    FIG_DST = os.path.join(FRONTEND_DIR, "figures")

    os.makedirs(FRONTEND_DIR, exist_ok=True)
    os.makedirs(TRAJ_DIR, exist_ok=True)

    df = load_merged_episodes()
    policies = sorted(df["policy"].unique().tolist())

    q = run_quantitative_tests(df, policies)
    tbl = pd.DataFrame(q["policy_level_table"])
    tbl.to_csv(os.path.join(FRONTEND_DIR, "quantitative_policy_table.csv"), index=False)
    with open(os.path.join(FRONTEND_DIR, "quantitative_tests.json"), "w", encoding="utf-8") as f:
        json.dump(q, f, ensure_ascii=False, indent=2)

    with open(os.path.join(FRONTEND_DIR, "heatmap_kmeans.json"), "w", encoding="utf-8") as f:
        json.dump(heatmap_json(df, "kmeans_cluster", policies), f, ensure_ascii=False, indent=2)
    with open(os.path.join(FRONTEND_DIR, "heatmap_gmm.json"), "w", encoding="utf-8") as f:
        json.dump(heatmap_json(df, "gmm_cluster", policies), f, ensure_ascii=False, indent=2)
    if "agglomerative_cluster" in df.columns:
        with open(os.path.join(FRONTEND_DIR, "heatmap_agglomerative.json"), "w", encoding="utf-8") as f:
            json.dump(heatmap_json(df, "agglomerative_cluster", policies), f, ensure_ascii=False, indent=2)
    if "spectral_cluster" in df.columns:
        with open(os.path.join(FRONTEND_DIR, "heatmap_spectral.json"), "w", encoding="utf-8") as f:
            json.dump(heatmap_json(df, "spectral_cluster", policies), f, ensure_ascii=False, indent=2)

    scatter_cols = [
        "episode_key",
        "policy_id",
        "policy",
        "episode",
        "success",
        "episode_length_result",
        "blue_fuel_used",
        "red_fuel_used",
        "kmeans_cluster",
        "gmm_cluster",
    ]
    if "agglomerative_cluster" in df.columns:
        scatter_cols.append("agglomerative_cluster")
    if "spectral_cluster" in df.columns:
        scatter_cols.append("spectral_cluster")
    df[scatter_cols].to_csv(os.path.join(FRONTEND_DIR, "scatter_episodes.csv"), index=False)

    centroids = policy_centroids(df, policies)
    with open(os.path.join(FRONTEND_DIR, "scatter_policy_centroids.json"), "w", encoding="utf-8") as f:
        json.dump(centroids, f, ensure_ascii=False, indent=2)

    with open(os.path.join(FRONTEND_DIR, "quadrant_policies.json"), "w", encoding="utf-8") as f:
        json.dump(quadrant_payload(centroids), f, ensure_ascii=False, indent=2)
    with open(os.path.join(FRONTEND_DIR, "quadrant_success_vs_length.json"), "w", encoding="utf-8") as f:
        json.dump(quadrant_success_vs_length(centroids), f, ensure_ascii=False, indent=2)

    traj_index: List[Dict[str, Any]] = []
    if "policy_id" in df.columns:
        pairs = (
            df[["policy", "policy_id"]]
            .drop_duplicates()
            .sort_values("policy")
            .to_dict("records")
        )
    else:
        pairs = [{"policy": p, "policy_id": p} for p in policies]
    ref_policy = pairs[0]["policy"]
    global_picks = pick_global_sample_episodes(df, ref_policy)
    for pair in pairs:
        p = pair["policy"]
        p_id = pair["policy_id"]
        spath = policy_steps_path(p_id)
        for role, ep in global_picks.items():
            series = extract_episode_series(spath, ep)
            safe_p = p_id.replace("/", "_")
            fname = f"{safe_p}_ep{ep}_{role}.json"
            payload = {
                "policy": p,
                "policy_id": p_id,
                "episode": ep,
                "sample_role": role,
                "same_initial_condition_group": f"ref_policy={ref_policy};episode={ep}",
                "series": series,
                "series_fields": [
                    "step",
                    "sim_time",
                    "action_mag",
                    "action_theta",
                    "action_phi",
                    "blue_fuel_remaining",
                    "red_fuel_remaining",
                    "rel_speed",
                    "visibility",
                    "done",
                ],
            }
            with open(os.path.join(TRAJ_DIR, fname), "w", encoding="utf-8") as tf:
                json.dump(payload, tf, ensure_ascii=False, indent=2)
            traj_index.append(
                {"policy": p, "policy_id": p_id, "episode": ep, "sample_role": role, "file": f"trajectories/{fname}"}
            )

    with open(os.path.join(FRONTEND_DIR, "trajectories_index.json"), "w", encoding="utf-8") as f:
        json.dump({"items": traj_index}, f, ensure_ascii=False, indent=2)

    if os.path.isdir(FIG_SRC):
        os.makedirs(FIG_DST, exist_ok=True)
        for fn in os.listdir(FIG_SRC):
            if fn.lower().endswith(".png"):
                shutil.copy2(os.path.join(FIG_SRC, fn), os.path.join(FIG_DST, fn))

    write_readme()
    print(f"Frontend bundle -> {FRONTEND_DIR}")


if __name__ == "__main__":
    main()
