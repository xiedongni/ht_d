#!/usr/bin/env python3
"""Blue policy diversity: manifest, features, KMeans/GMM/Ward clustering, metrics, figures, report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import LabelEncoder, StandardScaler

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.blue_policy_diversity.features import build_episode_features_dataframe
from scripts.blue_policy_diversity.manifest import (
    DEFAULT_SYNC_EVALUATE_FOLDERS,
    build_manifest,
    write_manifest_csv,
)

META_COLS = {"sync_folder", "job_id", "blue_policy_ref", "episode"}
RANDOM_STATE = 42
N_CLUSTERS = 6

_METHOD_ZH = {
    "KMeans": "K-均值聚类",
    "GaussianMixture": "高斯混合模型（GMM）",
    "Agglomerative_Ward": "Ward 层次聚类",
}


def _setup_matplotlib_cjk() -> None:
    """Use a Chinese-capable sans-serif font so axis labels render correctly."""
    plt.rcParams["font.sans-serif"] = [
        "PingFang SC",
        "Heiti SC",
        "Songti SC",
        "STHeiti",
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def _feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    num_cols = [c for c in df.columns if c not in META_COLS and pd.api.types.is_numeric_dtype(df[c])]
    X = df[num_cols].copy()
    return X, num_cols


def run(
    *,
    data_root: Path,
    out_dir: Path,
) -> None:
    _setup_matplotlib_cjk()
    out_tables = out_dir / "tables"
    out_figs = out_dir / "figures"
    out_tables.mkdir(parents=True, exist_ok=True)
    out_figs.mkdir(parents=True, exist_ok=True)

    jobs_root = data_root / "jobs"
    manifest_rows = build_manifest(jobs_root, DEFAULT_SYNC_EVALUATE_FOLDERS)
    write_manifest_csv(manifest_rows, out_tables / "manifest.csv")

    df = build_episode_features_dataframe(manifest_rows)
    df.to_csv(out_tables / "episode_features.csv", index=False)

    X_raw, feature_names = _feature_matrix(df)
    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X_raw)
    scaler = StandardScaler()
    X = scaler.fit_transform(X_imp)

    y_true = df["blue_policy_ref"].astype(str).values
    le = LabelEncoder()
    y_int = le.fit_transform(y_true)

    results_rows = []
    labels_by_method: dict[str, np.ndarray] = {}

    # --- KMeans ---
    km = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
    y_km = km.fit_predict(X)
    labels_by_method["KMeans"] = y_km
    results_rows.append(
        _metrics_row("KMeans", X, y_km, y_int, km.n_iter_, converged=True, note="k=6, n_init=10")
    )

    # --- GMM ---
    gmm_note = "n_components=6, covariance=tied, reg_covar=1e-3"
    gmm = GaussianMixture(
        n_components=N_CLUSTERS,
        covariance_type="tied",
        random_state=RANDOM_STATE,
        reg_covar=1e-3,
        max_iter=500,
    )
    gmm.fit(X)
    y_gmm = gmm.predict(X)
    labels_by_method["GaussianMixture"] = y_gmm
    results_rows.append(
        _metrics_row(
            "GaussianMixture",
            X,
            y_gmm,
            y_int,
            int(gmm.n_iter_),
            converged=bool(gmm.converged_),
            note=gmm_note,
        )
    )

    # --- Ward ---
    ward = AgglomerativeClustering(n_clusters=N_CLUSTERS, linkage="ward")
    y_w = ward.fit_predict(X)
    labels_by_method["Agglomerative_Ward"] = y_w
    results_rows.append(
        _metrics_row(
            "Agglomerative_Ward",
            X,
            y_w,
            y_int,
            n_iter=np.nan,
            converged=True,
            note="linkage=ward, n_clusters=6",
        )
    )

    comp_df = pd.DataFrame(results_rows)
    comp_df.to_csv(out_tables / "clustering_method_comparison.csv", index=False)

    # Strategy centroids (scaled space) — policy diversity independent of clustering
    policy_centroids = (
        pd.DataFrame(X, columns=feature_names)
        .assign(blue_policy_ref=df["blue_policy_ref"].values)
        .groupby("blue_policy_ref", sort=True)
        .mean()
    )
    policies = policy_centroids.index.tolist()
    C = policy_centroids.values

    pd_vec = pdist(C, metric="euclidean")
    dist_mat = squareform(pd_vec)
    dist_df = pd.DataFrame(dist_mat, index=policies, columns=policies)
    dist_df.to_csv(out_tables / "policy_centroid_distances.csv")

    spread_rows = []
    for pol in policies:
        mask = df["blue_policy_ref"].values == pol
        sub = X[mask]
        cen = C[policies.index(pol)]
        d = np.linalg.norm(sub - cen, axis=1)
        spread_rows.append(
            {"blue_policy_ref": pol, "mean_dist_to_centroid": float(d.mean()), "n_episodes": int(mask.sum())}
        )
    pd.DataFrame(spread_rows).to_csv(out_tables / "policy_within_spread.csv", index=False)

    # --- Figures ---
    pca2 = PCA(n_components=2, random_state=RANDOM_STATE)
    Z = pca2.fit_transform(X)

    fig, ax = plt.subplots(figsize=(8, 6))
    for pol in sorted(df["blue_policy_ref"].unique()):
        m = df["blue_policy_ref"].values == pol
        ax.scatter(Z[m, 0], Z[m, 1], s=22, alpha=0.75, label=pol)
    ax.set_xlabel(
        f"横轴：第一主成分 PC1（解释方差占比 {pca2.explained_variance_ratio_[0]:.1%}）\n"
        "含义：在原始特征线性组合中，方差最大的方向，用于观察局级样本分布"
    )
    ax.set_ylabel(
        f"纵轴：第二主成分 PC2（解释方差占比 {pca2.explained_variance_ratio_[1]:.1%}）\n"
        "含义：与 PC1 正交、方差次大的方向，与 PC1 共同构成二维投影"
    )
    ax.set_title("主成分二维投影（按真实蓝方策略名着色，每点为一局 episode）")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7, title="蓝方策略")
    fig.tight_layout()
    fig.savefig(out_figs / "pca_by_policy.png", dpi=150)
    plt.close(fig)

    _plot_centroid_heatmap(dist_df, out_figs / "policy_centroid_distance_heatmap.png")

    for method, y_pred in labels_by_method.items():
        _plot_policy_cluster_heatmap(
            df,
            y_pred,
            out_figs / f"heatmap_policy_cluster_{method}.png",
            method_zh=_METHOD_ZH.get(method, method),
        )

    # --- Markdown report ---
    _write_report(
        out_dir / "clustering_method_comparison.md",
        comp_df,
        pca2.explained_variance_ratio_,
        float(pd_vec.mean()) if len(pd_vec) else float("nan"),
    )


def _metrics_row(
    name: str,
    X: np.ndarray,
    labels: np.ndarray,
    y_true_int: np.ndarray,
    n_iter: float,
    *,
    converged: bool,
    note: str,
) -> dict:
    ari = float(adjusted_rand_score(y_true_int, labels))
    nmi = float(normalized_mutual_info_score(y_true_int, labels))
    try:
        ch = float(calinski_harabasz_score(X, labels))
    except Exception:
        ch = float("nan")
    try:
        db = float(davies_bouldin_score(X, labels))
    except Exception:
        db = float("nan")
    return {
        "method": name,
        "ARI": ari,
        "NMI": nmi,
        "Calinski_Harabasz": ch,
        "Davies_Bouldin": db,
        "n_iter": n_iter,
        "converged": converged,
        "notes": note,
    }


def _plot_policy_cluster_heatmap(
    df: pd.DataFrame,
    cluster_labels: np.ndarray,
    out_path: Path,
    *,
    method_zh: str,
) -> None:
    df2 = df.copy()
    df2["cluster"] = cluster_labels
    ct = pd.crosstab(df2["blue_policy_ref"], df2["cluster"], normalize="index")
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(ct.values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(ct.shape[1]))
    ax.set_xticklabels([str(c) for c in ct.columns])
    ax.set_yticks(range(ct.shape[0]))
    ax.set_yticklabels(list(ct.index), fontsize=8)
    ax.set_xlabel(
        "横轴：聚类簇编号（0～5，共 6 簇）\n"
        "含义：无监督算法在标准化行为特征上划分的簇，与策略名无必然对应"
    )
    ax.set_ylabel(
        "纵轴：蓝方策略配置名（blue_policy_ref）\n"
        "含义：评估任务中配置的真实策略标签，每行该策略下各局 episode 的分布"
    )
    ax.set_title(f"{method_zh}：策略—簇占比热图（按行归一化，格内为该行策略落在该簇的比例）")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("颜色：该行策略的局样本落入该簇的比例（0～1）")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_centroid_heatmap(dist_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(dist_df.values, aspect="auto", cmap="Oranges")
    ax.set_xticks(range(len(dist_df.columns)))
    ax.set_xticklabels(dist_df.columns, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(dist_df.index)))
    ax.set_yticklabels(dist_df.index, fontsize=7)
    ax.set_xlabel(
        "横轴：蓝方策略（列）\n"
        "含义：各策略在标准化局级特征上的质心，列与行对称；格(i,j)为第 i 行与第 j 列两策略质心的欧氏距离"
    )
    ax.set_ylabel(
        "纵轴：蓝方策略（行）\n"
        "含义：与横轴相同集合，矩阵对称；对角线为 0（自身距离）"
    )
    ax.set_title("策略质心间距离热图（在标准化后的 episode 特征空间度量，与聚类无关）")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("颜色：两策略行为质心之间的欧氏距离（越大表示统计行为差异越大）")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _df_to_markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append(f"{v:.6g}" if np.isfinite(v) else "")
            elif isinstance(v, bool):
                cells.append(str(v))
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep] + rows)


def _write_report(
    path: Path,
    comp_df: pd.DataFrame,
    pca_var: np.ndarray,
    mean_pairwise_centroid_dist: float,
) -> None:
    display_cols = ["method", "ARI", "NMI", "Calinski_Harabasz", "Davies_Bouldin", "converged", "notes"]
    comp_display = comp_df[[c for c in display_cols if c in comp_df.columns]]
    table_md = _df_to_markdown_table(comp_display)
    lines = [
        "# 蓝方策略聚类多样性评估（多方法对比）",
        "",
        "## 1. 数据与特征",
        "",
        "- 样本：6 个 `sync-evaluate-*` job，对应 `eval_default_blue_policy_sweep` 中六种 `blue_policy_ref`。",
        "- 每个样本为一局 **episode**：由 `evaluation_steps.jsonl` 按步聚合蓝方动作幅值、DV 范数、推力指令、燃料、相对速度、对齐项等；并合并 `evaluation_results.json` 中的局奖励、长度、胜负。",
        "- 数值特征经 **中位数填补缺失** 与 **StandardScaler** 后，供三种聚类共用，保证可比。",
        "- **PCA 图**仅用于二维可视化；聚类在标准化后的原始特征空间上进行。",
        f"- PC1 / PC2 解释方差比：{pca_var[0]:.3f}, {pca_var[1]:.3f}。",
        "",
        "## 2. 三种聚类方法说明",
        "",
        "### 2.1 K-Means",
        "",
        "- **原理**：最小化样本到簇质心的平方和（SSE），交替指派与更新质心。",
        "- **优势**：速度快、可复现；质心可解释为「典型行为向量」。",
        "- **劣势**：需指定 k；假设簇近似球形、对离群点敏感。",
        "",
        "### 2.2 Gaussian Mixture（GMM）",
        "",
        "- **原理**：假设数据为 k 个多元高斯混合，EM 估计参数；本实现 `covariance_type=tied` 并在小样本下加 `reg_covar` 稳定协方差。",
        "- **优势**：软分配；可刻画相关结构下的椭球形簇。",
        "- **劣势**：易局部最优；维数高、样本少时不稳定。",
        "",
        "### 2.3 层次聚类 Ward",
        "",
        "- **原理**：凝聚式合并簇，Ward 最小化合并导致的簇内方差增量。",
        "- **优势**：不依赖 KMeans 式随机初值；可衍生树状多尺度分析。",
        "- **劣势**：贪心合并不可逆；对噪声与密度差异仍可能敏感。",
        "",
        "**为何三种一起看**：假设不同；若划分与 **ARI/NMI** 结论一致，行为可分性结论更稳；若差异大，说明边界局或簇形状与球形/高斯假设不匹配。",
        "",
        "## 3. 指标对照表（与真标签 `blue_policy_ref`）",
        "",
        table_md,
        "",
        "- **ARI**（越大越好）：调整兰德指数，衡量与真实策略标签的一致性。",
        "- **NMI**（越大越好）：归一化互信息。",
        "- **Calinski-Harabasz**（越大越好）：类间离散与类内离散比。",
        "- **Davies-Bouldin**（越小越好）：簇内距离与簇间距离比。",
        "",
        "## 4. 策略集合分散度（与聚类无关）",
        "",
        f"- 各策略在标准化特征上的质心，两两欧氏距离的 **平均值**：{mean_pairwise_centroid_dist:.4f}。",
        "- 详见 `tables/policy_centroid_distances.csv` 与 `figures/policy_centroid_distance_heatmap.png`。",
        "- 各策略内部到质心的平均距离见 `tables/policy_within_spread.csv`。",
        "",
        "## 5. 图表清单",
        "",
        "- `figures/pca_by_policy.png`：PCA 着色（真标签）。",
        "- `figures/heatmap_policy_cluster_<Method>.png`：每种聚类下一幅策略×簇比例热图。",
        "- `figures/policy_centroid_distance_heatmap.png`：策略质心距离矩阵。",
        "",
        "## 6. 简要解读（自动占位，请结合图做人工补充）",
        "",
    ]
    best_methods = comp_df.loc[comp_df["ARI"] >= comp_df["ARI"].max() - 1e-12, "method"].tolist()
    best_txt = "、".join(f"`{m}`" for m in best_methods) if best_methods else "`无`"
    lines.append(f"- 本次运行中 **ARI 最高** 的方法：{best_txt}。")
    lines.append("- 若三种方法 ARI 接近，说明在当前特征下策略行为分区较稳定；若差异大，建议检查特征尺度或增加 episode 样本。")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Blue policy clustering diversity analysis.")
    p.add_argument(
        "--data-root",
        type=Path,
        default=_REPO_ROOT / "stable_v2_remote",
        help="Root containing jobs/ (default: <repo>/stable_v2_remote)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=_REPO_ROOT / "outputs" / "blue_diversity_analysis",
        help="Output directory for tables, figures, report",
    )
    args = p.parse_args()
    run(data_root=args.data_root.resolve(), out_dir=args.out_dir.resolve())
    print(f"Wrote results to {args.out_dir}")


if __name__ == "__main__":
    main()
