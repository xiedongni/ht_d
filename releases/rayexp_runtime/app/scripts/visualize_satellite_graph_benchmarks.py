from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, List

import pandas as pd


def _load_rows(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise TypeError(f"benchmark file must contain a list: {path}")
    return data


def _load_repeated_rows(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "rows" not in data:
        raise TypeError(f"repeated benchmark file must contain a top-level 'rows' field: {path}")
    rows = data["rows"]
    if not isinstance(rows, list):
        raise TypeError(f"'rows' must be a list: {path}")
    return rows


def _prepare_frame(rows: Iterable[dict], value_columns: List[str], metric_name: str) -> pd.DataFrame:
    df = pd.DataFrame(list(rows))
    if df.empty:
        raise ValueError(f"no rows found for metric set: {metric_name}")
    keep = [c for c in ["scenario", "agents", "backend", "propagation_workers", "parallel_degree"] if c in df.columns]
    melt_cols = [c for c in value_columns if c in df.columns]
    if not melt_cols:
        raise ValueError(f"none of expected columns {value_columns!r} found in dataset")
    return df.melt(
        id_vars=keep,
        value_vars=melt_cols,
        var_name="metric",
        value_name="value_ms",
    ).assign(metric_set=metric_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize satellite compute-graph benchmark JSON files.")
    parser.add_argument(
        "--benchmark",
        default="docs/benchmarks/satellite_graph_benchmark_20260325.json",
        help="Path to the short-run benchmark JSON.",
    )
    parser.add_argument(
        "--steady-benchmark",
        default="docs/benchmarks/satellite_graph_benchmark_steady_20260325.json",
        help="Path to the steady-state benchmark JSON.",
    )
    parser.add_argument(
        "--output-dir",
        default="docs/benchmarks/plots",
        help="Directory for generated PNG files.",
    )
    parser.add_argument(
        "--repeated-benchmark",
        default="docs/benchmarks/satellite_graph_benchmark_repeated_20260325.json",
        help="Path to the repeated benchmark JSON.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError as exc:
        raise SystemExit(
            "This script requires `matplotlib`, `pandas`, and `seaborn`. "
            "Install seaborn first, for example: `pip install seaborn`."
        ) from exc

    sns.set_theme(style="whitegrid", context="talk")

    short_rows = _load_rows(Path(args.benchmark))
    steady_rows = _load_rows(Path(args.steady_benchmark))
    repeated_path = Path(args.repeated_benchmark)
    repeated_rows = _load_repeated_rows(repeated_path) if repeated_path.exists() else []

    short_df = _prepare_frame(short_rows, ["step0_ms", "later_avg_ms"], "short_run")
    steady_df = _prepare_frame(steady_rows, ["warmup_avg_ms", "steady_avg_ms"], "steady_run")
    repeated_df = None
    if repeated_rows:
        repeated_records = []
        for row in repeated_rows:
            base = {
                "scenario": row.get("scenario"),
                "agents": row.get("agents"),
                "backend": row.get("backend"),
                "propagation_workers": row.get("propagation_workers"),
                "parallel_degree": row.get("parallel_degree"),
            }
            for stat_key, metric_name in [
                ("short_later_avg", "short_later_mean_ms"),
                ("steady_avg", "steady_mean_ms"),
                ("short_step0", "short_step0_mean_ms"),
                ("steady_warmup_avg", "steady_warmup_mean_ms"),
            ]:
                stats = row.get(stat_key) or {}
                repeated_records.append(
                    {
                        **base,
                        "metric": metric_name,
                        "value_ms": stats.get("mean_ms"),
                        "std_ms": stats.get("std_ms"),
                    }
                )
        repeated_df = pd.DataFrame(repeated_records)
        repeated_df = repeated_df.dropna(subset=["value_ms"])

    def save_barplot(df: pd.DataFrame, metric: str, filename: str, title: str) -> None:
        plot_df = df[df["metric"] == metric].copy()
        plot_df["scenario_agents"] = plot_df["scenario"] + " / " + plot_df["agents"]
        fig, ax = plt.subplots(figsize=(14, 7))
        sns.barplot(
            data=plot_df,
            x="scenario_agents",
            y="value_ms",
            hue="backend",
            order=sorted(plot_df["scenario_agents"].unique()),
            hue_order=["sequential", "ray_tasks", "ray_actors"],
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Scenario / Agent Scale")
        ax.set_ylabel("Milliseconds per Step")
        ax.tick_params(axis="x", rotation=20)
        ax.legend(title="Backend")
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=180)
        plt.close(fig)

    def save_repeated_barplot(df: pd.DataFrame, metric: str, filename: str, title: str) -> None:
        plot_df = df[df["metric"] == metric].copy()
        if plot_df.empty:
            return
        plot_df["scenario_agents"] = plot_df["scenario"] + " / " + plot_df["agents"]
        fig, ax = plt.subplots(figsize=(14, 7))
        sns.barplot(
            data=plot_df,
            x="scenario_agents",
            y="value_ms",
            hue="backend",
            order=sorted(plot_df["scenario_agents"].unique()),
            hue_order=["sequential", "ray_tasks", "ray_actors"],
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Scenario / Agent Scale")
        ax.set_ylabel("Mean Milliseconds per Step")
        ax.tick_params(axis="x", rotation=20)
        ax.legend(title="Backend")
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=180)
        plt.close(fig)

    def save_repeated_lineplot(df: pd.DataFrame, metric: str, filename: str, title: str) -> None:
        plot_df = df[df["metric"] == metric].copy()
        if plot_df.empty:
            return
        plot_df["agents_n"] = plot_df["agents"].str.extract(r"(\d+)").astype(int)
        fig, ax = plt.subplots(figsize=(14, 7))
        sns.lineplot(
            data=plot_df,
            x="agents_n",
            y="value_ms",
            hue="backend",
            style="scenario",
            markers=True,
            dashes=False,
            hue_order=["sequential", "ray_tasks", "ray_actors"],
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Per-Team Agent Count")
        ax.set_ylabel("Mean Milliseconds per Step")
        ax.set_xticks(sorted(plot_df["agents_n"].unique()))
        ax.legend(title="Backend / Scenario")
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=180)
        plt.close(fig)

    def save_lineplot(df: pd.DataFrame, metric: str, filename: str, title: str) -> None:
        plot_df = df[df["metric"] == metric].copy()
        plot_df["agents_n"] = plot_df["agents"].str.extract(r"(\d+)").astype(int)
        fig, ax = plt.subplots(figsize=(14, 7))
        sns.lineplot(
            data=plot_df,
            x="agents_n",
            y="value_ms",
            hue="backend",
            style="scenario",
            markers=True,
            dashes=False,
            hue_order=["sequential", "ray_tasks", "ray_actors"],
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Per-Team Agent Count")
        ax.set_ylabel("Milliseconds per Step")
        ax.set_xticks(sorted(plot_df["agents_n"].unique()))
        ax.legend(title="Backend / Scenario")
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=180)
        plt.close(fig)

    save_barplot(
        short_df,
        "later_avg_ms",
        "short_run_later_avg_ms.png",
        "Satellite Compute-Graph Benchmark: Short-Run Stable Step Time",
    )
    save_barplot(
        short_df,
        "step0_ms",
        "short_run_step0_ms.png",
        "Satellite Compute-Graph Benchmark: Step-0 Cold Start Cost",
    )
    save_barplot(
        steady_df,
        "steady_avg_ms",
        "steady_run_avg_ms.png",
        "Satellite Compute-Graph Benchmark: Steady-State Step Time",
    )
    save_barplot(
        steady_df,
        "warmup_avg_ms",
        "steady_run_warmup_avg_ms.png",
        "Satellite Compute-Graph Benchmark: Warmup Step Time",
    )
    save_lineplot(
        short_df,
        "later_avg_ms",
        "short_run_later_avg_trend.png",
        "Satellite Compute-Graph Benchmark: Stable Step Time Trend",
    )
    save_lineplot(
        steady_df,
        "steady_avg_ms",
        "steady_run_avg_trend.png",
        "Satellite Compute-Graph Benchmark: Steady-State Trend",
    )

    if repeated_df is not None and not repeated_df.empty:
        save_repeated_barplot(
            repeated_df,
            "short_later_mean_ms",
            "repeated_short_later_mean_ms.png",
            "Satellite Compute-Graph Benchmark: Repeated Short-Run Stable Step Time",
        )
        save_repeated_barplot(
            repeated_df,
            "steady_mean_ms",
            "repeated_steady_mean_ms.png",
            "Satellite Compute-Graph Benchmark: Repeated Steady-State Step Time",
        )
        save_repeated_lineplot(
            repeated_df,
            "short_later_mean_ms",
            "repeated_short_later_trend.png",
            "Satellite Compute-Graph Benchmark: Repeated Short-Run Trend",
        )
        save_repeated_lineplot(
            repeated_df,
            "steady_mean_ms",
            "repeated_steady_trend.png",
            "Satellite Compute-Graph Benchmark: Repeated Steady-State Trend",
        )
        repeated_summary = output_dir / "benchmark_repeated_summary.csv"
        repeated_df.to_csv(repeated_summary, index=False)
        print(f"Wrote repeated summary CSV to: {repeated_summary}")

    summary_path = output_dir / "benchmark_summary.csv"
    pd.concat([short_df, steady_df], ignore_index=True).to_csv(summary_path, index=False)
    print(f"Wrote plots to: {output_dir}")
    print(f"Wrote summary CSV to: {summary_path}")


if __name__ == "__main__":
    main()
