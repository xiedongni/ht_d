#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR_DEFAULT="$ROOT_DIR/../策略800_nosum"
CLUSTER_DIR_DEFAULT="$ROOT_DIR/policy800_cluster_eval_copy"
FRONTEND_DIR_DEFAULT="$ROOT_DIR/frontend_bundle/policy800_frontend"

DATA_DIR="${1:-$DATA_DIR_DEFAULT}"
CLUSTER_DIR="${2:-$CLUSTER_DIR_DEFAULT}"
FRONTEND_DIR="${3:-$FRONTEND_DIR_DEFAULT}"

mkdir -p "$CLUSTER_DIR" "$FRONTEND_DIR"

echo "[1/3] 运行聚类评估 -> $CLUSTER_DIR"
python3 "$ROOT_DIR/scripts/run_policy800_cluster_eval.py" \
  --data-dir "$DATA_DIR" \
  --out-dir "$CLUSTER_DIR" \
  --kmin 2 --kmax 8 --stability_rounds 20

echo "[2/3] 计算多样性评分"
python3 "$ROOT_DIR/scripts/run_policy800_diversity_score.py" \
  --cluster-dir "$CLUSTER_DIR"

echo "[3/3] 导出前端包 -> $FRONTEND_DIR"
python3 "$ROOT_DIR/scripts/run_policy800_frontend_export.py" \
  --cluster-dir "$CLUSTER_DIR" \
  --data-dir "$DATA_DIR" \
  --frontend-dir "$FRONTEND_DIR"

echo "完成："
echo "  聚类结果: $CLUSTER_DIR"
echo "  前端包:   $FRONTEND_DIR"
