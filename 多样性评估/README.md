# 多样性评估交付说明

本目录只包含三类内容：
- 可生成 `policy800_cluster_eval` 全量产物的脚本（`scripts/`）
- 运行得到的副本结果（`policy800_cluster_eval_copy/`）
- 前端接口明细（`frontend_api/`）

## 1. 目录结构
- `scripts/run_policy800_cluster_eval.py`：聚类与评估主流程（参数化）
- `scripts/run_policy800_diversity_score.py`：多样性百分制评分（参数化）
- `scripts/run_policy800_frontend_export.py`：前端数据导出（参数化）
- `scripts/run_all_pipeline.sh`：一键串联执行
- `policy800_cluster_eval_copy/`：副本重跑结果（不覆盖原目录）
- `frontend_bundle/policy800_frontend/`：前端消费数据包
- `frontend_api/policy800_frontend.openapi.yaml`：OpenAPI YAML
- `frontend_api/policy800_frontend.openapi.json`：OpenAPI JSON
- `frontend_api/policy800_frontend_api.md`：Markdown 接口说明
- `frontend_api/sample_payloads/`：样例响应

## 2. 一键运行
```bash
bash 多样性评估/scripts/run_all_pipeline.sh   /Users/nixiedong/Desktop/HT_PJ/HT-EXP_stable/策略800_nosum   /Users/nixiedong/Desktop/HT_PJ/HT-EXP_stable/多样性评估/policy800_cluster_eval_copy   /Users/nixiedong/Desktop/HT_PJ/HT-EXP_stable/多样性评估/frontend_bundle/policy800_frontend
```

## 3. 单脚本运行
```bash
python3 多样性评估/scripts/run_policy800_cluster_eval.py   --data-dir /Users/nixiedong/Desktop/HT_PJ/HT-EXP_stable/策略800_nosum   --out-dir /Users/nixiedong/Desktop/HT_PJ/HT-EXP_stable/多样性评估/policy800_cluster_eval_copy   --seed 42 --kmin 2 --kmax 8 --stability_rounds 20

python3 多样性评估/scripts/run_policy800_diversity_score.py   --cluster-dir /Users/nixiedong/Desktop/HT_PJ/HT-EXP_stable/多样性评估/policy800_cluster_eval_copy

python3 多样性评估/scripts/run_policy800_frontend_export.py   --cluster-dir /Users/nixiedong/Desktop/HT_PJ/HT-EXP_stable/多样性评估/policy800_cluster_eval_copy   --data-dir /Users/nixiedong/Desktop/HT_PJ/HT-EXP_stable/策略800_nosum   --frontend-dir /Users/nixiedong/Desktop/HT_PJ/HT-EXP_stable/多样性评估/frontend_bundle/policy800_frontend
```

## 4. 前端接入顺序
1) 先接 `quantitative_tests` + `quantitative_policy_table`
2) 再接 `heatmap_{method}`（kmeans/gmm/agglomerative/spectral）
3) 然后接 `scatter_episodes` + `scatter_policy_centroids` + `quadrant_*`
4) 最后接 `trajectories_index` 做轨迹详情懒加载

## 5. 验收结果
- 一键脚本可执行：已验证
- 副本结果完整：`episode_feature_matrix.csv`、`*_cluster_metrics.csv`、`heatmap*.json`、`figures/` 已生成
- OpenAPI 与 Markdown 已交付且字段对齐
- 原 `policy800_cluster_eval` 已做前后哈希比对，确认未变更
