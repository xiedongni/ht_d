# policy800 前端接口明细

## 1) 总览
- 数据源目录：`多样性评估/frontend_bundle/policy800_frontend`
- 推荐服务前缀：`/api/policy800`
- 返回格式：JSON（CSV建议在后端转JSON后返回）

## 2) 接口列表
- `GET /quantitative/tests` -> `quantitative_tests.json`
- `GET /quantitative/policies` -> `quantitative_policy_table.csv` (转JSON)
- `GET /heatmap/{method}` -> `heatmap_{method}.json`
- `GET /scatter/episodes` -> `scatter_episodes.csv` (转JSON)
- `GET /scatter/centroids` -> `scatter_policy_centroids.json`
- `GET /quadrants/policies` -> `quadrant_policies.json`
- `GET /quadrants/success-vs-length` -> `quadrant_success_vs_length.json`
- `GET /trajectories/index` -> `trajectories_index.json`

## 3) 前端渲染建议
- 定量检验：卡片 + 表格（显著性高亮）
- 热力图：按 `method` 切换标签页
- 散点图：回合级点位 + 策略质心叠加
- 象限图：`success_rate` 对 `mean_episode_length`
- 轨迹层：先读 `trajectories_index` 再懒加载单条轨迹文件

## 4) 样例响应
见 `sample_payloads/` 目录。

## 5) 通过 `POST /functions/call` 生成并获取多样性前端数据

当前仓库已提供可直接通过通用接口调用的项目函数模块：`demo_ext.diversity_http_functions`（位于 `examples/http_project_demo/src/demo_ext/`）。

### 5.1 生成数据并返回总览（推荐）

```bash
curl -sS -X POST http://127.0.0.1:18083/functions/call \
  -H 'Content-Type: application/json' \
  -d '{
    "project_dir": "/Users/nixiedong/Desktop/HT_PJ/HT-EXP_stable/examples/http_project_demo",
    "module": "demo_ext.diversity_http_functions",
    "class": "build_diversity_frontend_data",
    "kwargs": {
      "repo_root": "/Users/nixiedong/Desktop/HT_PJ/HT-EXP_stable",
      "data_dir": "策略800_nosum",
      "cluster_dir": "多样性评估/policy800_cluster_eval_copy",
      "frontend_dir": "多样性评估/frontend_bundle/policy800_frontend",
      "method": "kmeans",
      "run_cluster_eval": true,
      "run_diversity_score": true,
      "run_frontend_export": true
    }
  }'
```

返回体中的 `data.result.overview` 可直接用于前端总览页。

### 5.2 仅读取当前总览（不重跑）

```bash
curl -sS -X POST http://127.0.0.1:18083/functions/call \
  -H 'Content-Type: application/json' \
  -d '{
    "project_dir": "/Users/nixiedong/Desktop/HT_PJ/HT-EXP_stable/examples/http_project_demo",
    "module": "demo_ext.diversity_http_functions",
    "class": "get_diversity_overview",
    "kwargs": {
      "repo_root": "/Users/nixiedong/Desktop/HT_PJ/HT-EXP_stable",
      "cluster_dir": "多样性评估/policy800_cluster_eval_copy",
      "method": "gmm"
    }
  }'
```

### 5.3 方法说明

- `build_diversity_frontend_data`：串联执行三步  
  1) `run_policy800_cluster_eval.py`  
  2) `run_policy800_diversity_score.py`  
  3) `run_policy800_frontend_export.py`
- `get_diversity_overview`：读取 `diversity_score_breakdown.json` 和 `policy_summary_metrics.csv`，返回前端可消费总览结构。
- `project_dir` 建议固定传：`/Users/nixiedong/Desktop/HT_PJ/HT-EXP_stable/examples/http_project_demo`（用于通过 HTTP 服务加载 `demo_ext.*` 模块）。
