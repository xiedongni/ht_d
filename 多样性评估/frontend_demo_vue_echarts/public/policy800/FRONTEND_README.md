# 策略800 前端对接包（policy800_frontend）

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
