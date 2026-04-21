# policy800 前端展示 Demo（Vue3 + ECharts，多页）

## 运行

```bash
cd /Users/nixiedong/Desktop/HT_PJ/HT-EXP_stable/多样性评估/frontend_demo_vue_echarts
npm install
npm run dev
```

启动后打开终端输出的本地地址（例如 `http://127.0.0.1:5175/`）。

## 数据来源

本 demo 通过 `fetch('/policy800/...')` 直接读取 Vite 的 `public` 静态目录：

- `public/policy800/quantitative_tests.json`
- `public/policy800/quantitative_policy_table.csv`
- `public/policy800/heatmap_*.json`
- `public/policy800/scatter_episodes.csv`
- `public/policy800/trajectories_index.json`
- `public/policy800/trajectories/*.json`

如果需要重新生成这份数据包：

```bash
python3 /Users/nixiedong/Desktop/HT_PJ/HT-EXP_stable/多样性评估/scripts/run_policy800_frontend_export.py \
  --cluster-dir /Users/nixiedong/Desktop/HT_PJ/HT-EXP_stable/多样性评估/policy800_cluster_eval_copy \
  --data-dir /Users/nixiedong/Desktop/HT_PJ/HT-EXP_stable/策略800_nosum \
  --frontend-dir /Users/nixiedong/Desktop/HT_PJ/HT-EXP_stable/多样性评估/frontend_demo_vue_echarts/public/policy800
```

## 页面

- `/quantitative`：定量检验 + 策略表
- `/heatmap`：聚类热力图（方法切换）
- `/scatter`：回合散点图
- `/trajectories`：轨迹索引（展示可请求的轨迹文件路径）

# Vue 3 + Vite

This template should help get you started developing with Vue 3 in Vite. The template uses Vue 3 `<script setup>` SFCs, check out the [script setup docs](https://v3.vuejs.org/api/sfc-script-setup.html#sfc-script-setup) to learn more.

Learn more about IDE Support for Vue in the [Vue Docs Scaling up Guide](https://vuejs.org/guide/scaling-up/tooling.html#ide-support).
