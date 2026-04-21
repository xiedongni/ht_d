# 基准数据与可视化

本目录保存计算图相关的原始基准数据和可视化输出。

当前已有数据：

- [`satellite_graph_benchmark_repeated_20260325.json`](/workspace/RayRL_2/HT-EXP/docs/benchmarks/satellite_graph_benchmark_repeated_20260325.json)
  重复基准，包含 repeated short-run / steady-state 统计，是当前汇报推荐使用的数据源。
- [`satellite_graph_benchmark_20260325.json`](/workspace/RayRL_2/HT-EXP/docs/benchmarks/satellite_graph_benchmark_20260325.json)
  原始短序列基准，包含 `step0_ms` 与 `later_avg_ms`。
- [`satellite_graph_benchmark_steady_20260325.json`](/workspace/RayRL_2/HT-EXP/docs/benchmarks/satellite_graph_benchmark_steady_20260325.json)
  原始长序列基准，包含 `warmup_avg_ms` 与 `steady_avg_ms`。

## 可视化脚本

可视化脚本位置：

- [`visualize_satellite_graph_benchmarks.py`](/workspace/RayRL_2/HT-EXP/scripts/visualize_satellite_graph_benchmarks.py)

脚本使用 `pandas + matplotlib + seaborn`，默认读取本目录下的两个 JSON，并把图输出到 `docs/benchmarks/plots/`。
如果发现 repeated benchmark 文件存在，脚本还会额外生成 repeated 统计图。

### 安装依赖

如果当前环境尚未安装 `seaborn`，先执行：

```bash
pip install seaborn
```

### 运行命令

在项目根目录执行：

```bash
python scripts/visualize_satellite_graph_benchmarks.py
```

也可以显式指定输入和输出路径：

```bash
python scripts/visualize_satellite_graph_benchmarks.py \
  --benchmark docs/benchmarks/satellite_graph_benchmark_20260325.json \
  --steady-benchmark docs/benchmarks/satellite_graph_benchmark_steady_20260325.json \
  --output-dir docs/benchmarks/plots
```

### 输出内容

脚本会生成以下文件：

- `repeated_short_later_mean_ms.png`
- `repeated_steady_mean_ms.png`
- `repeated_short_later_trend.png`
- `repeated_steady_trend.png`
- `benchmark_repeated_summary.csv`
- `short_run_later_avg_ms.png`
- `short_run_step0_ms.png`
- `steady_run_avg_ms.png`
- `steady_run_warmup_avg_ms.png`
- `short_run_later_avg_trend.png`
- `steady_run_avg_trend.png`
- `benchmark_summary.csv`

其中：

- `repeated_*` 用于 repeated benchmark，是当前报告推荐优先查看的图表
- `short_run_*` 用于对比短序列基准
- `steady_run_*` 用于对比剔除 warmup 后的稳定阶段
- `benchmark_summary.csv` 便于继续做外部分析或导入表格工具
- `benchmark_repeated_summary.csv` 便于继续做 repeated 统计分析

## 当前推荐图表

### 重复短序列均值

![Repeated Short Later Mean](./plots/repeated_short_later_mean_ms.png)

### 重复稳态均值

![Repeated Steady Mean](./plots/repeated_steady_mean_ms.png)

### 重复短序列趋势图

![Repeated Short Later Trend](./plots/repeated_short_later_trend.png)

### 重复稳态趋势图

![Repeated Steady Trend](./plots/repeated_steady_trend.png)

## 图表示例

### 短序列稳定阶段

![Short Run Later Avg](./plots/short_run_later_avg_ms.png)

### 短序列冷启动开销

![Short Run Step0](./plots/short_run_step0_ms.png)

### 稳态阶段平均耗时

![Steady Run Avg](./plots/steady_run_avg_ms.png)

### Warmup 阶段平均耗时

![Steady Run Warmup](./plots/steady_run_warmup_avg_ms.png)

### 短序列趋势图

![Short Run Trend](./plots/short_run_later_avg_trend.png)

### 稳态趋势图

![Steady Run Trend](./plots/steady_run_avg_trend.png)
