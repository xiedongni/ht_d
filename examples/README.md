# 示例目录

这里放的是仓库里的演示脚本和历史示例，不再占用根目录。

## 文件

- [`stable_v2_demo/README.md`](/workspace/RayRL_2/HT-EXP/examples/stable_v2_demo/README.md)
  当前推荐的可运行工作台样例，覆盖 `rayexp` CLI、本地项目源码、第三方依赖、step trace、TensorBoard、远程 Ray 和 MinIO 配置。
- [`http_project_demo/README.md`](/workspace/RayRL_2/HT-EXP/examples/http_project_demo/README.md)
  当前推荐的 service-first 项目样例，对应 `rayexp init --profile http` 的初始化结果，适合多用户 HTTP 服务场景。
- [`http_examples/README.md`](/workspace/RayRL_2/HT-EXP/examples/http_examples/README.md)
  当前统一维护的 HTTP 请求样例与数据查询样例目录。

- [`configs/lightweight_satellite_graph_train.json`](/workspace/RayRL_2/HT-EXP/examples/configs/lightweight_satellite_graph_train.json)
  当前推荐的轻量多星图环境训练示例。配置完整，可直接用于本地 PPO 烟测和参数基线记录。
- [`demo_framework.py`](/workspace/RayRL_2/HT-EXP/examples/demo_framework.py)
  早期框架演示脚本，覆盖计算图、本地训练和远程 Ray 配置示例。
- [`demo_final_framework.py`](/workspace/RayRL_2/HT-EXP/examples/demo_final_framework.py)
  较完整的历史演示脚本，包含模块导入、计算图、远程 Ray 和入口文件示例。

## 说明

- 这些脚本主要用于说明旧接口和兼容入口，不作为当前主文档。
- 当前推荐的真实使用方式，优先参考 [`docs/README.md`](/workspace/RayRL_2/HT-EXP/docs/README.md)。
- 当前推荐的 HTTP 请求 JSON，不再放在 `others/`，统一放在 [`http_examples/`](/workspace/RayRL_2/HT-EXP/examples/http_examples)。
- `configs/lightweight_satellite_graph_train.json` 的设计目标是“完整字段 + 轻量运行”，方便本地先验证训练链路和环境配置是否正常。
- 多星图环境现在对外推荐使用 `environment.propagation_backend` 控制传播并行模式：
  `ray_tasks` 为默认值，`ray_actors` 适合长时间训练或评估；线程模式只保留为内部兜底，不再作为公开配置项。

## 运行

当前推荐优先使用项目化 CLI：

```bash
python -m src.cli.app --project-dir examples/stable_v2_demo inspect --json
python -m src.cli.app --project-dir examples/stable_v2_demo run experiments/train_demo.yaml --json
python -m src.cli.app --project-dir examples/http_project_demo service start --json
```

如果需要验证旧的 raw-config / `run_config` 链路，仍然可以这样运行：

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate marl_ray_310
python - <<'PY'
import json
from pathlib import Path
from src.entry_service import run_config

config = json.loads(Path("examples/configs/lightweight_satellite_graph_train.json").read_text())
result = run_config(config)
print(result["result"]["train_success"])
print(result["result"]["checkpoint_path"])
PY
```
