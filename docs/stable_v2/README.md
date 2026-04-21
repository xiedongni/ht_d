# stable_v2 兼容目录

`docs/stable_v2/` 现在只保留为旧链接兼容层，不再作为当前主文档入口。

当前应优先阅读：

- [`../architecture/overview.md`](/workspace/RayRL_2/HT-EXP/docs/architecture/overview.md)
- [`../guides/getting-started.md`](/workspace/RayRL_2/HT-EXP/docs/guides/getting-started.md)
- [`../reference/project_layout.md`](/workspace/RayRL_2/HT-EXP/docs/reference/project_layout.md)
- [`../reference/config_model.md`](/workspace/RayRL_2/HT-EXP/docs/reference/config_model.md)
- [`../roadmap/tdd-implementation-plan.md`](/workspace/RayRL_2/HT-EXP/docs/roadmap/tdd-implementation-plan.md)

当前边界：

- 当前主入口是 `rayexp`、`python -m src.cli.app` 和 HTTP 服务
- 当前主配置模型是项目目录 `.rayexp/ + configs/ + experiments/`
- 代码实现已经收敛到 `src.application`、`src.cli`、`src.http`
- 仓库根目录 `configs/` 与 `src/entry.py` 属于旧入口链路
- `docs/stable_v2/` 下的内容只为避免旧引用失效而保留
