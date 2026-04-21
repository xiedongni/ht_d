# 项目工作台规范

## 1. 推荐目录

```text
project-root/
  .rayexp/
    project.yaml
    state.yaml
    cache/
  configs/
    systems/
    simulations/
    environments/
    tasks/
    algorithms/
    storages/
    hooks/
  experiments/
  src/
  resources/
  outputs/
  artifacts/
  logs/
```

## 2. 职责划分

- `.rayexp/`
  平台元数据
- `configs/`
  模块配置
  其中推荐进一步拆成 `simulations/ + environments/ + tasks/`
  `simulations/` 负责底层仿真场景与动力学参数，`environments/` 负责环境入口与装配，`tasks/` 负责任务目标与评估语义
- `experiments/`
  实验装配定义
- `src/`
  Python 源码
- `resources/`
  DLL / EXE / 数据 / 模型等资源
- `outputs/`
  本地输出
- `artifacts/`
  artifact 缓存与索引
- `logs/`
  本地日志

补充约束：

- 这里的 `configs/` 是项目目录自己的配置空间
- `stable_v2` 不会在运行时读取仓库根目录的遗留 `configs/`
- `environments/*.yaml` 必须有 `environment` 顶层块
- `simulations/*.yaml` 是按需存在的可选层，不是所有环境都必须有

## 3. 项目识别规则

CLI 建议从当前目录向上查找 `.rayexp/project.yaml`，找到即视为项目根。
