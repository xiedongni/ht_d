# 配置模板指南

本文档专门说明 `configs/http_templates/modules/` 下的模块模板应该怎么写、怎么查、以及前端怎么使用。

相关代码：

- [src/config_templates.py](/workspace/RayRL_2/HT-EXP/src/config_templates.py)
- [src/config_template_parsers.py](/workspace/RayRL_2/HT-EXP/src/config_template_parsers.py)
- [src/http_service.py](/workspace/RayRL_2/HT-EXP/src/http_service.py)

## 1. 设计目标

当前模板系统只承担一件事：

- 给人和前端提供稳定的配置说明

它不再参与训练/评估请求的运行时组装。

这意味着模板要尽量满足下面几点：

1. 模板文件本身应该自包含，前端查一个模板就能拿到默认值和字段说明。
2. 模板的执行锚点固定在默认配置里的 `module` + `class/name`。
3. 像 `algorithm`、`framework` 这类字段不属于固定锚点，但可以作为筛选条件。
4. 同一个执行器下允许存在多个模板变体，例如 `PPO`、`DQN`、`SAC`、`multi_agent`。
5. 模板要面向前端动态表单，服务端需要直接给出 `required / optional / nullable / has_default`。

## 2. 模板目录结构

当前内置模板按槽位放在：

```text
configs/http_templates/modules/
  environment/
  training/
  storage/
```

约定：

- `slot=environment`：环境模板
- `slot=training`：训练算法模板
- `slot=storage`：固定存储模板

## 3. 模板文件格式

推荐模板结构：

```yaml
name: training_rllib_sac
slot: training
replaceable: true
title: RLlib SAC 训练模板
description: 与 RLlibRL 同一执行器对应的 SAC 训练模板
tags: [module, training, sac]
tasks: [train, train_and_evaluate, evaluate, run]
config_fragment:
  module: src.impl.rllib_rl
  name: RLlibRL
  algorithm: SAC
  framework: torch
  total_timesteps: 3000
  rllib:
    disable_env_checking: true
schema:
  type: object
  fields:
    module:
      type: string
      enum: [src.impl.rllib_rl]
    name:
      type: string
      enum: [RLlibRL]
    algorithm:
      type: string
      enum: [SAC]
```

字段说明：

- `name`
  模板唯一名。前端最后应优先用它来确定具体模板。
- `slot`
  模板所属模块类型。
- `replaceable`
  是否属于可插拔模块。`storage` 一般为 `false`。
- `config_fragment`
  模板默认配置。前端动态表单默认值直接从这里来。
- `schema`
  字段说明。前端动态表单结构主要从这里来。

## 4. 推荐写法

### 4.1 优先用 `config_fragment`

现在推荐所有模块模板都直接写 `config_fragment`，不要再混用一部分 `config_fragment_path`、一部分 `config_fragment`。

原因：

- 模板文件更自包含
- 前端查模板时不需要再理解“这个模板还引用了哪个外部配置文件”
- 模板作为文档时更稳定，不容易受外部配置文件重构影响

当前 `training` 模板已经统一成这种写法。
当前 `environment` 模板也已经统一成这种写法。

### 4.2 固定锚点只放执行器识别信息

固定锚点是：

- `module`
- `class`
- `name`

这是模板和真实执行代码之间的对应关系。

例如：

- 环境模板一般用 `module + class`
- 训练模板一般用 `module + name`

像 `algorithm`、`framework`、`multi_agent` 不是固定锚点，它们属于模板筛选条件。

### 4.3 同一执行器的不同变体，用筛选字段区分

例如 `src.impl.rllib_rl + RLlibRL` 下可以同时有：

- `training_rllib_ppo`
- `training_rllib_ppo_multi_agent`
- `training_rllib_dqn`
- `training_rllib_sac`

前端先按：

- `slot=training`
- `module=src.impl.rllib_rl`
- `component_name=RLlibRL`

查询候选；

再按：

- `filters.algorithm=PPO`
- `filters.algorithm=SAC`
- `filters.rllib.multi_agent.enabled=true`

进一步收窄。

## 5. 前端推荐调用方式

前端动态表单推荐直接用：

- `POST /config/templates/ui-schema`

推荐流程：

1. 先按 `slot + module + class/name` 查询
2. 看返回里的 `selection.candidates` 和 `selection.filter_options`
3. 用户选中 `algorithm` 等筛选项后，再次请求
4. 当 `selection.resolved=true` 时，直接使用 `form.defaults + form.fields` 渲染表单
5. 如果 `form_error` 非空，再回退到 `raw_form.defaults + raw_form.fields`
6. 前端不需要自己判断必填项，直接使用 `form.required_fields` 和 `form.optional_fields`

`ui-schema` 里每个字段节点都会带：

- `path`
- `required`
- `nullable`
- `has_default`

判定规则：

1. 没有默认值，且 `nullable=false`，则为必填
2. 有默认值，则为选填
3. `nullable=true`，即使没有默认值，也视为选填

### 5.1 `form` 和 `raw_form` 的区别

`ui-schema` 现在会同时返回两套表单视角：

- `form`
  项目引用展开后的视角。适合前端直接看到和修改最终细节，例如 `simulation_ref` 指向的完整 `simulation` 配置
- `raw_form`
  模板原始视角。适合保留模板作者写下来的原始结构，例如环境模板里只写 `simulation_ref`

推荐前端策略：

1. 默认直接读取 `form`
2. 如果 `form_error` 非空，再回退到 `raw_form`
3. 如果前端需要展示“原始模板长什么样”，再额外使用 `raw_form`

环境相关的默认行为：

- 默认 `ui-schema` 不区分 `environment` 和 `simulation` 分层，环境里可直接编辑的字段会优先扁平化到 `form.defaults`
- 如果你确实需要保留 `simulation` 子块，显式传 `preserve_environment_sections=true`

实际请求样例：

```bash
curl -sS -X POST http://127.0.0.1:56589/config/templates/ui-schema \
  -H 'Content-Type: application/json' \
  -d '{
    "project_dir": "/workspace/HT-EXP/examples/http_project_demo",
    "template_name": "env_http_project_demo_satellite_sensor_only_sparse_eval_gaussian_mul_noise"
  }'
```

实际返回关键片段：

```json
{
  "form": {
    "defaults": {
      "simulation_ref": "satellite_1v1_sensor_only_sparse_eval_gaussian_mul_noise_simulation",
      "simulation": {
        "observation_mode": "sensor_only",
        "max_episode_steps": 8
      }
    }
  },
  "raw_form": {
    "defaults": {
      "simulation_ref": "satellite_1v1_sensor_only_sparse_eval_gaussian_mul_noise_simulation"
    }
  },
  "form_error": null
}
```

这个例子说明：

- `form` 已经把 `simulation_ref` 对应的仿真参数展开
- `raw_form` 仍然保留原始模板视角
- 如果前端需要让用户改 `simulation.max_episode_steps` 这类字段，默认直接用 `form` 即可

## 6. 训练模板约定

`training` 模板建议统一遵循：

1. `config_fragment` 必须包含 `module`、`name`、`algorithm`
2. 训练执行器的身份锚点固定为 `module=src.impl.rllib_rl` 和 `name=RLlibRL`
3. 算法超参数放在训练模块顶层，运行器/资源/模型/multi-agent 配置放在 `config_fragment.rllib`
4. 所有算法模板都保留 `config_fragment.rllib.multi_agent`，这样前端切换算法时配置块结构稳定
5. 当前只保留完整算法模板，不再保留 `ppo_tiny` 这种缩略模板

当前例子：

- [rllib_ppo.yaml](/workspace/RayRL_2/HT-EXP/configs/http_templates/modules/training/rllib_ppo.yaml)
- [rllib_ppo_multi_agent.yaml](/workspace/RayRL_2/HT-EXP/configs/http_templates/modules/training/rllib_ppo_multi_agent.yaml)
- [rllib_dqn.yaml](/workspace/RayRL_2/HT-EXP/configs/http_templates/modules/training/rllib_dqn.yaml)
- [rllib_sac.yaml](/workspace/RayRL_2/HT-EXP/configs/http_templates/modules/training/rllib_sac.yaml)

说明：

- `training_rllib_ppo`
  单智能体 PPO 完整模板
- `training_rllib_ppo_multi_agent`
  当前项目多星环境的多智能体 PPO 完整模板
- `training_rllib_dqn`
  DQN 完整模板
- `training_rllib_sac`
  SAC 完整模板

这些模板的字段范围参考了 Ray RLlib 2.53.0 官方文档和当前环境里的 `PPOConfig / DQNConfig / SACConfig`。

官方参考：

- https://docs.ray.io/en/latest/rllib/rllib-algorithms.html
- https://docs.ray.io/en/latest/_modules/ray/rllib/algorithms/ppo/ppo.html
- https://docs.ray.io/en/latest/_modules/ray/rllib/algorithms/dqn/dqn.html
- https://docs.ray.io/en/latest/_modules/ray/rllib/algorithms/sac/sac.html

## 7. 存储模板约定

`storage` 模板不参与替换，但仍然需要模板，是因为：

- 前端也要知道 `storage` 这部分应该怎么填
- 路径字段经常需要标明“单文件/多文件/目录/任意”

这类约束通过 `schema.fields.*.path_spec` 表示。

## 8. 新增一个模板的最小步骤

以新增一个训练模板为例：

1. 在 `configs/http_templates/modules/training/` 下新增一个 yaml 文件
2. 填 `name / slot / replaceable / title / description`
3. 写完整 `config_fragment`
4. 补 `schema.fields`
5. 通过 `/config/templates/ui-schema` 验证前端视角是否合理

## 9. 不建议的写法

当前不建议：

- 把模板设计成完整请求模板
- 在模板里再引入额外解析器概念
- 让前端依赖运行时组装逻辑
- 一个模板文件只给出很少的 schema，却把大部分默认值藏在外部配置里
- 为同一个算法再维护一份“tiny 模板”和一份“full 模板”，导致前端选择逻辑变复杂
