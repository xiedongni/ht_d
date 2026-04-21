# JSON 配置参数参考

本文档专门解释 HTTP 接口里提交的 JSON 配置参数含义，对应当前服务实现：

- [src/http_service.py](/workspace/RayRL_2/HT-EXP/src/http_service.py)
- [src/entry_service.py](/workspace/RayRL_2/HT-EXP/src/entry_service.py)
- [src/storage_utils.py](/workspace/RayRL_2/HT-EXP/src/storage_utils.py)

如果你主要关心接口怎么调用，先看 [http_api_guide.md](/workspace/RayRL_2/HT-EXP/docs/http_api_guide.md)。
如果你主要关心卫星环境本身的物理参数，配合看 [mul_env_satellite_config.md](/workspace/RayRL_2/HT-EXP/docs/mul_env_satellite_config.md)。
如果你主要关心模块模板的设计和前端动态表单用法，配合看 [config_template_guide.md](/workspace/RayRL_2/HT-EXP/docs/config_template_guide.md)。

## 1. 配置是怎么生效的

HTTP 请求里的 JSON 进入服务后，大致会经过这几步：

1. 解析请求体，支持直接传对象，也支持 `{"config": {...}}`
2. 解析配置引用和配置处理器
3. 补服务默认值
4. 如果开启了 `storage.enabled=true`，自动重写日志、checkpoint、evaluation 输出路径
5. 真正开始 train / evaluate / run

这意味着：

- 有些字段是你必须显式提供的
- 有些字段你不填时服务会自动补默认值
- 有些字段在开启 `storage` 后会被服务重写成本地 staging 路径或 HTTP URL

## 2. 顶层字段

下面是一个请求 JSON 常见的顶层结构：

```json
{
  "task": "train",
  "job_id": "optional-job-id",
  "model_path": "optional-model-path-or-url",
  "evaluate_after_training": false,
  "ray": {},
  "environment": {},
  "training": {},
  "evaluation": {},
  "run": {},
  "logging": {},
  "service": {},
  "storage": {},
  "redis": {},
  "config_processors": []
}
```

### 2.1 顶层字段说明

| 字段 | 类型 | 是否常用 | 说明 |
| --- | --- | --- | --- |
| `task` | `string` | 是 | 任务类型。支持 `train`、`train_and_evaluate`、`evaluate`、`run`。默认 `train`。 |
| `job_id` | `string` | 可选 | 任务 ID。不传时服务自动生成。 |
| `model_path` | `string` | 评估/推理常用 | 模型路径。可传本地路径，也可传 HTTP file server 的下载 URL。 |
| `evaluate_after_training` | `boolean` | 训练场景可选 | 训练结束后是否自动评估。服务默认会补成 `false`。 |
| `ray` | `object` | 是 | Ray 集群与远程资源配置。 |
| `environment` | `object` | 是 | 环境配置。 |
| `training` | `object` | train/evaluate/run 都常用 | 算法、训练参数、RLlib 参数。 |
| `evaluation` | `object` | evaluate 常用 | 评估回合数和评估输出目录。 |
| `run` | `object` | run 常用 | 推理时最大步数、帧缓存等。 |
| `logging` | `object` | 可选 | 服务日志配置。 |
| `service` | `object` | 可选但推荐 | 服务层执行策略。 |
| `storage` | `object` | 可选但推荐 | 产物保存位置，支持本地文件系统和 HTTP file server。 |
| `redis` | `object` | evaluate 常用 | 评估事件写入 Redis Stream 的配置。 |
| `config_processors` | `array` | 进阶 | 配置预处理器列表。默认空数组。 |

## 3. `task`

| 取值 | 含义 |
| --- | --- |
| `train` | 训练模型 |
| `train_and_evaluate` | 训练完成后继续评估 |
| `evaluate` | 加载已有模型做评估 |
| `run` | 加载已有模型做推理运行，并可查询 frame |

说明：

- 如果你调用的是快捷接口，比如 `/train/async`、`/evaluate`，服务端会覆盖 `task`
- 如果你调用 `/jobs/submit`，则以 JSON 里的 `task` 为准
- 如果你显式传了 `job_id`，它必须在当前服务实例里唯一；重复提交会返回 `409 job_conflict`

配置模板现在只用于“查询模块配置说明”，不再参与执行接口的请求拼装。

当前内置模板按模块槽位组织：

- `slot=environment`：环境模块模板
- `slot=training`：训练/算法模块模板
- `slot=storage`：固定存储模块模板

查询模板时可以：

- 用模板名直接查详情
- 用 `slot + module + class/name` 做过滤查询
- 用 `template_source + storage` 查询文件服务器上的远程模板文件

如果是前端动态表单场景，推荐直接使用 `/config/templates/ui-schema`。

这个接口会返回：

- 候选模板列表
- 可筛选项及可选值
- 唯一模板的默认值
- 可直接渲染的字段结构
- 服务端已经分好的 `required_fields` 和 `optional_fields`

这样前端不需要自己从多个原始接口里拼装“下拉选项 + 默认值 + schema”。

当前内置训练模板已经整理为完整版本：

- `training_rllib_ppo`
- `training_rllib_ppo_multi_agent`
- `training_rllib_dqn`
- `training_rllib_sac`

训练模板统一保留 `rllib.multi_agent` 配置块。前端切换 `algorithm` 时，可以继续按 `filters.algorithm` 收窄；如果需要区分单智能体和多智能体变体，可以继续按 `filters.rllib.multi_agent.enabled` 收窄。

## 3.1 实验配置记录

同步接口返回、异步任务快照、异步任务结果现在都会包含三组配置：

- `submitted_config`
  原始提交内容，适合回放用户请求
- `effective_config`
  服务端补全默认值、应用处理器、展开存储路径后的最终生效配置
- `resolved_runtime`
  执行器进一步推导出的关键运行参数

对于 `RLlibRL`，`resolved_runtime.training` 会包含：

- `train_batch_size`
- `rollout_fragment_length`
- `num_env_runners`
- `multi_agent`
- `training_kwargs`

`resolved_runtime.ray` 会包含服务层对 Ray 资源的最终决策，例如：

- `requested_num_gpus`
- `effective_num_gpus`
- `duplicate_gpu_avoided`
- `policy_reason`
- `inner_uses_local_algorithm_gpu`
- `inner_uses_distributed_gpu`
- `pinned_to_gpu_node`
- `placement_resources`

因此如果用户提交的是简化 JSON，最终实验记录仍然可以拿到完整的可追溯配置。

异步接口的几个返回约定也值得注意：

- `/train/async`、`/evaluate`、`/run`、`/jobs/submit` 的提交响应会直接返回这三组配置
- `GET /jobs/{job_id}`、`GET /jobs/{job_id}/result`、`GET /jobs`、`POST /jobs/query` 默认不返回这些大字段
- 如果你需要完整实验记录，请显式传 `include_config=true`
- 如果请求里多传了 HTTP 服务当前不识别的字段，服务默认会继续提交，但会在响应 `warnings` 里返回 `unknown_config_fields`

## 4. `ray`

参考基础配置文件：

- [configs/ray/default.yaml](/workspace/RayRL_2/HT-EXP/configs/ray/default.yaml)

### 4.1 `ray` 顶层

| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `ray.address` | `string \| null` | `null` | Ray 集群地址。`null` 表示本地 Ray；远程通常写成 `ray://host:10001`。 |
| `ray.local` | `object` | 无强制默认 | 本地 Ray 初始化参数。主要用于本地模式。 |
| `ray.remote` | `object` | 自动补默认 | 远程任务资源参数。 |
| `ray.runtime_env` | `object` | 不补 | 远程执行环境。可包含 `pip`、`conda`、`uv` 等。 |
| `ray.object_store` | `object` | 可选 | 本地对象存储配置。 |
| `ray.logging` | `object` | 可选 | Ray 自身日志相关参数。 |

### 4.2 `ray.remote`

服务层默认会补：

```json
{
  "num_cpus_per_task": 1,
  "num_gpus_per_task": 0
}
```

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `ray.remote.num_cpus_per_task` | `number` | 每个远程任务申请的 CPU 数。 |
| `ray.remote.num_gpus_per_task` | `number` | 外层 managed job actor 申请的 GPU 数。对 RLlib 训练时，是否真正保留这个 GPU，还会受服务层 GPU 资源策略影响。 |
| `ray.remote.memory_per_task` | `number` | 每个任务申请的内存字节数。当前不是所有路径都显式使用。 |
| `ray.remote.max_concurrent_tasks` | `number` | 最大并发任务数。当前主要作为上层配置语义保留。 |
| `ray.remote.actor_gpu_policy` | `string` | 可选。当前支持 `auto`。默认 `auto`，表示服务自动判断外层 actor 是否应让出 GPU。 |
| `ray.remote.pin_actor_to_gpu_node_when_inner_gpu_used` | `boolean` | 可选。默认 `true`。当外层 actor 自己不占 GPU，但内层分布式 worker/learner 要 GPU 时，把 actor 固定到 GPU 节点。 |
| `ray.remote.gpu_node_resource_key` | `string` | 可选。默认 `accelerator_type:G`。用于固定 actor 到 GPU 节点的自定义资源名。 |
| `ray.remote.gpu_node_resource_amount` | `number` | 可选。默认 `0.001`。固定 actor 到 GPU 节点时申请的最小自定义资源量。 |

GPU 资源策略说明：

- `training.rllib.num_gpus` 表示 RLlib 算法本地进程自己要用 GPU。这种场景下，外层 actor 会保留 `ray.remote.num_gpus_per_task`，因为 GPU 需要直接暴露给当前 actor 进程。
- `training.rllib.num_gpus_per_env_runner` / `training.rllib.num_gpus_per_learner` 表示 RLlib 还会额外拉起带 GPU 的 worker 或 learner。为了避免“外层 actor 先占 1 张 GPU，内层再申请 1 张 GPU”导致单卡集群不可调度，服务会在 `actor_gpu_policy=auto` 时自动把外层 actor 的 `effective_num_gpus` 调整为 `0`。
- 当外层 actor 被自动降为 `0` GPU，但内层分布式组件仍然需要 GPU 时，服务会额外申请一个很小的 `accelerator_type:G` 资源，把 actor 固定到 GPU 节点，避免 actor 被调度到没有安装完整 GPU/RLlib 运行环境的 head 节点。
- 最终生效结果请以返回里的 `resolved_runtime.ray` 为准，而不是只看原始提交的 `ray.remote.num_gpus_per_task`。

### 4.3 `ray.runtime_env`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `ray.runtime_env.pip` | `array[string] \| string \| object` | Ray 原生 pip 配置。可直接写包列表，也可写 `requirements.txt` 路径，或写带 `packages` / `pip_install_options` 的对象。 |
| `ray.runtime_env.py_modules` | `array[string]` | 通过 Ray 原生 `py_modules` 推送本地 Python 包、源码目录、zip 或 wheel。 |
| `ray.runtime_env.working_dir` | `string` | 通过 Ray 原生 `working_dir` 推送目录/zip。适合本地 wheelhouse、dll、exe、配置文件等。 |
| `ray.runtime_env.conda` | `object \| string` | 远端 conda 环境描述。 |
| `ray.runtime_env.uv` | `object` | 远端 uv 环境描述。 |
| `ray.runtime_env.env_vars` | `object` | 传给远程 worker 的环境变量。 |
| `ray.runtime_env.excludes` | `array[string]` | `working_dir` / `py_modules` 打包时要排除的文件模式。 |
| `runtime_extensions.workspaces` | `array[object]` | 附加的远程 workspace 描述，可来自 zip 或 HTTP file server 目录。 |

说明：

- 如果 `ray.address` 是 `ray://...`，并且 `runtime_env` 里带了 `pip/conda/uv`，服务默认会倾向把同步任务也委托到远端执行
- 如果远程机器已经装好依赖，可以不传 `runtime_env`
- 如果 `training.module=src.impl.rllib_rl` 且 `training.name=RLlibRL`，服务会自动把当前版本的 `ray[rllib]` 加进执行侧 runtime env。当前代码验证的是 `ray[rllib]==2.53.0`。
- 当你显式设置 `ray.runtime_env.working_dir` 时，服务会自动把当前项目源码改为通过 Ray `py_modules` 分发，这样你仍然可以导入 `src.*`，同时把 `working_dir` 留给 wheel、dll、exe 等资源
- 当前服务对 per-actor / per-task 的 runtime env 会只保留可继承的远端 `py_modules` URI；本地路径形式的 `py_modules` 由 `ray.init(..., runtime_env=...)` 这一层统一分发

### 4.3.1 `runtime_extensions.workspaces[]`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `name` | `string` | workspace 名称，仅用于标识和日志。 |
| `uri` | `string` | workspace 来源。zip 模式下可写 zip URL；目录模式下写 file server base URL。 |
| `remote_path` | `string` | 仅 `http_directory` / `file_server_directory` 模式使用，表示 file server 内目录路径。 |
| `format` | `string` | 当前支持 `auto`、`zip`、`http_directory`、`file_server_directory`。 |
| `python_paths` | `array[string]` | 相对 workspace 根目录的 Python 导入路径。默认 `["."]`。 |
| `add_to_pythonpath` | `boolean` | 是否在当前进程导入时把这些路径加入 `sys.path`。 |
| `runtime_env.py_modules` | `boolean` | 是否把 workspace 作为 Ray `py_modules` 分发。 |
| `runtime_env.working_dir` | `boolean` | 是否把 workspace 根目录作为 Ray `working_dir` 分发。 |

目录模式示例：

```json
{
  "runtime_extensions": {
    "workspaces": [
      {
        "name": "custom_runtime_workspace",
        "uri": "http://192.168.99.240:8088",
        "remote_path": "workspaces/custom_runtime_bundle",
        "format": "http_directory",
        "python_paths": ["."],
        "add_to_pythonpath": true,
        "runtime_env": {
          "working_dir": true,
          "py_modules": false
        }
      }
    ]
  }
}
```

适用建议：

- 纯 Python 自定义包：优先 `format: "zip"` 或直接 `ray.runtime_env.py_modules`
- Python + 资源文件混合 workspace：优先 `format: "http_directory"`
- 如果 workspace 里有 `.dll` / `.so` / `.exe` / 模型文件 / 配置模板，通常应使用 `runtime_env.working_dir: true`

补充说明：

- `http_directory` 会从 file server 递归下载整个目录并缓存
- managed job 不会把本地物化后的目录直接塞进 actor `runtime_env`，而是在 actor 内按同样配置重新物化，兼容 Ray 对 actor `runtime_env` 的本地目录限制

### 4.4 本地推送依赖推荐写法

#### 4.4.1 本地 Python 源码包 / wheel

```json
{
  "ray": {
    "runtime_env": {
      "py_modules": [
        "./vendor/my_local_lib",
        "./dist/custom_ops-0.1.0-py3-none-any.whl"
      ]
    }
  }
}
```

适用场景：

- 你有自己打包好的 wheel
- 你有本地源码目录，希望直接上传给 Ray
- 这类依赖本质上还是 Python import 资源

#### 4.4.2 本地 wheelhouse / requirements.txt

```json
{
  "ray": {
    "include_default_service_pip": false,
    "runtime_env": {
      "working_dir": "./runtime_bundle",
      "pip": "./runtime_bundle/requirements.txt"
    }
  }
}
```

示例 `requirements.txt`：

```txt
--find-links ${RAY_RUNTIME_ENV_CREATE_WORKING_DIR}/wheels
omegaconf==2.3.0
numpy==1.26.4
```

适用场景：

- 远端不能直接访问公网 PyPI
- 你想把 wheelhouse 一起推上去
- 你需要精确控制 pip 安装来源

注意：

- 这种写法下，建议把服务自身依赖也写进 requirements，并设置 `include_default_service_pip: false`
- 如果 `pip` 写成 requirements 文件路径，服务不会再自动把默认 pip 包拼接进去

#### 4.4.3 DLL / EXE / SO / 数据文件

```json
{
  "ray": {
    "runtime_env": {
      "working_dir": "./runtime_bundle",
      "env_vars": {
        "PATH": "${RAY_RUNTIME_ENV_CREATE_WORKING_DIR}/bin:${PATH}",
        "LD_LIBRARY_PATH": "${RAY_RUNTIME_ENV_CREATE_WORKING_DIR}/lib:${LD_LIBRARY_PATH}"
      }
    }
  }
}
```

适用场景：

- 本地 simulator 依赖 `.dll` / `.so`
- 需要通过 `subprocess` 调用 `.exe`
- 需要一起上传配置模板、模型文件、查找表等非 Python 资源

### 4.5 服务层补充字段

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `ray.include_default_service_pip` | `boolean` | 是否自动补齐服务运行最基本依赖。默认 `true`。 |
| `ray.auto_required_pip` | `boolean` | 是否根据训练算法和环境类型自动补齐推断出的 pip 依赖。默认 `true`。远端镜像已预装依赖时，建议设为 `false`。 |
| `ray.required_pip` | `array[string]` | 在服务默认依赖之外，再追加的 pip 包。 |

## 5. `environment`

### 5.1 通用环境字段

服务层会自动补这些默认值：

```json
{
  "module": "src.envs.ob_gym_multi",
  "class": "MultiAgentOrbitalEnv",
  "multi_agent_env": true,
  "training_agent_key": "red_0",
  "adapter": {
    "module": "src.engine.rllib_env",
    "name": "SingleAgentRLlibAdapter"
  },
  "wrappers": []
}
```

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `environment.module` | `string` | 环境 Python 模块路径。 |
| `environment.class` | `string` | 环境类名。 |
| `environment.multi_agent_env` | `boolean` | 是否多智能体环境。 |
| `environment.training_agent_key` | `string` | 多智能体模式下，训练主智能体名称。 |
| `environment.adapter` | `object` | RLlib 环境适配器配置。一般不用改。 |
| `environment.wrappers` | `array` | 环境 wrapper 列表。 |
| `environment.agents` | `object` | 非训练智能体的策略配置。 |

### 5.2 常见单环境字段

例如测试环境 `TinyCounterEnv` 常见字段：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `environment.max_episode_steps` | `number` | 每个 episode 最大步数。 |
| `environment.random_seed` | `number` | 随机种子。 |

### 5.3 多星图环境字段

参考：

- [configs/environments/mul_env_satellite_graph.yaml](/workspace/RayRL_2/HT-EXP/configs/environments/mul_env_satellite_graph.yaml)
- [configs/simulations/mul_env_satellite_graph.yaml](/workspace/RayRL_2/HT-EXP/configs/simulations/mul_env_satellite_graph.yaml)
- [configs/tasks/mul_env_satellite_chase.yaml](/workspace/RayRL_2/HT-EXP/configs/tasks/mul_env_satellite_chase.yaml)

说明：

- 旧的 [configs/environment/mul_env_satellite_graph.yaml](/workspace/RayRL_2/HT-EXP/configs/environment/mul_env_satellite_graph.yaml) 仍保留为兼容入口
- 新设计推荐将环境入口、仿真参数、任务参数拆开维护

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `environment.use_compute_graph_proxy` | `boolean` | 是否使用 compute graph 代理执行传播。 |
| `environment.initial_state_mode` | `string` | 初始状态模式。当前常用 `fixed` 或 `random`。 |
| `environment.max_episode_steps` | `number` | episode 最大步数。 |
| `environment.dt` | `number` | 每一步传播时间，单位秒。 |
| `environment.R_cap` | `number` | 捕获/距离阈值。 |
| `environment.n` | `number` | 简化太阳可见性模型中的角速度参数。默认建议用太阳视运动量级，约 `1.991e-7 rad/s`。 |
| `environment.have_sun` | `boolean` | 是否启用太阳可见性逻辑。 |
| `environment.have_fuel_constraint` | `boolean` | 是否启用燃料约束语义。在 `direct_dv` 下主要体现为 `dv` 预算扣减；在 `thruster_control` 下会叠加真实推进器燃料消耗。 |
| `environment.sun_visibility_angle` | `number` | 太阳遮挡角阈值，弧度。 |
| `environment.sun_phase` | `number` | 初始太阳相位。 |
| `environment.sun_vector_source` | `string` | 太阳方向来源。支持 `simplified` 与 `ephemeris`。 |
| `environment.reference_orbit_radius` | `number` | 参考轨道半径回退值。后端传播使用绝对轨道状态，环境仍维护相对状态。 |
| `environment.propagation_backend` | `string` | 图环境传播后端。公开可选 `ray_tasks` 与 `ray_actors`。默认 `ray_tasks`。 |
| `environment.propagation_workers` | `number` | 图环境传播 worker 数。 |
| `environment.propagation_ray_remote_args` | `object` | Ray 传播高级覆盖项。通常不需要；用于覆盖 `num_cpus`、`_init.address` 等 Ray 细节。 |
| `environment.num_red` | `number` | 红方智能体数量。 |
| `environment.num_blue` | `number` | 蓝方智能体数量。 |
| `environment.red_names` | `array[string]` | 显式指定红方 agent 名称。 |
| `environment.blue_names` | `array[string]` | 显式指定蓝方 agent 名称。 |
| `environment.reward_scale` | `number` | 全局 reward 缩放系数。 |
| `environment.red_reward_threshold` | `number` | 红方奖励基准距离。 |
| `environment.red_team_weight` | `number` | 红方团队奖励权重。 |
| `environment.red_personal_weight` | `number` | 红方个体奖励权重。 |
| `environment.action_mode` | `string` | 动作解释模式。支持 `direct_dv` 和 `thruster_control`。默认 `direct_dv`。 |
| `environment.observation_mode` | `string` | 观测模式。支持 `state`、`hybrid`、`sensor_only`。默认 `state`。兼容旧别名 `sensor_augmented`。 |
| `environment.simulation_backend` | `object` | 底层轨道传播后端。 |
| `environment.orbital_config` | `object` | 轨道传播器配置。 |
| `environment.red_satellite` | `object` | 红方默认航天器配置。 |
| `environment.blue_satellite` | `object` | 蓝方默认航天器配置。 |
| `environment.satellite_configs` | `object` | 按 agent 的个性化覆盖配置。 |

说明：

- 当 `environment.class=MultiAgentOrbitalSatelliteGraphEnv` 且未显式设置 `environment.propagation_backend` 时，系统默认按 `ray_tasks` 处理。
- `ray_tasks` 适合多用户共享服务，资源按 step 临时调度。
- `ray_actors` 适合长时间运行的训练/评估任务，actor 会在该请求生命周期内保活复用，但不会全局常驻。
- 线程模式仍保留在底层作为兜底路径，但不再建议作为公开配置使用。

### 5.3.1 `action_mode` / `observation_mode`

| 字段 | 取值 | 说明 |
| --- | --- | --- |
| `environment.action_mode` | `direct_dv` | 直接把动作解释为 `dv`，最快，适合大规模训练。 |
| `environment.action_mode` | `thruster_control` | 先得到期望 `dv`，再由卫星推进器系统执行，返回实际 `dv`。当前仅把平动 `dv` 闭环回环境，尚未自动积分姿态变化。 |
| `environment.observation_mode` | `state` | 基础 19 维观测。 |
| `environment.observation_mode` | `hybrid` | 在 19 维基础上追加 4 维传感器特征，总共 23 维。 |
| `environment.observation_mode` | `sensor_only` | 不再暴露对手真值状态，只保留自身导航量和 4 维传感器特征，总共 13 维。 |
| `environment.observation_mode` | `sensor_augmented` | 旧别名，服务端会自动映射为 `hybrid`。 |

生效与回退规则：

- `thruster_control` 依赖后端对象暴露 `apply_desired_delta_v(...)`
- `hybrid` / `sensor_only` 依赖后端对象暴露 `observe_targets(...)`
- 如果后端不支持这些扩展能力，环境会自动回退到 `direct_dv` 或 `state`
- 这种回退是预期行为，用来保持环境与仿真后端解耦和可替换

推荐理解方式：

- `direct_dv + state`：默认、最轻量
- `thruster_control + hybrid`：组件增强模式，兼顾训练稳定性
- `thruster_control + sensor_only`：更接近真实任务的部分可观测设置

### 5.4 `environment.simulation_backend`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `environment.simulation_backend.module` | `string` | 后端模块路径。 |
| `environment.simulation_backend.class` | `string` | 后端类名。当前常用 `OrbitalMechanicsSimulationBackend`。 |

### 5.5 `environment.orbital_config`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `orbit_type` | `string` | 轨道问题类型。支持 `rv` 与 `six_elements`。在多星相对状态环境里，`six_elements` 用于定义参考轨道；每颗卫星的运行时传播仍会基于各自当前 `r/v` 状态推进。 |
| `a` | `number` | 当 `orbit_type=six_elements` 时的半长轴。默认按 `km` 解释。 |
| `a_unit` | `string` | 当 `orbit_type=six_elements` 时半长轴单位，默认 `km`。 |
| `ecc` | `number` | 当 `orbit_type=six_elements` 时的偏心率。 |
| `inc` | `number` | 当 `orbit_type=six_elements` 时的轨道倾角，单位度。 |
| `raan` | `number` | 当 `orbit_type=six_elements` 时的升交点赤经，单位度。 |
| `argp` | `number` | 当 `orbit_type=six_elements` 时的近地点幅角，单位度。 |
| `nu` | `number` | 当 `orbit_type=six_elements` 时的真近点角，单位度。 |
| `time` | `string` | 仿真起始时间。 |
| `time_unit` | `string` | 时间单位。示例常用 `s`。 |
| `J2.enabled` | `boolean` | 是否开启 J2 摄动。 |
| `J3.enabled` | `boolean` | 是否开启 J3 摄动。 |
| `drag.enabled` | `boolean` | 是否开启大气阻力。 |
| `drag.C_D` | `number` | 阻力系数。 |
| `drag.A_over_m` | `number` | 面积质量比。 |
| `drag.rho0` | `number` | 参考密度。 |
| `radiation.enabled` | `boolean` | 是否开启太阳辐射压。 |
| `radiation.C_R` | `number` | 反射系数。 |
| `radiation.A_over_m` | `number` | 面积质量比。 |
| `radiation.Wdivc_s` | `number` | 辐射压常数项。 |
| `radiation.star_position_function` | `string` | 星体位置函数名。 |
| `radiation.position_source` | `string` | 星体位置来源。支持 `fixed` 与 `ephemeris`。 |
| `thrust.enabled` | `boolean` | 是否启用常值推力项。 |
| `thrust.ax` | `number` | x 方向推力/加速度参数。 |
| `thrust.ay` | `number` | y 方向推力/加速度参数。 |
| `thrust.az` | `number` | z 方向推力/加速度参数。 |
| `body_position_source` | `string` | 第三体/辐射默认位置来源。支持 `fixed` 与 `ephemeris`。 |
| `third_body` | `array` | 第三天体摄动配置列表；每项可单独覆盖 `position_source`。 |

### 5.6 `red_satellite` / `blue_satellite` / `satellite_configs.<agent>`

这三个块的字段结构相同：

- `red_satellite` / `blue_satellite` 是队伍默认值
- `satellite_configs.<agent>` 是单个 agent 的覆盖值

底层 `Satellite` 归一化逻辑在这里：

- [src/modules/simulator/satellite.py](/workspace/RayRL_2/HT-EXP/src/modules/simulator/satellite.py)

#### 5.6.1 航天器基础字段

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `spacecraft.name` | `string` | 航天器名称。主要用于标识和日志。 |
| `spacecraft.dry_mass` | `number` | 干质量。会自动归一化成 `dry_mass_kg`。 |
| `spacecraft.center_of_mass` | `array[number]` | 质心坐标。会自动归一化成 `com_body`。 |
| `dry_mass_kg` | `number` | 直接写干质量也可以。与 `spacecraft.dry_mass` 二选一即可。 |
| `com_body` | `array[number]` | 直接写质心也可以。与 `spacecraft.center_of_mass` 二选一即可。 |
| `A_over_m` | `number` | 面积质量比，用于 drag/radiation 辅助参数。 |
| `C_R` | `number` | 反射系数。 |
| `C_D` | `number` | 阻力系数。 |
| `frontal_area_m2` | `number` | 正面面积。 |
| `sunlit_area_m2` | `number` | 受光面积。 |
| `fuel_budget_dv` | `number` | 显式给总 `dv` 预算时使用。若提供，会优先于基于燃料和比冲的估算。 |
| `sensor_quaternion` | `array[number]` | 传感器姿态四元数。主要在 `hybrid` / `sensor_only` 下用于传感器观测方向。 |

说明：

- `sensor_quaternion` 不传时，环境默认用单位四元数 `[1, 0, 0, 0]`
- `sensor_quaternion` 长度不对时，环境会告警并回退到单位四元数

#### 5.6.2 `main_engines[]`

`main_engines` 会自动转换成可产生平动推力的 actuator。

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `engine_type` | `string` | 引擎类型。示例常用 `main`。 |
| `thruster_type` | `string` | 推进器种类，如 `CHEMICAL`、`ELECTRIC`。 |
| `chemical_subtype` | `string` | 化学推进子类型。 |
| `name` | `string` | 引擎名称。 |
| `fuel_type` | `string` | 燃料名称。 |
| `fuel_density` | `number` | 燃料密度。 |
| `max_thrust` | `number` | 最大推力。会归一化为 `max_thrust_n`。 |
| `max_thrust_n` | `number` | 直接写归一化后的最大推力也可以。 |
| `isp` | `number` | 比冲。 |
| `fuel_efficiency` | `number` | 燃料效率参数。 |
| `current_fuel` | `number` | 当前燃料量。 |
| `max_fuel` | `number` | 最大燃料量。 |
| `max_gimbal_angle` | `number` | 最大摆角。 |
| `position` | `array[number]` | 安装位置。 |
| `direction` | `array[number]` | 喷口方向。 |

说明：

- 在 `direct_dv` 模式下，这些字段主要用于计算每步最大 `dv` 和燃料预算
- 在 `thruster_control` 模式下，这些字段会直接参与推进器执行、推力计算和燃料消耗
- 如果 `isp`、`current_fuel`、`max_thrust` 缺失，组件增强模式下的物理约束会明显变弱

#### 5.6.3 `attitude_engines[]`

`attitude_engines` 会自动转换成姿控 actuator，默认不计入平动总推力。

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `engine_type` | `string` | 引擎类型。示例常用 `attitude`。 |
| `thruster_type` | `string` | 推进器类型。 |
| `monoprop_subtype` | `string` | 单组元子类型。 |
| `name` | `string` | 引擎名称。 |
| `fuel_type` | `string` | 燃料名称。 |
| `fuel_density` | `number` | 燃料密度。 |
| `rated_thrust` | `number` | 额定推力。会被归一化为 `max_thrust_n`。 |
| `isp` | `number` | 比冲。 |
| `ips` | `number` | 历史字段名。如果传了 `ips`，归一化时会自动映射到 `isp`。 |
| `fuel_efficiency` | `number` | 燃料效率。 |
| `current_fuel` | `number` | 当前燃料量。 |
| `max_fuel` | `number` | 最大燃料量。 |
| `min_impulse_bit` | `number` | 最小脉冲位。 |
| `max_impulse_duration` | `number` | 最大脉冲时长。 |
| `min_impulse_duration` | `number` | 最小脉冲时长。 |
| `position` | `array[number]` | 安装位置。 |
| `direction` | `array[number]` | 喷口方向。 |

说明：

- 当前环境没有把姿控力矩进一步闭环到姿态演化，但底层 simulator 已经会计算姿控推进器执行详情
- 这意味着这些字段在当前版本更适合作为真实组件执行日志和后续扩展的基础
- `ips` 是历史字段名，底层会自动归一化为 `isp`

#### 5.6.4 `actuators[]`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `id` | `string` | 执行器标识。 |
| `type` | `string` | 执行器类型，如 `reaction_wheel`、`magnetorquer`、`thruster`。 |
| `max_torque_nm` | `number` | 反作用轮最大力矩。 |
| `max_dipole_Am2` | `number` | 磁力矩器最大磁偶极矩。 |
| `max_thrust_n` | `number` | 最大推力。 |

说明：

- `main_engines` 和 `attitude_engines` 最终也会被追加进 `actuators`
- 当前真正参与平动总推力计算的主要是 `thruster`、`main_thruster`、`chemical_thruster`、`electric_thruster`

#### 5.6.5 `sensors`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `sensors` | `array[string \| object]` | 传感器列表。 |
| `sun_sensor` | `string` | 太阳传感器名称之一。会影响可见性逻辑。 |
| `gyro` | `string` | 陀螺仪。当前更多作为元数据。 |

如果 `sensors[]` 里放的是对象，当前常见的是跟踪传感器：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `id` | `string` | 传感器标识。 |
| `type` | `string` | 传感器类型。当前组件增强模式常用 `tracking_sensor`。 |
| `fov_deg` | `number` | 视场角。 |
| `enable_sun` | `boolean` | 是否启用太阳干扰判定。 |
| `sun_avoid_deg` | `number` | 太阳避让角阈值。 |
| `sun_radius_deg` | `number` | 太阳遮挡圆半径阈值。 |
| `enable_noise` | `boolean` | 是否开启测量噪声。 |
| `angle_noise_std_deg` | `number` | 角度噪声标准差。 |
| `range_noise_fixed` | `number` | 固定距离噪声项。 |
| `range_noise_relative` | `number` | 相对距离噪声项。 |
| `cam_axis_body` | `array[number]` | 相机在本体坐标系下的指向。 |
| `cam_position_body` | `array[number]` | 相机安装位置。 |

说明：

- 只有在 `observation_mode=hybrid`、`sensor_only` 或旧别名 `sensor_augmented` 且后端支持 `observe_targets(...)` 时，这些字段才会真正参与观测生成
- 其它模式下，它们更多作为元数据或未来扩展配置保留

#### 5.6.6 组件字段的生效范围

| 字段 | `direct_dv + state` | `thruster_control + hybrid / sensor_only` |
| --- | --- | --- |
| `main_engines` | 参与能力估算 | 参与真实执行 |
| `attitude_engines` | 基本不影响主流程 | 参与姿控执行和日志 |
| `sensors[].tracking_sensor` | 基本不参与 | 参与传感器观测 |
| `sensor_quaternion` | 基本不参与 | 参与传感器朝向计算 |

## 6. `training`

参考：

- [configs/training/default.yaml](/workspace/RayRL_2/HT-EXP/configs/training/default.yaml)
- [configs/training/multi_agent.yaml](/workspace/RayRL_2/HT-EXP/configs/training/multi_agent.yaml)

服务层默认会补：

```json
{
  "module": "src.impl.rllib_rl",
  "name": "RLlibRL",
  "algorithm": "PPO",
  "policy": "MlpPolicy",
  "total_timesteps": 3000,
  "n_envs": 1,
  "num_envs": 1,
  "checkpoint_dir": "./checkpoints",
  "save_freq": 10000
}
```

### 6.1 `training` 常用字段

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `training.module` | `string` | 算法实现模块。当前常用 `src.impl.rllib_rl`。 |
| `training.name` | `string` | 算法类名。当前常用 `RLlibRL`。 |
| `training.algorithm` | `string` | 算法名。当前支持 `PPO`、`DQN`、`SAC`。 |
| `training.policy` | `string` | 兼容字段。对当前 RLlib 路径影响较小。 |
| `training.framework` | `string` | 深度学习框架。当前常用 `torch`。 |
| `training.total_timesteps` | `number` | 训练总步数。服务会据此换算训练 iteration 数。 |
| `training.n_envs` | `number` | 训练环境数。 |
| `training.num_envs` | `number` | `n_envs` 的兼容别名。 |
| `training.learning_rate` | `number` | 学习率。 |
| `training.gamma` | `number` | 折扣因子。 |
| `training.gae_lambda` | `number` | GAE lambda。 |
| `training.ent_coef` | `number` | 熵系数。 |
| `training.vf_coef` | `number` | 价值函数损失权重。 |
| `training.max_grad_norm` | `number` | 梯度裁剪阈值。 |
| `training.n_steps` | `number` | rollout fragment 基准步数。 |
| `training.batch_size` | `number` | batch size。 |
| `training.n_epochs` | `number` | 每轮更新 epoch 数。 |
| `training.clip_range` | `number` | PPO clip 参数。 |
| `training.checkpoint_dir` | `string` | checkpoint 目录。开启 `storage` 后可能被重写。 |
| `training.save_freq` | `number` | 保存频率。当前 managed 训练结束时会至少保存一次最终模型。 |
| `training.tensorboard_log` | `string \| boolean \| null` | TensorBoard 日志目录。传字符串时写到指定目录；传 `true` 时服务会使用任务 artifact 下的默认 TensorBoard 目录；传 `null` / `false` 时关闭。 |
| `training.log_dir` | `string` | coordinator 日志目录。通常由服务自动设置。 |
| `training.n_eval_episodes` | `number` | 默认评估回合数。 |
| `training.deterministic_eval` | `boolean` | 评估时是否 deterministic。 |

### 6.2 `training.rllib`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `training.rllib.disable_env_checking` | `boolean` | 是否关闭 RLlib 环境检查。 |
| `training.rllib.num_env_runners` | `number` | RLlib env runner 数量。 |
| `training.rllib.num_envs_per_env_runner` | `number` | 每个 env runner 挂多少环境。 |
| `training.rllib.num_cpus_per_env_runner` | `number` | 每个 env runner 的 CPU 数。 |
| `training.rllib.num_gpus` | `number` | 当前 RLlib 算法进程本地使用的 GPU 数。通常和 `ray.remote.num_gpus_per_task` 配合使用。 |
| `training.rllib.num_gpus_per_env_runner` | `number` | 每个 env runner 的 GPU 数。 |
| `training.rllib.num_learners` | `number` | learner 数量。 |
| `training.rllib.num_gpus_per_learner` | `number` | 每个 learner 的 GPU 数。 |
| `training.rllib.num_cpus_per_learner` | `number \| string` | 每个 learner 的 CPU 数。 |
| `training.rllib.train_batch_size` | `number` | RLlib train batch size。 |
| `training.rllib.minibatch_size` | `number` | RLlib mini-batch size。 |
| `training.rllib.rollout_fragment_length` | `number \| string` | rollout fragment 长度。 |
| `training.rllib.disable_env_checking` | `boolean` | 是否跳过 RLlib env check。 |
| `training.rllib.model` | `object` | RLlib 模型参数。 |
| `training.rllib.use_new_api_stack` | `boolean` | 是否启用 RLlib 新 API stack。会影响 checkpoint 保存/恢复路径。 |
| `training.rllib.multi_agent` | `object` | 多智能体训练配置。 |

GPU 参数搭配建议：

- 单卡、算法本地直接吃 GPU：推荐 `ray.remote.num_gpus_per_task=1` 且 `training.rllib.num_gpus=1`，同时保持 `num_gpus_per_env_runner=0`、`num_gpus_per_learner=0`
- 多卡或分布式 learner/env runner：让 `training.rllib.num_gpus_per_env_runner` / `training.rllib.num_gpus_per_learner` 表达内层 GPU 需求；服务会自动决定外层 actor 是否让出 GPU
- 如果你看到返回里的 `resolved_runtime.ray.duplicate_gpu_avoided=true`，表示服务已经自动规避了一次潜在的 GPU 重复申请

真实验证结果：

- 2026-03-22 已在远程 Ray 集群上完成一次最小 PPO GPU 训练验证
- 提交参数包含 `ray.remote.num_gpus_per_task=1` 和 `training.rllib.num_gpus=1`
- 最终 `resolved_runtime.ray.effective_num_gpus=1`
- 训练成功，状态为 `succeeded`，并保存了 `model.zip`
- 这类 checkpoint 路径默认是远端节点上的本地路径；如果你希望 HTTP 返回可直接下载的地址，建议同时开启 `storage`

### 6.3 `training.rllib.multi_agent`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `enabled` | `boolean` | 是否启用多智能体 RLlib 配置。 |
| `shared_policy` | `boolean` | 所有 agent 是否共享一个 policy。 |
| `policies_to_train` | `array[string]` | 指定需要训练的 policy 列表。 |
| `count_steps_by` | `string` | RLlib 多智能体计步方式，常用 `env_steps`。 |

## 7. `evaluation`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `evaluation.num_episodes` | `number` | 评估回合数。 |
| `evaluation.output_dir` | `string` | 评估输出目录。开启 `storage` 后可能被服务重写。 |
| `evaluation.step_trace.enabled` | `boolean` | 是否保存 step 级 JSONL。 |
| `evaluation.step_trace.path` | `string \| null` | 自定义 step trace 输出文件路径。默认写到 `evaluation_steps.jsonl`。 |
| `evaluation.step_trace.include_observation` | `boolean` | 是否把观测向量直接写入 step trace。 |
| `evaluation.step_trace.include_action` | `boolean` | 是否把 action 写入 step trace。 |
| `evaluation.step_trace.include_info` | `boolean` | 是否把环境 `info` 写入 step trace。 |
| `evaluation.step_trace.include_frame` | `boolean` | 是否附带前端友好的轻量 frame。 |
| `evaluation.step_trace.hooks` | `array<object>` | step trace 变换 hook 列表。每个 hook 可指定 `name` 和 `executor`。 |

说明：

- 如果不传 `evaluation.num_episodes`，服务会回退到 `training.n_eval_episodes`
- evaluate 成功后，结果通常会写到 `evaluation_results.json`
- 如果启用 `evaluation.step_trace.enabled=true`，服务还会写出 `evaluation_steps.jsonl`
- step trace hook 会在每个 step 落盘前执行，可用于补充姿态转换、筛字段、重命名字段等后处理，不要求先把派生字段硬编码进环境 `info`

示例：

```json
{
  "training": {
    "tensorboard_log": true
  },
  "evaluation": {
    "output_dir": "./evaluation",
    "step_trace": {
      "enabled": true,
      "include_info": true,
      "hooks": [
        {
          "name": "quat_to_axes",
          "executor": {
            "module": "src.hooks.step_trace_hooks",
            "name": "quaternion_body_axes_hook"
          }
        }
      ]
    }
  }
}
```

## 8. `run`

服务层默认会补：

```json
{
  "max_steps": 1000,
  "frame_buffer_size": 200,
  "deterministic": true
}
```

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `run.max_steps` | `number` | 推理模式最多执行多少步。 |
| `run.frame_buffer_size` | `number` | 服务端缓存多少帧，供 `/jobs/{id}/frames` 查询。 |
| `run.deterministic` | `boolean` | 推理是否使用确定性动作。 |

## 9. `logging`

参考：

- [configs/logging/default.yaml](/workspace/RayRL_2/HT-EXP/configs/logging/default.yaml)

服务层会至少保证这些字段存在：

```json
{
  "dir": "./logs",
  "level": "INFO",
  "file": "service_framework.log"
}
```

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `logging.level` | `string` | 日志级别，如 `DEBUG`、`INFO`。 |
| `logging.file` | `string` | 服务日志文件名。 |
| `logging.dir` | `string` | 服务日志目录。 |
| `logging.name` | `string` | logger 名称。开启 `storage` 时通常自动设为 `HydraRayRL.<job_id>.<task>`。 |
| `logging.max_size` | `number` | 单文件最大大小。 |
| `logging.backup_count` | `number` | 备份文件数量。 |
| `logging.encoding` | `string` | 编码。 |
| `logging.console` | `object` | 控制台日志配置。 |
| `logging.file_output` | `object` | 文件日志配置。 |
| `logging.loggers` | `object` | 指定 logger 的级别覆盖。 |
| `logging.structured` | `object` | 结构化日志配置。 |
| `logging.performance` | `object` | 性能监控日志配置。 |
| `logging.audit` | `object` | 审计日志配置。 |
| `logging.rotation` | `object` | 日志轮转配置。 |
| `logging.compression` | `object` | 日志压缩配置。 |
| `logging.remote` | `object` | 远程日志输出配置。 |

说明：

- 如果开启了 `storage.enabled=true`，服务端可能重写 `logging.dir` 和 `logging.file`
- `training.log_dir` 也会被同步改到 artifact 工作目录下

## 10. `service`

服务层默认会补这些字段：

```json
{
  "disable_train_runtime_env": true,
  "log_stage": true,
  "task_handlers": {...},
  "managed_job_handlers": {...},
  "task_options": {...}
}
```

### 10.1 常用字段

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `service.disable_train_runtime_env` | `boolean` | 是否禁用训练主流程里对子任务再次下发 runtime env。一般推荐 `true`。 |
| `service.delegate_remote_sync_task` | `boolean` | 同步请求在 `ray://...` 下是否直接委托到远端 worker。 |
| `service.iteration_sleep_seconds` | `number` | 每个训练 iteration 后 sleep 多久。测试 interrupt/resume 时有用。 |
| `service.actor_start_timeout_seconds` | `number` | 异步任务从提交到 managed actor 真正启动的最长等待时间。`0` 或不传表示不主动超时。超过后任务会标记为 `failed`，错误类型为 `resource_timeout`。 |
| `service.snapshot_sync_timeout_seconds` | `number` | 查询任务状态时，等待 actor 返回最新快照的最长时间。超时后会快速返回缓存快照，并在 `metadata.snapshot_source=cache`、`metadata.snapshot_stale=true` 中标记。 |
| `service.log_stage` | `boolean` | 是否输出 train/evaluate 各阶段服务日志。 |

### 10.2 进阶字段

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `service.task_handlers` | `object` | 同步任务 handler 映射。一般不需要改。 |
| `service.managed_job_handlers` | `object` | 异步任务 handler 映射。一般不需要改。 |
| `service.task_options` | `object` | 各任务的生命周期能力，如 `supports_resume`。 |

## 11. `storage`

这是你当前最常用的一组参数。

### 11.1 通用字段

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `storage.enabled` | `boolean` | 是否启用产物存储布局管理。 |
| `storage.backend` | `string` | 存储后端。当前支持 `filesystem`、`http_file_server`。 |
| `storage.root_dir` | `string` | 根路径。不同 backend 语义不同。 |
| `storage.base_dir` | `string` | `root_dir` 的兼容别名。 |
| `storage.remote_root_dir` | `string` | HTTP 存储下 `root_dir` 的兼容别名。 |
| `storage.local_cache_dir` | `string` | HTTP 存储时本地 staging / download cache 目录。 |
| `storage.staging_dir` | `string` | `local_cache_dir` 的兼容别名。 |
| `storage.inputs` | `array[object]` | 可选的资源输入声明，用于描述额外文件/目录依赖及其路径约束。当前主要用于模板说明和上层配置约束表达。 |
| `storage.nfs` | `object` | NFS 元信息。主要用于 artifact index 记录。 |
| `storage.file_server` | `object` | HTTP file server 参数。 |

### 11.1.1 `storage.inputs[]`

这组字段用于表达“某个配置位置需要单个文件、多个文件、单个目录或任意路径”的约束，便于模板接口返回统一说明。

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `storage.inputs[].key` | `string` | 资源逻辑名称。 |
| `storage.inputs[].paths` | `array[string]` | 实际路径列表。 |
| `storage.inputs[].cardinality` | `string` | 数量约束。支持 `one`、`many`。 |
| `storage.inputs[].expected_kind` | `string` | 路径类型约束。支持 `file`、`directory`、`either`。 |
| `storage.inputs[].required` | `boolean` | 是否必填。 |
| `storage.inputs[].description` | `string` | 文字说明。 |

说明：

- 这组字段不改变当前训练/评估主流程的存储布局
- 它主要用于模板接口表达路径输入约束，避免把“单文件/多文件/目录”这些规则散落到额外文档里

### 11.2 `filesystem` 后端

```json
{
  "storage": {
    "enabled": true,
    "backend": "filesystem",
    "root_dir": "./artifacts/demo-run"
  }
}
```

含义：

- `storage.root_dir` 是本地文件系统根目录
- 服务会自动创建 `jobs/<job_id>/<task>/...`

### 11.3 `http_file_server` 后端

```json
{
  "storage": {
    "enabled": true,
    "backend": "http_file_server",
    "root_dir": "demo/satellite-http-storage/run-001",
    "local_cache_dir": "/tmp/rayrl-http-storage/run-001",
    "file_server": {
      "base_url": "http://192.168.99.240:8088"
    }
  }
}
```

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `storage.root_dir` | `string` | 文件服务内部的远端相对路径，不是本地目录。 |
| `storage.local_cache_dir` | `string` | 本地 staging 路径。训练日志、评估结果、下载回来的模型都暂存这里。 |
| `storage.file_server.base_url` | `string` | 文件服务基地址。Ray worker 必须能访问到。 |
| `storage.base_url` | `string` | `storage.file_server.base_url` 的兼容写法。 |

说明：

- 训练完成后，`checkpoint_path` 和 `model_path` 会被改写成下载 URL
- 评估完成后，`output_path` 也会被改写成下载 URL
- artifact index 里保存的是可下载的 URL，不再是 worker 本地路径

### 11.4 `storage.nfs`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `storage.nfs.enabled` | `boolean` | 是否记录 NFS 语义。 |
| `storage.nfs.server` | `string` | NFS 服务器地址。 |
| `storage.nfs.port` | `number` | NFS 端口。 |
| `storage.nfs.mounted` | `boolean` | 当前是否已挂载。更多是状态记录。 |

## 12. `redis`

服务层默认会补：

```json
{
  "enabled": false,
  "url": "redis://127.0.0.1:6379/0",
  "stream_key": "rayrl:evaluate:events",
  "job_stream_key": "rayrl:job:events",
  "maxlen": 100000
}
```

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `redis.enabled` | `boolean` | 是否开启 Redis 事件发布。 |
| `redis.url` | `string` | Redis 连接地址。 |
| `redis.stream_key` | `string` | 评估事件 Stream key。 |
| `redis.job_stream_key` | `string` | 任务状态事件 Stream key。 |
| `redis.maxlen` | `number` | Stream 最大长度。 |

说明：

- 当前同时支持两类事件：
- `evaluate_*` 事件写到 `redis.stream_key`
- `job_status` 事件写到 `redis.job_stream_key`
- 会写入 `evaluate_started`、`evaluate_step`、`evaluate_episode_completed`、`evaluate_completed`、`evaluate_failed`
- 会写入 `job_status`，其中包含 `submitted`、`running`、`paused`、`canceled`、`succeeded`、`failed` 等状态快照
- 如果你提交任务时完全没带 `redis` 字段，接口仍会正常返回，但响应里会带一个提醒，提示补充 Redis 配置以启用状态流

## 13. `config_processors`

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `config_processors` | `array[object]` | 配置处理器列表。服务会在正式执行前调用。 |

这部分属于进阶扩展能力，通常在你需要对配置做自动补全、模板展开、wrapper 注入时使用。

## 14. 运行时会被自动补或重写的字段

这部分很重要，很多“为什么我传进去的路径变了”都在这里。

### 14.1 自动补默认值

服务层常见默认补值：

- `task=train`
- `evaluate_after_training=false`
- `ray.remote.num_cpus_per_task=1`
- `ray.remote.num_gpus_per_task=0`
- `training.module=src.impl.rllib_rl`
- `training.name=RLlibRL`
- `training.algorithm=PPO`
- `training.policy=MlpPolicy`
- `training.total_timesteps=3000`
- `training.n_envs=1`
- `training.num_envs=1`
- `training.checkpoint_dir=./checkpoints`
- `training.save_freq=10000`
- `environment.module=src.envs.ob_gym_multi`
- `environment.class=MultiAgentOrbitalEnv`
- `environment.multi_agent_env=true`
- `environment.training_agent_key=red_0`
- `run.max_steps=1000`
- `run.frame_buffer_size=200`
- `run.deterministic=true`
- `redis.enabled=false`
- `redis.url=redis://127.0.0.1:6379/0`
- `redis.job_stream_key=rayrl:job:events`

### 14.2 开启 `storage` 后常见重写

- `logging.dir`
- `logging.file`
- `training.log_dir`
- `training.checkpoint_dir`
- `evaluation.output_dir`

如果是 HTTP file server 后端，任务结束后返回结果中的这些字段还会再被改成下载 URL：

- `checkpoint_path`
- `model_path`
- `output_path`
- `artifact_index_path`

## 15. 一个完整、常用、可工作的多星训练 JSON

```json
{
  "task": "train",
  "ray": {
    "address": null,
    "remote": {
      "num_cpus_per_task": 1,
      "num_gpus_per_task": 0
    }
  },
  "environment": {
    "module": "src.envs.ob_gym_multi_satellite",
    "class": "MultiAgentOrbitalSatelliteGraphEnv",
    "training_agent_key": "red_0",
    "multi_agent_env": true,
    "use_compute_graph_proxy": true,
    "initial_state_mode": "fixed",
    "max_episode_steps": 4,
    "dt": 120.0,
    "num_red": 2,
    "num_blue": 2,
    "have_sun": true,
    "propagation_workers": 1,
    "simulation_backend": {
      "module": "src.envs.satellite_backends",
      "class": "OrbitalMechanicsSimulationBackend"
    },
    "red_satellite": {
      "spacecraft": {
        "name": "红方默认航天器",
        "dry_mass": 12.5,
        "center_of_mass": [0.1, -0.2, 0.3]
      },
      "main_engines": [
        {
          "engine_type": "main",
          "thruster_type": "CHEMICAL",
          "name": "红方主推进器",
          "max_thrust": 0.12,
          "isp": 320.0
        }
      ],
      "sensors": ["gyro", "sun_sensor"]
    },
    "blue_satellite": {
      "spacecraft": {
        "name": "蓝方默认航天器",
        "dry_mass": 13.0,
        "center_of_mass": [0.0, 0.0, 0.0]
      },
      "main_engines": [
        {
          "engine_type": "main",
          "thruster_type": "CHEMICAL",
          "name": "蓝方主推进器",
          "max_thrust": 0.09,
          "isp": 300.0
        }
      ],
      "sensors": ["gyro", "sun_sensor"]
    }
  },
  "training": {
    "module": "src.impl.rllib_rl",
    "name": "RLlibRL",
    "algorithm": "PPO",
    "framework": "torch",
    "total_timesteps": 64,
    "n_envs": 1,
    "n_steps": 8,
    "batch_size": 16,
    "n_epochs": 1,
    "tensorboard_log": null,
    "n_eval_episodes": 2,
    "rllib": {
      "disable_env_checking": true,
      "num_env_runners": 1,
      "num_envs_per_env_runner": 1,
      "num_cpus_per_env_runner": 1,
      "num_gpus_per_env_runner": 0,
      "num_learners": 0,
      "num_gpus_per_learner": 0,
      "train_batch_size": 16,
      "minibatch_size": 16,
      "rollout_fragment_length": 8,
      "multi_agent": {
        "enabled": true,
        "shared_policy": true,
        "count_steps_by": "env_steps"
      }
    }
  },
  "service": {
    "disable_train_runtime_env": true
  },
  "storage": {
    "enabled": true,
    "backend": "http_file_server",
    "root_dir": "demo/satellite-http-storage/run-001",
    "local_cache_dir": "/tmp/rayrl-http-storage/run-001",
    "file_server": {
      "base_url": "http://192.168.99.240:8088"
    }
  }
}
```

## 16. 最容易混淆的几个参数

| 参数 | 常见误解 | 正确理解 |
| --- | --- | --- |
| `storage.root_dir` | 以为永远是本地目录 | 在 `http_file_server` 后端下，它表示文件服务内部相对路径。 |
| `model_path` | 以为只能传本地路径 | 也可以传 file server 下载 URL。 |
| `training.checkpoint_dir` | 以为一定是最终保存路径 | 开启 `storage` 后，它通常先变成本地 staging 路径。 |
| `spacecraft.dry_mass` 和 `dry_mass_kg` | 以为必须同时传 | 二选一即可，服务会归一化。 |
| `spacecraft.center_of_mass` 和 `com_body` | 以为是两个不同概念 | 前者是嵌套写法，后者是归一化后的直接字段。 |
| `attitude_engines[].ips` 和 `attitude_engines[].isp` | 以为拼写错了就不能用 | 当前底层会把 `ips` 自动映射成 `isp`。 |
| `service.delegate_remote_sync_task` | 以为只有异步接口才会远端执行 | 同步 `run_config` 路径在远程 Ray 下也可能委托到远端 worker。 |

## 17. 建议

如果你自己手写 JSON，请优先按这个顺序思考：

1. 先确定 `task`
2. 再确定 `ray.address`
3. 再确定 `environment`
4. 再确定 `training`
5. 如果是评估或推理，再补 `model_path`
6. 如果要保存产物，再补 `storage`
7. 如果要实时拿评估步数据，再补 `redis`

如果你愿意，我下一步可以继续给你补一份“按任务类型拆开的最小 JSON 模板”，分别给出：

- `train` 最小模板
- `evaluate` 最小模板
- `run` 最小模板
- `train_and_evaluate` 最小模板
