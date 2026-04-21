# HTTP 接口文档

本文档对应当前代码中的 HTTP 服务实现 [src/http_service.py](/workspace/RayRL_2/HT-EXP/src/http_service.py)。

如果你想逐字段理解请求 JSON 里每个参数的含义，直接看 [json_config_reference.md](/workspace/RayRL_2/HT-EXP/docs/json_config_reference.md)。
如果你想系统理解模块模板怎么写、前端怎么查，直接看 [config_template_guide.md](/workspace/RayRL_2/HT-EXP/docs/config_template_guide.md)。
如果你想直接找当前维护中的 HTTP 请求样例、数据查询样例、支持的查询键和执行边界，直接看 [http_examples_guide.md](/workspace/RayRL_2/HT-EXP/docs/http_examples_guide.md)。

关于压缩传输需要先说明一个边界：

- 当前服务支持的是“响应压缩”，不是“请求体 gzip 压缩”
- 大多数非流式 JSON 响应都挂了全局 `GZipMiddleware`
- 当客户端发送 `Accept-Encoding: gzip`，且响应体大于当前阈值时，服务会自动返回 gzip 压缩响应
- 对流式下载接口，例如 step trace 下载，压缩由接口自身控制
- 因此推荐：
  - 查询类请求统一使用 `curl --compressed`
  - 或显式加 `-H 'Accept-Encoding: gzip'`
  - 不要把请求 JSON 自己先 gzip 再发给服务

## 1. 启动服务

推荐环境：

```bash
conda activate marl_ray_310
```

如果你是从零开始创建一个“以 HTTP 服务为主”的项目，推荐直接这样初始化：

```bash
rayexp init --name demo-http --profile http --ray-address ray://192.168.99.242:10001
```

说明：

- `--profile http` 会默认把项目初始化成 `service-first` 模式
- 默认写入 `system.execution.mode=service`
- 默认写入 `system.execution.service.base_url=http://127.0.0.1:18083`
- 新项目的模块化配置模板默认放在 `resources/default_config/`
- 项目根目录的 `src/` 继续作为可导入基础模块目录，例如自定义环境、wrapper、蓝方策略实现
- 如果需要把已有目录改造成这种项目，也可以使用 `rayexp adopt --profile http`

推荐直接使用 `rayexp` 管理命令启动服务：

```bash
conda run -n marl_ray_310 python -m src.cli.app service start --host 0.0.0.0 --port 18083
conda run -n marl_ray_310 python -m src.cli.app service status
conda run -n marl_ray_310 python -m src.cli.app service health
conda run -n marl_ray_310 python -m src.cli.app service stop
```

说明：

- `rayexp service start` 默认会设置 `RAYRL_WARMUP_ON_START=1`
- 如果没有显式传 `--ray-address`，CLI 会优先读取当前项目配置里的 `system.ray.address`
- 也就是服务启动时会先建立 Ray 连接，并预创建 detached `rayrl_job_manager`
- 这样第一个异步请求通常不需要再等待一次服务级连接和代码包上传
- 如果你不想预热，可以显式使用 `rayexp service start --no-warmup`

如果你希望启动时自动清理旧的 detached job manager actor：

```bash
conda run -n marl_ray_310 python -m src.cli.app service start \
  --reset-manager \
  --ray-address ray://192.168.99.242:10001 \
  --port 18083
```

启动命令：

```bash
python -m uvicorn src.http_service:app --host 0.0.0.0 --port 18083
```

如果你希望服务每次启动时自动清理旧的 detached job manager actor，可以这样启动：

```bash
RAYRL_RESET_MANAGER_ON_START=1 \
RAYRL_RESET_MANAGER_RAY_ADDRESS='ray://192.168.99.242:10001' \
RAYRL_WARMUP_ON_START=1 \
RAYRL_WARMUP_RAY_ADDRESS='ray://192.168.99.242:10001' \
python -m uvicorn src.http_service:app --host 0.0.0.0 --port 18083
```

说明：

- `RAYRL_RESET_MANAGER_ON_START=1` 表示启动时自动删除旧的 `rayrl_job_manager`
- `RAYRL_RESET_MANAGER_RAY_ADDRESS` 指定要清理哪个 Ray 集群上的 detached actor
- `RAYRL_WARMUP_ON_START=1` 表示服务启动时主动连接 Ray，并预创建 detached manager
- `RAYRL_WARMUP_RAY_ADDRESS` 指定预热时连接哪个 Ray 集群；不设时回退到 `RAY_ADDRESS`
- 如果不设这个开关，服务不会主动清理旧 manager actor
- 如果不设预热开关，异步接口第一次请求通常会更慢，因为它要现场做服务级连接和 runtime package 上传
- CLI 默认使用当前 Python 环境、`0.0.0.0:18083`，服务日志写到项目的 `.rayexp/runtime/http-service/`
- 如果需要临时改端口，可以直接写 `rayexp service start --port 8000`
- 当前支持 `start/stop/restart/status/health/logs/logs-follow/reset-manager`

GPU 相关补充：

- 如果是 `RLlibRL` 训练，服务会自动把当前 Ray 版本对应的 `ray[rllib]` 加到远端执行 runtime env
- 对单卡 PPO 这类“算法本地直接吃 GPU”的场景，推荐同时设置：
  - `ray.remote.num_gpus_per_task=1`
  - `training.rllib.num_gpus=1`
  - `training.rllib.num_gpus_per_env_runner=0`
  - `training.rllib.num_gpus_per_learner=0`
- 对分布式 env runner / learner 的 GPU 场景，服务会根据 `resolved_runtime.ray` 自动避免外层 actor 和内层 worker 重复占 GPU

健康检查：

```bash
curl http://127.0.0.1:18083/health
```

返回示例：

```json
{
  "success": true,
  "message": "ok",
  "data": {
    "service": "rayrl",
    "status": "up",
    "ray_initialized": true,
    "startup": {
      "manager_cleanup": {
        "enabled": false
      },
      "ray_warmup": {
        "enabled": true,
        "ray_address": "ray://192.168.99.242:10001",
        "succeeded": true,
        "message": "ray connection and detached manager are ready"
      }
    }
  },
  "error": null
}
```

## 2. 请求体格式

大多数写接口都接受 JSON 对象。

当前执行类接口分成两类：

1. 项目化实验接口
2. 原始配置接口

### 2.1 项目化实验接口

这类接口直接复用 CLI 的项目装配主链路，也就是服务端会调用同一套 `ExecutionService`。

当前提供：

- `POST /experiments/validate`
- `POST /experiments/render`
- `POST /experiments/submit`

请求体格式：

```json
{
  "project_dir": "/workspace/RayRL_2/HT-EXP/examples/stable_v2_demo",
  "experiment_ref": "experiments/train_demo.yaml"
}
```

说明：

- `project_dir`
  服务端本机可访问的项目目录
- `experiment_ref`
  相对项目根目录的实验文件路径
- 这条链路和 CLI `rayexp config validate` / `rayexp config render` / `rayexp run` 共享同一个应用服务层
- 推荐优先使用这组接口，因为它们已经走当前主系统的项目化配置模型

同时，`POST /jobs/submit` 也兼容这种项目化请求体；如果请求体里带 `project_dir + experiment_ref`，HTTP 服务会按项目实验提交，而不是按原始 JSON 配置提交。

### 2.2 原始配置接口

这类接口保留给直接提交完整 JSON 配置的场景。

当前仍支持两种提交方式：

1. 直接提交完整配置对象
2. 用 `{"config": {...}}` 或 `{"config": "<json string>"}` 包一层

例如下面两种都合法：

```json
{
  "task": "train",
  "ray": {
    "address": null
  }
}
```

```json
{
  "config": {
    "task": "train",
    "ray": {
      "address": null
    }
  }
}
```

## 2.1 真实验证过的最小 GPU 训练请求

下面这个请求已经在远程 Ray 集群上真实跑通过一次最小 PPO GPU 训练：

```json
{
  "task": "train",
  "ray": {
    "address": "ray://192.168.99.242:10001",
    "remote": {
      "num_cpus_per_task": 1,
      "num_gpus_per_task": 1
    }
  },
  "environment": {
    "module": "src.testing.dummy_env",
    "class": "TinyCounterEnv",
    "max_episode_steps": 4,
    "multi_agent_env": false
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
    "checkpoint_dir": "./checkpoints/http_gpu_demo",
    "tensorboard_log": null,
    "rllib": {
      "disable_env_checking": true,
      "num_env_runners": 1,
      "num_envs_per_env_runner": 1,
      "num_cpus_per_env_runner": 1,
      "num_gpus_per_env_runner": 0,
      "num_learners": 0,
      "num_gpus_per_learner": 0,
      "num_gpus": 1,
      "train_batch_size": 16,
      "minibatch_size": 16,
      "rollout_fragment_length": 8
    }
  },
  "evaluation": {
    "num_episodes": 1
  },
  "service": {
    "disable_train_runtime_env": true,
    "iteration_sleep_seconds": 0.0
  }
}
```

使用异步接口：

```bash
curl -X POST http://127.0.0.1:18083/train/async \
  -H 'Content-Type: application/json' \
  -d @gpu_train.json
```

成功后建议再查 `/jobs/{job_id}` 或 `/jobs/{job_id}/result?include_config=true`，重点看：

- `data.metadata.resolved_runtime.ray.requested_num_gpus`
- `data.metadata.resolved_runtime.ray.effective_num_gpus`
- `data.metadata.resolved_runtime.ray.policy_reason`
- `data.metadata.resolved_runtime.ray.duplicate_gpu_avoided`

这几项能直接告诉你服务最终采用了哪种 GPU 分配策略。

说明：

- 训练、评估、运行接口现在只接收实际执行配置
- 模板系统只用于“查询配置说明”，不再参与请求提交时的组装
- 这样执行接口和模板文档接口职责分离，避免一个接口同时承担文档和运行时拼装逻辑

内置模板现在只保留模块级模板：

- `slot=environment`
- `slot=training`
- `slot=storage`

你后续如果新增其它任务或其它环境类型，通常只需要补一个新的模块模板文件。

## 3. 配置字段说明

下面这几个顶层字段最常用，示例取自当前配置文件：

- `task`
  可选值：`train`、`train_and_evaluate`、`evaluate`、`run`
- `ray`
  参考 [configs/ray/default.yaml](/workspace/RayRL_2/HT-EXP/configs/ray/default.yaml)
- `environment`
  参考 [configs/environment/default.yaml](/workspace/RayRL_2/HT-EXP/configs/environment/default.yaml)、[configs/environments/mul_env_satellite_graph.yaml](/workspace/RayRL_2/HT-EXP/configs/environments/mul_env_satellite_graph.yaml) 和 [configs/simulations/mul_env_satellite_graph.yaml](/workspace/RayRL_2/HT-EXP/configs/simulations/mul_env_satellite_graph.yaml)
- `training`
  参考 [configs/training/default.yaml](/workspace/RayRL_2/HT-EXP/configs/training/default.yaml) 和 [configs/training/multi_agent.yaml](/workspace/RayRL_2/HT-EXP/configs/training/multi_agent.yaml)
- `evaluation`
  评估输出目录、回合数
- `run`
  推理运行参数，如 `max_steps`
- `logging`
  参考 [configs/logging/default.yaml](/workspace/RayRL_2/HT-EXP/configs/logging/default.yaml)
- `service`
  服务模式参数，如 `disable_train_runtime_env`、`iteration_sleep_seconds`
- `storage`
  训练/评估产物存储配置，支持本地文件系统和 HTTP file server

### 3.1 `ray` 示例

本地 Ray：

```json
{
  "ray": {
    "address": null,
    "remote": {
      "num_cpus_per_task": 1,
      "num_gpus_per_task": 0
    }
  }
}
```

远程 Ray：

```json
{
  "ray": {
    "address": "ray://192.168.99.242:10001",
    "remote": {
      "num_cpus_per_task": 1,
      "num_gpus_per_task": 0
    },
    "runtime_env": {
      "pip": [
        "omegaconf==2.3.0",
        "torch==2.9.1"
      ]
    }
  }
}
```

说明：

- `address: null` 表示本地 Ray
- 远程 Ray 必须用 `ray://host:10001`
- `runtime_env.pip` 支持三种官方写法：包名数组、`requirements.txt` 路径、或带 `packages/pip_install_options` 的对象
- 如果你需要把本地依赖直接推到集群，而不是让远端节点走公网 PyPI，可以优先使用 Ray 原生的 `working_dir`、`py_modules`、`pip(requirements.txt)` 组合

### 3.1.1 本地推送第三方 Python 依赖

推荐优先级：

1. 本地源码包或本地 wheel：用 `ray.runtime_env.py_modules`
2. 本地 wheelhouse + requirements：用 `ray.runtime_env.working_dir` + `ray.runtime_env.pip`
3. 远端已经有稳定环境：用 `ray.runtime_env.conda` 或预装镜像

示例 1，本地源码目录或 wheel：

```json
{
  "ray": {
    "address": "ray://192.168.99.242:10001",
    "runtime_env": {
      "py_modules": [
        "./vendor/my_local_lib",
        "./dist/custom_ops-0.1.0-py3-none-any.whl"
      ]
    }
  }
}
```

示例 2，本地 wheelhouse：

```json
{
  "ray": {
    "address": "ray://192.168.99.242:10001",
    "include_default_service_pip": false,
    "runtime_env": {
      "working_dir": "./runtime_bundle",
      "pip": "./runtime_bundle/requirements.txt"
    }
  }
}
```

其中 `runtime_bundle/requirements.txt` 可以写成：

```txt
--find-links ${RAY_RUNTIME_ENV_CREATE_WORKING_DIR}/wheels
omegaconf==2.3.0
numpy==1.26.4
pandas==2.3.3
pyarrow==23.0.1
gymnasium==1.1.1
astropy==5.3.4
poliastro==0.17.0
```

说明：

- `working_dir` 会被 Ray 打包上传到远端，`wheels/` 目录里的本地 wheel 也会一起过去
- `RAY_RUNTIME_ENV_CREATE_WORKING_DIR` 是 Ray 官方提供的环境变量，用于在 `pip` 安装阶段引用 `working_dir` 里的文件
- 当 `ray.runtime_env.pip` 用的是 `requirements.txt` 路径时，建议显式设置 `include_default_service_pip: false`，并在这个 requirements 文件里写全依赖
- 如果远端节点镜像已经预装好了依赖，建议再加 `auto_required_pip: false`，避免服务根据算法 / 环境自动补更多 pip 包

示例 3，远端节点已经预装依赖：

```json
{
  "ray": {
    "address": "ray://192.168.99.242:10001",
    "include_default_service_pip": false,
    "auto_required_pip": false
  }
}
```

### 3.1.2 本地推送 DLL / EXE / SO 等二进制依赖

这类文件不要放进 `pip`，直接走 Ray 官方 `working_dir` 分发，再通过 `env_vars` 指向它们：

```json
{
  "ray": {
    "address": "ray://192.168.99.242:10001",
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

建议目录结构：

```text
runtime_bundle/
  bin/
    simulator.exe
  lib/
    simulator.dll
    libsimulator.so
  wheels/
  requirements.txt
```

说明：

- Python 代码继续由项目代码和 `py_modules` 提供
- 可执行文件、动态库、配置模板等非 Python 资源放在 `working_dir`
- 如果你的 Python 包需要调用这些 DLL/EXE，代码里优先从环境变量或 `${RAY_RUNTIME_ENV_CREATE_WORKING_DIR}` 对应目录读取

### 3.1.3 从 HTTP file server 加载自定义 workspace

如果你的自定义环境不是放在本地目录，而是已经上传到了 HTTP file server，可以直接通过 `runtime_extensions.workspaces` 引用文件服务器目录：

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
  },
  "environment": {
    "module": "remote_pkg.remote_env",
    "class": "RemoteTinyCounterEnv"
  }
}
```

适用场景：

- 当前工作目录已经提前上传到 file server
- workspace 里既有 Python 代码，也有 `.dll`、`.so`、`.exe`、配置模板、数据文件
- 希望通过一个 HTTP 路径复用同一套自定义运行时资源

说明：

- `uri` 是 file server 基地址，不是下载 URL
- `remote_path` 是 file server 内的目录路径
- `format: "http_directory"` 会把这个目录递归下载并物化到本地缓存
- `runtime_env.working_dir: true` 会把这个 workspace 根目录作为 Ray `working_dir`
- 同步训练路径会在 `ray.init(..., runtime_env=...)` 层分发这个 workspace
- managed job 路径会在 actor 内根据请求配置重新物化 workspace，避免触发 Ray actor-level `runtime_env` 对本地目录的限制

测试覆盖：

- 已有自动测试同时覆盖 zip workspace 和 file-server directory workspace
- 覆盖内容包括第三方 Python 包导入、资源文件读取、同步训练、managed job 训练、以及和 HTTP file server 联动的 artifact 持久化

### 3.2 `environment` 示例

最小单智能体测试环境：

```json
{
  "environment": {
    "module": "src.testing.dummy_env",
    "class": "TinyCounterEnv",
    "max_episode_steps": 4,
    "multi_agent_env": false
  }
}
```

多卫星图环境：

```json
{
  "environment": {
    "module": "src.envs.ob_gym_multi_satellite",
    "class": "MultiAgentOrbitalSatelliteGraphEnv",
    "training_agent_key": "red_0",
    "multi_agent_env": true,
    "agents": {},
    "use_compute_graph_proxy": true,
    "initial_state_mode": "fixed",
    "max_episode_steps": 50,
    "dt": 120.0,
    "num_red": 2,
    "num_blue": 2,
    "have_sun": true,
    "simulation_backend": {
      "module": "src.envs.satellite_backends",
      "class": "OrbitalMechanicsSimulationBackend"
    },
    "red_satellite": {
      "dry_mass_kg": 12.5,
      "actuators": [
        {
          "id": "thruster_main",
          "type": "thruster",
          "max_thrust_n": 0.12
        }
      ],
      "sensors": ["gyro", "sun_sensor"]
    },
    "blue_satellite": {
      "dry_mass_kg": 13.0,
      "actuators": [
        {
          "id": "thruster_main",
          "type": "thruster",
          "max_thrust_n": 0.09
        }
      ],
      "sensors": ["gyro", "sun_sensor"]
    },
    "orbital_config": {
      "orbit_type": "rv",
      "time": "2026-01-01 12:00:00",
      "time_unit": "s",
      "J2": { "enabled": false },
      "J3": { "enabled": false },
      "drag": {
        "enabled": false,
        "C_D": 2.2,
        "A_over_m": 0.01,
        "rho0": 1.225
      },
      "radiation": {
        "enabled": false,
        "C_R": 1.5,
        "A_over_m": 0.01,
        "Wdivc_s": 4.56e-6,
        "star_position_function": "sun_position"
      },
      "thrust": {
        "enabled": false,
        "ax": 0.0,
        "ay": 0.0,
        "az": 0.0
      },
      "third_body": []
    }
  }
}
```

### 3.3 `training` 示例

最小 PPO 训练配置：

```json
{
  "training": {
    "module": "src.impl.rllib_rl",
    "name": "RLlibRL",
    "algorithm": "PPO",
    "framework": "torch",
    "total_timesteps": 64,
    "n_envs": 2,
    "n_steps": 8,
    "batch_size": 16,
    "n_epochs": 1,
    "checkpoint_dir": "./checkpoints/http_train_demo",
    "tensorboard_log": null,
    "n_eval_episodes": 2,
    "rllib": {
      "disable_env_checking": true,
      "num_env_runners": 2,
      "num_envs_per_env_runner": 1,
      "num_cpus_per_env_runner": 1,
      "num_gpus_per_env_runner": 0,
      "num_learners": 0,
      "num_gpus_per_learner": 0,
      "train_batch_size": 16,
      "minibatch_size": 16,
      "rollout_fragment_length": 8
    }
  }
}
```

多智能体 PPO 配置可以参考：

- [configs/training/multi_agent.yaml](/workspace/RayRL_2/HT-EXP/configs/training/multi_agent.yaml)

### 3.4 `service` 示例

```json
{
  "service": {
    "disable_train_runtime_env": true,
    "iteration_sleep_seconds": 0.0
  }
}
```

常用说明：

- `disable_train_runtime_env: true`
  训练主流程不再重复给内部远程训练 actor 下发 runtime env
- `delegate_remote_sync_task: true`
  对 `ray://...` 的同步任务，直接委托到远端 worker 执行
- `iteration_sleep_seconds`
  主要用于测试中放慢训练迭代，方便演示 interrupt/resume

### 3.5 `storage` 示例

本地文件系统：

```json
{
  "storage": {
    "enabled": true,
    "backend": "filesystem",
    "root_dir": "./artifacts/demo-run"
  }
}
```

HTTP file server：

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

说明：

- `storage.root_dir` 在 `http_file_server` 后端下表示文件服务内部的远端相对路径，不是本地目录
- `storage.local_cache_dir` 用于本地暂存日志、评估结果和从 HTTP 下载回来的模型
- `storage.file_server.base_url` 必须是 Ray worker 实际可访问的地址
- 如果 `storage.file_server.base_url` 使用 `127.0.0.1`、`localhost` 或内网地址，而服务启动环境配置了 HTTP 代理，请在启动服务前设置 `NO_PROXY` / `no_proxy`
- 训练成功后，`checkpoint_path`、`model_path`、`artifact_index_path` 会被重写成 HTTP 下载 URL
- 评估成功后，`output_path` 也会被重写成 HTTP 下载 URL

## 4. 完整脚本示例

仓库里已经补了两个可直接运行的 Bash 示例：

- [train_then_evaluate_satellite_http_storage.sh](/workspace/RayRL_2/HT-EXP/scripts/http_examples/train_then_evaluate_satellite_http_storage.sh)
- [evaluate_async_satellite_http_storage.sh](/workspace/RayRL_2/HT-EXP/scripts/http_examples/evaluate_async_satellite_http_storage.sh)

推荐先跑完整链路脚本：

```bash
API_BASE_URL=http://127.0.0.1:8000 \
FILE_SERVER_BASE_URL=http://192.168.99.240:8088 \
bash scripts/http_examples/train_then_evaluate_satellite_http_storage.sh
```

如果文件服务地址是本机或内网地址，推荐这样启动主服务：

```bash
NO_PROXY=127.0.0.1,localhost,192.168.99.240 \
no_proxy=127.0.0.1,localhost,192.168.99.240 \
python -m uvicorn src.http_service:app --host 0.0.0.0 --port 8000
```

如果已经有训练产出的模型 URL，再单独发起评估：

```bash
API_BASE_URL=http://127.0.0.1:8000 \
FILE_SERVER_BASE_URL=http://192.168.99.240:8088 \
MODEL_URL='http://192.168.99.240:8088/files/download?path=demo/satellite-http-storage/run-001/jobs/<train_job_id>/train/checkpoints/model.zip' \
bash scripts/http_examples/evaluate_async_satellite_http_storage.sh
```

脚本说明：

- 两个脚本当前仍直接读取兼容入口 [configs/environment/mul_env_satellite_graph.yaml](/workspace/RayRL_2/HT-EXP/configs/environment/mul_env_satellite_graph.yaml) 和 [configs/training/multi_agent.yaml](/workspace/RayRL_2/HT-EXP/configs/training/multi_agent.yaml)
- 对应的拆分配置已迁移到 [configs/environments/mul_env_satellite_graph.yaml](/workspace/RayRL_2/HT-EXP/configs/environments/mul_env_satellite_graph.yaml)、[configs/simulations/mul_env_satellite_graph.yaml](/workspace/RayRL_2/HT-EXP/configs/simulations/mul_env_satellite_graph.yaml) 和 [configs/tasks/mul_env_satellite_chase.yaml](/workspace/RayRL_2/HT-EXP/configs/tasks/mul_env_satellite_chase.yaml)
- 脚本会自动把训练步数缩小到可快速验证的 smoke 规模
- 解析 JSON 只依赖 `python`，不依赖 `jq`
- 运行结束后会打印 `job_id`、`model_url`、`output_url`、`artifact_index_url`
- 如果你想保留脚本生成的临时 JSON，请加 `KEEP_TMP=1`

## 5. 常用接口

### 5.1 `GET /health`

用途：服务健康检查

```bash
curl http://127.0.0.1:8000/health
```

### 5.1.1 `GET /config/templates`

用途：列出当前服务支持的模块配置模板

```bash
curl http://127.0.0.1:8000/config/templates
curl "http://127.0.0.1:8000/config/templates?slot=environment"
curl "http://127.0.0.1:8000/config/templates?slot=training&module=src.impl.rllib_rl&component_name=RLlibRL"
curl "http://127.0.0.1:8000/config/templates?slot=training&module=src.impl.rllib_rl&component_name=RLlibRL&filters=%7B%22algorithm%22%3A%22SAC%22%7D"
curl "http://127.0.0.1:8000/config/templates?slot=storage&replaceable=false"
```

典型返回字段：

- `name`
- `title`
- `description`
- `slot`
  例如 `environment`、`training`、`storage`
- `replaceable`
  是否属于可插拔模块。`storage` 这类固定模块会标成 `false`
- `tasks`
- `target`
  模板默认配置对应的执行入口，例如 `module`、`class`、`name`、`algorithm`
- `filter_values`
  模板默认配置里适合做筛选的常见标量字段，例如 `algorithm`、`framework`

### 5.1.2 `GET /config/templates/{template_name}`

用途：查询某个模板的完整配置格式说明

```bash
curl http://127.0.0.1:8000/config/templates/env_satellite_graph_chase
curl http://127.0.0.1:8000/config/templates/training_rllib_ppo_multi_agent
```

返回中包含：

- `schema`
  字段类型定义
- `default_config`
  模板默认配置
- `target`
  模板对应的执行入口识别信息

字段说明格式约定：

- `type`
  例如 `string`、`integer`、`number`、`boolean`、`object`、`array`
- `enum`
  固定值候选列表
- `range`
  数值区间定义
- `range_display`
  区间的人类可读形式，例如 `[1, +inf)`、`(0, +inf)`
- `fields`
  `object` 的子字段
- `items`
  `array` 元素结构
- `additional_properties`
  字典型对象中 value 的结构说明
- `path_spec`
  路径输入约束，例如限定只能是文件、目录、单个或多个
- `path_spec_display`
  路径约束的人类可读形式，例如 `single:directory`、`single:file_or_directory`

### 5.1.3 `POST /config/templates/resolve`

用途：按模板名、本地/远程模板路径，或按 `module + class/name` 查询模板说明。

```bash
curl -X POST http://127.0.0.1:8000/config/templates/resolve \
  -H 'Content-Type: application/json' \
  -d '{
    "slot": "environment",
    "module": "src.envs.ob_gym_multi_satellite",
    "class": "MultiAgentOrbitalSatelliteGraphEnv"
  }'
```

也支持通过 `storage` 指定远程模板根位置：

```json
{
  "template_source": "templates/custom_env.yaml",
  "storage": {
    "backend": "http_file_server",
    "root_dir": ".",
    "file_server": {
      "base_url": "http://127.0.0.1:8088"
    }
  }
}
```

说明：

- `template_name` 用于唯一定位某个模板
- `template_source` 可以是本地路径，也可以配合 `storage` 使用远程模板相对路径
- `module + class/name` 更适合按执行器查询模板
- `filters` 是一个 JSON 对象，用于按模板默认配置继续收窄，例如 `{"algorithm":"SAC"}`、`{"framework":"torch"}`、`{"rllib.multi_agent.enabled":true}`
- 如果同一个执行器有多个模板，例如 `PPO`、`DQN`、`SAC` 或单智能体/多智能体变体，按执行器查询可能会得到多个候选；这时应该先用 `GET /config/templates` 过滤，再用 `template_name` 查详情

### 5.1.4 `POST /config/templates/ui-schema`

用途：给前端动态表单直接返回稳定的 UI schema 协议。

典型用法：

1. 先只按执行器查询，拿候选模板和可筛选项
2. 再带上 `filters`，拿唯一模板的默认值和字段结构

示例 1，候选查询：

```bash
curl -X POST http://127.0.0.1:8000/config/templates/ui-schema \
  -H 'Content-Type: application/json' \
  -d '{
    "slot": "training",
    "module": "src.impl.rllib_rl",
    "component_name": "RLlibRL"
  }'
```

示例 2，按算法收窄：

```bash
curl -X POST http://127.0.0.1:8000/config/templates/ui-schema \
  -H 'Content-Type: application/json' \
  -d '{
    "slot": "training",
    "module": "src.impl.rllib_rl",
    "component_name": "RLlibRL",
    "filters": {
      "algorithm": "SAC"
    }
  }'
```

返回结构重点字段：

- `schema_version`
  当前固定为 `1`
- `query`
  本次查询条件
- `selection.resolved`
  是否已经唯一选中模板
- `selection.ambiguous`
  是否还有多个候选
- `selection.candidates`
  候选模板列表，适合前端下拉框
- `selection.filter_options`
  当前候选里可用的筛选项和值，例如 `algorithm -> [PPO, SAC]`
- `form`
  只有在唯一选中模板时返回。带 `project_dir` 时，默认会把项目内可展开的 ref 编译进来，前端应直接使用这一份。
- `form.defaults`
  表单默认值。带 `project_dir` 时，这里默认就是展开后的最终可编辑配置。
- `form.schema`
  完整字段结构
- `form.fields`
  `schema.fields` 的快捷入口，前端渲染最常用
- `form.required_fields`
  服务端已经判定好的必填字段列表
- `form.optional_fields`
  服务端已经判定好的选填字段列表
- `raw_form`
  原始模板视角。保留模板作者最初写下的 defaults，适合调试或做对照。
- `form_error`
  如果服务尝试把项目内 ref 编译进 `form` 时失败，这里会返回错误字符串；此时前端可以回退到 `raw_form`。

可选参数：

- `preserve_environment_sections`
  `boolean`，默认 `false`。默认情况下，`ui-schema` 会把环境里的 `simulation` 等分层尽量扁平化到 `environment` 自身，方便前端直接编辑；如果显式传 `true`，则会保留 `simulation` 子块。

说明：

- 这是给前端动态加载配置界面用的推荐接口
- 它不会因为“同一个 module/class 下有多个模板”而直接报错
- 如果还不唯一，它会返回候选模板和筛选项，让前端继续缩小范围
- 字段必填规则由服务端统一判定：无默认值且 `nullable=false` 才是必填；有默认值或允许 `null` 的字段都归为选填
- `form` 现在默认就是项目内引用展开后的视角，适合前端直接查看和修改最终细节
- `raw_form` 保留模板原始默认值视角，适合调试和做差异对照
- 对环境模板和 job 模板里的 `environment`，默认会优先返回“扁平环境模式”；如果你确实要保留 `simulation` 分层，显式传 `preserve_environment_sections=true`

实际请求样例，查看 `http_project_demo` 里的高斯乘性噪声评估环境模板：

```bash
curl -sS -X POST http://127.0.0.1:56589/config/templates/ui-schema \
  -H 'Content-Type: application/json' \
  -d '{
    "project_dir": "/workspace/HT-EXP/examples/http_project_demo",
    "template_name": "env_http_project_demo_satellite_sensor_only_sparse_eval_gaussian_mul_noise"
  }'
```

实际返回关键片段如下：

```json
{
  "selection": {
    "resolved": true,
    "selected_template": {
      "name": "env_http_project_demo_satellite_sensor_only_sparse_eval_gaussian_mul_noise"
    }
  },
  "form": {
    "defaults": {
      "simulation_ref": "satellite_1v1_sensor_only_sparse_eval_gaussian_mul_noise_simulation",
      "simulation": {
        "observation_mode": "sensor_only",
        "max_episode_steps": 8,
        "random_blue_distance_range": [950.0, 1100.0]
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

可以看到：

- `form.defaults` 已经补出了完整 `simulation`
- `raw_form.defaults` 里仍然保留原始模板写法里的 `simulation_ref`
- 前端如果要让用户直接修改 `max_episode_steps`、`observation_mode` 这类引用内字段，应该直接使用 `form`

### 5.1.5 `POST /plans/validate`、`POST /plans/render`、`POST /plans/run`

用途：按项目目录提交或渲染计划定义。

这三个接口都支持额外传入 `inputs`，用于覆盖计划文件里 `plan.inputs` 的默认值。计划内部可以通过 `${inputs.xxx}` 引用这些值。

请求示例：

```bash
curl -X POST http://127.0.0.1:8000/plans/run \
  -H 'Content-Type: application/json' \
  -d '{
    "project_dir": "/workspace/HT-EXP/examples/stable_v2_reward_shaping_exp",
    "plan_ref": "plans/top_reward_shaping_pipeline_debug.yaml",
    "inputs": {
      "baseline_total_timesteps": 2048,
      "shaped_total_timesteps": 1024,
      "dataset_num_episodes": 64
    }
  }'
```

说明：

- `plan_ref` 与 step 内部的 `experiment_ref` 一样，支持本地路径、HTTP URL 和 `s3://`
- `inputs` 必须是一个 JSON 对象
- 不传 `inputs` 时，服务端使用计划 YAML 中声明的默认值
- `POST /plans/validate` 和 `POST /plans/render` 也支持同样的 `inputs` 参数

### 5.1.6 `POST /functions/call`

用途：调用项目级 Python 自定义函数。

这个接口适合在 HTTP 服务下暴露一些项目内的辅助逻辑。服务会先根据 `project_dir` 定位项目根目录，再自动把项目根目录和项目 `src/` 加入导入路径，然后按 `module + class/name/method + kwargs` 调用目标函数。

请求示例：

```bash
curl -X POST http://127.0.0.1:8000/functions/call \
  -H 'Content-Type: application/json' \
  -d '{
    "project_dir": "/workspace/HT-EXP/examples/http_project_demo",
    "module": "demo_ext.project_functions",
    "class": "build_demo_payload",
    "kwargs": {
      "project": "http_project_demo",
      "score": 0.625,
      "tags": ["satellite", "demo"]
    }
  }'
```

实际返回样例：

```json
{
  "success": true,
  "message": "ok",
  "data": {
    "project_dir": "/workspace/HT-EXP/examples/http_project_demo",
    "module": "demo_ext.project_functions",
    "name": "build_demo_payload",
    "kwargs": {
      "project": "http_project_demo",
      "score": 0.625,
      "tags": ["satellite", "demo"]
    },
    "result": {
      "project": "http_project_demo",
      "score": 0.625,
      "tags": ["satellite", "demo"],
      "tag_count": 2,
      "summary": "http_project_demo:0.62"
    }
  },
  "error": null
}
```

说明：

- `module` 必填
- `class`、`name`、`method` 三者任意一个都可以，用来指定函数名
- `kwargs` 可选，必须是对象
- 当前接口只支持同步函数，不支持 `async def`

### 5.2 `POST /train`

返回结果现在会额外包含：

- `submitted_config`
  原始提交配置，保留用户请求时的字段形态
- `effective_config`
  服务端在执行前经过 `prepare_runtime_config`、缺省值补全、存储路径展开后的生效配置
- `resolved_runtime`
  进一步按执行器推导出的运行期关键参数，例如 RLlib 的 `train_batch_size`、`rollout_fragment_length`、`training_kwargs`

异步接口 `POST /train/async`、`POST /evaluate`、`POST /run` 也会返回同样三组字段；并且：

- `GET /jobs/{job_id}`、`GET /jobs/{job_id}/result`、`GET /jobs`、`POST /jobs/query` 默认不返回这些大字段
- 如果你确实需要记录完整实验配置，请显式传 `include_config=true`
- `GET /jobs/{job_id}?include_config=true` 会在 `data.metadata` 里返回它们
- `GET /jobs/{job_id}/result?include_config=true` 会在顶层和 `data.result` 里返回它们

这样可以直接把实验配置原样记录下来，而不是只记录用户提交的简化 JSON。

用途：同步训练，请求返回时训练已完成

示例：

```bash
curl -X POST http://127.0.0.1:8000/train \
  -H 'Content-Type: application/json' \
  -d '{
    "task": "train",
    "ray": {
      "address": null,
      "remote": {
        "num_cpus_per_task": 1,
        "num_gpus_per_task": 0
      }
    },
    "environment": {
      "module": "src.testing.dummy_env",
      "class": "TinyCounterEnv",
      "max_episode_steps": 4,
      "multi_agent_env": false
    },
    "training": {
      "module": "src.impl.rllib_rl",
      "name": "RLlibRL",
      "algorithm": "PPO",
      "framework": "torch",
      "total_timesteps": 64,
      "n_envs": 2,
      "n_steps": 8,
      "batch_size": 16,
      "n_epochs": 1,
      "checkpoint_dir": "./checkpoints/http_train_demo",
      "tensorboard_log": null,
      "n_eval_episodes": 2,
      "rllib": {
        "disable_env_checking": true,
        "num_env_runners": 2,
        "num_envs_per_env_runner": 1,
        "num_cpus_per_env_runner": 1,
        "num_gpus_per_env_runner": 0,
        "num_learners": 0,
        "num_gpus_per_learner": 0,
        "train_batch_size": 16,
        "minibatch_size": 16,
        "rollout_fragment_length": 8
      }
    },
    "evaluation": {
      "num_episodes": 2,
      "output_dir": "./evaluation/http_train_demo"
    },
    "service": {
      "disable_train_runtime_env": true
    }
  }'
```

返回示例：

```json
{
  "success": true,
  "message": "training completed",
  "data": {
    "mode": "service",
    "task": "train",
    "ray": {
      "initialized": true,
      "reused": false,
      "address": null
    },
    "result": {
      "train_success": true,
      "checkpoint_path": "./checkpoints/http_train_demo/model.zip",
      "model_path": "./checkpoints/http_train_demo/model.zip",
      "evaluation_results": null,
      "duration_seconds": 12.345
    }
  },
  "error": null
}
```

### 5.3 `POST /train/async`

用途：异步训练，立即返回 `job_id`

```bash
curl -X POST http://127.0.0.1:8000/train/async \
  -H 'Content-Type: application/json' \
  -d @train_async.json
```

返回示例：

```json
{
  "success": true,
  "message": "job submitted",
  "data": {
    "job_id": "9c2c3f...",
    "jobId": "9c2c3f...",
    "task": "train",
    "status": "submitted",
    "snapshot": {
      "job_id": "9c2c3f...",
      "task": "train",
      "status": "submitted",
      "message": "job accepted and queued"
    }
  },
  "error": null
}
```

注意：

- 这是异步接口，只返回提交结果，不等待真正训练启动完成
- 服务现在会优先快速返回 `job_id`
- 真正的远程 actor 创建、依赖分发、任务启动在后台进行
- 真正的训练结果需要再查 `GET /jobs/{job_id}/result`
- `data.snapshot.status` 可能是 `submitted` 或 `running`，取决于调度时机
- 当任务刚提交、Ray 还没来得及拉起 managed actor 时，`metadata.pending_reason` 可能是 `waiting_for_actor_start`
- 如果后续是在等集群资源，`metadata.pending_reason` 会进一步变成 `waiting_for_cluster_resources_or_actor_start` 或 `waiting_for_gpu_resources`
- 即使 actor 还没启动完，`GET /jobs/{job_id}` 也会优先快速返回缓存状态，不会为了等 Ray 调度而长时间阻塞
- 如果设置了 `service.actor_start_timeout_seconds`，超过这个时间仍无法启动 actor，任务会转成 `failed`，错误类型为 `resource_timeout`
- 推荐调用顺序是：提交后立刻拿 `job_id`，再轮询 `GET /jobs/{job_id}` 或 `GET /jobs/{job_id}/result`

### 5.4 `POST /jobs/submit`

用途：统一异步入口，适合外部系统统一封装

支持直接传配置：

```bash
curl -X POST http://127.0.0.1:8000/jobs/submit \
  -H 'Content-Type: application/json' \
  -d @job.json
```

也支持包一层 `config`：

```bash
curl -X POST http://127.0.0.1:8000/jobs/submit \
  -H 'Content-Type: application/json' \
  -d '{
    "config": {
      "task": "train",
      "ray": { "address": null },
      "environment": {
        "module": "src.testing.dummy_env",
        "class": "TinyCounterEnv",
        "max_episode_steps": 4,
        "multi_agent_env": false
      },
      "training": {
        "module": "src.impl.rllib_rl",
        "name": "RLlibRL",
        "algorithm": "PPO",
        "framework": "torch",
        "total_timesteps": 64,
        "checkpoint_dir": "./checkpoints/job_submit_demo"
      }
    }
}'
```

补充说明：

- 如果请求里显式传了 `job_id`，服务会做唯一性检查；重复提交同一个 `job_id` 会返回 `409`，错误类型是 `job_conflict`
- 如果请求里包含 HTTP 服务当前不认识的配置字段，默认不会直接拒绝，而是继续提交，并在响应 `warnings` 里返回 `unknown_config_fields`
- 如果没有提供 `redis` 配置，响应 `warnings` 里也会给出 `redis_config_missing` 提示，但不影响任务提交

### 5.5 `GET /jobs`

用途：查询任务列表，支持分页和筛选

```bash
curl "http://127.0.0.1:8000/jobs?status=running&limit=20"
```

也支持多状态、多任务筛选：

```bash
curl "http://127.0.0.1:8000/jobs?statuses=submitted,running&tasks=train,evaluate&limit=50&offset=0"
```

如果你需要在列表结果里带回完整实验配置：

```bash
curl "http://127.0.0.1:8000/jobs?statuses=succeeded&include_config=true"
```

说明：

- `status` / `statuses` 二选一或同时传都可以，最终会合并去重
- `task` / `tasks` 同理
- 当前支持的任务类型：`train`、`evaluate`、`run`、`train_and_evaluate`
- 返回里的 `count` 是过滤后的总数，`returned` 是当前页实际返回条数
- `include_config` 默认是 `false`
- 默认会裁掉 `submitted_config`、`effective_config`、`resolved_runtime`，减少轮询和列表接口返回体积
- 建议前端列表页默认保持 `include_config=false`，只在详情页按需再查 `include_config=true`

### 5.5.1 `GET /jobs/ids`

用途：只查询 job ID 列表，适合外部轮询器或前端先拿主键再按需加载详情

```bash
curl "http://127.0.0.1:8000/jobs/ids?statuses=submitted,running&limit=100"
```

返回数据中会同时包含：

- `ids`
- `items`
  每项只带 `job_id`、`task`、`status`、`created_at`、`updated_at`

### 5.5.2 `GET /jobs/summary`

用途：查询任务统计摘要，适合任务面板、监控页、调度器快速看分布

```bash
curl "http://127.0.0.1:8000/jobs/summary"
curl "http://127.0.0.1:8000/jobs/summary?tasks=train&statuses=running,submitted"
```

返回字段包括：

- `count`
- `active`
- `final`
- `by_status`
- `by_task`

### 5.5.3 `POST /jobs/query`

用途：按一批 `job_id` 批量查询状态，避免调用方逐个请求

```bash
curl -X POST http://127.0.0.1:8000/jobs/query \
  -H 'Content-Type: application/json' \
  -d '{
    "job_ids": [
      "job-001",
      "job-002",
      "job-003"
    ]
  }'
```

如果需要在批量结果里带回完整实验配置：

```bash
curl -X POST http://127.0.0.1:8000/jobs/query \
  -H 'Content-Type: application/json' \
  -d '{
    "job_ids": ["job-001"],
    "include_config": true
  }'
```

返回中会区分：

- `items`
  找到的任务详情
- `missing_ids`
  没找到的任务 ID
- `include_config`
  当前返回是否包含完整实验配置

### 5.6 `GET /jobs/{job_id}`

用途：查询任务状态

```bash
curl http://127.0.0.1:8000/jobs/<job_id>
```

如果需要状态接口同时返回完整实验配置：

```bash
curl "http://127.0.0.1:8000/jobs/<job_id>?include_config=true"
```

返回示例：

```json
{
  "success": true,
  "message": "ok",
  "data": {
    "job_id": "65445c23e08a4d68b9fa18c63b518b4a",
    "task": "train",
    "status": "succeeded",
    "message": "job completed",
    "checkpoint_path": "http://192.168.99.240:8088/files/download?path=demo/satellite-http-storage/run-001/jobs/65445c23e08a4d68b9fa18c63b518b4a/train/checkpoints/model.zip",
    "result": {
      "train_success": true,
      "model_path": "http://192.168.99.240:8088/files/download?path=demo/satellite-http-storage/run-001/jobs/65445c23e08a4d68b9fa18c63b518b4a/train/checkpoints/model.zip",
      "artifact_index_path": "http://192.168.99.240:8088/files/download?path=demo/satellite-http-storage/run-001/jobs/65445c23e08a4d68b9fa18c63b518b4a/train/artifact_index.json"
    }
  },
  "error": null
}
```

补充说明：

- 如果任务仍在 `submitted`，这个接口会优先返回当前缓存快照
- `metadata.status_hint` 用来区分“刚提交还没启动 actor”“正在等集群资源”“正在等 GPU 资源”等阶段
- `metadata.snapshot_source=cache` 且 `metadata.snapshot_stale=true` 表示本次响应没有等待 actor 的最新快照，而是快速返回了缓存状态

### 5.7 `GET /jobs/{job_id}/result`

用途：查询任务结果

```bash
curl http://127.0.0.1:8000/jobs/<job_id>/result
```

如果需要结果接口同时返回完整实验配置：

```bash
curl "http://127.0.0.1:8000/jobs/<job_id>/result?include_config=true"
```

返回示例：

```json
{
  "code": 0,
  "message": "success",
  "data": {
    "jobId": "cad043c8b56042599216dae0e8c51ab9",
    "task": "evaluate",
    "status": "succeeded",
    "result": {
      "mean_reward": 0.123,
      "model_path": "http://192.168.99.240:8088/files/download?path=demo/satellite-http-storage/run-001/jobs/<train_job_id>/train/checkpoints/model.zip",
      "output_path": "http://192.168.99.240:8088/files/download?path=demo/satellite-http-storage/run-001/jobs/cad043c8b56042599216dae0e8c51ab9/evaluate/evaluation/evaluation_results.json",
      "artifact_index_path": "http://192.168.99.240:8088/files/download?path=demo/satellite-http-storage/run-001/jobs/cad043c8b56042599216dae0e8c51ab9/evaluate/artifact_index.json"
    },
    "error": null
  }
}
```

补充说明：

- 任务未完成时，这个接口仍然会立即返回 `200`
- 此时 `message` 是 `result not ready`，`data.status` 通常还是 `submitted` 或 `running`
- 这样调用方可以统一按 `job_id` 轮询，不需要把“未完成”当成异常处理

### 5.8 `GET /jobs/{job_id}/step-trace`

用途：读取评估阶段导出的 step trace 记录。

```bash
curl "http://127.0.0.1:8000/jobs/<job_id>/step-trace"
curl "http://127.0.0.1:8000/jobs/<job_id>/step-trace?episode=1&start_step=1&end_step=10&limit=20"
```

补充说明：

- 只有开启了 `evaluation.step_trace.enabled=true`，这里才会返回记录
- 支持按 `episode`、`start_step`、`end_step`、`limit` 过滤
- HTTP 接口和 CLI `rayexp jobs step-trace <job_id>` 使用同一套底层读取逻辑

### 5.9 `GET /jobs/{job_id}/logs`

用途：查看任务日志

```bash
curl "http://127.0.0.1:8000/jobs/<job_id>/logs?tail=200"
```

### 5.10 `POST /jobs/{job_id}/interrupt`

用途：中断训练任务

```bash
curl -X POST http://127.0.0.1:8000/jobs/<job_id>/interrupt
```

默认返回精简后的 snapshot；如果需要完整实验配置，也支持：

```bash
curl -X POST "http://127.0.0.1:8000/jobs/<job_id>/interrupt?include_config=true"
```

### 5.11 `POST /jobs/{job_id}/resume`

用途：恢复暂停任务

```bash
curl -X POST http://127.0.0.1:8000/jobs/<job_id>/resume
```

```bash
curl -X POST "http://127.0.0.1:8000/jobs/<job_id>/resume?include_config=true"
```

### 5.12 `POST /jobs/{job_id}/cancel`

用途：取消任务

```bash
curl -X POST http://127.0.0.1:8000/jobs/<job_id>/cancel
```

```bash
curl -X POST "http://127.0.0.1:8000/jobs/<job_id>/cancel?include_config=true"
```

### 5.13 `DELETE /jobs/{job_id}`

用途：删除任务记录

```bash
curl -X DELETE http://127.0.0.1:8000/jobs/<job_id>
```

### 5.13 `POST /train-and-evaluate`

用途：异步提交训练并评估

请求体与训练接口基本一致，只是 `task` 会被服务端覆盖成 `train_and_evaluate`。

```bash
curl -X POST http://127.0.0.1:8000/train-and-evaluate \
  -H 'Content-Type: application/json' \
  -d @train_eval.json
```

### 5.14 `POST /evaluate`

用途：异步评估已训练模型

最小请求示例：

```json
{
  "task": "evaluate",
  "ray": {
    "address": null
  },
  "environment": {
    "module": "src.testing.dummy_env",
    "class": "TinyCounterEnv",
    "max_episode_steps": 4,
    "multi_agent_env": false
  },
  "training": {
    "module": "src.impl.rllib_rl",
    "name": "RLlibRL",
    "algorithm": "PPO",
    "framework": "torch"
  },
  "model_path": "./checkpoints/http_train_demo/model.zip",
  "evaluation": {
    "num_episodes": 2,
    "output_dir": "./evaluation/http_eval_demo"
  }
}
```

如果模型已经保存在 HTTP file server，上面的 `model_path` 可以直接传 HTTP URL：

```json
{
  "task": "evaluate",
  "model_path": "http://192.168.99.240:8088/files/download?path=demo/satellite-http-storage/run-001/jobs/<train_job_id>/train/checkpoints/model.zip",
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

调用：

```bash
curl -X POST http://127.0.0.1:8000/evaluate \
  -H 'Content-Type: application/json' \
  -d @evaluate.json
```

### 5.15 `POST /run`

用途：异步推理运行，并可以配合帧接口读取轨迹

示例：

```json
{
  "task": "run",
  "ray": {
    "address": null
  },
  "environment": {
    "module": "src.testing.dummy_env",
    "class": "TinyCounterEnv",
    "max_episode_steps": 4,
    "multi_agent_env": false
  },
  "training": {
    "module": "src.impl.rllib_rl",
    "name": "RLlibRL",
    "algorithm": "PPO",
    "framework": "torch"
  },
  "model_path": "./checkpoints/http_train_demo/model.zip",
  "run": {
    "max_steps": 10,
    "frame_buffer_size": 64,
    "deterministic": true
  }
}
```

调用：

```bash
curl -X POST http://127.0.0.1:8000/run \
  -H 'Content-Type: application/json' \
  -d @run.json
```

结果相关接口：

```bash
curl http://127.0.0.1:8000/jobs/<job_id>/latest-frame
curl http://127.0.0.1:8000/jobs/<job_id>/frames
```

### 5.16 `POST /data/evaluations/query`

用途：只查询已经存在的评估数据，不触发训练，也不触发评估。适合前端做“历史评估列表”、“已有产物检索”、“条件筛选”。

支持的数据根：

- 本地目录
- 已挂载 NFS 路径
- 单个 `artifact_index.json`
- 单个 `evaluation_results.json`
- `s3://bucket/prefix` 形式的 MinIO / S3 前缀

本地 / NFS 示例：

```bash
curl -X POST http://127.0.0.1:8000/data/evaluations/query \
  -H 'Content-Type: application/json' \
  -d '{
    "roots": [
      "/workspace/RayRL_2/HT-EXP/examples/stable_v2_demo/artifacts/exported/jobs"
    ],
    "filters": {
      "tasks": ["evaluate", "train_and_evaluate"],
      "min_win_rate": 0.2,
      "has_step_trace": true,
      "text": "satellite"
    },
    "sort_by": "created_at",
    "sort_order": "desc",
    "offset": 0,
    "limit": 20
  }'
```

MinIO / S3 示例：

```json
{
  "roots": [
    "s3://satgame-data/runs/demo/jobs"
  ],
  "storage": {
    "backend": "minio",
    "s3": {
      "endpoint_url": "http://192.168.99.242:9000",
      "access_key_id": "minioadmin",
      "secret_access_key": "minioadmin"
    }
  },
  "filters": {
    "tasks": ["evaluate"],
    "storage_backends": ["minio"],
    "min_success_rate": 0.5
  },
  "sort_by": "win_rate",
  "sort_order": "desc"
}
```

如果响应比较大，服务支持标准 HTTP gzip 传输压缩。`curl` 推荐直接带 `--compressed`：

```bash
curl --compressed -X POST http://127.0.0.1:8000/data/evaluations/query \
  -H 'Content-Type: application/json' \
  -H 'Accept-Encoding: gzip' \
  -d '{
    "roots": ["/workspace/RayRL_2/HT-EXP/examples/stable_v2_demo/artifacts/exported/jobs"],
    "include_artifact_index": true,
    "include_evaluation_results": true,
    "limit": 20
  }'
```

常用请求字段：

- `roots`
  必填，非空数组。每一项可以是目录、JSON 文件路径或 `s3://bucket/prefix`
- `storage`
  当 `roots` 中包含对象存储路径时必需，用于提供 MinIO / S3 连接信息
- `recursive`
  是否递归扫描目录，默认 `true`
- `filters.job_ids`
  按 job id 精确过滤
- `filters.tasks`
  按任务类型过滤，例如 `evaluate`、`train_and_evaluate`
- `filters.storage_backends`
  按 `artifact_index.storage.backend` 过滤，例如 `filesystem`、`minio`
- `filters.has_step_trace`
  是否要求存在 step trace 数据
- `filters.has_service_log`
  是否要求存在 service 日志路径
- `filters.has_coordinator_log`
  是否要求存在 coordinator 日志路径
- `filters.has_evaluation_dir`
  是否要求存在评估目录路径
- `filters.text`
  模糊查询，会匹配 `job_id`、`task`、源路径、结果路径
- `filters.min_win_rate` / `filters.max_win_rate`
- `filters.min_success_rate` / `filters.max_success_rate`
- `filters.min_mean_reward` / `filters.max_mean_reward`
- `filters.min_mean_episode_length` / `filters.max_mean_episode_length`
- `filters.min_num_episodes` / `filters.max_num_episodes`
- `filters.created_after` / `filters.created_before`
  ISO 时间字符串，例如 `2026-04-07T10:00:00Z`
- `sort_by`
  支持：`created_at`、`job_id`、`task`、`win_rate`、`success_rate`、`mean_reward`、`mean_episode_length`、`num_episodes`
- `sort_order`
  `asc` 或 `desc`
- `group_by`
  可选。当前支持 `job_id`，会把同一个 job 下的多条评估记录聚合到同一组
- `include_artifact_index`
  是否在列表结果中直接附带完整 `artifact_index`
- `include_evaluation_results`
  是否在列表结果中直接附带完整 `evaluation_results`

返回重点字段：

- `data.total`
  满足筛选条件的总记录数
- `data.discovered_sources`
  扫描过程中发现的原始 JSON 源数
- `data.items[].id`
  当前记录的稳定 id，可作为前端列表 key
- `data.items[].source_path`
  该条记录的主来源，后续可直接拿去请求详情接口
- `data.items[].paths`
  包含 `artifact_index_path`、`task_root_path`、`evaluation_dir_path`、`evaluation_results_path`、`step_trace_path`、`service_log_path`、`coordinator_log_path` 等路径
- `data.items[].metrics`
  包含 `win_rate`、`success_rate`、`mean_reward`、`mean_episode_length`、`num_episodes`
- `data.groups`
  仅当 `group_by=job_id` 时返回。每组包含 `job_id`、`count`、`tasks`、`created_at_latest`、若干聚合路径以及该组 `items`

说明：

- 这个接口不会发起任何 Ray 任务，只会读取已经存在的产物
- 如果同一条记录同时存在 `artifact_index.json` 和 `evaluation_results.json`，会优先以 `artifact_index.json` 为主，避免重复
- 如果扫描目录中混入了未完成任务或损坏条目，例如 `artifact_index.json` 已存在但 `evaluation_results.json` 尚未生成，这类条目会被自动跳过，不会导致整个查询接口报错
- 前端建议先用这个接口做列表页，再拿 `source_path` 去查详情
- 当客户端带 `Accept-Encoding: gzip` 且返回体足够大时，服务会自动返回压缩 JSON
- 如果你需要“先看有哪些 job，再展开该 job 下面有哪些评估任务”，推荐传 `group_by=job_id`

按 `job_id` 归组的示例：

```bash
curl -X POST http://127.0.0.1:8000/data/evaluations/query \
  -H 'Content-Type: application/json' \
  -d '{
    "roots": ["/workspace/RayRL_2/HT-EXP/examples/stable_v2_demo/artifacts/exported/jobs"],
    "group_by": "job_id",
    "filters": {
      "job_ids": ["45917c55e09c4ec2b59dcf04e4f9184e"],
      "has_evaluation_dir": true,
      "has_service_log": true
    },
    "sort_by": "created_at",
    "sort_order": "desc"
  }'
```

### 5.17 `POST /data/evaluations/export/csv`

用途：对已有评估数据执行结构化查询，并把结果导出为 CSV 文件。这个接口只读取现有 artifact，不会触发训练或评估。

适用场景：

- 从 MinIO / 本地 jobs 目录批量导出评估摘要
- 从 step trace 中抽取 step 级数据，生成离线分析表格
- 做前端“导出报表”按钮，而不是把大 JSON 直接塞给浏览器

请求结构：

```json
{
  "roots": [
    "s3://satgame-data/runs/demo/jobs"
  ],
  "storage": {
    "backend": "minio",
    "s3": {
      "endpoint_url": "http://192.168.99.242:9000",
      "access_key_id": "minioadmin",
      "secret_access_key": "minioadmin"
    }
  },
  "query": {
    "from": "evaluation_records",
    "select": [
      {
        "expr": "task"
      },
      {
        "agg": "count",
        "expr": "*",
        "alias": "n"
      },
      {
        "agg": "avg",
        "expr": "metrics.win_rate",
        "alias": "avg_win_rate"
      }
    ],
    "group_by": ["task"],
    "order_by": [
      {
        "expr": "avg_win_rate",
        "direction": "desc"
      }
    ]
  },
  "output": {
    "path": "/tmp/evaluation-summary.csv"
  }
}
```

本地导出示例：

```bash
curl -X POST http://127.0.0.1:8000/data/evaluations/export/csv \
  -H 'Content-Type: application/json' \
  -d '{
    "roots": ["/workspace/RayRL_2/HT-EXP/examples/stable_v2_demo/artifacts/exported/jobs"],
    "query": {
      "from": "evaluation_records",
      "select": [
        "job_id",
        {"expr": "task"},
        {"expr": "metrics.win_rate", "alias": "win_rate"}
      ],
      "where": [
        {"expr": "metrics.win_rate", "op": ">=", "value": 0.1}
      ],
      "order_by": [
        {"expr": "win_rate", "direction": "desc"}
      ],
      "limit": 100
    },
    "output": {
      "path": "/tmp/evaluation-records.csv"
    }
  }'
```

MinIO step 级导出示例：

```bash
curl -X POST http://127.0.0.1:8000/data/evaluations/export/csv \
  -H 'Content-Type: application/json' \
  -d '{
    "roots": ["s3://satgame-data/runs/demo/jobs"],
    "storage": {
      "backend": "minio",
      "s3": {
        "endpoint_url": "http://192.168.99.242:9000",
        "access_key_id": "minioadmin",
        "secret_access_key": "minioadmin"
      }
    },
    "query": {
      "from": "evaluation_steps",
      "select": [
        "job_id",
        "episode",
        "step",
        "reward",
        {"expr": "info.phase", "alias": "phase"},
        {"expr": "info.agent_observations.red_0", "alias": "red_0_obs"}
      ],
      "where": [
        {"expr": "episode", "op": "=", "value": 1},
        {"expr": "step", "op": "<=", "value": 50}
      ],
      "order_by": [
        {"expr": "step", "direction": "asc"}
      ]
    },
    "output": {
      "path": "s3://satgame-data/exports/job-step-slice.csv",
      "compression": "gzip"
    }
  }'
```

`query` 字段说明：

- `query.from`
  必填。当前支持 `evaluation_records` 和 `evaluation_steps`
- `query.select`
  必填。非空数组；每项可以是字符串字段名，或 `{expr, alias, agg}` 对象
- `query.where`
  可选。行级过滤条件数组
- `query.group_by`
  可选。分组字段数组
- `query.having`
  可选。聚合后过滤；只有在 `group_by` 或聚合 `select` 存在时可用
- `query.order_by`
  可选。排序字段数组，每项形如 `{expr, direction}`
- `query.offset` / `query.limit`
  可选。分页切片

表达式规则：

- 使用点号访问嵌套字段，例如 `metrics.win_rate`
- step 级数据可访问 `info.phase`、`info.agent_observations.red_0`
- 当前不支持 `select: ["*"]`，需要显式列出要导出的字段

支持的过滤操作符：

- `=`, `==`, `!=`
- `>`, `>=`, `<`, `<=`
- `in`, `not_in`
- `contains`, `startswith`, `endswith`
- `is_null`, `is_not_null`

支持的聚合函数：

- `count`
- `sum`
- `avg`
- `min`
- `max`

`output` 字段说明：

- `output.path`
  必填。可以是本地路径，也可以是 `s3://bucket/key`
- `output.compression`
  可选。当前支持空值或 `gzip`

返回重点字段：

- `data.dataset`
  实际导出的数据集类型
- `data.columns`
  CSV 列顺序
- `data.row_count`
  本次写入的行数
- `data.total_rows`
  查询完成后的总行数，尚未应用 `offset/limit` 前的数量
- `data.output.path`
  最终输出位置；如果写到对象存储，这里返回上传后的 `s3://...`

说明：

- 这个接口返回的是“导出任务结果摘要”，不是 CSV 文件流本身
- 如果只想在前端预览列表，请优先使用 `/data/evaluations/query`
- 如果要下载原始 step trace 文件，继续使用 `/data/evaluations/step-trace/download`

### 5.18 `POST /data/evaluations/detail`

用途：读取某条已有评估数据的完整明细，可选附带 step trace 预览。

本地目录示例：

```bash
curl -X POST http://127.0.0.1:8000/data/evaluations/detail \
  -H 'Content-Type: application/json' \
  -d '{
    "path": "/workspace/RayRL_2/HT-EXP/examples/stable_v2_demo/artifacts/exported/jobs/45917c55e09c4ec2b59dcf04e4f9184e/train_and_evaluate",
    "step_trace": {
      "episode": 1,
      "start_step": 0,
      "end_step": 10,
      "limit": 50
    }
  }'
```

对象存储示例：

```json
{
  "path": "s3://satgame-data/runs/demo/jobs/job-001/evaluate/artifact_index.json",
  "storage": {
    "backend": "minio",
    "s3": {
      "endpoint_url": "http://192.168.99.242:9000",
      "access_key_id": "minioadmin",
      "secret_access_key": "minioadmin"
    }
  },
  "include_artifact_index": true,
  "include_evaluation_results": true,
  "step_trace": {
    "episode": 1,
    "start_step": 5,
    "end_step": 15,
    "limit": 20
  }
}
```

如果返回里直接包含完整 `artifact_index`、`evaluation_results` 和 step trace 预览，也可以同样使用 gzip 传输压缩：

```bash
curl --compressed -X POST http://127.0.0.1:8000/data/evaluations/detail \
  -H 'Content-Type: application/json' \
  -H 'Accept-Encoding: gzip' \
  -d '{
    "path": "/workspace/RayRL_2/HT-EXP/examples/stable_v2_demo/artifacts/exported/jobs/demo/evaluate",
    "include_artifact_index": true,
    "include_evaluation_results": true,
    "step_trace": {
      "episode": 1,
      "start_step": 0,
      "end_step": 50,
      "limit": 50
    }
  }'
```

请求字段说明：

- `path`
  必填。可以是：
  - 本地任务目录
  - 本地 `artifact_index.json`
  - 本地 `evaluation_results.json`
  - 对象存储上的 `artifact_index.json`
  - 对象存储上的 `evaluation_results.json`
- `storage`
  当 `path` 是对象存储路径时必需
- `include_artifact_index`
  默认 `true`
- `include_evaluation_results`
  默认 `true`
- `step_trace`
  可选，不传则只返回记录明细，不读 step trace 文件

返回重点字段：

- `data.record`
  统一后的记录摘要
- `data.record.artifact_index`
  原始 `artifact_index.json`，仅在启用 `include_artifact_index` 时返回
- `data.record.evaluation_results`
  原始 `evaluation_results.json`，仅在启用 `include_evaluation_results` 时返回
- `data.step_trace`
  仅在请求中带了 `step_trace` 时返回，包含：
  - `total_records`
  - `returned_records`
  - `step_range`
  - `items`

说明：

- 这个接口适合“详情页”和“按范围抽样查看 step 级数据”
- 如果想做复杂统计，建议先取到 `step_trace_path`，再按业务侧需要继续离线处理
- 如果需要拉取完整 step 级原始数据，而不是只看预览，应使用下面的下载接口

### 5.19 `POST /data/evaluations/step-trace/download`

用途：下载原始 step trace 文件流，适合大数据量查询、离线分析或前端按需加载。这个接口不会把 step trace 全量装进一个 JSON 数组里，而是返回流式 `jsonl` 或 `jsonl.gz`。

本地目录示例，下载过滤后的 `jsonl`：

```bash
curl -X POST http://127.0.0.1:8000/data/evaluations/step-trace/download \
  -H 'Content-Type: application/json' \
  -d '{
    "path": "/workspace/RayRL_2/HT-EXP/examples/stable_v2_demo/artifacts/exported/jobs/demo/evaluate",
    "format": "jsonl",
    "episode": 1,
    "start_step": 10,
    "end_step": 30
  }'
```

对象存储示例，下载压缩后的 `jsonl.gz`：

```bash
curl -X POST http://127.0.0.1:8000/data/evaluations/step-trace/download \
  -H 'Content-Type: application/json' \
  -o evaluation_steps.jsonl.gz \
  -d '{
    "path": "s3://satgame-data/runs/demo/jobs/job-001/evaluate/artifact_index.json",
    "storage": {
      "backend": "minio",
      "s3": {
        "endpoint_url": "http://192.168.99.242:9000",
        "access_key_id": "minioadmin",
        "secret_access_key": "minioadmin"
      }
    },
    "format": "jsonl.gz",
    "episode": 1,
    "start_step": 0,
    "end_step": 200,
    "limit": 5000,
    "filename": "job-001-episode-1.jsonl.gz"
  }'
```

请求字段说明：

- `path`
  必填。用法与 `POST /data/evaluations/detail` 一致
- `storage`
  当 `path` 是对象存储路径时必需
- `format`
  可选，支持 `jsonl`、`jsonl.gz`，默认 `jsonl.gz`
- `episode`
  可选，按 episode 过滤
- `start_step` / `end_step`
  可选，按 step 区间过滤
- `limit`
  可选，最多返回多少条记录
- `filename`
  可选，自定义下载文件名；不传则自动生成

返回说明：

- `format=jsonl`
  响应类型为 `application/x-ndjson`
- `format=jsonl.gz`
  响应类型为 `application/gzip`
- 两种模式都会返回 `Content-Disposition`，便于浏览器或前端直接保存

说明：

- 这个接口适合大规模 step 级数据导出
- 相比 `POST /data/evaluations/detail`，它不会在服务端把记录先拼成一个大 JSON 数组
- 推荐前端列表页先用 `query`，详情页先用 `detail` 预览，大数据下载再用这个接口

## 6. 推荐的完整训练 JSON

下面给一个更接近当前多卫星图环境配置文件的完整训练样例，可直接改路径后用于 HTTP 调用。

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
    "agents": {},
    "use_compute_graph_proxy": true,
    "initial_state_mode": "fixed",
    "max_episode_steps": 4,
    "dt": 120.0,
    "num_red": 2,
    "num_blue": 2,
    "have_sun": false,
    "simulation_backend": {
      "module": "src.envs.satellite_backends",
      "class": "OrbitalMechanicsSimulationBackend"
    },
    "red_satellite": {
      "dry_mass_kg": 10.0,
      "actuators": [
        {
          "id": "thruster_main",
          "type": "thruster",
          "max_thrust_n": 0.1
        }
      ]
    },
    "blue_satellite": {
      "dry_mass_kg": 10.0,
      "actuators": [
        {
          "id": "thruster_main",
          "type": "thruster",
          "max_thrust_n": 0.1
        }
      ]
    },
    "orbital_config": {
      "orbit_type": "rv",
      "time": "2026-01-01 12:00:00",
      "time_unit": "s",
      "J2": { "enabled": false },
      "J3": { "enabled": false },
      "drag": {
        "enabled": false,
        "C_D": 2.2,
        "A_over_m": 0.01,
        "rho0": 1.225
      },
      "radiation": {
        "enabled": false,
        "C_R": 1.5,
        "A_over_m": 0.01,
        "Wdivc_s": 4.56e-6,
        "star_position_function": "sun_position"
      },
      "thrust": {
        "enabled": false,
        "ax": 0.0,
        "ay": 0.0,
        "az": 0.0
      },
      "third_body": []
    }
  },
  "training": {
    "module": "src.impl.rllib_rl",
    "name": "RLlibRL",
    "algorithm": "PPO",
    "framework": "torch",
    "total_timesteps": 64,
    "n_envs": 2,
    "n_steps": 8,
    "batch_size": 16,
    "n_epochs": 1,
    "checkpoint_dir": "./checkpoints/http_satellite_graph_demo",
    "tensorboard_log": null,
    "rllib": {
      "disable_env_checking": true,
      "num_env_runners": 2,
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
  "evaluation": {
    "num_episodes": 2,
    "output_dir": "./evaluation/http_satellite_graph_demo"
  },
  "logging": {
    "level": "INFO",
    "file": "service_framework.log",
    "dir": "./logs"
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

## 7. 常见问题

### 7.1 为什么 `POST /train` 返回成功，但本地找不到模型文件？

如果 `ray.address` 是远程集群，并且服务启用了远端同步任务委托，那么训练实际在远端 worker 执行，`checkpoint_path` 指向的是远端机器上的路径。

### 7.2 为什么远程任务要加 `ray.runtime_env.pip`？

因为 `ray://` 只保证连接到远端集群，不保证远端节点已经装好了你当前任务依赖。缺少 `omegaconf`、`torch`、`gymnasium` 这类包时，需要通过 `runtime_env.pip` 补齐，或者在集群镜像里预装。

如果要判断“某个依赖到底该放 `runtime_env`、服务环境还是节点镜像”，见：

- [runtime_env_dependency_guide.md](/workspace/RayRL_2/HT-EXP/docs/runtime_env_dependency_guide.md)

### 7.3 `jobs/submit` 和 `train/async` 有什么区别？

- `jobs/submit` 是统一入口，适合外部系统按 `task` 字段自己组织请求
- `train/async`、`evaluate`、`run`、`train-and-evaluate` 是快捷入口，服务端会自动覆盖对应任务类型

### 7.4 为什么查询 job 成功了，但返回的 `model_path` 是 HTTP 链接？

这是当前 `http_file_server` 存储后端的预期行为。训练和评估先在本地工作目录产出文件，再上传到文件服务；接口最终返回可直接下载的 HTTP URL，避免调用方依赖某台机器上的本地路径。

### 7.5 文件服务接口文档在哪里？

见 [dockers/file_server/README.md](/workspace/RayRL_2/HT-EXP/dockers/file_server/README.md)。其中已经更新了：

- `GET /files/nfs-mounts`
- `POST /files/mount-nfs`
- `POST /files/unmount-nfs`
- 统一成功响应结构
- 结构化错误返回
- `export_path` 的含义和示例

### 7.6 为什么第一个异步请求比后面的慢？

通常是因为服务还没有完成 Ray 连接、detached manager 初始化，或者第一次把当前项目代码包上传到 Ray 集群。

建议：

- 用管理脚本启动，它默认会开启 `RAYRL_WARMUP_ON_START=1`
- 如果是远程 Ray，最好同时传 `--warmup-ray-address ray://host:10001`
- 异步接口只负责尽快返回 `job_id`；真正启动过程请改用 `/jobs/{job_id}` 轮询
