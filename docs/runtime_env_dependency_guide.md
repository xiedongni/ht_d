# Ray `runtime_env` 依赖分层说明

本文说明当前项目中，哪些依赖适合放进 Ray `runtime_env`，哪些必须放到服务端环境、集群镜像或节点系统环境里。

这份文档的目标不是解释 Ray 全部能力，而是回答一个工程问题：

- 某个依赖到底该放在哪一层，才能稳定运行

## 1. 核心结论

`runtime_env` 可以直接设置运行时环境，但它只对 **Ray 启动出来的 task / actor / worker** 生效，不会回头修改已经启动的 HTTP 服务进程，也不能替代节点级系统库安装。

因此在当前项目里，依赖通常分成四层：

1. 服务进程环境
2. Ray `runtime_env`
3. 项目工作目录 / 代码包分发
4. 节点系统环境或基础镜像

## 2. 推荐放置表

| 依赖类型 | 典型示例 | 是否适合放进 `runtime_env` | 推荐放置位置 | 说明 |
| --- | --- | --- | --- | --- |
| 纯 Python 第三方包 | `omegaconf`、`gymnasium`、`numpy`、`pydantic` | 是 | `ray.runtime_env.pip` | 这是 `runtime_env` 最适合处理的场景。 |
| 训练 / 推理框架 Python 包 | `torch`、`ray[rllib]`、`stable-baselines3` | 通常可以，但建议预装 | 小规模试验可用 `runtime_env.pip`，稳定集群建议预装到镜像 | 这类包体积大、安装慢，频繁用 `runtime_env.pip` 会拖慢首次启动。 |
| 项目内 Python 源码 | `src/` 下自定义环境、策略、hook、工具模块 | 是 | `working_dir` 或 `py_modules` | 当前项目里这部分通常由项目目录自动打包分发。 |
| 本地源码形式的第三方 Python 包 | 本地开发的自定义库、未发布到 PyPI 的 package | 是 | `py_modules`，必要时配合 `working_dir` | 适合把源码直接推到远端，而不是走公网安装。 |
| 本地 wheel / requirements bundle | `wheels/*.whl`、本地 `requirements.txt` | 是 | `working_dir` + `runtime_env.pip` | 适合内网或离线场景。 |
| 非 Python 资源文件 | YAML、JSON、模板、模型配置、静态资源 | 否，不靠 `pip` | `working_dir` | 这类文件应作为工作目录资源同步。 |
| 可执行文件 | `exe`、自定义二进制工具、shell helper | 部分支持 | `working_dir` + `env_vars` / 显式路径 | `runtime_env` 只负责分发文件，不负责让系统自动识别可执行依赖链。 |
| 动态库 | `.so`、`.dll`、`.dylib` | 部分支持 | 文件放 `working_dir`，系统搜索路径放 `env_vars`，必要时节点预装 | 是否真正能加载成功，取决于目标节点操作系统和 loader。 |
| Python 解释器级共享库 | `libpython3.10.so.1.0` | 否 | 节点系统环境 / 基础镜像 | 这是节点级问题，`runtime_env` 不能修复。 |
| 系统库 / C++ 运行时 | `glibc`、`libstdc++`、`libgomp`、CUDA runtime | 否 | 节点系统环境 / 容器镜像 | 属于系统层依赖，必须由节点或镜像保证。 |
| GPU 驱动与 CUDA 驱动栈 | NVIDIA driver、CUDA driver、容器 runtime | 否 | 宿主机 / K8s 节点 / 基础镜像 | Ray 只能调度资源，不能安装驱动。 |
| HTTP 服务启动时就要 import 的包 | 服务端 `entry_service.py`、配置解析时依赖的模块 | 否，不能只靠请求里的 `runtime_env` | 服务容器 / 本地 Python 环境 | 请求到达前就会 import，必须提前装好。 |
| detached manager actor 已经启动后的新依赖 | 新加的包、新改的环境变量 | 不可靠 | 重建 actor，必要时重启服务 | `runtime_env` 不会自动热更新到已存在 actor。 |

## 3. 当前主系统中的实际建议

### 3.1 建议放进 `runtime_env` 的内容

优先放这里：

- 请求级新增的 Python 依赖
- 实验专用的本地 Python 包
- 本地 wheelhouse
- 与任务强相关、但不值得预装到整个平台的依赖

常见例子：

- `omegaconf`
- 某个临时实验用的自定义策略库
- 样例项目里的本地扩展 package

### 3.2 建议放进 `working_dir` / `py_modules` 的内容

优先放这里：

- 项目源码
- 自定义环境
- hook 脚本
- 配置模板
- 本地可执行工具
- 本地动态库

常见例子：

- `src/`
- `configs/`
- `examples/`
- 任务需要调用的 `dll` / `exe`

注意：

- 文件能传过去，不等于目标节点一定能运行
- 二进制文件是否可执行，仍取决于目标系统架构、权限和依赖链

### 3.3 必须预装到服务环境的内容

这些内容不要指望请求里的 `runtime_env` 修复：

- HTTP 服务进程启动就会 import 的依赖
- 服务端配置解析所需依赖
- manager actor 初始化前就必须存在的基础包

例如：

- Web 服务本身依赖
- 服务端统一使用的 `ray`、`fastapi`、`uvicorn`
- 项目启动路径立即 import 的核心包

### 3.4 必须预装到节点 / 镜像的内容

这些属于系统级问题：

- `libpython3.10.so.1.0`
- CUDA 驱动
- 编译型包依赖的底层运行库
- 某些第三方二进制依赖的系统共享库

如果这里缺失，通常现象是：

- `runtime_env.pip` 安装失败
- actor 创建失败
- 二进制加载失败
- 同一请求在不同节点表现不一致

## 4. 为什么“配了 `runtime_env` 还是不生效”

常见原因有四类。

### 4.1 依赖在服务进程里先被 import 了

如果错误发生在 HTTP 服务解析请求、加载配置、导入模块的阶段，那么还没提交到 Ray，`runtime_env` 根本没有介入机会。

### 4.2 依赖改动没有作用到已存在的 actor

当前项目里有 detached / 长驻 actor。它们一旦已经按旧的 `runtime_env` 启动起来，后续请求里就算传了新的 `runtime_env`，也不会自动热更新。

这时通常需要：

- 重建 actor
- 或重启服务
- 或显式执行重新装配运行时的管理命令

### 4.3 依赖是系统库，不是 Python 包

例如：

- `libpython3.10.so.1.0`
- CUDA 相关运行库
- `libstdc++`

这类问题必须修节点或镜像，不能只修 `runtime_env.pip`。

### 4.4 依赖太重，首次安装时间过长

例如：

- `torch`
- 大型科学计算包
- 需要编译的包

即便理论上能通过 `runtime_env` 安装，工程上也可能不适合作为默认路径。

## 5. 是否需要重启服务

不是所有情况都需要，但下面这些情况通常需要：

| 场景 | 是否通常需要重启 / 重建 |
| --- | --- |
| 只改了某次请求里的 `runtime_env.pip`，目标是新建 task | 不一定 |
| HTTP 服务自身缺依赖 | 需要 |
| detached manager actor 已经按旧环境启动 | 需要重建 actor，常常伴随重启服务 |
| 节点系统库缺失 | 需要修节点或镜像，服务重启本身无效 |
| 修改 `working_dir` / `py_modules`，但连接是长期持有的 | 视当前实现而定，通常建议 reload |

## 6. 当前项目的推荐决策表

| 场景 | 推荐方案 |
| --- | --- |
| 缺少一个小型 Python 包，如 `omegaconf` | 先用 `runtime_env.pip` |
| 训练任务频繁用到 `torch`、`ray[rllib]` | 预装到集群镜像或节点环境 |
| 需要把本地实验源码推到远端 | 用 `py_modules` 或 `working_dir` |
| 需要把本地 wheel 一起带到远端 | 用 `working_dir` + `runtime_env.pip` |
| 需要携带 `dll` / `exe` / 配置模板 | 用 `working_dir`，必要时配 `env_vars` |
| 报错是共享库缺失 | 去修节点 / 镜像，不要继续堆 `pip` |
| 请求改了依赖，但行为完全没变 | 检查是否命中了已有 actor，需要 reload / restart |

## 7. 对应文档

- HTTP 接口与请求写法：
  [http_api_guide.md](/workspace/RayRL_2/HT-EXP/docs/http_api_guide.md)
- 请求 JSON 字段说明：
  [json_config_reference.md](/workspace/RayRL_2/HT-EXP/docs/json_config_reference.md)
- 项目配置与运行时工作区：
  [guides/projects-and-configuration.md](/workspace/RayRL_2/HT-EXP/docs/guides/projects-and-configuration.md)

## 8. 当前项目可直接复用的配置示例

下面的示例都面向当前 HTTP 服务配置结构，重点是说明：

- 哪些字段该怎么配
- 这些字段分别解决什么问题

### 8.1 只补一个小型 Python 包

适用场景：

- 远端节点没装 `omegaconf`
- 服务端已经能正常启动
- 缺失发生在 Ray 远端任务里，而不是 HTTP 服务进程里

示例：

```json
{
  "config": {
    "ray": {
      "mode": "remote",
      "address": "ray://192.168.99.242:10001",
      "include_default_service_pip": false,
      "auto_required_pip": false,
      "runtime_env": {
        "pip": [
          "omegaconf==2.3.0"
        ]
      }
    }
  }
}
```

说明：

- `runtime_env.pip` 负责把包装到 Ray task / actor 环境里
- `include_default_service_pip: false` 表示不再自动拼接服务默认 pip 依赖
- `auto_required_pip: false` 表示不根据算法和环境再自动补包

如果服务端在提交前就要 import 这个包，那么这份配置仍然不够，必须把依赖装到服务容器本身。

### 8.2 把本地项目代码一起推到远端

适用场景：

- 环境、hook、策略代码在本地项目目录
- 不想把这些代码单独发布成 pip 包

示例：

```json
{
  "config": {
    "ray": {
      "mode": "remote",
      "address": "ray://192.168.99.242:10001"
    },
    "runtime_extensions": {
      "workspaces": [
        {
          "name": "project-src",
          "path": ".",
          "runtime_env": {
            "working_dir": true,
            "py_modules": false
          }
        }
      ]
    }
  }
}
```

说明：

- `working_dir: true` 会把当前工作区整体同步给 Ray
- `py_modules: false` 表示这里按工作目录分发，而不是按 Python module 方式分发
- 适合同时携带源码、配置文件、模板、脚本等资源

如果只想分发 Python 源码，而不想整个目录都上传，可以改成：

```json
{
  "runtime_extensions": {
    "workspaces": [
      {
        "name": "project-src",
        "path": "./src",
        "runtime_env": {
          "working_dir": false,
          "py_modules": true
        }
      }
    ]
  }
}
```

### 8.3 同时携带本地 wheel 和 requirements

适用场景：

- 集群节点不能直接访问公网 PyPI
- 依赖已经在本地准备好

目录示意：

```text
runtime_bundle/
  requirements.txt
  wheels/
    omegaconf-2.3.0-py3-none-any.whl
    my_pkg-0.1.0-py3-none-any.whl
```

示例：

```json
{
  "config": {
    "ray": {
      "mode": "remote",
      "address": "ray://192.168.99.242:10001",
      "include_default_service_pip": false,
      "auto_required_pip": false,
      "runtime_env": {
        "working_dir": "./runtime_bundle",
        "env_vars": {
          "RAY_RUNTIME_ENV_CREATE_WORKING_DIR": "./runtime_bundle"
        },
        "pip": "./runtime_bundle/requirements.txt"
      }
    }
  }
}
```

说明：

- `working_dir` 先把本地 bundle 上传到远端
- `pip` 再从这个 bundle 里的 `requirements.txt` 安装依赖
- 适合离线、半离线或私有制品仓库场景

### 8.4 携带 `dll` / `exe` / `.so` 等二进制文件

适用场景：

- 环境或 hook 需要调用本地工具
- 依赖不是 Python 包，而是二进制文件

示例：

```json
{
  "config": {
    "ray": {
      "mode": "remote",
      "address": "ray://192.168.99.242:10001",
      "runtime_env": {
        "working_dir": "./runtime_bundle",
        "env_vars": {
          "MY_TOOL_HOME": "./runtime_bundle/tools",
          "LD_LIBRARY_PATH": "./runtime_bundle/lib"
        }
      }
    }
  }
}
```

说明：

- 二进制文件不要放进 `pip`
- 应通过 `working_dir` 分发文件，再用 `env_vars` 告诉远端进程去哪里找它们
- 如果目标节点缺少底层系统库，仍然会失败

### 8.5 为什么有时还要配 `disable_train_runtime_env`

适用场景：

- 服务启动时已经完成了一次 Ray 连接和代码同步
- 不想每个训练请求都重复创建运行时环境

示例：

```json
{
  "config": {
    "service": {
      "disable_train_runtime_env": true
    },
    "ray": {
      "mode": "remote",
      "address": "ray://192.168.99.242:10001"
    }
  }
}
```

说明：

- `disable_train_runtime_env: true` 的作用不是“禁用 Ray”
- 它的作用是避免训练任务在远端再次重复声明一套 `runtime_env`
- 当前项目里，如果服务初始化阶段已经把代码包和依赖同步好了，这样能减少首次启动等待

但要注意：

- 如果本次请求确实依赖新的 `working_dir`、`py_modules` 或 `pip`
- 或者依赖已经变化，而常驻 actor 还没重建

那么就不能简单依赖这个开关，需要重新装配运行时，必要时重启服务或重建 actor。

## 9. 当前集群的实际检查结果与部署建议

检查时间：

- `2026-04-07`

检查对象：

- `10.42.0.134` -> 宿主机 `192.168.99.242`
- `10.42.1.44` -> 宿主机 `192.168.99.240`
- `10.42.2.40` -> 宿主机 `192.168.99.241`

实际核对结果：

- 三个 Ray Pod 都存在 `/opt/python31019/lib/libpython3.10.so.1.0`
- 三个节点都能成功执行 `/opt/python31019/bin/python3`
- 当前在线集群里不存在“某个节点缺 `libpython3.10.so.1.0`”的问题

对关键 Python 包的抽样检查结果如下：

| 包 | 当前 Ray Pod 状态 | 建议 |
| --- | --- | --- |
| `ray` | 已安装 | 保持预装 |
| `torch` | 已安装 | 保持预装 |
| `gymnasium` | 已安装 | 保持预装 |
| `omegaconf` | 已安装 | 保持预装 |
| `numpy` | 已安装 | 保持预装 |
| `scipy` | 已安装 | 保持预装 |
| `astropy` | 已安装 | 保持预装 |
| `poliastro` | 已安装 | 保持预装 |
| `redis` | 已安装 | 保持预装 |
| `boto3` | 已安装 | 保持预装 |
| `networkx` | 已安装 | 保持预装 |
| `PyYAML` | 已安装 | 保持预装 |
| `fastapi` | 未安装 | 只需要装在 HTTP 服务容器，不需要装到 Ray worker |
| `uvicorn` | 未安装 | 只需要装在 HTTP 服务容器，不需要装到 Ray worker |
| `stable-baselines3` | 未安装 | 如果要在集群上运行 SB3 训练，再预装；否则可不装 |
| `tensorboard` | 未安装 | 如果需要在远端直接写 TensorBoard 事件文件，建议预装；否则可选 |

### 9.1 Ray 镜像推荐预装清单

这是当前项目建议直接预装到 Ray head / worker 镜像里的“基础运行层”。

#### 必装

- Python `3.10.19`
- `ray==2.54.1`
- `torch==2.9.1`
- `gymnasium==1.2.3`
- `numpy==1.26.4`
- `scipy==1.15.3`
- `omegaconf==2.3.0`
- `hydra-core==1.3.2`
- `networkx==3.4.2`
- `dm-tree==0.1.9`
- `PyYAML==6.0.3`
- `requests==2.32.5`
- `httpx==0.28.1`
- `redis`
- `boto3`
- `botocore`

#### 卫星环境必装

- `astropy==5.3.4`
- `poliastro==0.17.0`
- `astroquery==0.4.11`
- `jplephem==2.23`
- `pyerfa==2.0.1.5`
- `sgp4==2.25`
- `numba==0.63.1`
- `llvmlite==0.46.0`

这些包不建议交给 `runtime_env.pip` 每次临时安装，因为：

- 包体积较大
- 某些版本需要额外的构建或二进制兼容
- 会显著拉长首次任务启动时间

#### 可选

- `stable-baselines3==2.7.1`
- `tensorboard==2.20.0`
- `matplotlib==3.10.8`
- `plotly==5.24.1`
- `pandas==2.3.3`
- `seaborn`

说明：

- 如果 Ray 集群只跑 RLlib 路径，`stable-baselines3` 不必预装
- 如果只需要把结果写成 JSON，不需要在集群内直接产出 TensorBoard 事件文件，那么 `tensorboard` 可以不装
- `matplotlib`、`plotly`、`pandas`、`seaborn` 更偏向分析和离线可视化，不是训练执行的硬依赖

### 9.2 HTTP 服务容器推荐预装清单

HTTP 服务容器建议预装：

- `fastapi`
- `uvicorn`
- `python-multipart`
- `ray`
- `omegaconf`
- `pydantic`
- `requests`
- `httpx`
- `redis`
- `boto3`
- `botocore`
- `PyYAML`

如果服务端本身还要做本地配置渲染、模板查询、step 数据转发或轻量评估，也建议同时装：

- `numpy`
- `gymnasium`
- `networkx`

### 9.3 系统层推荐预装清单

这部分不属于 Python 包，但对集群稳定性很重要。

建议在 Ray 镜像或节点系统中保证：

- `libpython3.10.so.1.0`
- `libstdc++`
- `libgomp`
- `glibc`
- GPU 节点上的 NVIDIA driver / CUDA driver

如果使用 PyTorch CUDA 版本，还需要保证：

- 宿主机驱动版本与容器内 CUDA 用户态兼容
- K8s / KubeRay 的 GPU 资源插件配置正确

### 9.4 部署策略建议

当前项目推荐的做法是：

1. 把 RLlib、卫星仿真、对象存储、Redis 相关核心包都预装到 Ray 镜像
2. 把 HTTP 接口相关包预装到服务容器
3. 把实验专用小包、临时源码、`dll` / `exe` / 模板继续留给 `runtime_env` 或 `working_dir`

这样做的好处是：

- 首次任务提交更快
- 避免每次任务都重新装大包
- 降低节点间环境漂移风险
- 依然保留实验级动态扩展能力
