# Ray Jobs API 提交配置文件丢失排查说明

本文记录 2026-04-15 排查到的一个 Ray Jobs API 提交问题：HTTP 服务或 CLI 成功把 job 提交给远端 Ray，但远端 driver 进程启动后立刻失败，报找不到提交配置 JSON。

相关实现：

- [src/service/ray_jobs_api.py](/workspace/HT-EXP/src/service/ray_jobs_api.py)
- [src/service/ray_jobs_entrypoint.py](/workspace/HT-EXP/src/service/ray_jobs_entrypoint.py)
- [src/ray_manager.py](/workspace/HT-EXP/src/ray_manager.py)
- [tests/test_ray_jobs_api_client.py](/workspace/HT-EXP/tests/test_ray_jobs_api_client.py)

## 现象

典型报错长这样：

```text
FileNotFoundError: [Errno 2] No such file or directory: '.cache/ray_jobs_api_submit/<job_id>.json'
```

在服务侧通常会表现为：

- `/evaluate` 或 `/train/async` 提交返回 200，job_id 已生成
- `/jobs/{job_id}` 很快进入 `failed`
- `message` 里能看到 `Job entrypoint command failed`
- 失败发生在 managed actor 真正启动之前

这类错误不是训练逻辑本身失败，而是 Ray Jobs API 的 entrypoint 连提交配置都没读到。

## 根因

Ray Jobs API 提交时，会先把请求配置序列化成一个 JSON 文件，再把 entrypoint 组织成：

```bash
python -m src.service.ray_jobs_entrypoint --job-id <job_id> --config <relative_path>
```

远端 driver 启动后，[src/service/ray_jobs_entrypoint.py](/workspace/HT-EXP/src/service/ray_jobs_entrypoint.py) 会直接按这个相对路径读文件。

这次问题的根因是旧逻辑在“没有显式 workspace `working_dir`”时，把 JSON 写到了：

```text
.cache/ray_jobs_api_submit/<job_id>.json
```

但 `.cache/` 已在仓库的 `.gitignore` 中。Ray 在打包 `working_dir` 时会遵守 `.gitignore`，于是这个 JSON 没有被上传到远端集群。最终远端 entrypoint 可以启动，但读取 `--config .cache/...` 时直接失败。

这次修复后，fallback 路径改成了：

```text
.rayexp/ray_jobs_api_submit/<job_id>.json
```

这个目录默认会进入 Ray 的 `working_dir` 打包，因此远端 driver 可以稳定读到提交配置。

## 为什么会命中这个分支

命中 fallback 路径通常说明当前 prepared config 里没有解析出一个本地 workspace 作为 `runtime_env.working_dir`，也就是 [src/service/ray_jobs_api.py](/workspace/HT-EXP/src/service/ray_jobs_api.py) 的 `_working_dir_local_path()` 返回了 `None`。

常见触发方式：

- 请求配置本身没有 workspace 扩展
- 当前提交是通过项目默认配置补全的，但补全后也没有 workspace `working_dir`
- 使用的是项目级默认后端配置，用户请求里只给了任务参数，没有显式给运行时资源目录

注意，这不代表最终 Ray job 没有 `working_dir`。当前实现里，即使没有实验 workspace，项目源码仍可能通过 repo root 的默认 `working_dir` 打包上传。真正的问题是“提交 JSON 被写到了一个会被打包阶段忽略的路径”。

## 这次修复改了什么

[src/service/ray_jobs_api.py](/workspace/HT-EXP/src/service/ray_jobs_api.py) 里的 `_submission_payload_path()` 现在分两种情况：

1. 如果存在显式 workspace `working_dir`
   把提交 JSON 写到 workspace 内的 `.rayexp/runtime/ray_jobs_api_submit/<job_id>.json`
2. 如果没有显式 workspace `working_dir`
   把提交 JSON 写到 repo 内的 `.rayexp/ray_jobs_api_submit/<job_id>.json`

这样两种路径都位于会被 Ray 打包的目录里。

同时补了一个回归测试：

- [tests/test_ray_jobs_api_client.py](/workspace/HT-EXP/tests/test_ray_jobs_api_client.py)

它专门覆盖“没有 workspace `working_dir` 时，entrypoint 不再引用 `.cache/...`”这个场景。

## 需要注意的配置

### 1. 哪些配置会让请求走 Ray Jobs API

[src/service/ray_job_manager.py](/workspace/HT-EXP/src/service/ray_job_manager.py) 的判定规则大致是：

- `ray.address` 以 `ray://` 开头
- 或 `ray.job_submission_backend: jobs_api`
- 或 `ray.submission_backend: jobs_api`
- 或 `ray.use_jobs_api: true`
- 或显式给了 `jobs_api_url` / `dashboard_url` / `dashboard_host`

只要命中这些条件，提交就会走 `RayJobsAPIClient`，也就会经过上面的“先落盘 JSON，再由 entrypoint 读取”的路径。

### 2. 项目默认配置会自动合并

如果 HTTP 服务是结合项目使用的，比如：

- 启动服务时带 `RAYEXP_PROJECT_DIR`
- 请求 payload 带 `project_dir`
- 项目本身是 `http_project_demo`

那么 [src/http_service.py](/workspace/HT-EXP/src/http_service.py) 会把项目里的默认后端配置合并进请求配置。也就是说，哪怕请求体里没写完整 Ray 配置，最终生效的配置仍可能来自：

- [examples/http_project_demo/.rayexp/project.yaml](/workspace/HT-EXP/examples/http_project_demo/.rayexp/project.yaml)

排查时不要只看请求 JSON，还要看项目默认配置。

### 3. `jobs_api_py_executable` 必须是远端 driver 真正存在的 Python

如果用了 Ray Jobs API，entrypoint 是在远端集群里执行的，不是本地环境执行的。因此：

- `ray.jobs_api_py_executable` 必须存在于远端 head / driver 容器
- 本地 conda 环境名能用，不代表远端也能用

这个值不对时，报错会变成“entrypoint 启动失败”或找不到解释器，而不是本文这个配置文件缺失问题。

### 4. `dashboard_url` / `jobs_api_url` 影响提交目标

`RayJobsAPIClient` 会按以下信息推导 Ray dashboard：

- `ray.jobs_api_url`
- `ray.dashboard_url`
- `ray.local.jobs_api_url`
- `ray.local.dashboard_url`
- `ray.address` + `dashboard_host/dashboard_port`

如果这里配错，可能会把 job 提交到错误集群，或者提交成功但查询的是另一个 dashboard。

### 5. `working_dir` 打包会受 `.gitignore` 和 excludes 影响

这是这次问题最关键的坑。

需要特别记住：

- Ray 打包本地目录时会考虑 `.gitignore`
- 代码里也会给 repo root 增加默认 excludes
- 你自己配置的 `ray.runtime_env.excludes` 也会继续过滤文件

所以不要把“运行时必须存在的文件”写进一个会被忽略的目录，比如：

- `.cache/`
- 你自定义 excludes 里的目录
- 被 `.gitignore` 排除但又希望远端运行时读取的目录

如果某个文件必须被远端 driver 或 worker 读取，应该把它放在一个明确会进入 `working_dir` 的位置。

### 6. 自定义 excludes 时不要误伤 `.rayexp/ray_jobs_api_submit/`

修复后 fallback 路径在：

```text
.rayexp/ray_jobs_api_submit/
```

如果后续有人在：

- `.gitignore`
- `ray.runtime_env.excludes`
- 远端 workspace 打包规则

里把 `.rayexp/` 或其子目录排除了，就可能重新引入同类问题。

## 推荐排查顺序

遇到 Ray Jobs API job 很快失败时，建议按下面顺序看：

1. 看 `/jobs/{job_id}` 的 `message` 和 `error`
2. 看 Ray dashboard 上这个 job 的 logs
3. 确认 entrypoint 里的 `--config <path>` 指向哪个相对路径
4. 判断这个路径是否位于会被打包的 `working_dir` 内
5. 检查该路径是否被 `.gitignore` 或 `runtime_env.excludes` 过滤
6. 再检查远端 `jobs_api_py_executable`、dashboard 地址、依赖环境

如果报错里出现：

- `FileNotFoundError`
- 路径是 `.cache/...`
- 失败位置在 `ray_jobs_entrypoint.py`

优先怀疑提交 JSON 没进入 Ray runtime bundle，而不是怀疑训练代码。

## 这次的实际验证

本次修复后，已完成一轮真实验证：

- 本地启动 HTTP 服务
- 服务绑定项目默认配置 `http_project_demo`
- 使用项目默认远端 Ray：`ray://192.168.99.242:10001`
- 提交 [others/error_json_modify.json](/workspace/HT-EXP/others/error_json_modify.json) 作为基础请求
- 实际 job `a77a0a89dfbd44eda1c062e86f5600ae` 状态从 `submitted -> running -> succeeded`

这说明修复点命中了根因，不再复现 `.cache/ray_jobs_api_submit/<job_id>.json` 缺失问题。
