# 测试套件整理与执行说明

本文档对应当前仓库的自动化测试整理结果，以及默认的一键执行入口。

## 当前测试边界

自动化测试默认只覆盖 [tests](/workspace/HT-EXP/tests) 下符合 `test_*.py` 命名的文件。

当前 `pytest.ini` 约束：

- `testpaths = tests`
- `python_files = test_*.py`

这意味着以下内容不在默认自动化套件中：

- [tests/manual](/workspace/HT-EXP/tests/manual)
  这里是手工验证脚本，命名为 `manual_test_*.py`
- `others/*/tests`
  这些更像外部组件或历史子项目自带测试，不属于当前主仓默认套件

## 本次整理结论

### 不建议删除的

- [tests/rayexp](/workspace/HT-EXP/tests/rayexp)
  虽然目录名还保留旧分层，但它是当前 CLI / project / gateway / service 相关能力的主测试集，不是过时目录
- 顶层 `tests/test_*.py`
  仍然覆盖 HTTP 服务、Ray runtime_env、训练/评估链路、配置模板、卫星环境等核心逻辑

### 需要明确“不是默认自动化”的

- [tests/manual](/workspace/HT-EXP/tests/manual)
  这些不是过时垃圾，但它们不应该混进默认 CI / 日常一键测试
- `others/*/tests`
  默认不纳入主仓回归；如果后续确实要维护，建议迁回 `tests/` 或单独做子项目入口

### 真正过时的是测试入口约定

仓库里之前最容易误导的点是直接写：

```bash
pytest -q
```

这在当前环境里并不稳，因为默认 shell Python 未必装了 `pytest`，实际项目通常在 `marl_ray_310` 环境中运行。

## 一键测试入口

默认命令：

```bash
scripts/run-test-suite
```

它会：

1. 自动进入 `marl_ray_310` conda 环境
2. 按测试文件逐个启动独立 `pytest` 子进程
3. 单个测试文件失败时继续执行后续文件
4. 为每个测试文件生成独立日志和 JUnit XML
5. 最后输出整体汇总

日志目录默认在：

```text
artifacts/test_runs/<UTC timestamp>/
```

其中包含：

- `summary.json`
- `logs/<test-file>.log`
- `junit/<test-file>.xml`
- `basetemp/<test-file>/`

## 查看进度与报告

先找最近一次测试运行目录：

```bash
LATEST_RUN="$(find /workspace/HT-EXP/artifacts/test_runs -mindepth 1 -maxdepth 1 -type d | sort | tail -n 1)"
echo "${LATEST_RUN}"
```

查看当前已经跑到哪些测试文件：

```bash
find "${LATEST_RUN}/logs" -maxdepth 1 -type f | sort
```

持续刷新查看最新进度：

```bash
watch -n 2 "find '${LATEST_RUN}/logs' -maxdepth 1 -type f | sort | tail -20"
```

查看某个测试文件的详细日志：

```bash
sed -n '1,220p' "${LATEST_RUN}/logs/rayexp__test_cli_activation.log"
```

查看整轮汇总：

```bash
cat "${LATEST_RUN}/summary.json"
```

查看 JUnit XML：

```bash
find "${LATEST_RUN}/junit" -maxdepth 1 -type f | sort
```

如果要确认 runner 进程还在不在：

```bash
ps -ef | grep 'src.testing.test_suite_runner' | grep -v grep
```

或：

```bash
ps -ef | grep 'scripts/run-test-suite' | grep -v grep
```

## 为什么这样执行

主要是为了解决测试之间的污染问题。

当前测试里虽然已经有一些清理措施，比如：

- [tests/conftest.py](/workspace/HT-EXP/tests/conftest.py) 会清理 HTTP client cache、Ray 连接和本地 manager

但仍然有不少测试会触碰全局状态，例如：

- 本地 Ray 初始化与关闭
- HTTP 服务缓存
- 远端 Ray 地址相关环境变量
- subprocess 方式测试 shell/CLI

如果把 400+ 个测试都放在单个进程里连续跑，排查失败时很难区分是“代码真坏了”还是“前一个测试残留状态污染了后一个”。

逐文件独立进程的好处是：

- 失败不会中断全量执行
- 进程级状态天然隔离
- `--basetemp` 每个文件单独目录，避免 pytest 临时目录串用
- 日志按文件拆开，定位更直接

## 常用变体

只跑包含某个关键字的用例文件内容：

```bash
scripts/run-test-suite --keyword-expression jobs_api
```

只跑指定文件：

```bash
scripts/run-test-suite --file tests/test_ray_jobs_api_client.py --file tests/test_http_service.py
```

只跑某类 marker：

```bash
scripts/run-test-suite --marker-expression integration
```

把额外参数透传给每个 pytest 子进程：

```bash
scripts/run-test-suite --disable-warnings
```

如果你需要切换环境：

```bash
RAYEXP_TEST_ENV=marl_ray_310 scripts/run-test-suite
```

## 建议

- 日常回归优先跑 `scripts/run-test-suite`
- 只想快速验证单个问题时，再直接用 `conda run -n marl_ray_310 python -m pytest -q <file>`
- 手工验证脚本继续留在 [tests/manual](/workspace/HT-EXP/tests/manual)，不要并入默认自动化入口
