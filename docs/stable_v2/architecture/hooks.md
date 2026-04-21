# Hook 架构设计

## 1. 目标

Hook 机制用于为训练、评估、artifact 和任务状态变化提供通用扩展点。

当前阶段的重点是先定义稳定接口，而不是一次做完整系统。

## 2. 三个核心对象

- `Event`
  标准事件
- `HookSpec`
  事件匹配与动作定义
- `HookExecutor`
  具体执行方式

## 3. 第一阶段建议事件

- `job_submitted`
- `job_started`
- `job_status_changed`
- `train_iteration_completed`
- `evaluate_step`
- `evaluate_episode_completed`
- `artifact_persisted`
- `job_completed`
- `job_failed`

## 4. 第一阶段建议执行器

- Python callable
- HTTP callback
- 组件执行器
  使用 `module + name` 形式加载 Python 组件，对事件做变换或副作用处理

## 5. 失败隔离

默认原则：

- Hook 失败不拖垮主任务
- 失败写日志和事件
- 后续再增加强约束 Hook 模式

## 6. 当前已落地的最小能力

- `HookService` 支持两类 executor
  - 直接传 Python callable
  - 传组件配置 `{module, name, ...}`，运行时通过组件加载器执行
- Hook 可以返回事件变换结果
  - 返回 `{"event": ...}` 表示整体替换事件
  - 返回 `{"merge": ...}` 表示把结果深度合并回当前事件
- 评估 step trace 已接入 hook
  - 事件名使用 `evaluate_step` / `train_step` / `run_step` 这一类 step 事件
  - hook 在 step JSONL 落盘前执行，适合做坐标系转换、字段裁剪、附加派生量

## 7. step trace 示例

```yaml
evaluation:
  step_trace:
    enabled: true
    include_info: true
    hooks:
      - name: quat_to_axes
        executor:
          module: src.hooks.step_trace_hooks
          name: quaternion_body_axes_hook
```

这个 hook 会尝试从 step `info` 或环境配置里的卫星姿态配置中解析四元数，并把本体系三轴在参考系下的方向写回到 step payload 中。
