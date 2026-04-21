# 仿真环境与任务拆分

## 1. 目标

新版稳定版本需要在配置和设计层面明确分离：

- 仿真环境
- 任务定义

## 2. 为什么必须拆

因为一个仿真环境可以支持多个任务。

例如同一套卫星轨道仿真能力，可以承载：

- 追击任务
- 规避任务
- 编队任务
- 巡检任务

若继续把任务写进环境配置本体，后续扩展会越来越耦合。

## 3. 职责划分

### 3.1 仿真环境

负责：

- 世界状态演化
- 动力学与传播
- 时间推进
- 实体与组件装配
- 物理约束

### 3.2 任务定义

负责：

- 目标
- 奖励
- 终止
- 任务视角观测
- 动作解释
- 任务指标

## 4. 配置层建议

建议目录拆成：

- `configs/simulations/`
- `configs/environments/`
- `configs/tasks/`

实验配置中同时选择：

- `environment`
- `task`
- `algorithm`

推荐的配置语义：

- `environment` 是必选层，定义环境入口
- `simulation` 是可选层，只在环境依赖底层仿真时出现
- `simulation_ref` 用于从 `configs/simulations/` 引用独立仿真模块
- 环境入口只能来自 `environment.module/class`
- `simulation` 不再允许承担环境入口语义

自包含环境示例：

```yaml
name: demo_counter_env

environment:
  module: demo_ext.demo_env
  class: DemoCounterEnv
  max_episode_steps: 4
```

仿真驱动环境示例：

```yaml
name: satellite_1v1_step_trace_env

environment:
  module: src.envs.ob_gym_multi_satellite
  class: MultiAgentOrbitalSatelliteGraphEnv
  training_agent_key: red_0
  multi_agent_env: true

simulation_ref: satellite_1v1_step_trace_simulation
```

## 5. 当前执行桥接关系

- 当前执行链路仍会把：
  - 环境配置
  - 可选仿真配置
  - 任务配置

装配成底层执行器可以接受的提交载荷。

但桥接层只负责装配，不再兜底推断环境入口。也就是说：

- 缺少 `environment.module/class` 时，配置应直接视为无效
- 即使 `simulation` 里写了 `module/class`，也不会再被当成环境入口使用
