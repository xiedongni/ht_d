# 蓝方策略模块说明

本文档说明当前项目里“蓝方策略模块化”的设计，以及 `examples/stable_v2_demo` 里当前已经实现的蓝方策略集合。

相关入口：

- 教程入口：[`../http_satellite_training_evaluation_data_tutorial.md`](../http_satellite_training_evaluation_data_tutorial.md)
- 策略实现：[`../../examples/stable_v2_demo/src/demo_ext/blue_policies.py`](../../examples/stable_v2_demo/src/demo_ext/blue_policies.py)
- 策略配置：[`../../examples/stable_v2_demo/configs/blue_policies/satellite_greedy_impulse_v1.yaml`](../../examples/stable_v2_demo/configs/blue_policies/satellite_greedy_impulse_v1.yaml)
- 策略配置：[`../../examples/stable_v2_demo/configs/blue_policies/satellite_random_impulse_v1.yaml`](../../examples/stable_v2_demo/configs/blue_policies/satellite_random_impulse_v1.yaml)
- 策略 sweep：[`../../examples/stable_v2_demo/experiments/eval_default_blue_policy_sweep.yaml`](../../examples/stable_v2_demo/experiments/eval_default_blue_policy_sweep.yaml)
- sweep 结果：[`../eval_default_blue_policy_sweep_results_20260412.md`](../eval_default_blue_policy_sweep_results_20260412.md)
- 展开逻辑：[`../../src/application/services/blue_policy_service.py`](../../src/application/services/blue_policy_service.py)
- 运行时包装：[`../../src/impl/basic_policy.py`](../../src/impl/basic_policy.py)

当前样例项目内置的蓝方策略配置有 8 个：

- `satellite_greedy_impulse_v1`
- `satellite_random_impulse_v1`
- `satellite_hold_v1`
- `satellite_tangential_escape_v1`
- `satellite_zigzag_escape_v1`
- `satellite_velocity_aware_escape_v1`
- `satellite_distance_switch_v1`
- `satellite_greedy_tangential_mixture_v1`

## 1. 设计目标

当前设计的目标是把蓝方策略从环境内部硬编码中拆出来，改成独立模块：

- 环境负责提供观测、动作空间和蓝方 agent 名称
- 蓝方策略负责根据观测生成动作
- 实验负责选择“这次运行要挂哪一个蓝方策略”

这样做的直接好处是：

- 切换蓝方策略时不需要改环境定义
- 可以在同一套环境和任务上快速对比不同蓝方启发式策略
- sweep 可以直接作用在蓝方策略参数上
- 项目可以在 `src/` 中自行新增策略实现，而不必修改框架环境代码

## 2. 配置结构

蓝方策略当前分成三层。

第一层是项目源码实现，例如：

- [`../../examples/stable_v2_demo/src/demo_ext/blue_policies.py`](../../examples/stable_v2_demo/src/demo_ext/blue_policies.py)

第二层是蓝方策略模块配置，例如：

- [`../../examples/stable_v2_demo/configs/blue_policies/satellite_greedy_impulse_v1.yaml`](../../examples/stable_v2_demo/configs/blue_policies/satellite_greedy_impulse_v1.yaml)
- [`../../examples/stable_v2_demo/configs/blue_policies/satellite_random_impulse_v1.yaml`](../../examples/stable_v2_demo/configs/blue_policies/satellite_random_impulse_v1.yaml)

第三层是实验文件选择，例如：

- [`../../examples/stable_v2_demo/experiments/train_eval_sensor_only_sparse_lstm.yaml`](../../examples/stable_v2_demo/experiments/train_eval_sensor_only_sparse_lstm.yaml)

实验层的典型写法：

```yaml
experiment:
  environment: satellite_1v1_sensor_only_sparse_env
  blue_policy: satellite_greedy_impulse_v1
```

## 3. 运行时展开过程

实验中的 `experiment.blue_policy` 不会直接下发到运行时。

渲染阶段会经过 [`../../src/application/services/blue_policy_service.py`](../../src/application/services/blue_policy_service.py) 做展开，最终把蓝方策略 materialize 到：

```yaml
submitted_config:
  environment:
    agents:
      blue_0:
        module: src.impl.basic_policy
        class: BasicPolicy
        policy_module: demo_ext.blue_policies
        policy_class: SatelliteGreedyImpulsePolicy
        agent_name: blue_0
        inference_only: true
        parameters:
          action_gain: 1.0
```

关键点：

- 蓝方策略最终统一通过 `src.impl.basic_policy.BasicPolicy` 进入运行时
- `policy_module` 指向项目内真实的策略实现模块
- `policy_class` 或 `policy` 指向具体类或函数
- `parameters` / `params` 会被合并后传给目标策略
- 如果 `policy_module` 来自项目源码，例如 `demo_ext.blue_policies`，实验不要把 `runtime_extensions.workspaces` 清空；否则 HTTP service 和远端运行环境都无法导入该模块，除非它已经被预装

`BasicPolicy` 的职责是：

- 根据 `policy_module` + `policy_class` / `policy` 加载真实策略
- 在预测时自动取出当前 agent 对应的观测
- 把运行时参数转发给目标策略

## 4. 支持的配置字段

当前蓝方策略配置核心字段如下：

```yaml
blue_policy:
  selector:
    side: blue
    mode: all
  module: demo_ext.blue_policies
  class: SatelliteGreedyImpulsePolicy
  inference_only: true
  params:
    action_gain: 1.0
```

字段说明：

- `selector.side`
  当前只支持 `blue`
- `selector.mode`
  当前支持 `all` 和 `names`
- `selector.names`
  当 `mode=names` 时，显式指定要挂载的蓝方 agent 名称列表
- `module`
  策略实现所在 Python 模块
- `class`
  类形式策略入口
- `name`
  函数形式策略入口
- `inference_only`
  当前蓝方策略通常只做推理，不参与训练
- `params` / `parameters`
  传递给策略实现的参数块，渲染时会合并

当前选择器会依赖环境里的 `blue_names` 或 `num_blue` 来解析目标蓝方 agent。

## 5. 已实现策略

当前样例项目已经实现以下几类蓝方策略：

- `SatelliteGreedyImpulsePolicy`
- `satellite_random_impulse_policy`
- `SatelliteHoldImpulsePolicy`
- `SatelliteTangentialEscapePolicy`
- `SatelliteZigZagEscapePolicy`
- `SatelliteVelocityAwareEscapePolicy`
- `SatelliteDistanceSwitchPolicy`
- `SatelliteWeightedMixturePolicy`

其中前四类是基础策略，后四类分别对应“交替机动”“速度感知”“切换策略”“组合策略”。

### 5.1 `SatelliteGreedyImpulsePolicy`

对应文件：

- 配置：[`../../examples/stable_v2_demo/configs/blue_policies/satellite_greedy_impulse_v1.yaml`](../../examples/stable_v2_demo/configs/blue_policies/satellite_greedy_impulse_v1.yaml)
- 实现：[`../../examples/stable_v2_demo/src/demo_ext/blue_policies.py`](../../examples/stable_v2_demo/src/demo_ext/blue_policies.py)

它内部调用的是框架环境里已有的：

- [`../../src/envs/ob_gym_multi_satellite.py`](../../src/envs/ob_gym_multi_satellite.py) 中的 `greedy_B_impulse`

行为特点：

- 输入是当前蓝方观测
- 先从观测里提取相对目标向量和当前步允许的最大速度增量
- 计算“远离目标”的逃逸方向
- 最终输出球坐标动作 `[mag, theta, phi]`

这个策略本质上是一个确定性的逃逸启发式：

- 如果观测为空，输出零动作
- 如果当前步最大推进能力接近零，输出零动作
- 如果相对目标向量不可用，输出零动作
- 否则沿着“背离相对目标”的方向给出最大允许幅值的逃逸脉冲

在项目层又额外包了一层 `action_gain`：

- 当前只缩放动作的第一个分量 `mag`
- 缩放后会裁剪到 `[0.0, 1.0]`
- `theta` 和 `phi` 不变

这意味着你可以只调推进强度，不改方向逻辑。

### 5.2 `satellite_random_impulse_policy`

对应文件：

- 配置：[`../../examples/stable_v2_demo/configs/blue_policies/satellite_random_impulse_v1.yaml`](../../examples/stable_v2_demo/configs/blue_policies/satellite_random_impulse_v1.yaml)
- 实现：[`../../examples/stable_v2_demo/src/demo_ext/blue_policies.py`](../../examples/stable_v2_demo/src/demo_ext/blue_policies.py)

它内部调用的是框架环境里已有的：

- [`../../src/envs/ob_gym_multi_satellite.py`](../../src/envs/ob_gym_multi_satellite.py) 中的 `random_B_impulse`

行为特点：

- 幅值默认取当前步允许的最大脉冲
- `theta` 在 `[-pi/2, pi/2]` 上均匀采样
- `phi` 在 `[0, 2pi]` 上均匀采样
- 最终也输出球坐标动作 `[mag, theta, phi]`

这个策略适合做两类事情：

- 作为更强基线之外的随机对照组
- 在评估时快速切换成随机蓝方，观察训练模型对不同蓝方行为的鲁棒性

项目层同样支持 `action_gain`，作用方式与 greedy 版本相同：

- 只缩放 `mag`
- 裁剪到 `[0.0, 1.0]`

### 5.3 `SatelliteHoldImpulsePolicy`

对应文件：

- 配置：[`../../examples/stable_v2_demo/configs/blue_policies/satellite_hold_v1.yaml`](../../examples/stable_v2_demo/configs/blue_policies/satellite_hold_v1.yaml)
- 实现：[`../../examples/stable_v2_demo/src/demo_ext/blue_policies.py`](../../examples/stable_v2_demo/src/demo_ext/blue_policies.py)

行为特点：

- 永远返回零动作
- 适合作为最弱基线
- 也适合在 `switch` 策略里作为近距离“保守模式”或退化模式

### 5.4 `SatelliteTangentialEscapePolicy`

对应文件：

- 配置：[`../../examples/stable_v2_demo/configs/blue_policies/satellite_tangential_escape_v1.yaml`](../../examples/stable_v2_demo/configs/blue_policies/satellite_tangential_escape_v1.yaml)
- 实现：[`../../examples/stable_v2_demo/src/demo_ext/blue_policies.py`](../../examples/stable_v2_demo/src/demo_ext/blue_policies.py)

行为特点：

- 不直接沿反相对位置方向逃逸
- 而是围绕一个参考轴构造侧向逃逸方向
- `radial_mix` 可以把一部分反相对位置分量混进去，避免完全横向机动
- `direction` 支持固定正向、固定反向、随机和交替

适用场景：

- 想让蓝方表现出更明显的侧向规避
- 想测试红方策略对横向机动目标的适应性

### 5.5 `SatelliteZigZagEscapePolicy`

对应文件：

- 配置：[`../../examples/stable_v2_demo/configs/blue_policies/satellite_zigzag_escape_v1.yaml`](../../examples/stable_v2_demo/configs/blue_policies/satellite_zigzag_escape_v1.yaml)
- 实现：[`../../examples/stable_v2_demo/src/demo_ext/blue_policies.py`](../../examples/stable_v2_demo/src/demo_ext/blue_policies.py)

行为特点：

- 本质上是 `SatelliteTangentialEscapePolicy` 的交替版本
- 每次调用都会反转侧向机动方向
- 可以产生“左右摆动”式的蓝方规避轨迹

适用场景：

- 测试红方对非平滑规避目标的鲁棒性
- 作为比纯随机更结构化、但比 greedy 更难预测的基线

### 5.6 `SatelliteVelocityAwareEscapePolicy`

对应文件：

- 配置：[`../../examples/stable_v2_demo/configs/blue_policies/satellite_velocity_aware_escape_v1.yaml`](../../examples/stable_v2_demo/configs/blue_policies/satellite_velocity_aware_escape_v1.yaml)
- 实现：[`../../examples/stable_v2_demo/src/demo_ext/blue_policies.py`](../../examples/stable_v2_demo/src/demo_ext/blue_policies.py)

行为特点：

- 同时考虑相对位置和相对速度
- 用 `position_weight` 和 `velocity_weight` 控制两部分的权重
- 如果当前观测里没有相对速度信息，会自动退回到 greedy 逃逸

适用场景：

- hybrid 观测环境
- 想让蓝方更关注“正在逼近的方向”而不是只看相对位置

### 5.7 `SatelliteDistanceSwitchPolicy`

对应文件：

- 配置：[`../../examples/stable_v2_demo/configs/blue_policies/satellite_distance_switch_v1.yaml`](../../examples/stable_v2_demo/configs/blue_policies/satellite_distance_switch_v1.yaml)
- 实现：[`../../examples/stable_v2_demo/src/demo_ext/blue_policies.py`](../../examples/stable_v2_demo/src/demo_ext/blue_policies.py)

行为特点：

- 按相对距离切换策略
- `distance_threshold` 以内使用 `near_policy`
- `distance_threshold` 以外使用 `far_policy`

当前实现里，`near_policy` / `far_policy` 支持直接引用基础策略名字，例如：

- `greedy`
- `random`
- `hold`
- `tangential`

适用场景：

- 想让蓝方在远距离先机动拉开角度，近距离再切回确定性逃逸
- 需要明确、可解释的阶段式蓝方行为

### 5.8 `SatelliteWeightedMixturePolicy`

对应文件：

- 配置：[`../../examples/stable_v2_demo/configs/blue_policies/satellite_greedy_tangential_mixture_v1.yaml`](../../examples/stable_v2_demo/configs/blue_policies/satellite_greedy_tangential_mixture_v1.yaml)
- 实现：[`../../examples/stable_v2_demo/src/demo_ext/blue_policies.py`](../../examples/stable_v2_demo/src/demo_ext/blue_policies.py)

行为特点：

- 接受 `components` 列表
- 每个 component 指定 `policy` 和 `weight`
- 先把各 component 的球坐标动作转成笛卡尔向量
- 在笛卡尔空间做加权平均
- 再转换回球坐标动作输出

默认样例是：

- `0.7 * greedy`
- `0.3 * tangential`

适用场景：

- 想要介于两种启发式之间的平滑蓝方行为
- 作为后续更复杂 mixture 策略的最小起点

## 6. `sensor_only` 观测下的支持情况

当前这些策略已经补齐了 `sensor_only` 观测支持，不再局限于 `random` 才能工作。

核心约束是：

- `sensor_only` 观测只提供本体状态和传感器量测
- 当 `valid=0` 时，没有对手真值位置，也没有直接的相对速度
- 因此策略不能再依赖完整 `nearest_state`

当前实现的处理方式在 [`../../examples/stable_v2_demo/src/demo_ext/blue_policies.py`](../../examples/stable_v2_demo/src/demo_ext/blue_policies.py) 里统一做了兼容：

- 对于可见目标，会缓存最近一次有效的相对方向
- 对于短时丢失目标，会尽量复用最近一次有效 track
- 对于长期不可见目标，会按策略类型生成不同的搜索 / 退化方向，而不是一律输出零动作
- `velocity_aware` 在 `sensor_only` 下没有真实相对速度时，会退化为“轨道位置 + 最近方向”的近似启发式

这意味着现在在 `sensor_only` 环境下：

- `greedy`
- `tangential`
- `zigzag`
- `velocity_aware`
- `distance_switch`
- `mixture`

都能输出有区别的非零动作，不会再出现“除了 random 外评估结果几乎完全一致，只因为大家都在打零动作”的问题。

需要注意：

- `sensor_only` 支持的目标是“可运行、可区分、行为合理”
- 它不是把部分可观测问题还原成完整状态观测
- 因此 `sensor_only` 下不同策略的差异主要来自各自的 fallback / search 逻辑，而不是完整相对状态反馈

## 7. 如何检查策略是否生效

推荐先渲染实验：

```bash
rayexp config render experiments/train_eval_sensor_only_sparse_lstm.yaml --view summary
```

建议重点检查：

- `effective_config.blue_policy`
  看实验层是不是正确选择了想要的蓝方策略
- `submitted_config.environment.agents.blue_0.policy_module`
  看运行时是否已经绑定到项目模块
- `submitted_config.environment.agents.blue_0.policy_class`
  或 `policy`
- `submitted_config.environment.agents.blue_0.parameters`
  看参数是否按预期展开

如果只是想换蓝方策略、不改训练模型，可以直接看：

- [`../../examples/stable_v2_demo/experiments/eval_sensor_only_sparse_lstm_random_blue.yaml`](../../examples/stable_v2_demo/experiments/eval_sensor_only_sparse_lstm_random_blue.yaml)
- [`../../examples/stable_v2_demo/experiments/eval_sensor_only_sparse_lstm_tangential_blue.yaml`](../../examples/stable_v2_demo/experiments/eval_sensor_only_sparse_lstm_tangential_blue.yaml)
- [`../../examples/stable_v2_demo/experiments/eval_sensor_only_sparse_lstm_switch_blue.yaml`](../../examples/stable_v2_demo/experiments/eval_sensor_only_sparse_lstm_switch_blue.yaml)

如果要直接比较多种策略，推荐看：

- [`../../examples/stable_v2_demo/experiments/eval_default_blue_policy_sweep.yaml`](../../examples/stable_v2_demo/experiments/eval_default_blue_policy_sweep.yaml)
- [`../eval_default_blue_policy_sweep_results_20260412.md`](../eval_default_blue_policy_sweep_results_20260412.md)

## 8. 如何做蓝方策略 sweep

如果目标是“调同一个蓝方策略自己的参数”，当前 sweep 路径是显式的：

```yaml
experiment:
  sweep:
    blue_policy.params.action_gain:
      kind: values
      values: [0.5, 1.0, 1.5]
```

这意味着 sweep 是作用在实验层的蓝方策略配置上，而不是直接改运行时 `environment.agents.blue_0.parameters`。

如果目标是“比较不同蓝方策略”，而且这些策略的参数结构不一致，推荐直接 sweep `blue_policy_ref`：

```yaml
experiment:
  blue_policy: satellite_greedy_impulse_v1
  sweep:
    blue_policy_ref:
      kind: values
      values:
        - satellite_greedy_impulse_v1
        - satellite_tangential_escape_v1
        - satellite_distance_switch_v1
```

这里的含义是：

- `blue_policy_ref` 会在每个变体里重新加载对应的 `configs/blue_policies/*.yaml`
- 然后再物化成运行时 `environment.agents`
- 不同策略各自的参数块保持独立，不会互相串线

因此推荐规则很简单：

- 比较不同策略：`blue_policy_ref`
- 调某个策略自己的参数：`blue_policy.params.xxx`

推荐优先使用实验层路径，原因是：

- 可读性更好
- 更符合项目化渲染流程
- 渲染后的运行时配置仍然由系统统一生成

## 9. 当前边界

当前蓝方策略模块化有几个明确边界：

- `experiment.blue_policy` 属于项目实验渲染能力
- 更适合 `rayexp run <experiment>` 或 `project_dir + experiment_ref` 这类项目化提交流程
- 如果直接提交原始 HTTP JSON 运行配置，当前仍应传展开后的兼容运行时配置
- `selector.side` 目前只支持 `blue`
- 当前样例只展示了单 blue agent 和 `mode=all` 的使用方式

## 10. 新增策略的推荐方式

推荐步骤：

1. 在项目 `src/` 下新增策略实现模块。
2. 在 `configs/blue_policies/` 下新增对应配置。
3. 在实验文件里用 `experiment.blue_policy` 引用。
4. 先用 `rayexp config render ...` 检查展开结果，再提交运行。

最小模板：

```yaml
name: my_blue_policy_v1

blue_policy:
  selector:
    side: blue
    mode: all
  module: demo_ext.blue_policies
  name: my_blue_policy
  inference_only: true
  params:
    some_param: 1.0
```
