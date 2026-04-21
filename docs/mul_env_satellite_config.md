# 多智能体卫星环境配置说明

本文档用于说明当前多智能体卫星环境的推荐配置方式。

当前建议只区分两层：

- `environment`：强化学习侧看到的环境入口、观测/奖励/捕获语义、wrapper、训练智能体与非训练智能体策略
- `simulation`：底层仿真与传播配置，例如轨道参考、传播后端、卫星组件、时间步长及初始状态采样

这里不再把 `task` 作为卫星环境配置中的必要独立层来讲。历史上有些配置会把 `task` 单独拆出来，但就当前卫星环境实现来说，任务语义大多已经直接体现在 `environment` 字段里，例如：

- `observation_mode`
- `action_mode`
- `R_cap`
- 奖励相关字段
- 成功判定与距离阈值相关字段

所以更实用的理解方式是：

- `simulation` 负责“世界怎么演化”
- `environment` 负责“把这个世界以什么训练接口暴露出来”

## 1. 当前推荐结构

一个卫星项目通常由以下几类配置组成：

1. 仿真配置
2. 环境配置
3. 实验配置

典型示例可参考：

- `examples/stable_v2_demo/configs/simulations/satellite_1v1_step_trace_simulation.yaml`
- `examples/stable_v2_demo/configs/environments/satellite_1v1_step_trace_env.yaml`
- `examples/stable_v2_demo/experiments/train_eval_sensor_only_sparse_lstm_small.yaml`

推荐写法如下。

### 1.1 仿真配置

```yaml
name: satellite_1v1_step_trace_simulation
export_name: satellite_1v1_step_trace_simulation

simulation:
  simulation_backend:
    module: src.envs.satellite_backends
    class: OrbitalMechanicsSimulationBackend
  initial_state_mode: fixed
  max_episode_steps: 24
  dt: 10.0
  R_cap: 900.0
  have_sun: false
  have_fuel_constraint: true
  reference_orbit_radius: 6878.0
  propagation_backend: sequential
  num_red: 1
  num_blue: 1
  red_names: [red_0]
  blue_names: [blue_0]
  red_satellite:
    body_quaternion: [1.0, 0.0, 0.0, 0.0]
    sensors:
      - gyro
      - id: tracking_sensor
        type: tracking_sensor
        fov_deg: 60.0
        enable_sun: false
        enable_noise: false
  blue_satellite:
    sensors: [gyro]
  orbital_config:
    orbit_type: six_elements
    a: 6878.0
    ecc: 0.001
    inc: 28.5
    raan: 15.0
    argp: 5.0
    nu: 40.0
    time: "2026-01-01 12:00:00"
```

### 1.2 环境配置

```yaml
name: satellite_1v1_step_trace_env
export_name: satellite_1v1_step_trace_env

environment:
  module: src.envs.ob_gym_multi_satellite
  class: MultiAgentOrbitalSatelliteGraphEnv
  training_agent_key: red_0
  multi_agent_env: true
  use_compute_graph_proxy: true
simulation_ref: satellite_1v1_step_trace_simulation
```

## 2. `environment` 和 `simulation` 的边界

### 2.1 放在 `simulation` 里的内容

`simulation` 更适合承载以下信息：

- 时间推进参数，例如 `dt`、`max_episode_steps`
- 初始状态生成方式，例如 `initial_state_mode`
- 红蓝双方数量、命名和卫星默认组件
- 轨道参考与传播设置，例如 `reference_orbit_radius`、`orbital_config`
- 传播执行方式，例如 `propagation_backend`
- 物理语义，例如太阳可见性、燃料约束
- 初始随机采样范围，例如距离和速度范围

### 2.2 放在 `environment` 里的内容

`environment` 更适合承载以下信息：

- 环境入口类：`module`、`class`
- 训练使用的 agent：`training_agent_key`
- 多智能体到单智能体训练流的适配方式
- 观测模式与动作解释模式
- 奖励与成功判定
- 蓝方策略配置
- wrapper 配置

### 2.3 为什么不再强调 `task`

当前卫星环境里，很多原先会被理解成“任务层”的概念，实际上已经在环境字段中直接生效。例如：

- `observation_mode`
- `capture_bonus`
- `capture_requires_visibility`
- `capture_relative_speed_threshold`
- `ready_distance_threshold`
- `ready_relative_speed_threshold`
- `distance_milestone_rewards`

因此对当前项目来说，更推荐直接在 `environment` 中维护这些语义，而不是再人为拆一个 `task` 层。

## 3. 关键单位说明

这一节是本文档最重要的补充。多智能体卫星环境里同时存在：

- 相对状态
- 参考轨道绝对状态

两者单位并不一样。

### 3.1 相对状态的单位

环境内部维护的相对状态向量是 6 维：

- 前 3 维：相对位置，单位是 `m`
- 后 3 维：相对速度，单位是 `m/s`

这一点可以从轨道后端的转换逻辑看出来：环境把相对状态传给传播后端之前，会把位置乘 `1e-3` 变成 `km`，把速度乘 `1e-3` 变成 `km/s`。

所以以下字段的单位分别是：

| 字段 | 含义 | 单位 |
| --- | --- | --- |
| `random_red_distance_range` | 红方初始相对位置模长采样范围 | `m` |
| `random_blue_distance_range` | 蓝方初始相对位置模长采样范围 | `m` |
| `random_red_speed_range` | 红方初始相对速度模长采样范围 | `m/s` |
| `random_blue_speed_range` | 蓝方初始相对速度模长采样范围 | `m/s` |
| `random_pair_distance_range` | 红蓝之间初始相对距离约束范围 | `m` |
| `R_cap` | 捕获判定距离阈值 | `m` |
| `red_reward_threshold` | 红方奖励参考距离阈值 | `m` |
| `ready_distance_threshold` | ready 条件的距离阈值 | `m` |
| `capture_relative_speed_threshold` | 捕获时相对速度阈值 | `m/s` |
| `ready_relative_speed_threshold` | ready 条件的相对速度阈值 | `m/s` |
| `dt` | 每一步仿真时间 | `s` |

因此你提到的这一组配置：

```yaml
random_red_distance_range: [0.0, 40.0]
random_blue_distance_range: [950.0, 1100.0]
random_red_speed_range: [0.0, 0.002]
random_blue_speed_range: [0.0, 0.005]
random_pair_distance_range: [950.0, 1100.0]
```

应当理解为：

- 红方初始距离在 `0` 到 `40 m`
- 蓝方初始距离在 `950` 到 `1100 m`
- 红方初始速度在 `0` 到 `0.002 m/s`
- 蓝方初始速度在 `0` 到 `0.005 m/s`
- 红蓝最小配对距离约束在 `950` 到 `1100 m`

### 3.2 参考轨道与轨道根数的单位

参考轨道和轨道传播器相关字段通常按轨道力学常见单位解释：

| 字段 | 含义 | 单位 |
| --- | --- | --- |
| `reference_orbit_radius` | 参考轨道半径 | `km` |
| `reference_orbit_position_km` | 参考轨道位置向量 | `km` |
| `reference_orbit_velocity_km_s` | 参考轨道速度向量 | `km/s` |
| `orbital_config.a` | 半长轴 | 默认 `km` |
| `orbital_config.inc` | 轨道倾角 | `deg` |
| `orbital_config.raan` | 升交点赤经 | `deg` |
| `orbital_config.argp` | 近地点幅角 | `deg` |
| `orbital_config.nu` | 真近点角 | `deg` |

### 3.3 太阳与角度相关字段

| 字段 | 含义 | 单位 |
| --- | --- | --- |
| `sun_visibility_angle` | 太阳可见性阈值角 | `rad` |
| `n` | 简化太阳模型角速度 | `rad/s` |
| 传感器里的 `fov_deg` | 视场角 | `deg` |

## 4. 随机初始状态字段如何生效

随机初始状态模式下：

- 红方先按 `random_red_distance_range` 和 `random_red_speed_range` 独立采样
- 蓝方再按 `random_blue_distance_range` 和 `random_blue_speed_range` 采样
- 采样后再检查蓝方到所有红方的最小距离是否落入 `random_pair_distance_range`
- 如果不满足，就重新采样蓝方，直到满足约束或达到重试上限

所以这几个范围不是重复字段，而是分工不同：

- `random_red_distance_range` / `random_blue_distance_range`
  控制各自相对原点的分布
- `random_pair_distance_range`
  控制红蓝之间的相对距离关系

## 5. wrapper 仍然属于环境层

如果要给卫星环境加 wrapper，例如观测噪声、项目自定义 wrapper，应放在 `environment.wrappers` 下。

示例：

```yaml
environment:
  module: src.envs.ob_gym_multi_satellite
  class: MultiAgentOrbitalSatelliteGraphEnv
  training_agent_key: red_0
  multi_agent_env: true
  use_compute_graph_proxy: true
  wrappers:
    - module: src.envs.wrappers
      name: ObservationNoiseWrapper
      distribution: gaussian
      mode: multiplicative
      scale: 0.02
      seed: 20260410
simulation_ref: satellite_1v1_step_trace_simulation
```

说明：

- wrapper 改的是训练侧拿到的环境接口
- 它不改变底层轨道传播器本身
- 因此它应归到 `environment`，而不是 `simulation`

## 6. 蓝方策略也属于环境层

蓝方策略模块的职责是驱动非训练智能体，因此也更适合归到 `environment`。

典型写法是：

```yaml
environment:
  module: src.envs.ob_gym_multi_satellite
  class: MultiAgentOrbitalSatelliteGraphEnv
  training_agent_key: red_0
  multi_agent_env: true
  agents:
    blue_0:
      policy:
        module: demo_ext.blue_policies
        class: RandomImpulseBluePolicy
        kwargs:
          impulse_prob: 0.15
          delta_v_scale: 0.4
```

这里的设计重点是：

- `module` / `class` 负责策略实现替换
- `kwargs` 负责具体参数

## 7. 推荐理解方式

如果你现在维护卫星项目配置，建议按下面的原则执行：

1. 不必再额外拆一个 `task` 配置来承载任务语义。
2. 传播、轨道、卫星组件、初始状态采样放进 `simulation`。
3. 训练接口、观测、奖励、蓝方策略、wrapper 放进 `environment`。
4. 距离类随机范围默认按 `m` 理解，速度类随机范围默认按 `m/s` 理解。
5. 参考轨道和轨道根数字段按 `km` / `km/s` / `deg` 的轨道力学常用单位理解。

## 8. 与现有代码的一致性说明

本文档基于当前实现整理，关键依据包括：

- `src/envs/ob_gym_multi_satellite.py`
- `src/envs/satellite_backends.py`

其中最容易混淆的一点是：

- 环境维护的相对状态是 `m` / `m/s`
- 后端传播时会转换成 `km` / `km/s`

所以在写随机初始状态范围时，不要把它误写成 `km` 或 `km/s`。

## 9. 为什么有些速度范围看起来很小

这一点很容易误解。

例如下面这组配置：

```yaml
random_red_distance_range: [0.0, 40.0]
random_blue_distance_range: [950.0, 1100.0]
random_red_speed_range: [0.0, 0.002]
random_blue_speed_range: [0.0, 0.005]
random_pair_distance_range: [950.0, 1100.0]
```

如果把它误解为“卫星轨道速度”，那当然会显得极不合理，因为真实轨道速度通常是 `km/s` 量级。

但当前环境里这些字段描述的不是绝对轨道速度，而是：

- 相对于参考轨道的相对位置
- 相对于参考轨道的相对速度

因此它表达的是“目标构型附近的相对运动强度”，不是“卫星绕地飞行的绝对速度”。

### 9.1 为什么这种小速度有时是合理的

当任务场景是：

- 近距离交会
- 编队附近机动
- 捕获前的末端逼近
- 强调控制策略而不是自然漂移

那么毫米每秒到厘米每秒量级的初始相对速度是可以理解的，因为它表示：

- 初始构型比较平稳
- 自然漂移很弱
- 主要由 agent 的动作来决定追逃结果

而当前环境中的动作能力通常明显大于这个初始漂移量级，所以这样的初始化会让“控制”成为主导因素。

### 9.2 为什么这种小速度有时又不合适

如果你的目标是：

- 做明显的追逃对抗
- 观察更强的闭合速度效应
- 让自然相对运动本身更有存在感
- 减少“几乎静止开局”的感觉

那这组速度通常会偏小。

例如总仿真时长如果只有几分钟，那么 `0.002 ~ 0.005 m/s` 的相对速度只会带来亚米到米级的自然漂移，这种量级往往很难主导任务走势。

因此是否“合理”，取决于你想模拟的是哪一类任务，而不是简单看数值本身大小。

## 10. 不同任务类型的推荐初始化量级

下面给的是经验型推荐区间，目的是帮助快速起步，不是硬性标准。

### 10.1 末端捕获 / 近距离交会

特点：

- 初始距离较近
- 更强调传感器、控制和末端逼近
- 希望自然漂移较弱

推荐量级：

```yaml
random_red_distance_range: [0.0, 100.0]
random_blue_distance_range: [500.0, 2000.0]
random_red_speed_range: [0.0, 0.01]
random_blue_speed_range: [0.0, 0.05]
random_pair_distance_range: [500.0, 2000.0]
R_cap: 300.0 ~ 1500.0
```

适用理解：

- 这是“已经接近到任务末段”的配置
- 初始相对速度可以比较小
- 控制能力通常比自然漂移更重要

### 10.2 稀疏奖励追击 / 中距离博弈

特点：

- 初始距离在公里级附近
- 既要有控制作用，也要有一定的自然相对运动
- 更适合训练追击策略

推荐量级：

```yaml
random_red_distance_range: [0.0, 300.0]
random_blue_distance_range: [1000.0, 5000.0]
random_red_speed_range: [0.0, 0.05]
random_blue_speed_range: [0.0, 0.2]
random_pair_distance_range: [1000.0, 5000.0]
R_cap: 500.0 ~ 3000.0
```

适用理解：

- 这是比较通用的追逃训练区间
- 不会过分接近“静止开局”
- 也不会大到让控制完全被初始速度掩盖

### 10.3 强对抗追逃 / 高机动场景

特点：

- 初始相对运动更明显
- 追逃双方都有较强机动
- 更容易出现快速接近、快速脱离

推荐量级：

```yaml
random_red_distance_range: [0.0, 500.0]
random_blue_distance_range: [2000.0, 10000.0]
random_red_speed_range: [0.0, 0.2]
random_blue_speed_range: [0.0, 1.0]
random_pair_distance_range: [2000.0, 10000.0]
R_cap: 1000.0 ~ 5000.0
```

适用理解：

- 更强调相对速度和机动博弈
- 训练会更难，分布也更散
- 如果奖励设计太弱，可能会让任务变得不稳定

### 10.4 接近静止的观测/控制验证场景

特点：

- 主要是 smoke test、观测链路验证、step trace 验证
- 不追求真实追逃难度
- 希望问题尽量可控、可复现

推荐量级：

```yaml
random_red_distance_range: [0.0, 50.0]
random_blue_distance_range: [500.0, 1500.0]
random_red_speed_range: [0.0, 0.005]
random_blue_speed_range: [0.0, 0.02]
random_pair_distance_range: [500.0, 1500.0]
```

适用理解：

- 这类配置的重点不是“物理 realism”
- 而是让训练/评估/可视化链路更容易稳定复现

## 11. 如何判断当前参数是否偏小或偏大

实践里最有用的判断方式不是只看单个参数，而是看三个量级是否匹配：

1. 初始距离量级
2. 初始相对速度量级
3. 每步可施加的 `delta-v` 量级

如果出现以下情况，通常说明初始化速度偏小：

- 总仿真时长内自然漂移几乎可以忽略
- 开局完全靠动作推动，环境自身动力学存在感很弱
- 蓝方即使“不动策略”，轨迹也几乎不变

如果出现以下情况，通常说明初始化速度偏大：

- 不动作时目标很快脱离或快速逼近
- 训练早期 reward 方差极大
- 控制动作对结果影响被初始相对运动淹没

一个实用经验是：

- 先估算 `初始相对速度 × 总仿真时长`
- 再和 `初始距离`、`R_cap`、`每步最大 delta-v` 做对比

如果这个漂移量级远小于 `R_cap`，那它通常是“控制主导型”任务。

如果这个漂移量级已经接近或超过 `R_cap`，那自然相对运动就已经足够强，会显著影响任务难度。

## 12. 推荐使用方式

为了避免后续忘记“为什么这组参数这样写”，建议在项目配置时遵循下面的做法：

1. 先明确当前任务属于“末端捕获”“通用追逃”“高机动对抗”还是“链路验证”。
2. 再根据该类型选择初始化距离和速度范围。
3. 最后检查它和 `dt`、`max_episode_steps`、`R_cap`、卫星可用 `delta-v` 是否量级匹配。

如果你只是想快速判断一组数值是否可能太小，可以优先问自己两个问题：

1. 在整个 episode 内，自然漂移一共能带来多少米的位移？
2. 这个位移相比 `R_cap` 和每步动作能力，是不是几乎可以忽略？

如果答案是“几乎可以忽略”，那它通常就不是“现实轨道追逃”风格，而是“近静止、控制主导”的任务设定。
