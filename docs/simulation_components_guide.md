# 仿真组件、环境桥接与使用说明

本文档说明当前卫星仿真组件、强化学习环境和可替换后端之间的关系，重点覆盖：

- 仿真组件有哪些
- 各组件负责什么
- 组件如何接入强化学习环境
- 当前设计如何保持解耦与可替换
- 如何在配置中启用更真实的推进器执行和传感器观测
- 当前已经完成的真实验证和已知限制

## 总体结构

当前卫星环境分成三层：

1. 组件层
   文件：[`src/modules/simulator/satellite_components.py`](/workspace/RayRL_2/HT-EXP/src/modules/simulator/satellite_components.py)
   负责传感器、主推进器、姿控推进器、推进器系统的具体运行时模型。
2. 卫星实体层
   文件：[`src/modules/simulator/satellite.py`](/workspace/RayRL_2/HT-EXP/src/modules/simulator/satellite.py)
   负责把配置解析成统一的卫星对象，并聚合组件模型。
3. 环境/后端适配层
   文件：
   [`src/envs/interfaces.py`](/workspace/RayRL_2/HT-EXP/src/envs/interfaces.py)
   [`src/envs/satellite_backends.py`](/workspace/RayRL_2/HT-EXP/src/envs/satellite_backends.py)
   [`src/envs/ob_gym_multi_satellite.py`](/workspace/RayRL_2/HT-EXP/src/envs/ob_gym_multi_satellite.py)
   负责把卫星实体接到轨道传播后端和强化学习环境。

依赖方向是单向的：

- 环境层依赖抽象协议 `SatelliteHandle`
- 适配层把具体 `Satellite` 封装成协议对象
- 组件层完全不依赖 RL 环境

这意味着 simulator 不是为了当前 RL 环境反向定制的，环境只是这些能力的一个调用方。

## 文件与职责映射

| 文件 | 核心对象 | 职责 |
| --- | --- | --- |
| [`src/modules/simulator/satellite_components.py`](/workspace/RayRL_2/HT-EXP/src/modules/simulator/satellite_components.py) | `TrackingSensorModel`、`MainThrusterModel`、`AttitudeThrusterModel`、`ThrusterSystemModel` | 组件级运行时模型、观测与执行细节 |
| [`src/modules/simulator/satellite.py`](/workspace/RayRL_2/HT-EXP/src/modules/simulator/satellite.py) | `Satellite` | 配置归一化、组件实例化、统一卫星实体接口 |
| [`src/envs/interfaces.py`](/workspace/RayRL_2/HT-EXP/src/envs/interfaces.py) | `SatelliteHandle`、`ComponentAwareSatelliteHandle`、`OrbitalSimulationBackend` | 环境依赖的最小协议和可选扩展协议 |
| [`src/envs/satellite_backends.py`](/workspace/RayRL_2/HT-EXP/src/envs/satellite_backends.py) | `SatelliteModelAdapter`、`OrbitalMechanicsSimulationBackend` | 把现有 simulator 适配到环境协议 |
| [`src/envs/ob_gym_multi_satellite.py`](/workspace/RayRL_2/HT-EXP/src/envs/ob_gym_multi_satellite.py) | `MultiAgentOrbitalSatelliteEnv`、`MultiAgentOrbitalSatelliteGraphEnv` | 奖励、动作解释、观测拼装、多星任务逻辑 |
| [`tests/test_satellite_components.py`](/workspace/RayRL_2/HT-EXP/tests/test_satellite_components.py) | 单元测试 | 组件功能、桥接行为、LSP 回退验证 |

## 组件层

### 传感器

当前已经接入两类传感器模型：

- 基础传感器模型 `SensorModel`
  只保存配置和状态，不做几何观测计算。
- 跟踪传感器模型 `TrackingSensorModel`
  提供 `observe(...)`，支持：
  - 视场约束
  - 太阳干扰开关
  - 角度/距离噪声
  - 最近可见目标提取

核心输入：

- 自身位置 `own_position`
- 自身姿态四元数 `own_quaternion`
- 目标位置集合 `target_positions`
- 可选太阳方向 `sun_direction_inertial`

核心输出：

- 每个目标的观测结果
- 最近可见目标

输出字段的核心语义：

| 字段 | 含义 |
| --- | --- |
| `in_fov` | 是否落在视场内 |
| `valid` | 是否可作为有效测量使用，综合考虑视场与太阳干扰 |
| `range_m` | 测得距离 |
| `azimuth_rad` | 方位角 |
| `elevation_rad` | 俯仰角 |
| `closest_visible_target` | 最近的可见目标，便于环境直接做目标选择 |

### 主推进器

主推进器模型 `MainThrusterModel` 负责：

- 最大推力、当前推力、比冲、燃料效率
- 燃料流量估算
- 摆角约束
- 推力向量和力矩向量计算
- 燃料消耗

支持两种推力方向来源：

- 自身安装方向 + 云台摆角
- 外部给定 `direction_override`

这使得环境可以先给出期望 `dv` 方向，再由推进器层执行。

当前主推进器实现已经覆盖：

- 最大推力上限裁剪
- 比冲和燃料效率下的流量估算
- 油量不足时的工作时长截断
- 推力矢量与力矩计算
- `current_fuel` 到运行时状态、再回写配置的同步

### 姿控推进器

姿控推进器模型 `AttitudeThrusterModel` 负责：

- 额定推力、比冲、燃料效率
- 脉冲最小冲量与持续时间约束
- 连续工作和脉冲工作
- 推力向量、力矩向量和燃料消耗

当前环境还没有把姿控推进器的姿态改变闭环反馈到轨道与传感器姿态，但组件层已经具备：

- 脉冲式开火约束
- 连续工作约束
- 对总力/总力矩的贡献计算
- 独立燃料消耗

### 推进器系统

推进器系统 `ThrusterSystemModel` 负责：

- 接收多台主推/姿控推进器控制指令
- 汇总总力、总力矩、总加速度
- 返回每台发动机的执行详情

核心接口：

- `execute_commands(main_commands=..., attitude_commands=..., mass_kg=...)`

返回内容除了总力、总力矩、总加速度，还包括逐台发动机的执行细节。这样环境、日志系统或后续可视化层都能复用，不需要重新解释底层组件状态。

## 卫星实体层

[`satellite.py`](/workspace/RayRL_2/HT-EXP/src/modules/simulator/satellite.py) 现在不仅保存配置，还会实例化运行时组件：

- `main_thruster_models`
- `attitude_thruster_models`
- `sensor_models`
- `thruster_system`

新增的重要接口：

- `get_total_current_mass_kg()`
  返回干质量 + 当前燃料质量
- `observe_targets(...)`
  调用指定传感器观测目标
- `execute_thruster_commands(...)`
  直接执行推进器控制指令
- `apply_desired_delta_v(...)`
  将期望的 `dv` 向量转换为主推进器执行结果

配置归一化阶段还做了两件关键事情：

1. 把 `spacecraft.dry_mass`、`spacecraft.center_of_mass` 归一化为统一字段
2. 把 `main_engines`、`attitude_engines` 自动补进 `actuators`

因此 simulator 内部面对的是统一结构，而不是多套历史格式。

其中 `apply_desired_delta_v(...)` 是当前 RL 环境桥接层最关键的接口。它不是最真实的制导/控制器，而是一个环境可用的中间层：

- 输入：期望 `dv`
- 输出：推进器系统实际执行后的 `actual_delta_v_m_s`
- 同时更新燃料、推力和执行详情

这层的意义是把控制语义和动力学组件解耦：

- RL 环境仍然输出一个简洁的控制目标
- simulator 决定目标能否在当前推力和燃料约束下实现
- 两边都不需要知道对方的完整内部实现

## 环境/后端适配层

### 基础接口

基础后端协议在 [`interfaces.py`](/workspace/RayRL_2/HT-EXP/src/envs/interfaces.py) 中定义为 `SatelliteHandle`。

基础协议只要求后端提供环境最小必需能力：

- 质量
- 执行器列表
- 最大推力估算
- 每步最大 `dv`
- 总 `dv` 预算
- 太阳传感器可用性
- 阻力/光压配置

这部分是环境的基础依赖。

注意这里的 `SatelliteHandle` 没有包含：

- 具体传感器类型
- 具体推进器系统类型
- 具体组件集合的访问方式

这是刻意的。否则环境会被迫依赖 `Satellite` 这个具体实现，替换后端时就会立刻失去可替换性。

### 扩展能力

更真实的组件能力没有强行并入基础协议，而是作为可选扩展能力存在。环境在运行时通过 `hasattr(...)` 检查：

- `apply_desired_delta_v`
- `observe_targets`

如果后端没有这些能力：

- `action_mode="thruster_control"` 会自动回退到 `direct_dv`
- `observation_mode="hybrid"` 或 `observation_mode="sensor_only"` 会自动回退到 `state`

这点很重要，因为它保证了：

- 强化学习环境依赖的是抽象能力，不依赖某个具体卫星实现
- 旧的轻量后端、假后端、测试后端仍然可以替换进环境
- 新组件能力是可选增强，不是强耦合前提

### 为什么这符合里氏替换原则

里氏替换的关键不是子类更强，而是弱一些的实现替换进去时，系统仍然语义正确。

当前设计满足这一点：

1. 环境的基本合同只要求 `SatelliteHandle`
2. 扩展能力不是合同前提，只是增强能力
3. 不支持增强能力时，环境自动退化为基础行为，而不是抛异常

也就是说：

- 强实现：现有 `SatelliteModelAdapter`
- 弱实现：测试里的 `MinimalSatelliteHandle`

两者都能被环境接收；区别只是功能层级不同，而不是是否可运行。

## 这是否符合里氏替换原则

目前设计是符合的，理由如下：

1. 基础环境逻辑只依赖基础协议 `SatelliteHandle`
   任何能提供基础质量、推力和轨道参数能力的卫星句柄，都可以替换到环境中。
2. 扩展能力不是基础前提
   组件感知能力通过运行时能力检测启用，不要求所有后端都必须实现。
3. 不支持扩展能力时环境会退化而不是崩溃
   这意味着弱实现仍然能替换强实现，只是功能退化为基础模式。

当前为此补了一个专门测试：

- [`tests/test_satellite_components.py`](/workspace/RayRL_2/HT-EXP/tests/test_satellite_components.py)
  `test_env_falls_back_to_base_modes_with_minimal_backend_for_lsp`

这个测试验证：

- 一个只实现基础接口的最小后端
- 在请求 `thruster_control + sensor_only` 时
- 环境会自动回退到 `direct_dv + state`
- 不会破坏可运行性

## 动作与观测模式矩阵

| 动作模式 | 观测模式 | 组件依赖 | 说明 |
| --- | --- | --- | --- |
| `direct_dv` | `state` | 无额外依赖 | 默认、最快、兼容所有后端 |
| `direct_dv` | `hybrid` | `observe_targets(...)` | 保留原状态观测，同时追加传感器特征 |
| `direct_dv` | `sensor_only` | `observe_targets(...)` | 去掉对手真值状态，只保留本体导航量和传感器特征 |
| `thruster_control` | `state` | `apply_desired_delta_v(...)` | 推进器执行更真实，观测仍保持轻量 |
| `thruster_control` | `hybrid` | 两者都要 | 完整组件增强链路，兼顾训练稳定性 |
| `thruster_control` | `sensor_only` | 两者都要 | 更接近真实任务的部分可观测设置 |

如果所需扩展能力不满足，环境会自动回退，而不是中断运行。

## 环境中的两种动作模式

### `action_mode: "direct_dv"`

旧模式，默认值。

流程：

1. 动作直接解释成球坐标下的 `dv`
2. 直接叠加到相对速度
3. 若启用燃料约束，则按 `dv` 大小线性扣减

优点：

- 速度快
- 训练稳定
- 适合大规模实验

限制：

- 不反映具体推进器执行细节

### `action_mode: "thruster_control"`

新模式。

流程：

1. 动作先解释成期望 `dv`
2. 调用 `Satellite.apply_desired_delta_v(...)`
3. 推进器系统根据总推力能力与燃料状态给出实际执行结果
4. 环境使用 `actual_delta_v_m_s` 更新平动速度

当前限制：

- 这条链路目前只把主推进器执行结果闭环到平动状态
- 姿控推进器虽然已经有组件模型和力矩输出，但环境 step 主流程还没有把力矩进一步积分成姿态变化
- 因此 `body_quaternion` / `sensor_quaternion` 目前仍然是静态配置，不会在 `thruster_control` 中自动更新

额外返回：

- `info["thruster_execution_map"]`

其中包含每颗星本步的：

- 请求 `dv`
- 实际 `dv`
- 总力
- 总加速度
- 各推进器执行详情

## 环境中的三种观测模式

### `observation_mode: "state"`

旧模式，默认值。

仍然返回原来的 19 维观测：

- 自身状态 6
- 最近目标状态 6
- 时间归一化 1
- 场景标志 2
- 太阳相位 1
- 可见性 1
- 自身每步 `dv` 上限 1
- 对手每步 `dv` 上限 1

### `observation_mode: "hybrid"`

推荐的过渡模式。

在原有 19 维基础上再追加 4 维：

- `sensor_valid`
- `sensor_range_m`
- `sensor_azimuth_rad`
- `sensor_elevation_rad`

总维度变为 23。

如果卫星支持 `observe_targets(...)` 且配置了跟踪传感器：

- 最近目标的选择优先基于传感器可见目标
- 追加特征来自传感器结果

如果不支持：

- 自动回退为 `state`
  或在同一模式下补零特征，保证观测维度稳定

旧配置里的 `sensor_augmented` 现在仍然兼容，但会被内部当作 `hybrid` 处理。

### `observation_mode: "sensor_only"`

更接近真实任务的模式。

当前返回 13 维：

- 自身状态 6
- 时间归一化 1
- 太阳相位 1
- 自身每步 `dv` 上限 1
- 传感器特征 4

这里刻意不再暴露：

- 对手真值位置速度
- 对手每步 `dv` 上限
- 基于仿真真值直接选择出来的最近目标状态

因此该模式更像“本体导航 + 载荷传感器”观测，而不是仿真器把对手真值直接喂给策略。

## 配置和生效条件

不是所有组件字段在任何模式下都会真正参与运行，建议按下面理解：

| 配置字段 | 在 `direct_dv` 下 | 在 `thruster_control` 下 |
| --- | --- | --- |
| `main_engines` | 主要用于估算每步 `dv` 上限和总燃料预算 | 直接参与推进器执行和燃料消耗 |
| `attitude_engines` | 主要作为元数据存在 | 参与姿控推进器执行接口与总力/力矩汇总 |
| `sensors` | 主要影响可见性辅助逻辑 | `tracking_sensor` 会参与真实目标观测 |
| `sensor_quaternion` | 一般不使用 | `hybrid` / `sensor_only` 时用于传感器朝向 |

因此如果你只想做大规模训练，可以只提供最小推进器参数；如果你要做组件增强验证，就要把推进器和传感器字段写完整。

## 配置方法

示例配置已经放在：

- [`others/train_satellite_1v1_thruster_sensor_smoke.json`](/workspace/RayRL_2/HT-EXP/others/train_satellite_1v1_thruster_sensor_smoke.json)
- [`http_train_satellite_1v1_thruster_sensor_smoke.json`](/workspace/RayRL_2/HT-EXP/examples/http_examples/requests/satellite_1v1/http_train_satellite_1v1_thruster_sensor_smoke.json)

关键字段：

```json
{
  "environment": {
    "module": "src.envs.ob_gym_multi_satellite",
    "class": "MultiAgentOrbitalSatelliteGraphEnv",
    "training_agent_key": "red_0",
    "multi_agent_env": true
  },
  "simulation": {
    "action_mode": "thruster_control",
    "observation_mode": "hybrid",
    "red_satellite": {
      "sensor_quaternion": [1.0, 0.0, 0.0, 0.0],
      "main_engines": [
        {
          "engine_type": "main",
          "thruster_type": "CHEMICAL",
          "max_thrust": 2.0,
          "isp": 230.0,
          "current_fuel": 1.5,
          "max_fuel": 1.5
        }
      ],
      "attitude_engines": [
        {
          "engine_type": "attitude",
          "thruster_type": "MONOPROPELLANT",
          "rated_thrust": 0.2,
          "ips": 200.0,
          "current_fuel": 0.4,
          "max_fuel": 0.4
        }
      ],
      "sensors": [
        {
          "id": "tracking_sensor",
          "type": "tracking_sensor",
          "fov_deg": 60.0,
          "enable_noise": false,
          "cam_axis_body": [1.0, 0.0, 0.0],
          "cam_position_body": [0.0, 0.0, 0.0]
        }
      ]
    }
  }
}
```

通过 HTTP 提交时可以直接：

```bash
curl -X POST http://127.0.0.1:18083/train/async \
  -H "Content-Type: application/json" \
  --data @examples/http_examples/requests/satellite_1v1/http_train_satellite_1v1_thruster_sensor_smoke.json
```

## 使用建议

如果你要大规模训练：

- 优先用 `direct_dv + state`
- 因为更快、方差更小

如果你要做更真实的控制链验证：

- 用 `thruster_control + hybrid`
- 并适当减小并行环境数和 episode 长度

如果你要逼近真实星上观测闭环：

- 用 `thruster_control + sensor_only`
- 接受训练会更难，因为对手真值不再直接暴露给策略

如果你要接新的仿真后端：

1. 至少实现 `SatelliteHandle` 的基础能力
2. 如果要支持更真实组件链，再实现：
   - `apply_desired_delta_v(...)`
   - `observe_targets(...)`
3. 如果不实现扩展能力，也不会破坏环境基本运行

## 后端接入检查清单

如果你要接一个新的 simulator 后端，建议按这个顺序做：

1. 实现 `OrbitalSimulationBackend.build_satellite(...)`
2. 让返回对象至少满足 `SatelliteHandle`
3. 实现 `propagate_relative_state(...)`
4. 先验证 `direct_dv + state`
5. 再按需补 `observe_targets(...)` 和 `apply_desired_delta_v(...)`
6. 最后验证 `thruster_control + hybrid`
7. 如果目标是更真实的部分可观测任务，再验证 `sensor_only`

这样接入过程是渐进式的，不会因为缺一个高级组件接口就完全无法集成。

## 当前限制

目前仍有三点是桥接式实现，而非完整高保真闭环：

1. `thruster_control` 仍然是期望 `dv` -> 推进器执行的桥接，不是每台发动机独立动作空间。
2. 传感器姿态目前默认采用固定四元数，除非配置中显式提供 `sensor_quaternion`。
3. 轨道传播时尚未把姿控推进器产生的姿态变化反向耦合到传感器姿态演化。

这些不影响当前组件接入和环境解耦目标，但属于后续可以继续增强的方向。

## 已完成验证

组件接入后，已经完成以下验证：

- 单元测试：
  - `conda run -n marl_ray_310 pytest -q tests/test_satellite_components.py`
  - `conda run -n marl_ray_310 pytest -q tests/test_satellite_config_schema.py`
- 真实 smoke 训练：
  - `conda run -n marl_ray_310 python scripts/run_satellite_tune_trial.py --config others/train_satellite_1v1_thruster_sensor_smoke.json --output tmp/tune_thruster_sensor_smoke.json`

最近一次真实 smoke 结果保存在：

- [`tmp/tune_thruster_sensor_smoke.json`](/workspace/RayRL_2/HT-EXP/tmp/tune_thruster_sensor_smoke.json)

关键信息：

- `ok=true`
- `train_ok=true`
- `elapsed_s=31.32`
- `win_rate=0.125`
- `mean_length=22.625`

说明：

- 这是随机初始化下的一次真实 smoke 结果，用来证明链路可运行
- 具体 `win_rate` 会随随机种子、采样和训练时长波动，不应当把这里的数值当作稳定性能基线

这说明当前组件建模 -> 卫星实体 -> 环境桥接 -> RLlib 训练链路已经可以真实跑通。
