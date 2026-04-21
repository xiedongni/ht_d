# 航天器作用器

该部分结构如下：

```text
Thruster/
├── config/
│   └── thruster_config.yaml
├── utils/
│   └── utils.py
├── attitude_thruster.py
├── main_thruster.py
└── thruster_system.py
```



## 配置文件 (`thruster_config.yaml`)

```yaml
# 航天器推进系统配置
# 日期: 2026-01-30

spacecraft:
  name: "测试航天器"
  center_of_mass: [0.0, 0.0, 0.0]  # 质心位置（m）

# 主推进器配置
# thruster_type可选值: CHEMICAL, ELECTRIC, SOLID, NUCLEAR, SOLAR_SAIL
# chemical_subtype可选值: STORABLE, CRYOGENIC, METHANE
# electric_subtype可选值: ION_THRUSTER, HALL_THRUSTER
main_engines:
  - engine_type: "main"
    thruster_type: "CHEMICAL"  
    chemical_subtype: "STORABLE"
    name: "化学常温主推进器"
    fuel_type: "N2H4/N2O4"
    fuel_density: 1210.0  # kg/m³
    max_thrust: 1000000.0  # N
    isp: 320.0  # s
    fuel_efficiency: 1.00  # 燃料效率
    current_fuel: 1500.0  # kg
    max_fuel: 3000.0  # kg
    max_gimbal_angle: 8.0  # 度
    position: [-2.0, 0.0, 0.0]  # m
    direction: [1.0, 0.0, 0.0]
    
  - engine_type: "main"
    thruster_type: "CHEMICAL"
    chemical_subtype: "CRYOGENIC"
    name: "化学低温主推进器"
    fuel_type: "LOX/LH2"
    fuel_density: 300.0  # kg/m³
    max_thrust: 800000.0  # N
    isp: 450.0  # s
    fuel_efficiency: 1.00  # 燃料效率
    current_fuel: 1000.0  # kg
    max_fuel: 2500.0  # kg
    max_gimbal_angle: 6.0  # 度
    position: [-2.0, 0.5, 0.0]  # m
    direction: [1.0, 0.0, 0.0]

# 姿控推进器配置
# thruster_type可选值：MONOPROPELLANT, BIPROPELLANT,  COLD_GAS, MICRO_ELECTRIC
# monoprop_subtype可选值: HYDRAZINE, GREEN
# micro_subtype可选值: PULSED_PLASMA, FIELD_EMISSION
attitude_engines:
  - engine_type: "attitude"
    thruster_type: "MONOPROPELLANT"
    monoprop_subtype: "HYDRAZINE"
    name: "单组元姿控推进器-0"
    fuel_type: "N2H4"
    fuel_density: 1010.0  # kg/m³
    rated_thrust: 4.0  # N
    ips: 220.0  # s
    fuel_efficiency: 1.00  # 燃料效率
    current_fuel: 20.0  # kg
    max_fuel: 40.0  # kg
    min_impulse_bit: 0.002  # N·s
    max_impulse_duration: 0.5  # s
    min_impulse_duration: 0.01  # s
    position: [0.0, 1.0, 1.0]  # m
    direction: [0.0, -1.0, 0.0]
    
  - engine_type: "attitude"
    thruster_type: "MONOPROPELLANT"
    monoprop_subtype: "HYDRAZINE"
    name: "单组元姿控推进器-1"
    fuel_type: "N2H4"
    fuel_density: 1010.0  # kg/m³
    rated_thrust: 4.0  # N
    ips: 220.0  # s
    fuel_efficiency: 1.00  # 燃料效率
    current_fuel: 30.0  # kg
    max_fuel: 40.0  # kg
    min_impulse_bit: 0.002  # N·s
    max_impulse_duration: 0.5  # s
    min_impulse_duration: 0.01  # s
    position: [0.0, -1.0, 1.0]  # m
    direction: [0.0, 1.0, 0.0]
    
  - engine_type: "attitude"
    thruster_type: "MONOPROPELLANT"
    monoprop_subtype: "GREEN"
    name: "单组元姿控推进器-2"
    fuel_type: "H2O2"
    fuel_density: 1450.0  # kg/m³
    rated_thrust: 3.0  # N
    ips: 180.0  # s
    fuel_efficiency: 1.00  # 燃料效率
    current_fuel: 15.0  # kg
    max_fuel: 30.0  # kg
    min_impulse_bit: 0.003  # N·s
    max_impulse_duration: 0.5  # s
    min_impulse_duration: 0.01  # s
    position: [0.0, 1.0, -1.0]  # m
    direction: [0.0, 0.0, 1.0]
    
  - engine_type: "attitude"
    thruster_type: "MONOPROPELLANT"
    monoprop_subtype: "GREEN"
    name: "单组元姿控推进器-3"
    fuel_type: "H2O2"
    fuel_density: 1450.0  # kg/m³
    rated_thrust: 3.0  # N
    ips: 180.0  # s
    fuel_efficiency: 1.00  # 燃料效率
    current_fuel: 15.0  # kg
    max_fuel: 30.0  # kg
    min_impulse_bit: 0.003  # N·s
    max_impulse_duration: 0.5  # s
    min_impulse_duration: 0.01  # s
    position: [0.0, -1.0, -1.0]  # m
    direction: [0.0, 0.0, -1.0]
```



## 工具文件 (`utils.py`)

本模块提供通用工具函数，包括向量归一化、摆动角度旋转、向量叉乘计算以及燃料消耗格式化显示

| 函数                                            | 参数                                                         | 返回值        | 说明                                                         |
| :---------------------------------------------- | :----------------------------------------------------------- | :------------ | :----------------------------------------------------------- |
| `normalize_vector(vector)`                      | `vector: List[float]`                                        | `List[float]` | 将向量归一化（单位向量）。若输入为零向量则返回 `[0,0,0]`。   |
| `apply_gimbal_rotation(direction, pitch, yaw)`  | `direction: List[float]` `pitch: float` (度) `yaw: float` (度) | `List[float]` | 对推力方向向量应用摆动角（俯仰、偏航）旋转，返回新的单位向量。旋转顺序：先绕Y轴（俯仰），再绕Z轴（偏航）。 |
| `calculate_cross_product(a, b)`                 | `a: List[float]` `b: List[float]`                            | `List[float]` | 计算两个三维向量的叉积 `a × b`，返回结果向量。               |
| `format_fuel_consumption(fuel_kg, engine_type)` | `fuel_kg: float` (燃料质量，kg) `engine_type: str` (`"main"` 或 `"attitude"`) | `str`         | 根据发动机类型格式化燃料消耗显示： • 主发动机：超过1吨显示吨，否则显示千克（3位小数） • 姿控发动机：大于1kg显示千克，否则显示克（3位或6位小数） |



## 作用器

说明：作用器分为主作用器（`main_thruster`）和姿控作用器（`attitude_thruster`）两大类，为使操作简易，这里还另外给出一个作用器整合系统模块，用于整合主作用器和姿控作用器，提供统一的控制接口、指令管理、结果汇总和系统状态监控功能。支持从YAML配置文件读取作用器配置，并可执行复合控制指令

### 主作用器模块 (`main_thruster.py`)

#### 类说明

##### `MainThruster` (基类)

**说明**：所有主推进器的抽象基类，提供通用属性和方法

**初始化参数**

| 参数                   | 类型                    | 默认值               | 说明                                                         |
| :--------------------- | :---------------------- | :------------------- | :----------------------------------------------------------- |
| `name`                 | `str`                   | 必填                 | 推进器名称                                                   |
| `thruster_type`        | `MainThrusterSystem`    | 必填                 | 推进器类型（值可选：`MainThrusterSystem.CHEMICAL`、`MainThrusterSystem.ELECTRIC`、`MainThrusterSystem.SOLID`、`MainThrusterSystem.NUCLEAR`、`MainThrusterSystem.SOLAR_SAIL`） |
| `max_thrust`           | `float`                 | 派生类所对应的默认值 | 最大推力 (N)                                                 |
| `current_thrust`       | `float`                 | `0.0`                | 当前推力设定值 (N)                                           |
| `isp`                  | `float`                 | `300.0`              | 比冲 (s)                                                     |
| `fuel_efficiency`      | `float`                 | `1.00`               | 燃料效率 (0-1)                                               |
| `fuel_type`            | `str`                   | `"未知"`             | 燃料类型                                                     |
| `fuel_density`         | `Optional[float]`       | `None`               | 燃料密度 (kg/m³)                                             |
| `current_fuel`         | `float`                 | `1000.0`             | 当前剩余燃料 (kg)                                            |
| `max_fuel`             | `float`                 | `2000.0`             | 最大燃料容量 (kg)                                            |
| `max_gimbal_angle`     | `float`                 | `5.0`                | 最大摆动角 (度)                                              |
| `current_gimbal_angle` | `Optional[List[float]]` | `None`               | 当前摆动角 [俯仰, 偏航] (度)                                 |
| `position`             | `Optional[List[float]]` | `None`               | 安装位置 [x, y, z] (m)                                       |
| `direction`            | `Optional[List[float]]` | `None`               | 安装指向向量 [x, y, z]                                       |
| `can_gimbal`           | `bool`                  | `True`               | 是否可摆动                                                   |
| `can_throttle`         | `bool`                  | `True`               | 是否可节流                                                   |

**方法定义**

| 方法                                    | 返回值                | 说明                                                         |
| :-------------------------------------- | :-------------------- | :----------------------------------------------------------- |
| `get_fuel_flow_rate()`                  | `float`               | 计算当前推力下的燃料流量 (kg/s)                              |
| `get_max_operation_time()`              | `float`               | 基于当前燃料计算最大可持续工作时间 (s)                       |
| `get_thrust_vector(swing_angles=None)`  | `List[float]`         | 获取推力向量 [Fx, Fy, Fz] (N)。若提供`swing_angles`则同时更新摆动角。 |
| `get_torque_vector(thrust_vector=None)` | `List[float]`         | 计算推力产生的力矩向量 [τx, τy, τz] (N·m)。若未提供推力向量则自动计算。 |
| `fuel_consumption(delta_time)`          | `Tuple[float, float]` | 模拟给定时间内的燃料消耗，返回 (消耗量kg, 实际工作时间s)。   |
| `set_gimbal_angle(pitch, yaw)`          | `None`                | 设置发动机摆动角 (度)。                                      |
| `get_status()`                          | `Dict[str, Any]`      | 返回推进器当前状态的字典（包含所有重要属性）。               |

##### 派生推进器类

**说明**：各派生类继承 `MainThruster` 的所有初始化参数和方法，以下仅列出其特有的初始化参数或重写的方法

| 类                 | 特有参数/方法                                                | 说明                                                         |
| :----------------- | :----------------------------------------------------------- | :----------------------------------------------------------- |
| `ChemicalThruster` | `chemical_subtype: ChemicalSubtype`                          | 化学推进子类型，默认 `ChemicalSubtype.STORABLE`              |
| `ElectricThruster` | `electric_subtype: ElectricSubtype`                          | 电推进子类型，默认 `ElectricSubtype.HALL_THRUSTER`           |
| `SolidThruster`    | 无特有参数                                                   | 默认 `can_gimbal=False`, `can_throttle=False`, `max_gimbal_angle=0.0` |
| `NuclearThruster`  | `nuclear_subtype: NuclearSubtype`                            | 核热推进子类型，默认 `NuclearSubtype.SOLID_CORE`             |
| `SolarSail`        | `sail_subtype: SailSubtype` `sail_area: float` `reflectivity: float` `areal_density: float` `calculate_sail_thrust(sail_area, reflectivity)` (静态方法) `get_fuel_flow_rate()` → 返回 0.0 `get_max_operation_time()` → 返回 `inf` | 太阳帆特有属性；推力根据面积和反射率自动                     |

所有派生类的 `get_status()` 方法会在基类状态字典的基础上增加对应的子类型字段

##### `MainThrusterFactory` 类

**说明**：推进器工厂类，用于根据类型创建相应的推进器实例

| 方法                                       | 返回值         | 说明                                                         |
| :----------------------------------------- | :------------- | :----------------------------------------------------------- |
| `create_thruster(thruster_type, **kwargs)` | `MainThruster` | 根据 `thruster_type`（`MainThrusterSystem` 枚举值）创建对应的推进器实例，`kwargs` 传入该类的初始化参数。若类型未知则抛出 `ValueError`。 |

#### 使用示例

```python
# 创建化学推进器
chem = ChemicalThruster(
    name="主引擎",
    chemical_subtype=ChemicalSubtype.METHANE,
    max_thrust=500000,
    current_fuel=800,
    max_fuel=1000,
    position=[0, 0, 0],
    direction=[1, 0, 0]
)

# 启动（设置当前推力）
chem.current_thrust = 300000

# 获取推力向量
thrust = chem.get_thrust_vector()
# 获取力矩
torque = chem.get_torque_vector()

# 消耗燃料
consumed, elapsed = chem.fuel_consumption(10.0)

# 使用工厂创建电推进器
elec = MainThrusterFactory.create_thruster(
    MainThrusterSystem.ELECTRIC,
    electric_subtype=ElectricSubtype.ION_THRUSTER,
    max_thrust=0.8,
    current_fuel=50
)
```

### 姿态作用器模块 (`attitude_thruster.py`)

#### 类说明

##### `AttitudeThruster` (基类)

**说明**：所有姿控推进器的抽象基类，提供通用属性和方法

**初始化参数**

| 参数                   | 类型                     | 默认值   | 说明                                                         |
| :--------------------- | :----------------------- | :------- | :----------------------------------------------------------- |
| `name`                 | `str`                    | 必填     | 推进器名称                                                   |
| `thruster_type`        | `AttitudeThrusterSystem` | 必填     | 推进器类型（值可选：`AttitudeThrusterSystem.MONOPROPELLANT`、`AttitudeThrusterSystem.BIPROPELLANT`、`AttitudeThrusterSystem.COLD_GAS`、`AttitudeThrusterSystem.MICRO_ELECTRIC`） |
| `rated_thrust`         | `float`                  | `0.0`    | 额定推力 (N)                                                 |
| `fuel_efficiency`      | `float`                  | `1.00`   | 燃料效率 (0-1)                                               |
| `fuel_type`            | `str`                    | `"未知"` | 燃料类型                                                     |
| `fuel_density`         | `Optional[float]`        | `None`   | 燃料密度 (kg/m³)                                             |
| `current_fuel`         | `float`                  | `50.0`   | 当前剩余燃料 (kg)                                            |
| `max_fuel`             | `float`                  | `100.0`  | 最大燃料容量 (kg)                                            |
| `ips`                  | `float`                  | `1000.0` | 比冲 (s)                                                     |
| `min_impulse_bit`      | `float`                  | `1.0`    | 最小冲量 (N·s)                                               |
| `max_impulse_duration` | `float`                  | `1.0`    | 最大脉冲持续时间 (s)                                         |
| `min_impulse_duration` | `float`                  | `0.1`    | 最小脉冲持续时间 (s)                                         |
| `position`             | `Optional[List[float]]`  | `None`   | 安装位置 [x, y, z] (m)，相对航天器质心                       |
| `direction`            | `Optional[List[float]]`  | `None`   | 推力方向 [dx, dy, dz]，单位向量                              |
| `is_active`            | `bool`                   | `False`  | 是否正在连续工作                                             |
| `total_firing_time`    | `float`                  | `0.0`    | 累计点火时间 (s)                                             |
| `total_impulse`        | `float`                  | `0.0`    | 累计产生的总冲量 (N·s)                                       |
| `pulse_width`          | `float`                  | `0.0`    | 当前脉冲宽度 (s)                                             |
| `pulse_start_time`     | `Optional[float]`        | `None`   | 脉冲开始时间（内部记录）                                     |

**方法定义**

| 方法                                               | 返回值           | 说明                                                         |
| :------------------------------------------------- | :--------------- | :----------------------------------------------------------- |
| `get_fuel_flow_rate()`                             | `float`          | 计算额定推力下的燃料流量 (kg/s)                              |
| `get_max_operation_time()`                         | `float`          | 基于当前燃料计算最大可持续工作时间 (s)                       |
| `get_thrust_vector()`                              | `List[float]`    | 获取推力向量 [Fx, Fy, Fz] (N)。仅当 `is_active=True` 时返回非零向量。 |
| `get_torque_vector()`                              | `List[float]`    | 计算推力产生的力矩向量 [τx, τy, τz] (N·m)。仅当 `is_active=True` 时返回非零向量。 |
| `fire_pulse(pulse_width)`                          | `float`          | 点火一个脉冲，返回实际产生的冲量 (N·s)。自动处理脉冲宽度限制、最小冲量要求和燃料消耗。 |
| `start_firing()`                                   | `None`           | 开始连续点火（设置 `is_active=True`）。                      |
| `stop_firing()`                                    | `None`           | 停止连续点火（设置 `is_active=False`）。                     |
| `set_direction(dx, dy, dz)`                        | `None`           | 设置推力方向向量，自动归一化。                               |
| `get_impulse_for_rotation(desired_torque, dt=1.0)` | `float`          | 计算产生期望力矩所需的冲量 (N·s)。基于当前推力方向和力矩。   |
| `get_pulse_width_for_impulse(desired_impulse)`     | `float`          | 计算产生指定冲量所需的脉冲宽度 (s)，自动裁剪至允许范围。     |
| `get_status()`                                     | `Dict[str, Any]` | 返回推进器当前状态的字典（包含所有重要属性）。               |

##### 派生推进器类

**说明**：各派生类继承 `AttitudeThruster` 的所有初始化参数和方法，以下仅列出其特有的初始化参数、属性或重写的方法

| 类                       | 特有参数/属性                                                | 说明                                                         |
| :----------------------- | :----------------------------------------------------------- | :----------------------------------------------------------- |
| `MonopropellantThruster` | `monoprop_subtype: MonopropellantSubtype`                    | 单组元化学推进子类型，默认 `MonopropellantSubtype.HYDRAZINE` |
| `BipropellantThruster`   | 无特有参数                                                   | 双组元姿控推进发动机                                         |
| `ColdGasThruster`        | `simple_system: bool = True` `can_use_residual_gas: bool = True` | 冷气推进器，系统简单，可使用残余气体                         |
| `MicroElectricThruster`  | `micro_subtype: MicroElectricSubtype` `power_required: float` | 微型电推进子类型，默认 `MicroElectricSubtype.FIELD_EMISSION`；所需电功率 (W) |

##### `AttitudeThrusterFactory` 类

**说明**：姿控推进器工厂类，用于根据类型创建相应的姿控推进器实例

| 方法                                       | 返回值             | 说明                                                         |
| :----------------------------------------- | :----------------- | :----------------------------------------------------------- |
| `create_thruster(thruster_type, **kwargs)` | `AttitudeThruster` | 根据 `thruster_type`（`AttitudeThrusterSystem` 枚举值）创建对应的推进器实例，`kwargs` 传入该类的初始化参数。若类型未知则抛出 `ValueError`。 |

#### 使用示例

```python
# 创建单组元姿控推进器
mono = MonopropellantThruster(
    name="RCS-1",
    monoprop_subtype=MonopropellantSubtype.GREEN,
    rated_thrust=22.0,
    ips=235,
    current_fuel=45,
    max_fuel=60,
    position=[1.0, 0.0, 0.5],
    direction=[0.0, 1.0, 0.0]
)

# 点火一个脉冲
impulse = mono.fire_pulse(pulse_width=0.2)
print(f"产生的冲量: {impulse:.3f} N·s")

# 连续点火
mono.start_firing()
# 模拟一段时间后停止
# ... 动力学积分 ...
mono.stop_firing()

# 使用工厂创建冷气推进器
cold = AttitudeThrusterFactory.create_thruster(
    AttitudeThrusterSystem.COLD_GAS,
    name="ColdGas-1",
    rated_thrust=5.0,
    ips=70,
    current_fuel=30
)

# 获取状态
print(mono.get_status())
```

### 作用器整合系统模块 (`thruster_system.py`)

#### 类说明

##### **`ControlCommand` 类**

**说明**：控制指令基类，所有具体指令均继承自此

| 属性        | 类型              | 说明                                                 |
| :---------- | :---------------- | :--------------------------------------------------- |
| `engine_id` | `int`             | 发动机ID（对应 `ThrusterSystem` 中作用器列表的索引） |
| `duration`  | `float`           | 指令作用时间（秒）                                   |
| `thrust`    | `Optional[float]` | 推力大小（N），可选                                  |
| `is_active` | `bool`            | 指令是否激活                                         |

##### **`MainThrusterCommand` 类**

**说明**：主发动机控制指令，继承自 `ControlCommand`

| 属性               | 类型                    | 说明                                             |
| :----------------- | :---------------------- | :----------------------------------------------- |
| `engine_id`        | `int`                   | 主发动机ID                                       |
| `duration`         | `float`                 | 作用时间（秒）                                   |
| `thrust`           | `float`                 | 必须指定推力大小（N）                            |
| `swing_angles`     | `Optional[List[float]]` | 摆动角度 [俯仰, 偏航]（度）                      |
| `thrust_direction` | `Optional[List[float]]` | 推力方向单位向量（若不提供则使用发动机固有方向） |
| `is_active`        | `bool`                  | 是否激活                                         |

> 注：`thrust` 必须提供，否则会引发 `ValueError`。

##### **`AttitudeThrusterCommand` 类**

**说明**：姿控发动机控制指令，继承自 `ControlCommand`

| 属性            | 类型              | 说明                                             |
| :-------------- | :---------------- | :----------------------------------------------- |
| `engine_id`     | `int`             | 姿控发动机ID                                     |
| `duration`      | `float`           | 作用时间（秒）                                   |
| `thrust`        | `Optional[float]` | 推力大小（N），若未指定则使用发动机的额定推力    |
| `pulse_width`   | `Optional[float]` | 脉冲宽度（秒），仅在 `is_pulse_mode=True` 时有效 |
| `is_pulse_mode` | `bool`            | 是否为脉冲模式（默认为连续模式）                 |
| `is_active`     | `bool`            | 是否激活                                         |

> 注：在脉冲模式下，发动机仅在脉冲宽度内工作，有效工作时间 = `pulse_width`；在连续模式下，发动机在整个 `duration` 内持续工作。

##### **`ControlResult` 类**

**说明**：`execute_control()` 方法返回的结果对象，包含所有控制效果的详细信息

| 属性                          | 类型                        | 说明                                               |
| :---------------------------- | :-------------------------- | :------------------------------------------------- |
| `individual_results`          | `List[Dict[str, Any]]`      | 每个发动机的详细结果（推力、力矩、燃料消耗等）     |
| `total_force`                 | `List[float]`               | 总力向量 [Fx, Fy, Fz] (N)                          |
| `total_torque`                | `List[float]`               | 总力矩向量 [τx, τy, τz] (N·m)                      |
| `main_total_force`            | `List[float]`               | 所有主发动机合力                                   |
| `main_total_torque`           | `List[float]`               | 所有主发动机合力矩                                 |
| `attitude_total_force`        | `List[float]`               | 所有姿控发动机合力                                 |
| `attitude_total_torque`       | `List[float]`               | 所有姿控发动机合力矩                               |
| `individual_forces`           | `Dict[str, List[float]]`    | 单个发动机推力，键为 `"main_0"`, `"attitude_1"` 等 |
| `individual_torques`          | `Dict[str, List[float]]`    | 单个发动机力矩                                     |
| `individual_fuel_consumption` | `Dict[str, Dict[str, Any]]` | 每个发动机的燃料消耗信息                           |
| `individual_durations`        | `Dict[str, float]`          | 每个发动机的实际作用时间                           |
| `constraints_violated`        | `List[str]`                 | 违反的约束条件（如推力超限、燃料不足等）           |
| `total_duration`              | `float`                     | 所有发动机中最大的作用时间（秒）                   |

**方法**：

- `display_summary(detail_level=1, show_individual=False)`：打印结果摘要。
  - `detail_level`：0=仅摘要，1=分类摘要，2=详细结果
  - `show_individual`：是否显示单个发动机的力和力矩

##### **`ThrusterSystem` 类**

**说明**：航天器作用器系统整合管理类

**初始化参数**

| 参数              | 类型          | 默认值          | 说明                   |
| :---------------- | :------------ | :-------------- | :--------------------- |
| `spacecraft_name` | `str`         | 必填            | 航天器名称             |
| `center_of_mass`  | `List[float]` | `[0.0,0.0,0.0]` | 质心位置 [x, y, z] (m) |

**管理方法**

| 方法                                                | 返回值           | 说明                                 |
| :-------------------------------------------------- | :--------------- | :----------------------------------- |
| `add_main_thruster(thruster)`                       | `int`            | 添加主发动机实例，返回分配的ID       |
| `add_attitude_thruster(thruster)`                   | `int`            | 添加姿控发动机实例，返回分配的ID     |
| `create_main_thruster(thruster_type, **kwargs)`     | `int`            | 使用工厂创建主发动机并添加，返回ID   |
| `create_attitude_thruster(thruster_type, **kwargs)` | `int`            | 使用工厂创建姿控发动机并添加，返回ID |
| `get_thruster_status(thruster_type, thruster_id)`   | `Optional[Dict]` | 获取指定发动机的状态字典             |

**控制执行方法**

| 方法                                                         | 返回值          | 说明                                                         |
| :----------------------------------------------------------- | :-------------- | :----------------------------------------------------------- |
| `execute_control(main_commands=None, attitude_commands=None, max_duration=None, return_individual=True)` | `ControlResult` | 执行一组控制指令。 - `main_commands`: `List[MainThrusterCommand]` - `attitude_commands`: `List[AttitudeThrusterCommand]` - `max_duration`: 可选，限制最大作用时间（秒） - `return_individual`: 是否在结果中包含单个发动机的力/力矩 |

执行时自动处理：

- 推力限幅（不超过最大推力）
- 燃料消耗计算
- 脉冲模式处理
- 约束违反检测
- 实际作用时间裁剪（受燃料限制或 `max_duration` 限制）

**系统状态方法**

| 方法                                    | 返回值             | 说明                                                       |
| :-------------------------------------- | :----------------- | :--------------------------------------------------------- |
| `get_total_thrust_capability()`         | `Dict[str, float]` | 返回主、姿控及总的最大推力能力                             |
| `get_fuel_info()`                       | `Dict[str, Dict]`  | 返回所有发动机的燃料信息（剩余量、百分比等）               |
| `display_system_status(detail_level=1)` | `None`             | 打印系统状态摘要                                           |
| `read_yaml_config(yaml_file_path)`      | `ThrusterSystem`   | 类方法，从YAML配置文件读取配置并返回 `ThrusterSystem` 实例 |

#### 使用示例

##### 1. 手动创建作用器系统并添加作用器

```python
from thruster_system import ThrusterSystem, MainThrusterCommand, AttitudeThrusterCommand
from main_thruster import MainThrusterSystem, ChemicalSubtype
from attitude_thruster import AttitudeThrusterSystem

# 创建航天器推进系统，设置质心位置
spacecraft = ThrusterSystem("天问号", center_of_mass=[0, 0, 0])

# 添加主发动机（化学推进）
main_id = spacecraft.create_main_thruster(
    MainThrusterSystem.CHEMICAL,
    name="主引擎",
    chemical_subtype=ChemicalSubtype.METHANE,
    max_thrust=500000,          # N
    isp=350,
    max_fuel=2000,
    current_fuel=1800,
    position=[0, 0, 0],
    direction=[1, 0, 0],
    max_gimbal_angle=8
)

# 添加姿控发动机（单组元）
att_id1 = spacecraft.create_attitude_thruster(
    AttitudeThrusterSystem.MONOPROPELLANT,
    name="RCS-俯仰",
    rated_thrust=20,
    ips=230,
    current_fuel=50,
    max_fuel=80,
    position=[2, 0, 0],
    direction=[0, 1, 0],
    min_impulse_bit=0.01
)

# 添加第二个姿控发动机（冷气）
att_id2 = spacecraft.create_attitude_thruster(
    AttitudeThrusterSystem.COLD_GAS,
    name="RCS-偏航",
    rated_thrust=5,
    ips=70,
    current_fuel=30,
    max_fuel=50,
    position=[-2, 0, 0],
    direction=[0, 0, 1]
)

# 显示系统状态
spacecraft.display_system_status(detail_level=1)
```

##### 2. 从配置文件中加载

```python
# 从YAML配置文件创建航天器推进系统
spacecraft = ThrusterSystem.read_yaml_config("../config/thruster_config.yaml")
```

##### 3. 构造控制指令

```python
# 主发动机指令：推力200kN，持续20秒，摆动角俯仰2度、偏航1度
main_cmd = MainThrusterCommand(
    engine_id=0,
    duration=20.0,
    thrust=200000,
    swing_angles=[2.0, 1.0],
    is_active=True
)

# 姿控发动机1（单组元）连续模式：作用5秒，推力使用额定值20N
att_cmd1 = AttitudeThrusterCommand(
    engine_id=0,
    duration=5.0,
    is_pulse_mode=False,
    is_active=True
)

# 姿控发动机2（冷气）脉冲模式：脉冲宽度0.5秒，总作用时间1秒（实际发动机只工作0.5秒）
att_cmd2 = AttitudeThrusterCommand(
    engine_id=1,
    duration=1.0,
    pulse_width=0.5,
    is_pulse_mode=True,
    is_active=True
)
```

##### 4. 执行控制并查看结果

```python
# 执行指令
result = spacecraft.execute_control(
    main_commands=[main_cmd],
    attitude_commands=[att_cmd1, att_cmd2],
    max_duration=None,           # 不限制最大作用时间
    return_individual=True
)

# 显示结果摘要（详细级别2，显示单个发动机）
result.display_summary(detail_level=2, show_individual=True)
```

##### 5. 执行指令后返回的结果

```python
ControlResult(
    individual_results=[
        {
            'engine_type': 'main',
            'engine_id': 0,
            'engine_name': '化学常温主推进器',
            'thrust_vector': [
                199847.72299109653,
                3488.354980566032,
                6979.899340500194
            ],
            'torque_vector': [
                0.0,
                13959.798681000388,
                -6976.709961132064
            ],
            'fuel_consumption': 1274.6452662224103,
            'fuel_type': 'N2H4/N2O4',
            'actual_duration': 20.0,
            'swing_angles': [2.0, 1.0]
        },
        {
            'engine_type': 'attitude',
            'engine_id': 0,
            'engine_name': '单组元姿控推进器-0',
            'thrust_vector': [0.0, -4.0, 0.0],
            'torque_vector': [4.0, 0.0, -0.0],
            'fuel_consumption': 0.00927014739070844,
            'fuel_type': 'N2H4',
            'actual_duration': 5.0,
            'pulse_width': None,
            'thrust_used': 4.0,
            'thrust_source': '额定推力'
        },
        {
            'engine_type': 'attitude',
            'engine_id': 1,
            'engine_name': '单组元姿控推进器-1',
            'thrust_vector': [0.0, 4.0, 0.0],
            'torque_vector': [-4.0, 0.0, 0.0],
            'fuel_consumption': 0.000927014739070844,
            'fuel_type': 'N2H4',
            'actual_duration': 0.5,
            'pulse_width': 0.5,
            'thrust_used': 4.0,
            'thrust_source': '额定推力'
        }
    ],
    total_force=[
        199847.72299109653,
        3488.354980566032,
        6979.899340500194
    ],
    total_torque=[
        0.0,
        13959.798681000388,
        -6976.709961132064
    ],
    main_total_force=[
        199847.72299109653,
        3488.354980566032,
        6979.899340500194
    ],
    main_total_torque=[
        0.0,
        13959.798681000388,
        -6976.709961132064
    ],
    attitude_total_force=[0.0, 0.0, 0.0],
    attitude_total_torque=[0.0, 0.0, 0.0],
    individual_forces={
        'main_0': [
            199847.72299109653,
            3488.354980566032,
            6979.899340500194
        ],
        'attitude_0': [0.0, -4.0, 0.0],
        'attitude_1': [0.0, 4.0, 0.0]
    },
    individual_torques={
        'main_0': [
            0.0,
            13959.798681000388,
            -6976.709961132064
        ],
        'attitude_0': [4.0, 0.0, -0.0],
        'attitude_1': [-4.0, 0.0, 0.0]
    },
    individual_fuel_consumption={
        'main_0': {
            'consumption': 1274.6452662224103,
            'initial_fuel': 1500.0,
            'final_fuel': 225.35473377758967,
            'fuel_type': 'N2H4/N2O4',
            'engine_type': 'main'
        },
        'attitude_0': {
            'consumption': 0.00927014739070844,
            'initial_fuel': 20.0,
            'final_fuel': 19.99072985260929,
            'fuel_type': 'N2H4',
            'engine_type': 'attitude'
        },
        'attitude_1': {
            'consumption': 0.000927014739070844,
            'initial_fuel': 30.0,
            'final_fuel': 29.99907298526093,
            'fuel_type': 'N2H4',
            'engine_type': 'attitude'
        }
    },
    individual_durations={
        'main_0': 20.0,
        'attitude_0': 5.0,
        'attitude_1': 0.5
    },
    constraints_violated=[],
    total_duration=20.0
)
```

##### 6. 检查燃料状态

```python
# 查看所有发动机燃料信息
fuel_info = spacecraft.get_fuel_info()
for engine_key, info in fuel_info.items():
    print(f"{engine_key}: {info['fuel_percentage']:.1f}% 剩余")

# 查看总推力能力
thrust_cap = spacecraft.get_total_thrust_capability()
print(f"总推力能力: {thrust_cap['total']/1000:.1f} kN")
```

#### 注意事项

1. **主作用器指令必须指定推力**：`MainThrusterCommand` 的 `thrust` 参数不能为 `None`。
2. **姿控作用器推力可选**：若未指定，则使用作用器的 `rated_thrust`。
3. **燃料消耗**：自动根据推力、比冲和效率计算，并更新作用器的 `current_fuel`。
4. **脉冲模式**：有效工作时间由 `pulse_width` 决定，但指令的 `duration` 仍用于限制总窗口时间。
5. **约束检测**：推力超限、燃料不足、ID无效等情况会被记录到 `constraints_violated` 中，不会中断执行。
