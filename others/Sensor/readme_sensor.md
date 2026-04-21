# 航天器敏感器

## 参数设置

### 初始化参数

| 参数名                 | 类型              | 默认值    | 说明                                                         |
| :--------------------- | :---------------- | :-------- | :----------------------------------------------------------- |
| `fov_deg`              | `float`           | `5.0`     | 相机视场半锥角（度）                                         |
| `enable_sun`           | `bool`            | `False`   | 是否启用太阳干扰功能                                         |
| `sun_avoid_deg`        | `Optional[float]` | `None`    | 太阳规避角（度），启用太阳干扰功能时至少提供一个             |
| `sun_radius_deg`       | `Optional[float]` | `None`    | 太阳视半径（度），启用太阳干扰功能时至少提供一个             |
| `enable_noise`         | `bool`            | `False`   | 是否启用测量噪声                                             |
| `angle_noise_std_deg`  | `Optional[float]` | `None`    | 角度噪声标准差（度），启用噪声时若为None则使用默认值0.1      |
| `range_noise_fixed`    | `Optional[float]` | `None`    | 距离噪声固定部分标准差（米），启用噪声时若为None则使用默认值1.0 |
| `range_noise_relative` | `Optional[float]` | `None`    | 距离噪声相对部分标准差（比例，如0.01表示1%），启用噪声时若为None则默认为0.0 |
| `noise_seed`           | `Optional[int]`   | `None`    | 随机数种子，用于噪声的可重复性                               |
| `cam_axis_body`        | `np.ndarray`      | `[0,0,1]` | 相机光轴在本体系中的方向（单位向量）                         |
| `cam_position_body`    | `np.ndarray`      | `[0,0,0]` | 相机光心在本体系中的位置（米）                               |



## 方法定义

### observe 方法

功能：根据当前红方状态和所有蓝方位置，计算每个蓝方的观测结果，并返回最近可见目标的信息

#### 输入参数

| 参数名          | 类型                   | 说明                                                   |
| :-------------- | :--------------------- | :----------------------------------------------------- |
| `pos_red`       | `np.ndarray`           | 红方位置（惯性系，三维向量）                           |
| `quat_red`      | `np.ndarray`           | 红方姿态四元数 `[w, x, y, z]`（惯性→本体）             |
| `pos_blue_list` | `List[np.ndarray]`     | 蓝方位置列表（惯性系，每个为三维向量）                 |
| `sun_dir_iner`  | `Optional[np.ndarray]` | 太阳方向单位向量（惯性系），仅当启用太阳干扰时必须提供 |

#### 返回值

返回一个元组 `(results, closest_info)`：

`results` 字典

键为 `blue_i`（i为索引），每个值是一个子字典，包含该蓝方的观测信息。子字典字段如下：

| 字段名          | 类型    | 说明                                                         |
| :-------------- | :------ | :----------------------------------------------------------- |
| `in_fov`        | `bool`  | 目标是否在视场内                                             |
| `azimuth_rad`   | `float` | 方位角（角度），如果启用噪声，结果=真实值+噪声值             |
| `elevation_rad` | `float` | 俯仰角（角度），如果启用噪声，结果=真实值+噪声值             |
| `range_m`       | `float` | 目标到相机的距离（米），如果启用噪声，结果=真实值+噪声值     |
| `sun_interfere` | `bool`  | （仅启用太阳干扰时返回）太阳是否在规避角内                   |
| `sun_cover`     | `bool`  | （仅启用太阳干扰时返回）目标是否被太阳覆盖                   |
| `valid`         | `bool`  | （仅启用太阳干扰时返回）目标可见：`in_fov and not sun_interfere and not sun_cover`，即目标在视场内，并且太阳未处于规避角之内和目标未被太阳覆盖 |

`closest_info` 字典

如果存在至少一个可见目标，则返回距离最近的目标信息字典；否则为 `None`。字典字段：

| 字段名          | 类型    | 说明                     |
| :-------------- | :------ | :----------------------- |
| `index`         | `int`   | 最近可见目标的索引       |
| `range_m`       | `float` | 距离（米）               |
| `azimuth_rad`   | `float` | 方位角（角度）           |
| `elevation_rad` | `float` | 俯仰角（角度）           |
| `sun_interfere` | `bool`  | （仅启用太阳干扰时返回） |
| `sun_cover`     | `bool`  | （仅启用太阳干扰时返回） |
| `valid`         | `bool`  | （仅启用太阳干扰时返回） |

### read_yaml_config 方法

1. 功能：从YAML配置文件读取敏感器配置
2. 参数：yaml_file_path: YAML配置文件路径
3. 返回：配置好的Sensor实例

### 辅助方法

| 方法名                           | 功能简述                                         |
| :------------------------------- | :----------------------------------------------- |
| `_quat_to_matrix(q)`             | 将四元数 `[w,x,y,z]` 转换为旋转矩阵（惯性→本体） |
| `_quat_rotate(v_iner, quat)`     | 使用四元数将惯性向量旋转到本体坐标系             |
| `_quat_rotate_inv(v_body, quat)` | 使用四元数将本体向量旋转到惯性坐标系             |

这些方法为内部使用，用户无需直接调用



## 功能特性

- **视场判断**：根据设定的半锥角（`fov_deg`）判断目标是否在相机视场内

- **是否添加太阳干扰（可选）**：可启用太阳干扰逻辑，包含两个子功能

  - **太阳规避角**：当太阳方向与光轴夹角小于规避角时，认为太阳干扰，目标不可见
  - **太阳覆盖**：当目标与太阳方向夹角小于太阳视半径时，认为目标被太阳淹没，不可见

- **是否添加测量噪声（可选）**：可启用噪声，包含四个子功能

  $$\alpha_{\mathrm{meas}}=\alpha_{\mathrm{true}}+\varepsilon_\alpha,\quad\varepsilon_\alpha\sim\mathcal{N}(0,\sigma_{\mathrm{angle}}^2)  \\  \beta_{\mathrm{meas}}=\beta_{\mathrm{true}}+\varepsilon_\beta,\quad\varepsilon_\beta\sim\mathcal{N}(0,\sigma_{\mathrm{angle}}^2)$$​

  - **角度噪声标准差**：在计算得出的真实值上加入方位角或者俯仰角噪声

  $$r_{\mathrm{meas}}=r_{\mathrm{true}}+\delta r,\quad\delta r\sim\mathcal{N}\left(0,\sigma_{\mathrm{fixed}}^2+(\eta_{\mathrm{rel}}\cdot r_{\mathrm{true}})^2\right)$$

  - **距离噪声固定部分标准差**：距离噪声中固定部分，公式中表示为 $\sigma_{\mathrm{fixed}}$
  - **距离噪声相对部分标准差**：距离噪声中相对部分，公式中表示为 $\eta_{\mathrm{rel}}$
  - **随机数种子**：用于噪声的可重复性

- **相机安装偏移**：支持设置相机光心在本体系中的位置（`cam_position_body`），计算相对位置时自动补偿

- **多目标支持**：可同时处理任意数量的蓝方目标，返回每个目标的详细观测信息

- **最近可见目标提取**：从所有可见目标中筛选出距离最近的一个，方便制导或跟踪逻辑使用

- **理想观测模型**：输出的视线角（方位角、俯仰角）和距离为无噪声、无延迟的理想值

- **姿态四元数接口**：使用标准四元数 `[w, x, y, z]` 表示从惯性系到本体系的旋转，兼容常见航天仿真框架



## 算法流程

1. **预处理**
   - 根据红方姿态和相机安装位置，计算相机在惯性系中的实际位置
   - 若启用太阳干扰，将太阳方向转换到本体坐标系
   - 若启用测量噪声，设置角度噪声和距离噪声，结果=真实值+噪声
2. **逐个蓝方目标处理**
   - 计算目标相对于相机的位置矢量及距离
   - 将相对位置转换到本体坐标系，得到目标在本体系下的方向向量
   - **视场判断**：计算该方向与光轴的夹角，判断是否在视场内
   - **视线角计算**：由方向向量计算方位角和俯仰角
   - **太阳干扰判断**（若启用）：分别检查太阳规避和太阳覆盖条件，综合得到可见性标志 `valid`
   - 记录该目标的结果，若可见则将其加入候选列表
   - **噪声数据添加**（若启用）：在真实数据中添加相对应设定的噪声数据
3. **筛选最近可见目标**
   - 从候选列表中找出距离最小的目标，返回其索引、距离、视线角及太阳干扰标志；若无可见目标则返回 `None`
4. **返回结果**
   - 返回包含所有蓝方观测结果的字典，以及最近可见目标的信息



## 使用方法

### 手动创建

```python
# 创建传感器实例（不带噪声，不使用太阳干扰）
sensor = Sensor(
    fov_deg=5.0,
    enable_sun=False,
    enable_noise=False,
    cam_axis_body=[0, 0, 1],
    cam_position_body=[0, 0, 2]
)
```

### 从 YAML 配置文件加载

```python
from sensor import Sensor
# 读取配置
sensor = Sensor.read_yaml_config("../config/sensor_config.yaml")
```

### 执行观测

```python
# 考虑太阳干扰
results, closest = sensor.observe(pos_red, quat_red, pos_blue_list, sun_dir_iner)
# 不考虑太阳干扰
obs_results, closest = sensor.observe(pos_red, q_rot, pos_blue_list)
```

说明：`results` 为所有目标的信息，`closest` 为最近目标的信息

### 输出示例

`results`：

```python
{'blue_0': {'in_fov': True, 'azimuth_rad': 0.049671415301124774, 'elevation_rad': 68.84326557104083, 'range_m': 98.78283024209013, 'sun_interfere': False, 'sun_cover': False, 'valid': True}, 'blue_1': {'in_fov': True, 'azimuth_rad': 0.15230298564080103, 'elevation_rad': 62.99756066524214, 'range_m': 97.97827487115403, 'sun_interfere': False, 'sun_cover': False, 'valid': True}, 'blue_2': {'in_fov': True, 'azimuth_rad': 0.15792128155072907, 'elevation_rad': 57.26708318796053, 'range_m': 97.84143950802851, 'sun_interfere': False, 'sun_cover': False, 'valid': True}, 'blue_3': {'in_fov': True, 'azimuth_rad': 0.0542560043585876, 'elevation_rad': 51.31988673786503, 'range_m': 97.96191805564222, 'sun_interfere': False, 'sun_cover': False, 'valid': True}, 'blue_4': {'in_fov': True, 'azimuth_rad': 0.024196227156614774, 'elevation_rad': 45.35828110297138, 'range_m': 96.82920124614758, 'sun_interfere': False, 'sun_cover': False, 'valid': True}}
```

`closest`：

```python
{'index': 4, 'range_m': 96.82920124614758, 'azimuth_rad': 0.024196227156614774, 'elevation_rad': 45.35828110297138, 'sun_interfere': False, 'sun_cover': False, 'valid': True}
```



## 配置文件

```yaml
# 敏感器配置文件sensor.yaml
sensor:
  fov_deg: 60.0                # 相机视场半锥角（度）
  enable_sun: true             # 是否启用太阳干扰检查
  sun_avoid_deg: 20.0          # 太阳规避角（度）
  sun_radius_deg: 0.25         # 太阳视半径（度）
  enable_noise: true           # 是否启用测量噪声
  angle_noise_std_deg: 0.1     # 角度噪声标准差（度）
  range_noise_fixed: 1.0       # 距离噪声固定部分标准差（米）
  range_noise_relative: 0.001  # 距离噪声相对部分标准差（比例，0.001 表示 0.1%）
  noise_seed: 42               # 随机数种子（用于噪声可重复性）
  cam_axis_body: [0, 0, 1]     # 相机光轴在本体系中的方向向量
  cam_position_body: [0, 0, 2] # 相机光心在本体系中的位置（米）
```

