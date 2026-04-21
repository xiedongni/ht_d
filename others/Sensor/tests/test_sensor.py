import math
import sys
import os
import time
import numpy as np
from math import sin, cos, atan2, asin, sqrt
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from sensor import Sensor

# ========== 使用示例 ==========
if __name__ == "__main__":
    start = time.time()

    # 从 YAML 配置文件读取敏感器参数并创建实例
    try:
        sensor = Sensor.read_yaml_config("../config/sensor_config.yaml")
        print(f"成功加载配置")
    except Exception as e:
        print(f"加载配置文件失败: {e}")
        print("使用默认参数创建传感器")
        sensor = Sensor()

    # 红方A位于原点，初始姿态：使光轴指向目标初始方向（由外部给定）
    init_angle = np.radians(15)
    target_init_dir = np.array([sin(init_angle), 0, cos(init_angle)])

    # 构造四元数，使本体Z轴（相机光轴）指向 target_init_dir
    z_axis = np.array([0, 0, 1])
    rot_axis = np.cross(z_axis, target_init_dir)
    rot_axis_norm = np.linalg.norm(rot_axis)
    if rot_axis_norm > 1e-6:
        rot_axis /= rot_axis_norm
        angle = np.arccos(np.clip(np.dot(z_axis, target_init_dir), -1, 1))
        q_rot = np.array([cos(angle/2), rot_axis[0]*sin(angle/2),
                          rot_axis[1]*sin(angle/2), rot_axis[2]*sin(angle/2)])
    else:
        q_rot = np.array([1, 0, 0, 0])  # 同向或反向

    # 太阳方向（用于有太阳干扰的示例）
    sun_angle = np.radians(10)
    sun_dir = np.array([sin(sun_angle), 0, cos(sun_angle)])

    # 生成测试数据：红方位置、蓝方目标列表
    pos_red = np.array([0.0, 0.0, 0.0])
    radius = 100.0
    angles = [0.1, 0.2, 0.3, 0.4, 0.5]  # 弧度
    pos_blue_list = [np.array([radius * sin(a), 0, radius * cos(a)]) for a in angles]

    # 执行观测
    if sensor.enable_sun:
        print("\n=== 启用太阳干扰模式 ===")
        obs_results, closest = sensor.observe(pos_red, q_rot, pos_blue_list, sun_dir)
    else:
        print("\n=== 未启用太阳干扰模式 ===")
        obs_results, closest = sensor.observe(pos_red, q_rot, pos_blue_list)

    # 打印观测结果
    print("观测结果:")
    for key, val in obs_results.items():
        if key.startswith('blue'):
            # 根据是否启用太阳干扰打印不同信息
            if sensor.enable_sun:
                print(f"{key}: in_fov={val['in_fov']}, sun_interfere={val['sun_interfere']}, "
                      f"sun_cover={val['sun_cover']}, valid={val['valid']}, "
                      f"range={val['range_m']:.2f}, az={val['azimuth_rad']:.2f}°, "
                      f"el={val['elevation_rad']:.2f}°")
            else:
                print(f"{key}: in_fov={val['in_fov']}, range={val['range_m']:.2f}, "
                      f"az={val['azimuth_rad']:.2f}°, el={val['elevation_rad']:.2f}°")

    print(f"最近可见目标: {closest}")

    end = time.time()
    print(f"总耗时: {end - start:.6f} 秒")