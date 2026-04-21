import csv
import orekit # 版本 13.1
orekit.initVM()

from orekit.pyhelpers import setup_orekit_curdir
setup_orekit_curdir('resources') 

import numpy as np
from org.orekit.time import AbsoluteDate, TimeScalesFactory
from org.orekit.frames import FramesFactory
from org.orekit.attitudes import Attitude
from org.hipparchus.geometry.euclidean.threed import Vector3D, Rotation
from orekit.pyhelpers import JArray_double2D

def _create_attitude_from_config(config, rotation):
    """
    根据配置创建一个初始姿态对象。
    
    :param config: 配置字典，包含时间、旋转（四元数或方向余弦矩阵）、角速度和角加速度
    :param rotation: 旋转对象，可能是四元数或方向余弦矩阵
    :return: 初始姿态对象
    """
    # 从配置中获取参数
    year = config.get('year', 2000)
    month = config.get('month', 1)
    day = config.get('day', 1)
    hour = config.get('hour', 12)
    minute = config.get('minute', 0)
    second = config.get('second', 0.0)
    spin = config['spin']
    acceleration = config['acceleration']
    
    # 创建初始日期和姿态
    ad = AbsoluteDate(year, month, day, hour, minute, second, TimeScalesFactory.getUTC())
    
    # 创建姿态对象
    attitude = Attitude(ad,
                        FramesFactory.getGCRF(),  # 获取EME2000框架
                        rotation,  # 使用四元数或方向余弦矩阵表示的旋转
                        Vector3D(spin[0], spin[1], spin[2]),  # 角速度
                        Vector3D(acceleration[0], acceleration[1], acceleration[2]))  # 角加速度
    
    return attitude

def compute_attitude_from_q(config):
    """
    从四元数计算姿态。
    
    :param config: 配置字典，包含四元数、时间、角速度、角加速度等信息
    :return: 姿态计算结果的四元数数组
    """
    # 从配置中获取四元数
    q0, q1, q2, q3 = config['quaternion']
    
    # 创建旋转对象（四元数表示的旋转）
    rotation = Rotation(q0, q1, q2, q3, False)
    
    # 使用公共函数创建初始姿态对象
    attitude = _create_attitude_from_config(config, rotation)

    # 计算姿态的四元数步骤
    interval = config.get('interval', 10)
    steps = config.get('steps', 10)
    return _compute_attitude_steps(attitude, interval, steps)

def compute_attitude_from_dcm(config):
    """
    从方向余弦矩阵（DCM）计算姿态。
    
    :param config: 配置字典，包含方向余弦矩阵、时间、角速度、角加速度等信息
    :return: 姿态计算结果的四元数数组
    """
    # 获取方向余弦矩阵（3x3）和其他参数
    # dcm = config['dcm']  # 3x3方向余弦矩阵
    dcm = np.array(config['dcm'])  # 3x3方向余弦矩阵，确保是 numpy 数组
    
    # 使用 JArray_double2D 将 numpy.ndarray 转换为 JCC 可识别的 Java 2D 数组
    rows, cols = dcm.shape
    java_dcm = JArray_double2D(rows, cols)
    
    # 创建旋转对象（使用方向余弦矩阵表示的旋转）
    rotation = Rotation(java_dcm, 1e-6)  # 修正矩阵的正交性
    
    # 使用公共函数创建初始姿态对象
    attitude = _create_attitude_from_config(config, rotation)

    # 计算姿态的四元数步骤
    interval = config.get('interval', 10)
    steps = config.get('steps', 10)
    return _compute_attitude_steps(attitude, interval, steps)

def _compute_attitude_steps(attitude, interval, steps):
    """
    逐步推进计算姿态并返回四元数数组。
    
    :param attitude: 初始的 Attitude 对象
    :param interval: 时间步长，单位秒
    :param steps: 计算步骤数
    :return: 四元数数组
    """
    qs = []
    # 记录初始姿态的四元数
    rRotation = attitude.getRotation()
    qs.append([rRotation.getQ0(), rRotation.getQ1(), rRotation.getQ2(), rRotation.getQ3()])
    
    # 逐步推进计算
    dt = interval * 1.0  # 时间步长，单位秒
    for _ in range(steps):
        rattitude = attitude.shiftedBy(dt)  # 获取时间推进后的新姿态
        rRotation = rattitude.getRotation()
        qs.append([rRotation.getQ0(), rRotation.getQ1(), rRotation.getQ2(), rRotation.getQ3()])
        dt += interval
    
    return np.array(qs)

def quaternion_to_body_axes_orekit(quaternions):
    """
    使用 Orekit / Hipparchus，根据四元数计算卫星本体 XYZ 轴在惯性系中的朝向

    参数
    ----
    quaternions : array-like, shape (N, 4)
        每行是一个四元数 [q0, q1, q2, q3] = [w, x, y, z]

    返回
    ----
    list of dict
        [
          {
            "x": [x_x, x_y, x_z],
            "y": [y_x, y_y, y_z],
            "z": [z_x, z_y, z_z],
          },
          ...
        ]
    """
    results = []

    for q in quaternions:
        # 确保是 Python float（避免 JCC / Java 类型问题）
        q0, q1, q2, q3 = map(float, q)

        # 构造 Rotation（reference -> body）
        rotation = Rotation(q0, q1, q2, q3, False)

        # 卫星本体坐标轴
        body_x = Vector3D.PLUS_I
        body_y = Vector3D.PLUS_J
        body_z = Vector3D.PLUS_K

        # 计算在参考系中的朝向
        x_ref = rotation.applyInverseTo(body_x)
        y_ref = rotation.applyInverseTo(body_y)
        z_ref = rotation.applyInverseTo(body_z)

        results.append({
            "x": [x_ref.getX(), x_ref.getY(), x_ref.getZ()],
            "y": [y_ref.getX(), y_ref.getY(), y_ref.getZ()],
            "z": [z_ref.getX(), z_ref.getY(), z_ref.getZ()],
        })

    return results

def quaternion_body_axes_to_csv_orekit(quaternions, csv_path, *, newline=""):
    """
    将 quaternion_to_body_axes_orekit 的结果导出为 CSV 文件（时间序列、三轴、不含时间列）

    参数
    ----
    quaternions : array-like, shape (N, 4)
        每行四元数 [q0, q1, q2, q3] = [w, x, y, z]
    csv_path : str | pathlib.Path
        输出 CSV 文件路径

    生成的 CSV 列
    ----------
    x_x, x_y, x_z, y_x, y_y, y_z, z_x, z_y, z_z

    返回
    ----
    str
        写出的 csv_path（字符串）
    """
    axes_list = quaternion_to_body_axes_orekit(quaternions)

    header = ["x_x","x_y","x_z","y_x","y_y","y_z","z_x","z_y","z_z"]

    # 兼容 Path 对象
    csv_path_str = str(csv_path)

    with open(csv_path_str, "w", encoding="utf-8", newline=newline) as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for item in axes_list:
            x = item["x"]
            y = item["y"]
            z = item["z"]
            writer.writerow([
                x[0], x[1], x[2],
                y[0], y[1], y[2],
                z[0], z[1], z[2],
            ])

    return csv_path_str

def test_compute_attitude_from_q():
    # 设置测试配置（使用四元数）
    config = {
        'year': 2023,
        'month': 1,
        'day': 1,
        'hour': 12,
        'minute': 0,
        'second': 0.0,
        # 'quaternion': [0.7071, 0.0, 0.7071, 0.0],  # 四元数表示的旋转（90度绕Z轴）
        'quaternion': [0.7071, 0.7071, 0.0, 0.0],  # 四元数表示的旋转
        'spin': [0.002, 0.001, 0.005],  # 角速度（单位：rad/s）
        'acceleration': [0.0, 0.0, 0.00],  # 角加速度（单位：rad/s^2）
        'interval': 1,  # 时间步长单位为1秒
        'steps': 10142  # 计算steps个时间步
    }
    
    # 调用 compute_attitude_from_q 函数
    result = compute_attitude_from_q(config)
    
    # 输出计算结果（四元数）
    print("Test Result (compute_attitude_from_q):")
    # print(result)
    print('='*60)
    # print(quaternion_to_body_axes_orekit(result))
    path = quaternion_body_axes_to_csv_orekit(result, "b_body_axes.csv")
    print(f"Test passed. CSV file saved to: {path}")

def test_compute_attitude_from_dcm():
    # 设置测试配置（使用方向余弦矩阵）
    config = {
        'year': 2023,
        'month': 1,
        'day': 1,
        'hour': 12,
        'minute': 0,
        'second': 0.0,
        'dcm': [
            [0.866, -0.5, 0],  # 旋转矩阵（假设是绕Z轴旋转30度）
            [0.5, 0.866, 0],
            [0, 0, 1]
        ],
        'spin': [0.0, 0.0, 0.003],  # 角速度（单位：rad/s）
        'acceleration': [0.0, 0.0, 0.0],  # 角加速度（单位：rad/s^2）
        'interval': 1,  # 时间步长为1秒
        'steps': 10142  # 计算10142个时间步
    }
    
    # 调用 compute_attitude_from_dcm 函数
    result = compute_attitude_from_dcm(config)
    
    # 输出计算结果（四元数）
    print("Test Result (compute_attitude_from_dcm):")
    # print(result)

    path = quaternion_body_axes_to_csv_orekit(result, "b_body_axes.csv")
    print(f"Test passed. CSV file saved to: {path}")


if __name__ == "__main__":
    test_compute_attitude_from_q()
    # test_compute_attitude_from_dcm()
    pass