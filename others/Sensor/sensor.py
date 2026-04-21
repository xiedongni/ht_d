import numpy as np
from numpy import sin, cos, arccos, arctan2, sqrt
from typing import Optional, Dict, List, Any
import time
import yaml

class Sensor:
    """
    模拟追踪航天器上的相机/跟踪敏感器
    功能：
    - 根据红方(追踪星)的位置和姿态，计算蓝方（目标星）在本体系下的方向
    - 考虑相机安装位置偏移(cam_position_body)
    - 检查每个蓝方是否在相机视场内
    - 可选检查太阳是否造成干扰(通过 enable_sun 启用，并设置相关角度)
    - 输出每个蓝方理想的视线角(方位角、俯仰角)和距离(可添加噪声)
    - 相机安装位置(光轴在本体系中的方向)可配置
    - 支持同时观测多个蓝方目标，并返回最近可见目标的信息
    """

    def __init__(self,
                 fov_deg: float = 5.0,                     # 相机视场半锥角（度）
                 enable_sun: bool = False,                  # 是否启用太阳干扰检查
                 sun_avoid_deg: Optional[float] = None,     # 太阳规避角（度），启用太阳干扰功能时至少提供一个
                 sun_radius_deg: Optional[float] = None,    # 太阳视半径（度），启用太阳干扰功能时至少提供一个
                 enable_noise: bool = False,                 # 是否启用测量噪声
                 angle_noise_std_deg: Optional[float] = None, # 角度噪声标准差（度），启用噪声时若为None则使用默认值0.1
                 range_noise_fixed: Optional[float] = None,   # 距离噪声固定部分标准差（米），启用噪声时若为None则使用默认值1.0
                 range_noise_relative: Optional[float] = None,# 距离噪声相对部分标准差（比例，如0.01表示1%），启用噪声时若为None则默认为0.0
                 noise_seed: Optional[int] = None,           # 随机数种子，用于噪声的可重复性
                 cam_axis_body: np.ndarray = np.array([0, 0, 1]),   # 相机光轴在本体系中的方向（单位向量）
                 cam_position_body: np.ndarray = np.array([0, 0, 0]) # 相机光心在本体系中的位置（米）
                 ):
        """ 
        初始化敏感器参数。
        """
        self.fov_rad = np.radians(fov_deg)
        self.enable_sun = enable_sun

        if self.enable_sun:
            if sun_avoid_deg is None and sun_radius_deg is None:
                raise ValueError("启用了太阳干扰功能,但未提供参数太阳规避角(sun_avoid_deg)或太阳视半径(sun_radius_deg)的数值")
            self.sun_avoid_rad = np.radians(sun_avoid_deg) if sun_avoid_deg is not None else None
            self.sun_radius_rad = np.radians(sun_radius_deg) if sun_radius_deg is not None else None
        else:
            # 未启用太阳干扰功能，忽略所有太阳参数
            self.sun_avoid_rad = None
            self.sun_radius_rad = None

        # 噪声相关初始化
        self.enable_noise = enable_noise
        if self.enable_noise:
            # 角度噪声默认 0.1 度
            if angle_noise_std_deg is None:
                angle_noise_std_deg = 0.1
            self.angle_noise_std_rad = np.radians(angle_noise_std_deg)

            # 距离噪声：固定部分默认 1.0 米，相对部分默认 0.0（即不启用）
            if range_noise_fixed is None:
                range_noise_fixed = 1.0
            if range_noise_relative is None:
                range_noise_relative = 0.0
            self.range_noise_fixed = range_noise_fixed
            self.range_noise_relative = range_noise_relative

            # 创建独立的随机数生成器
            self.rng = np.random.RandomState(noise_seed)
        else:
            self.angle_noise_std_rad = 0.0
            self.range_noise_fixed = 0.0
            self.range_noise_relative = 0.0
            self.rng = None

        # 相机光轴方向（归一化）
        self.cam_axis_body = np.asarray(cam_axis_body, dtype=float).flatten()
        norm = np.linalg.norm(self.cam_axis_body)
        if norm < 1e-6:
            raise ValueError("参数相机光轴(cam_axis_body)不能为零向量")
        self.cam_axis_body /= norm
        # 相机安装位置
        self.cam_position_body = np.asarray(cam_position_body, dtype=float).flatten()

    def _quat_to_matrix(self, q: np.ndarray) -> np.ndarray:
        """
        将四元数 [w, x, y, z] 转换为旋转矩阵(惯性 -> 本体)
        """
        w, x, y, z = q
        return np.array([
            [1 - 2*(y**2 + z**2),     2*(x*y - w*z),       2*(x*z + w*y)],
            [2*(x*y + w*z),           1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
            [2*(x*z - w*y),           2*(y*z + w*x),       1 - 2*(x**2 + y**2)]
        ])

    def _quat_rotate(self, v_iner: np.ndarray, quat: np.ndarray) -> np.ndarray:
        """
        使用四元数将惯性向量旋转到本体坐标系。
        """
        R = self._quat_to_matrix(quat)
        return R @ v_iner

    def _quat_rotate_inv(self, v_body: np.ndarray, quat: np.ndarray) -> np.ndarray:
        """
        使用四元数将本体向量旋转到惯性坐标系。
        """
        R = self._quat_to_matrix(quat)
        return R.T @ v_body

    def observe(self,
                pos_red: np.ndarray,                     # 红方位置（惯性系）
                quat_red: np.ndarray,                    # 红方姿态四元数 [w, x, y, z] 惯性->本体
                pos_blue_list: List[np.ndarray],         # 蓝方位置列表（惯性系）
                sun_dir_iner: Optional[np.ndarray] = None  # 太阳方向单位向量（惯性系），仅当启用太阳干扰功能时必须提供
                ) -> Dict[str, Any]:
        """
        根据当前状态计算对所有蓝方目标的观测结果。
        返回字典包含：
            - 每个蓝方的观测结果子字典，键为 "blue_0", "blue_1", ...
            - "closest_visible_blue": 可见(满足视场且未被太阳覆盖)且距离最近的目标信息字典，
              若无可见目标则为 None。该字典包含该蓝方的索引、距离、方位角、俯仰角以及
              (若启用太阳干扰) sun_cover 和 valid 标志。
        每个蓝方子字典的字段与单目标版本相同，取决于是否启用太阳干扰功能。
        """
        # 计算相机在惯性系中的位置
        cam_offset_iner = self._quat_rotate_inv(self.cam_position_body, quat_red)
        cam_pos_iner = pos_red + cam_offset_iner

        # 如果启用了太阳干扰，计算太阳方向在本体系下的表示（仅需一次）
        if self.enable_sun:
            if sun_dir_iner is None:
                raise ValueError("启用了太阳干扰功能,但未提供太阳方向向量(sun_dir_iner)")
            sun_dir_norm = np.asarray(sun_dir_iner, dtype=float).flatten()
            norm_sun = np.linalg.norm(sun_dir_norm)
            if norm_sun < 1e-6:
                raise ValueError("太阳方向向量(sun_dir_iner)不能为零")
            sun_dir_iner_unit = sun_dir_norm / norm_sun
            sun_dir_body = self._quat_rotate(sun_dir_iner_unit, quat_red)
        else:
            sun_dir_body = None

        results = {}
        # 存储可见目标信息，用于后续找出最近者（使用测量距离排序）
        visible_targets = []

        for idx, pos_blue in enumerate(pos_blue_list):
            # 目标相对于相机的位置矢量（惯性系）
            rel_pos_cam_iner = pos_blue - cam_pos_iner
            rng_true = np.linalg.norm(rel_pos_cam_iner)

            # 处理距离为零的特殊情况
            if rng_true < 1e-6:
                base_result = {
                    'in_fov': False,
                    'azimuth_rad': 0.0,
                    'elevation_rad': 0.0,
                    'range_m': 0.0
                }
                if self.enable_sun:
                    base_result.update({
                        'sun_interfere': False,
                        'sun_cover': False,
                        'valid': False
                    })
                results[f"blue_{idx}"] = base_result
                continue

            # 将相对位置转换到本体坐标系
            rel_pos_body = self._quat_rotate(rel_pos_cam_iner, quat_red)
            target_dir_body = rel_pos_body / rng_true

            # 计算目标与光轴夹角（真实值）
            cos_theta = np.dot(target_dir_body, self.cam_axis_body)
            cos_theta = np.clip(cos_theta, -1.0, 1.0)
            theta_los = np.arccos(cos_theta)
            in_fov = theta_los <= self.fov_rad

            # 计算真实方位角、俯仰角
            x, y, z = target_dir_body
            az_true = np.arctan2(y, x)          # 范围 -pi 到 pi
            el_true = np.arctan2(z, np.sqrt(x**2 + y**2))

            # 如果启用了太阳干扰，计算相关标志（真实值）
            if self.enable_sun:
                # 太阳与光轴夹角（若启用了规避角）
                sun_interfere = False
                if self.sun_avoid_rad is not None:
                    cos_sun = np.dot(sun_dir_body, self.cam_axis_body)
                    cos_sun = np.clip(cos_sun, -1.0, 1.0)
                    alpha_sun = np.arccos(cos_sun)
                    sun_interfere = alpha_sun <= self.sun_avoid_rad

                # 目标与太阳夹角（若启用了覆盖判断）
                sun_cover = False
                if self.sun_radius_rad is not None:
                    cos_beta = np.dot(target_dir_body, sun_dir_body)
                    cos_beta = np.clip(cos_beta, -1.0, 1.0)
                    beta = np.arccos(cos_beta)
                    sun_cover = beta <= self.sun_radius_rad

                # 可见性（真实值）：在视场内，且不在太阳规避角内，且不被太阳覆盖
                valid_true = in_fov and not sun_interfere and not sun_cover
            else:
                # 未启用太阳干扰时，可见性仅由视场决定
                valid_true = in_fov

            # ---------- 添加噪声（如果需要） ----------
            if self.enable_noise:
                # 角度噪声（固定标准差）
                az_noisy = az_true + self.rng.normal(0, self.angle_noise_std_rad)
                el_noisy = el_true + self.rng.normal(0, self.angle_noise_std_rad)
                # 角度范围处理
                az_noisy = (az_noisy + np.pi) % (2 * np.pi) - np.pi
                el_noisy = np.clip(el_noisy, -np.pi/2, np.pi/2)

                # 距离噪声：混合固定部分 + 相对部分（标准差平方和开方）
                range_std = np.sqrt(self.range_noise_fixed**2 + (self.range_noise_relative * rng_true)**2)
                rng_noisy = rng_true + self.rng.normal(0, range_std)
                rng_noisy = max(rng_noisy, 0.0)   # 非负

                az_out, el_out, rng_out = np.degrees(az_noisy), np.degrees(el_noisy), rng_noisy
            else:
                az_out, el_out, rng_out = np.degrees(az_true), np.degrees(el_true), rng_true

            # 构建结果字典（使用真实值判断可见性，输出测量值）
            result = {
                'in_fov': in_fov,
                'azimuth_rad': az_out,
                'elevation_rad': el_out,
                'range_m': rng_out
            }

            if self.enable_sun:
                result.update({
                    'sun_interfere': sun_interfere,
                    'sun_cover': sun_cover,
                    'valid': valid_true   # 注意：这里使用真实值判断有效，不随噪声改变
                })

            results[f"blue_{idx}"] = result

            # 判断该目标是否可见（基于真实值，用于最近目标选择）
            is_visible = valid_true
            if is_visible:
                # 记录可见目标时，距离使用测量值（rng_out），这样最近目标选择也会受噪声影响
                visible_targets.append((idx, rng_out, az_out, el_out,
                                        result.get('sun_interfere'),
                                        result.get('sun_cover'),
                                        result.get('valid')))

        # 找出可见且距离最近的目标（按测量距离排序）
        if visible_targets:
            visible_targets.sort(key=lambda x: x[1])   # 按距离（测量值）排序
            best_idx, best_rng, best_az, best_el, best_si, best_sc, best_v = visible_targets[0]
            closest_info = {
                'index': best_idx,
                'range_m': best_rng,
                'azimuth_rad': best_az,
                'elevation_rad': best_el
            }
            if self.enable_sun:
                closest_info.update({
                    'sun_interfere': best_si,
                    'sun_cover': best_sc,
                    'valid': best_v
                })
        else:
            closest_info = None

        return results, closest_info
    
    @classmethod
    def read_yaml_config(cls, yaml_file_path: str) -> 'Sensor':
        """
        从YAML配置文件读取敏感器配置

        参数:
            yaml_file_path: YAML配置文件路径

        返回:
            配置好的Sensor实例
        """
        try:
            with open(yaml_file_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"错误: 配置文件 {yaml_file_path} 未找到")
        except yaml.YAMLError as e:
            raise ValueError(f"错误: YAML文件解析失败 - {e}")

        # 检查顶层键
        if 'sensor' not in config:
            raise ValueError("配置文件缺少顶层键 'sensor'，请按照格式编写")

        config = config['sensor']

        # 将列表转换为 numpy 数组
        if 'cam_axis_body' in config:
            config['cam_axis_body'] = np.array(config['cam_axis_body'])
        if 'cam_position_body' in config:
            config['cam_position_body'] = np.array(config['cam_position_body'])

        # 使用配置字典创建 Sensor 实例
        return cls(**config)