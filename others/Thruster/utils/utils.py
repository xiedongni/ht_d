import math
from typing import List

def normalize_vector(vector: List[float]) -> List[float]:
    length = math.sqrt(sum(v**2 for v in vector))
    return [v/length for v in vector] if length > 0 else [0.0, 0.0, 0.0]

def apply_gimbal_rotation(direction: List[float], pitch: float, yaw: float) -> List[float]:
    dx, dy, dz = direction
    pitch_rad = math.radians(pitch)
    yaw_rad = math.radians(yaw)

    x_pitch = dx * math.cos(pitch_rad) - dz * math.sin(pitch_rad)
    z_pitch = dx * math.sin(pitch_rad) + dz * math.cos(pitch_rad)

    x_final = x_pitch * math.cos(yaw_rad) - dy * math.sin(yaw_rad)
    y_final = x_pitch * math.sin(yaw_rad) + dy * math.cos(yaw_rad)
    z_final = z_pitch

    return normalize_vector([x_final, y_final, z_final])

def calculate_cross_product(a: List[float], b: List[float]) -> List[float]:
    ax, ay, az = a
    bx, by, bz = b
    return [ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx]

def format_fuel_consumption(fuel_kg: float, engine_type: str = "main") -> str:
    """格式化燃料消耗显示"""
    if engine_type == "main":
        # 主发动机燃料消耗大，显示3位小数
        if fuel_kg >= 1000:
            return f"{fuel_kg/1000:.3f} t"  # 吨
        elif fuel_kg >= 1:
            return f"{fuel_kg:.3f} kg"
        else:
            return f"{fuel_kg:.6f} kg"
    else:
        # 姿控发动机燃料消耗小，显示6位小数
        if fuel_kg >= 1:
            return f"{fuel_kg:.3f} kg"
        elif fuel_kg >= 0.001:
            return f"{fuel_kg*1000:.3f} g"  # 克
        elif fuel_kg >= 0.000001:
            return f"{fuel_kg*1000:.6f} g"  # 毫克精度
        else:
            return f"{fuel_kg:.9f} kg"