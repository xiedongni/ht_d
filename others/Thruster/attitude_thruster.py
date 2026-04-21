import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum
from utils.utils import normalize_vector

# ==================== 枚举定义 ====================
class AttitudeThrusterSystem(Enum):
    """姿控推进器类型"""
    MONOPROPELLANT = "monopropellant"      # 单组元化学推进
    BIPROPELLANT = "bipropellant"          # 双组元姿控推进
    COLD_GAS = "cold_gas"                  # 冷气推进
    MICRO_ELECTRIC = "micro_electric"      # 微型电推进

class MonopropellantSubtype(Enum):
    """单组元化学推进子类型"""
    HYDRAZINE = "hydrazine"                # 单组元联氨
    GREEN = "green"                        # 绿色推进剂

class MicroElectricSubtype(Enum):
    """微型电推进子类型"""
    PULSED_PLASMA = "pulsed_plasma"        # 脉冲等离子推进
    FIELD_EMISSION = "field_emission"      # 场发射电推进

# ==================== 姿控推进器基类 ====================
@dataclass
class AttitudeThruster:
    """姿控推进器基类"""
    name: str
    thruster_type: AttitudeThrusterSystem
    
    # 额定推力参数
    rated_thrust: float = 0.0  # N, 额定推力（最大推力）
    
    # 效率参数
    fuel_efficiency: float = 1.00  # 燃料效率 0-1
    
    # 燃料参数
    fuel_type: str = "未知"  # 燃料类型
    fuel_density: Optional[float] = None  # kg/m³, 燃料密度
    current_fuel: float = 50.0   # kg, 当前燃料量
    max_fuel: float = 100.0  # kg, 最大燃料容量
    
    # 比冲参数
    ips: float = 1000.0  # s, 比冲
    
    # 脉冲特性
    min_impulse_bit: float = 1.0   # N·s, 最小冲量（最小脉冲冲量）
    max_impulse_duration: float = 1.0  # s, 最大脉冲持续时间
    min_impulse_duration: float = 0.1  # s, 最小脉冲持续时间
    
    # 安装位置和方向（固定，无摆动）
    position: Optional[List[float]] = None  # [x, y, z] (m)，相对于航天器质心
    direction: Optional[List[float]] = None  # 推力方向 [dx, dy, dz]，单位向量
    
    # 工作状态
    is_active: bool = False  # 是否正在工作
    total_firing_time: float = 0.0  # 累计点火时间(s)
    total_impulse: float = 0.0  # 累计产生的总冲量(N·s)
    
    # 脉冲工作参数
    pulse_width: float = 0.0  # s, 当前脉冲宽度
    pulse_start_time: Optional[float] = None  # 脉冲开始时间
    
    def __post_init__(self):
        """初始化后验证"""
        if self.position is None:
            self.position = [0.0, 0.0, 0.0]
        if self.direction is None:
            self.direction = [1.0, 0.0, 0.0]
        self.fuel_efficiency = max(0.0, min(self.fuel_efficiency, 1.0))
        self.ips = max(self.ips, 0.0)
        self.current_fuel = max(0.0, min(self.current_fuel, self.max_fuel))
        self.direction = normalize_vector(self.direction)
        
        # 验证推力范围（姿控发动机推力通常较小）
        if self.rated_thrust > 10000:
            print(f"警告: 姿控推进器推力 {self.rated_thrust} N 可能过大")
        
        # 验证脉冲持续时间
        if self.min_impulse_duration <= 0:
            raise ValueError(f"最小脉冲持续时间 {self.min_impulse_duration} s 必须大于0")
        if self.max_impulse_duration <= self.min_impulse_duration:
            raise ValueError(f"最大脉冲持续时间 {self.max_impulse_duration} s 必须大于最小脉冲持续时间 {self.min_impulse_duration} s")
        if self.min_impulse_bit <= 0:
            raise ValueError(f"最小冲量 {self.min_impulse_bit} N·s 必须大于0")
    
    def get_fuel_flow_rate(self) -> float:
        """计算燃料流量 (kg/s) - 基于额定推力和比冲，考虑燃料效率"""
        if self.rated_thrust <= 0 or self.ips <= 0 or self.fuel_efficiency <= 0:
            return 0.0
        g0 = 9.80665
        return self.rated_thrust / (self.ips * g0 * self.fuel_efficiency)
    
    def get_max_operation_time(self) -> float:
        """基于当前燃料计算最大工作时间 (s)"""
        flow_rate = self.get_fuel_flow_rate()
        return self.current_fuel / flow_rate if flow_rate > 0 else 0.0
    
    def get_thrust_vector(self) -> List[float]:
        """获取推力向量"""
        if not self.is_active:
            return [0.0, 0.0, 0.0]
        return [self.rated_thrust * d for d in self.direction]
    
    def get_torque_vector(self) -> List[float]:
        """计算力矩向量：τ = r × F"""
        if not self.is_active:
            return [0.0, 0.0, 0.0]
        thrust = self.get_thrust_vector()
        rx, ry, rz = self.position
        fx, fy, fz = thrust
        return [ry*fz - rz*fy, rz*fx - rx*fz, rx*fy - ry*fx]
    
    def fire_pulse(self, pulse_width: float) -> float:
        """点火一个脉冲，返回实际产生的冲量 (N·s)"""
        if pulse_width < self.min_impulse_duration:
            print(f"警告: 脉冲宽度 {pulse_width}s 小于最小脉冲持续时间 {self.min_impulse_duration}s")
            return 0.0
        
        if pulse_width > self.max_impulse_duration:
            print(f"警告: 脉冲宽度 {pulse_width}s 大于最大脉冲持续时间 {self.max_impulse_duration}s，将使用最大值")
            pulse_width = self.max_impulse_duration
        
        # 计算产生的冲量
        impulse = self.rated_thrust * pulse_width
        
        # 如果冲量小于最小冲量，调整脉冲宽度
        if impulse < self.min_impulse_bit:
            pulse_width = self.min_impulse_bit / self.rated_thrust
            impulse = self.min_impulse_bit
            print(f"注意: 调整脉冲宽度至 {pulse_width:.4f}s 以满足最小冲量要求")
        
        # 计算燃料消耗
        flow_rate = self.get_fuel_flow_rate()
        fuel_consumed = flow_rate * pulse_width
        
        if fuel_consumed > self.current_fuel:
            print(f"警告: 燃料不足，当前燃料 {self.current_fuel:.3f}kg，需要 {fuel_consumed:.3f}kg")
            pulse_width = self.current_fuel / flow_rate if flow_rate > 0 else 0
            impulse = self.rated_thrust * pulse_width
            fuel_consumed = self.current_fuel
            self.current_fuel = 0.0
        else:
            self.current_fuel -= fuel_consumed
        
        self.total_firing_time += pulse_width
        self.total_impulse += impulse
        self.pulse_width = pulse_width
        
        return impulse
    
    def start_firing(self):
        """开始连续点火"""
        self.is_active = True
    
    def stop_firing(self):
        """停止连续点火"""
        self.is_active = False
    
    def set_direction(self, dx: float, dy: float, dz: float):
        """设置推力方向"""
        self.direction = normalize_vector([dx, dy, dz])
    
    def get_impulse_for_rotation(self, desired_torque: List[float], dt: float = 1.0) -> float:
        """计算产生期望力矩所需的冲量"""
        torque = self.get_torque_vector()
        torque_mag = math.sqrt(sum(t**2 for t in torque))
        if torque_mag == 0:
            return 0.0
        desired_mag = math.sqrt(sum(t**2 for t in desired_torque))
        torque_ratio = desired_mag / torque_mag
        return self.rated_thrust * dt * torque_ratio
    
    def get_pulse_width_for_impulse(self, desired_impulse: float) -> float:
        """计算产生指定冲量所需的脉冲宽度"""
        if self.rated_thrust <= 0:
            return 0.0
        pulse_width = desired_impulse / self.rated_thrust
        if desired_impulse < self.min_impulse_bit:
            print(f"警告: 期望冲量 {desired_impulse} N·s 小于最小冲量 {self.min_impulse_bit} N·s")
            pulse_width = self.min_impulse_bit / self.rated_thrust
        if pulse_width > self.max_impulse_duration:
            print(f"警告: 所需脉冲宽度 {pulse_width}s 超过最大脉冲持续时间 {self.max_impulse_duration}s")
            pulse_width = self.max_impulse_duration
        return pulse_width
    
    def get_status(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "thruster_type": self.thruster_type.value,
            "rated_thrust": self.rated_thrust,
            "ips": self.ips,
            "fuel_efficiency": self.fuel_efficiency,
            "fuel_type": self.fuel_type,
            "fuel_density": self.fuel_density,
            "current_fuel": self.current_fuel,
            "max_fuel": self.max_fuel,
            "fuel_percentage": (self.current_fuel / self.max_fuel * 100) if self.max_fuel > 0 else 0,
            "min_impulse_bit": self.min_impulse_bit,
            "max_impulse_duration": self.max_impulse_duration,
            "min_impulse_duration": self.min_impulse_duration,
            "position": self.position,
            "direction": self.direction,
            "is_active": self.is_active,
            "total_firing_time": self.total_firing_time,
            "total_impulse": self.total_impulse,
            "fuel_flow_rate": self.get_fuel_flow_rate(),
            "max_operation_time": self.get_max_operation_time(),
        }

# ==================== 单组元化学推进器 ====================
class MonopropellantThruster(AttitudeThruster):
    """单组元化学推进姿控推进器"""
    def __init__(self,
                 name: str = "单组元姿控推进器",
                 monoprop_subtype: MonopropellantSubtype = MonopropellantSubtype.HYDRAZINE,
                 fuel_type: str = "N2H4",
                 rated_thrust: float = 10.0,
                 fuel_efficiency: float = 1.00,
                 ips: float = 230.0,
                 fuel_density: Optional[float] = None,
                 current_fuel: float = 50.0,
                 max_fuel: float = 100.0,
                 min_impulse_bit: float = 0.01,
                 max_impulse_duration: float = 5.0,
                 min_impulse_duration: float = 0.005,
                 position: Optional[List[float]] = None,
                 direction: Optional[List[float]] = None):
        super().__init__(
            name=name,
            thruster_type=AttitudeThrusterSystem.MONOPROPELLANT,
            rated_thrust=rated_thrust,
            fuel_efficiency=fuel_efficiency,
            fuel_type=fuel_type,
            fuel_density=fuel_density,
            current_fuel=current_fuel,
            max_fuel=max_fuel,
            ips=ips,
            min_impulse_bit=min_impulse_bit,
            max_impulse_duration=max_impulse_duration,
            min_impulse_duration=min_impulse_duration,
            position=position,
            direction=direction,
        )
        self.monoprop_subtype = monoprop_subtype
    
    def get_status(self) -> Dict[str, Any]:
        status = super().get_status()
        status["monoprop_subtype"] = self.monoprop_subtype.value
        return status

# ==================== 双组元姿控推进器 ====================
class BipropellantThruster(AttitudeThruster):
    """双组元姿控推进发动机"""
    
    def __init__(self,
                 name: str = "双组元姿控推进器",
                 fuel_type: str = "MMH/N2O4",
                 rated_thrust: float = 500.0,
                 fuel_efficiency: float = 1.00,
                 ips: float = 300.0,
                 fuel_density: Optional[float] = None,
                 current_fuel: float = 100.0,
                 max_fuel: float = 200.0,
                 min_impulse_bit: float = 0.01,
                 max_impulse_duration: float = 5.0,
                 min_impulse_duration: float = 0.005,
                 position: Optional[List[float]] = None,
                 direction: Optional[List[float]] = None):
        super().__init__(
            name=name,
            thruster_type=AttitudeThrusterSystem.BIPROPELLANT,
            rated_thrust=rated_thrust,
            fuel_efficiency=fuel_efficiency,
            fuel_type=fuel_type,
            fuel_density=fuel_density,
            current_fuel=current_fuel,
            max_fuel=max_fuel,
            ips=ips,
            min_impulse_bit=min_impulse_bit,
            max_impulse_duration=max_impulse_duration,
            min_impulse_duration=min_impulse_duration,
            position=position,
            direction=direction,
        )
    
    def get_status(self) -> Dict[str, Any]:
        return super().get_status()

# ==================== 冷气推进器 ====================
class ColdGasThruster(AttitudeThruster):
    """冷气推进姿控发动机"""
    def __init__(self,
                 name: str = "冷气姿控推进器",
                 fuel_type: str = "N2",
                 rated_thrust: float = 1.0,
                 fuel_efficiency: float = 1.00,
                 ips: float = 70.0,
                 fuel_density: Optional[float] = None,
                 current_fuel: float = 20.0,
                 max_fuel: float = 50.0,
                 min_impulse_bit: float = 0.00005,
                 max_impulse_duration: float = 15.0,
                 min_impulse_duration: float = 0.002,
                 position: Optional[List[float]] = None,
                 direction: Optional[List[float]] = None):
        super().__init__(
            name=name,
            thruster_type=AttitudeThrusterSystem.COLD_GAS,
            rated_thrust=rated_thrust,
            fuel_efficiency=fuel_efficiency,
            fuel_type=fuel_type,
            fuel_density=fuel_density,
            current_fuel=current_fuel,
            max_fuel=max_fuel,
            ips=ips,
            min_impulse_bit=min_impulse_bit,
            max_impulse_duration=max_impulse_duration,
            min_impulse_duration=min_impulse_duration,
            position=position,
            direction=direction,
        )
        self.simple_system = True
        self.can_use_residual_gas = True
    
    def get_status(self) -> Dict[str, Any]:
        status = super().get_status()
        status.update({
            "simple_system": self.simple_system,
            "can_use_residual_gas": self.can_use_residual_gas,
        })
        return status

# ==================== 微型电推进器 ====================
class MicroElectricThruster(AttitudeThruster):
    """微型电推进姿控发动机"""
    def __init__(self,
                 name: str = "微型电推进",
                 micro_subtype: MicroElectricSubtype = MicroElectricSubtype.FIELD_EMISSION,
                 fuel_type: str = "I2",
                 rated_thrust: float = 0.0001,
                 fuel_efficiency: float = 1.00,
                 ips: float = 2000.0,
                 fuel_density: Optional[float] = None,
                 current_fuel: float = 5.0,
                 max_fuel: float = 10.0,
                 min_impulse_bit: float = 1e-6,
                 max_impulse_duration: float = 3600.0,
                 min_impulse_duration: float = 0.001,
                 power_required: float = 40.0,
                 position: Optional[List[float]] = None,
                 direction: Optional[List[float]] = None):
        super().__init__(
            name=name,
            thruster_type=AttitudeThrusterSystem.MICRO_ELECTRIC,
            rated_thrust=rated_thrust,
            fuel_efficiency=fuel_efficiency,
            fuel_type=fuel_type,
            fuel_density=fuel_density,
            current_fuel=current_fuel,
            max_fuel=max_fuel,
            ips=ips,
            min_impulse_bit=min_impulse_bit,
            max_impulse_duration=max_impulse_duration,
            min_impulse_duration=min_impulse_duration,
            position=position,
            direction=direction,
        )
        self.micro_subtype = micro_subtype
        self.power_required = power_required

    def get_status(self) -> Dict[str, Any]:
        status = super().get_status()
        status.update({
            "micro_subtype": self.micro_subtype.value,
            "power_required": self.power_required,
        })
        return status

# ==================== 姿控推进器工厂类 ====================
class AttitudeThrusterFactory:
    """姿控推进器工厂类"""
    
    THRUSTER_CLASSES = {
        AttitudeThrusterSystem.MONOPROPELLANT: MonopropellantThruster,
        AttitudeThrusterSystem.BIPROPELLANT: BipropellantThruster,
        AttitudeThrusterSystem.COLD_GAS: ColdGasThruster,
        AttitudeThrusterSystem.MICRO_ELECTRIC: MicroElectricThruster,
    }
    
    @staticmethod
    def create_thruster(thruster_type: AttitudeThrusterSystem, **kwargs) -> AttitudeThruster:
        thruster_class = AttitudeThrusterFactory.THRUSTER_CLASSES.get(thruster_type)
        if not thruster_class:
            raise ValueError(f"未知的姿控推进器类型: {thruster_type}")
        return thruster_class(**kwargs)