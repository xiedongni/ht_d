import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum
from utils.utils import normalize_vector, apply_gimbal_rotation, calculate_cross_product

# ==================== 枚举定义 ====================
class MainThrusterSystem(Enum):
    """主推进系统类型"""
    CHEMICAL = "chemical"          # 化学推进
    ELECTRIC = "electric"          # 电推进
    SOLID = "solid"                # 固体推进
    NUCLEAR = "nuclear"            # 核热推进
    SOLAR_SAIL = "solar_sail"      # 太阳帆

class ChemicalSubtype(Enum):
    """化学推进子类型"""
    STORABLE = "storable"          # 常温推进（可储存）
    CRYOGENIC = "cryogenic"        # 低温推进
    METHANE = "methane"            # 甲烷推进

class ElectricSubtype(Enum):
    """电推进子类型"""
    HALL_THRUSTER = "hall_thruster"    # 霍尔推进器
    ION_THRUSTER = "ion_thruster"      # 离子推进器

class NuclearSubtype(Enum):
    """核热推进子类型"""
    SOLID_CORE = "solid_core"      # 固体堆芯
    GAS_CORE = "gas_core"          # 气体堆芯
    NUCLEAR_ELECTRIC = "nuclear_electric"  # 核电推进
    FISSION_FRAGMENT = "fission_fragment"  # 裂变碎片

class SailSubtype(Enum):
    """太阳帆子类型"""
    FLAT_SAIL = "flat_sail"          # 平面帆
    SPIN_SAIL = "spin_sail"          # 旋转帆
    SOLAR_PHOTON = "solar_photon"    # 太阳光子推进
    LASER_SAIL = "laser_sail"        # 激光帆

# ==================== 主推进器基类 ====================
@dataclass
class MainThruster:
    """主推进器基类"""
    name: str
    thruster_type: MainThrusterSystem

    # 推力参数
    max_thrust: float
    current_thrust: float = 0.0
    isp: float = 300.0
    fuel_efficiency: float = 1.00  # 燃料效率，范围0-1

    # 燃料参数
    fuel_type: str = "未知"
    fuel_density: Optional[float] = None
    current_fuel: float = 1000.0
    max_fuel: float = 2000.0

    # 摆动参数
    max_gimbal_angle: float = 5.0
    current_gimbal_angle: Optional[List[float]] = None

    # 安装参数
    position: Optional[List[float]] = None
    direction: Optional[List[float]] = None

    # 特性
    can_gimbal: bool = True
    can_throttle: bool = True

    def __post_init__(self):
        """初始化后验证和标准化"""
        if self.current_gimbal_angle is None:
            self.current_gimbal_angle = [0.0, 0.0]
        if self.position is None:
            self.position = [0.0, 0.0, 0.0]
        if self.direction is None:
            self.direction = [1.0, 0.0, 0.0]

        self.max_gimbal_angle = max(0.0, min(self.max_gimbal_angle, 10.5))
        self.fuel_efficiency = max(0.0, min(self.fuel_efficiency, 1.0))
        self.current_thrust = max(0.0, min(self.current_thrust, self.max_thrust))
        self.current_fuel = max(0.0, min(self.current_fuel, self.max_fuel))
        self.direction = normalize_vector(self.direction)
        self._limit_gimbal_angles()

    def _limit_gimbal_angles(self):
        """限制摆动角度在允许范围内"""
        for i in range(2):
            self.current_gimbal_angle[i] = max(-self.max_gimbal_angle,
                                               min(self.current_gimbal_angle[i],
                                                   self.max_gimbal_angle))

    def get_fuel_flow_rate(self) -> float:
        """计算燃料流量 (kg/s)"""
        if self.current_thrust <= 0 or self.isp <= 0 or self.fuel_efficiency <= 0:
            return 0.0
        g0 = 9.80665
        thrust = min(self.current_thrust, self.max_thrust)
        return thrust / (self.isp * g0 * self.fuel_efficiency)

    def get_max_operation_time(self) -> float:
        """基于当前燃料计算最大工作时间 (s)"""
        flow_rate = self.get_fuel_flow_rate()
        return self.current_fuel / flow_rate if flow_rate > 0 else 0.0

    def get_thrust_vector(self, swing_angles: Optional[List[float]] = None) -> List[float]:
        """获取推力向量"""
        thrust = min(self.current_thrust, self.max_thrust)
        if swing_angles:
            self.current_gimbal_angle = swing_angles.copy()
            self._limit_gimbal_angles()
        if self.can_gimbal and any(angle != 0 for angle in self.current_gimbal_angle):
            direction = apply_gimbal_rotation(self.direction,
                                              self.current_gimbal_angle[0],
                                              self.current_gimbal_angle[1])
        else:
            direction = self.direction
        return [thrust * d for d in direction]

    def get_torque_vector(self, thrust_vector: Optional[List[float]] = None) -> List[float]:
        """计算力矩向量：τ = r × F"""
        if thrust_vector is None:
            thrust_vector = self.get_thrust_vector()
        return calculate_cross_product(self.position, thrust_vector)

    def fuel_consumption(self, delta_time: float) -> Tuple[float, float]:
        """计算在给定时间内的燃料消耗量"""
        flow_rate = self.get_fuel_flow_rate()
        if flow_rate <= 0 or self.current_fuel <= 0:
            return 0.0, 0.0
        actual_time = min(delta_time, self.get_max_operation_time())
        consumption = flow_rate * actual_time
        self.current_fuel = max(0.0, self.current_fuel - consumption)
        return consumption, actual_time

    def set_gimbal_angle(self, pitch: float, yaw: float):
        """设置发动机当前摆动角度"""
        self.current_gimbal_angle = [pitch, yaw]
        self._limit_gimbal_angles()

    def get_status(self) -> Dict[str, Any]:
        """获取推进器状态"""
        return {
            "name": self.name,
            "thruster_type": self.thruster_type.value,
            "max_thrust": self.max_thrust,
            "current_thrust": self.current_thrust,
            "isp": self.isp,
            "fuel_efficiency": self.fuel_efficiency,
            "fuel_type": self.fuel_type,
            "fuel_density": self.fuel_density,
            "current_fuel": self.current_fuel,
            "max_fuel": self.max_fuel,
            "fuel_percentage": (self.current_fuel / self.max_fuel * 100) if self.max_fuel > 0 else 0,
            "max_gimbal_angle": self.max_gimbal_angle,
            "current_gimbal_angle": self.current_gimbal_angle,
            "position": self.position,
            "direction": self.direction,
            "can_gimbal": self.can_gimbal,
            "can_throttle": self.can_throttle,
        }

# ==================== 化学推进器 ====================
class ChemicalThruster(MainThruster):
    def __init__(self,
                 name: str = "化学推进发动机",
                 chemical_subtype: ChemicalSubtype = ChemicalSubtype.STORABLE,
                 fuel_type: str = "N2H4/N2O4",
                 max_thrust: float = 1000000.0,
                 current_thrust: float = 0.0,
                 isp: float = 320.0,
                 fuel_efficiency: float = 1.00,
                 fuel_density: Optional[float] = None,
                 current_fuel: float = 1000.0,
                 max_fuel: float = 2000.0,
                 max_gimbal_angle: float = 5.0,
                 current_gimbal_angle: Optional[List[float]] = None,
                 position: Optional[List[float]] = None,
                 direction: Optional[List[float]] = None,
                 can_gimbal: bool = True,
                 can_throttle: bool = True):
        super().__init__(
            name=name,
            thruster_type=MainThrusterSystem.CHEMICAL,
            max_thrust=max_thrust,
            current_thrust=current_thrust,
            isp=isp,
            fuel_efficiency=fuel_efficiency,
            fuel_type=fuel_type,
            fuel_density=fuel_density,
            current_fuel=current_fuel,
            max_fuel=max_fuel,
            max_gimbal_angle=max_gimbal_angle,
            current_gimbal_angle=current_gimbal_angle,
            position=position,
            direction=direction,
            can_gimbal=can_gimbal,
            can_throttle=can_throttle
        )
        self.chemical_subtype = chemical_subtype

    def get_status(self) -> Dict[str, Any]:
        status = super().get_status()
        status["chemical_subtype"] = self.chemical_subtype.value
        return status

# ==================== 电推进器 ====================
class ElectricThruster(MainThruster):
    def __init__(self,
                 name: str = "电推进发动机",
                 electric_subtype: ElectricSubtype = ElectricSubtype.HALL_THRUSTER,
                 fuel_type: str = "Xe",
                 max_thrust: float = 0.5,
                 current_thrust: float = 0.0,
                 isp: float = 1800.0,
                 fuel_efficiency: float = 1.00,
                 fuel_density: Optional[float] = None,
                 current_fuel: float = 100.0,
                 max_fuel: float = 150.0,
                 max_gimbal_angle: float = 2.0,
                 current_gimbal_angle: Optional[List[float]] = None,
                 position: Optional[List[float]] = None,
                 direction: Optional[List[float]] = None,
                 can_gimbal: bool = True,
                 can_throttle: bool = True):
        super().__init__(
            name=name,
            thruster_type=MainThrusterSystem.ELECTRIC,
            max_thrust=max_thrust,
            current_thrust=current_thrust,
            isp=isp,
            fuel_efficiency=fuel_efficiency,
            fuel_type=fuel_type,
            fuel_density=fuel_density,
            current_fuel=current_fuel,
            max_fuel=max_fuel,
            max_gimbal_angle=max_gimbal_angle,
            current_gimbal_angle=current_gimbal_angle,
            position=position,
            direction=direction,
            can_gimbal=can_gimbal,
            can_throttle=can_throttle
        )
        self.electric_subtype = electric_subtype

    def get_status(self) -> Dict[str, Any]:
        status = super().get_status()
        status["electric_subtype"] = self.electric_subtype.value
        return status

# ==================== 固体推进器 ====================
class SolidThruster(MainThruster):
    def __init__(self,
                 name: str = "固体推进发动机",
                 fuel_type: str = "APCP",
                 max_thrust: float = 2000000.0,
                 current_thrust: float = 0.0,
                 isp: float = 285.0,
                 fuel_efficiency: float = 1.00,
                 fuel_density: Optional[float] = None,
                 current_fuel: float = 5000.0,
                 max_fuel: float = 10000.0,
                 max_gimbal_angle: float = 0.0,
                 current_gimbal_angle: Optional[List[float]] = None,
                 position: Optional[List[float]] = None,
                 direction: Optional[List[float]] = None,
                 can_gimbal: bool = False,
                 can_throttle: bool = False):
        super().__init__(
            name=name,
            thruster_type=MainThrusterSystem.SOLID,
            max_thrust=max_thrust,
            current_thrust=current_thrust,
            isp=isp,
            fuel_efficiency=fuel_efficiency,
            fuel_type=fuel_type,
            fuel_density=fuel_density,
            current_fuel=current_fuel,
            max_fuel=max_fuel,
            max_gimbal_angle=max_gimbal_angle,
            current_gimbal_angle=current_gimbal_angle,
            position=position,
            direction=direction,
            can_gimbal=can_gimbal,
            can_throttle=can_throttle
        )

    def get_status(self) -> Dict[str, Any]:
        return super().get_status()

# ==================== 核热推进器 ====================
class NuclearThruster(MainThruster):
    def __init__(self,
                 name: str = "核热推进发动机",
                 nuclear_subtype: NuclearSubtype = NuclearSubtype.SOLID_CORE,
                 fuel_type: str = "LH2",
                 max_thrust: float = 100000.0,
                 current_thrust: float = 0.0,
                 isp: float = 850.0,
                 fuel_efficiency: float = 1.00,
                 fuel_density: Optional[float] = None,
                 current_fuel: float = 500.0,
                 max_fuel: float = 1000.0,
                 max_gimbal_angle: float = 7.0,
                 current_gimbal_angle: Optional[List[float]] = None,
                 position: Optional[List[float]] = None,
                 direction: Optional[List[float]] = None,
                 can_gimbal: bool = True,
                 can_throttle: bool = True):
        super().__init__(
            name=name,
            thruster_type=MainThrusterSystem.NUCLEAR,
            max_thrust=max_thrust,
            current_thrust=current_thrust,
            isp=isp,
            fuel_efficiency=fuel_efficiency,
            fuel_type=fuel_type,
            fuel_density=fuel_density,
            current_fuel=current_fuel,
            max_fuel=max_fuel,
            max_gimbal_angle=max_gimbal_angle,
            current_gimbal_angle=current_gimbal_angle,
            position=position,
            direction=direction,
            can_gimbal=can_gimbal,
            can_throttle=can_throttle
        )
        self.nuclear_subtype = nuclear_subtype

    def get_status(self) -> Dict[str, Any]:
        status = super().get_status()
        status["nuclear_subtype"] = self.nuclear_subtype.value
        return status

# ==================== 太阳帆 ====================
class SolarSail(MainThruster):
    @staticmethod
    def calculate_sail_thrust(sail_area: float, reflectivity: float) -> float:
        base_pressure = 4.56e-6  # N/m²
        return sail_area * base_pressure * (1 + reflectivity)

    def __init__(self,
                 name: str = "太阳帆",
                 sail_subtype: SailSubtype = SailSubtype.FLAT_SAIL,
                 sail_area: float = 1000.0,
                 reflectivity: float = 0.9,
                 areal_density: float = 0.001,
                 fuel_type: str = "光子动量",
                 fuel_density: Optional[float] = None,
                 max_gimbal_angle: float = 15.0,
                 current_gimbal_angle: Optional[List[float]] = None,
                 position: Optional[List[float]] = None,
                 direction: Optional[List[float]] = None,
                 can_gimbal: bool = True,
                 can_throttle: bool = False):
        # 计算推力
        max_thrust = self.calculate_sail_thrust(sail_area, reflectivity)
        # 计算燃料效率
        fuel_efficiency = reflectivity * 0.8
        isp = 10000000.0
        super().__init__(
            name=name,
            thruster_type=MainThrusterSystem.SOLAR_SAIL,
            max_thrust=max_thrust,
            current_thrust=max_thrust,
            isp=isp,
            fuel_efficiency=fuel_efficiency,
            fuel_type=fuel_type,
            fuel_density=fuel_density,
            current_fuel=0.0,
            max_fuel=0.0,
            max_gimbal_angle=max_gimbal_angle,
            current_gimbal_angle=current_gimbal_angle,
            position=position,
            direction=direction,
            can_gimbal=can_gimbal,
            can_throttle=can_throttle
        )
        self.sail_subtype = sail_subtype
        self.sail_area = sail_area
        self.reflectivity = reflectivity
        self.areal_density = areal_density

    def get_fuel_flow_rate(self) -> float:
        """太阳帆没有燃料消耗，返回0"""
        return 0.0
    
    def get_max_operation_time(self) -> float:
        """太阳帆可以无限工作"""
        return float('inf')

    def get_status(self) -> Dict[str, Any]:
        status = super().get_status()
        status.update({
            "sail_subtype": self.sail_subtype.value,
            "sail_area": self.sail_area,
            "reflectivity": self.reflectivity,
            "areal_density": self.areal_density,
            "total_mass": self.sail_area * self.areal_density,
        })
        return status

# ==================== 推进器工厂类 ====================
class MainThrusterFactory:
    """推进器工厂类，用于创建各种类型的推进器"""
    
    THRUSTER_CLASSES = {
        MainThrusterSystem.CHEMICAL: ChemicalThruster,
        MainThrusterSystem.ELECTRIC: ElectricThruster,
        MainThrusterSystem.SOLID: SolidThruster,
        MainThrusterSystem.NUCLEAR: NuclearThruster,
        MainThrusterSystem.SOLAR_SAIL: SolarSail,
    }

    @staticmethod
    def create_thruster(thruster_type: MainThrusterSystem, **kwargs) -> MainThruster:
        thruster_class = MainThrusterFactory.THRUSTER_CLASSES.get(thruster_type)
        if not thruster_class:
            raise ValueError(f"未知的推进类型: {thruster_type}")
        return thruster_class(**kwargs)