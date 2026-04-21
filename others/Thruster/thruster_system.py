"""
航天器推进系统整合模块
整合主推进系统和姿控推进系统，提供统一的控制接口
"""
import numpy as np
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import copy
from main_thruster import *
from attitude_thruster import *
import time
import yaml
from utils.utils import normalize_vector, format_fuel_consumption

# ==================== 控制指令类 ====================
@dataclass
class ControlCommand:
    """控制指令基类"""
    engine_id: int  # 发动机ID
    duration: float  # 作用时间 (s)
    thrust: Optional[float] = None  # 推力大小 (N)，改为可选
    is_active: bool = True  # 是否激活该指令

@dataclass
class MainThrusterCommand(ControlCommand):
    """主发动机控制指令"""
    swing_angles: Optional[List[float]] = None  # 摆动角度 [pitch, yaw] (度)
    thrust_direction: Optional[List[float]] = None  # 推力方向（单位向量）

    def __post_init__(self):
        """主发动机必须设置推力"""
        if self.thrust is None:
            raise ValueError("主发动机指令必须指定推力")

@dataclass
class AttitudeThrusterCommand(ControlCommand):
    """姿控发动机控制指令"""
    pulse_width: Optional[float] = None  # 脉冲宽度 (s)，用于脉冲调制
    is_pulse_mode: bool = False  # 是否脉冲模式

    def __post_init__(self):
        """姿控发动机推力可选，如果未指定则为None"""
        pass

# ==================== 控制结果类 ====================
@dataclass
class ControlResult:
    """控制计算结果"""
    # 各发动机详细结果
    individual_results: List[Dict[str, Any]]  # 每个发动机的详细结果

    # 整合结果
    total_force: List[float]  # 总力 [Fx, Fy, Fz] (N)
    total_torque: List[float]  # 总力矩 [τx, τy, τz] (N·m)

    # 分类结果
    main_total_force: List[float]  # 主发动机总力
    main_total_torque: List[float]  # 主发动机总力矩
    attitude_total_force: List[float]  # 姿控发动机总力
    attitude_total_torque: List[float]  # 姿控发动机总力矩

    # 单个发动机力/力矩（字典形式）
    individual_forces: Dict[str, List[float]]  # 键: "main_0", "attitude_1"等
    individual_torques: Dict[str, List[float]]  # 键: "main_0", "attitude_1"等

    # 燃料消耗信息（每个发动机独立）
    individual_fuel_consumption: Dict[str, Dict[str, Any]]  # 键: "main_0", "attitude_1"

    # 实际作用时间（每个发动机独立）
    individual_durations: Dict[str, float]  # 键: "main_0", "attitude_1"

    # 约束检查
    constraints_violated: List[str]  # 违反的约束条件

    # 总运行时间（取最大值）
    total_duration: float  # 所有发动机中最大的作用时间

    def display_summary(self, detail_level: int = 1, show_individual: bool = False):
        """显示结果摘要

        参数:
            detail_level: 0=仅摘要, 1=分类摘要, 2=详细结果
            show_individual: 是否显示单个发动机结果
        """
        print("=" * 80)
        print("控制结果摘要")
        print("=" * 80)

        if detail_level >= 0:
            print(f"总力: [{self.total_force[0]:.1f}, {self.total_force[1]:.1f}, {self.total_force[2]:.1f}] N")
            print(f"总力矩: [{self.total_torque[0]:.1f}, {self.total_torque[1]:.1f}, {self.total_torque[2]:.1f}] N·m")
            print(f"总运行时间: {self.total_duration:.3f} s")

        if detail_level >= 1:
            print(f"\n主发动机总力: [{self.main_total_force[0]:.1f}, {self.main_total_force[1]:.1f}, {self.main_total_force[2]:.1f}] N")
            print(f"主发动机总力矩: [{self.main_total_torque[0]:.1f}, {self.main_total_torque[1]:.1f}, {self.main_total_torque[2]:.1f}] N·m")
            print(f"姿控发动机总力: [{self.attitude_total_force[0]:.3f}, {self.attitude_total_force[1]:.3f}, {self.attitude_total_force[2]:.3f}] N")
            print(f"姿控发动机总力矩: [{self.attitude_total_torque[0]:.3f}, {self.attitude_total_torque[1]:.3f}, {self.attitude_total_torque[2]:.3f}] N·m")

        if show_individual and self.individual_forces:
            print(f"\n单个发动机力:")
            for engine_key, force in sorted(self.individual_forces.items()):
                force_mag = math.sqrt(sum(f**2 for f in force))
                print(f"  {engine_key}: [{force[0]:.2f}, {force[1]:.2f}, {force[2]:.2f}] N (大小: {force_mag:.2f} N)")

            print(f"\n单个发动机力矩:")
            for engine_key, torque in sorted(self.individual_torques.items()):
                torque_mag = math.sqrt(sum(t**2 for t in torque))
                print(f"  {engine_key}: [{torque[0]:.2f}, {torque[1]:.2f}, {torque[2]:.2f}] N·m (大小: {torque_mag:.2f} N·m)")

        # 显示燃料消耗信息
        if self.individual_fuel_consumption:
            print(f"\n燃料消耗信息:")
            for engine_key, fuel_info in sorted(self.individual_fuel_consumption.items()):
                engine_type = "主" if engine_key.startswith("main") else "姿控"
                fuel_display = format_fuel_consumption(fuel_info['consumption'], engine_type)
                duration = self.individual_durations.get(engine_key, 0.0)
                print(f"  {engine_key} ({engine_type}发动机):")
                print(f"    燃料类型: {fuel_info.get('fuel_type', '未知')}")
                print(f"    消耗量: {fuel_display}")
                print(f"    作用时间: {duration:.3f} s")

        if detail_level >= 2 and self.individual_results:
            print(f"\n详细结果（{len(self.individual_results)}个发动机）:")
            for i, result in enumerate(self.individual_results):
                engine_type = "主" if result['engine_type'] == 'main' else '姿控'
                thrust_mag = math.sqrt(sum(t**2 for t in result['thrust_vector']))
                fuel_display = format_fuel_consumption(result['fuel_consumption'], result['engine_type'])

                print(f"  发动机{i} ({engine_type}): {result['engine_name']}")
                print(f"    推力向量: [{result['thrust_vector'][0]:.2f}, {result['thrust_vector'][1]:.2f}, {result['thrust_vector'][2]:.2f}] N")
                print(f"    力矩向量: [{result['torque_vector'][0]:.2f}, {result['torque_vector'][1]:.2f}, {result['torque_vector'][2]:.2f}] N·m")
                print(f"    燃料类型: {result.get('fuel_type', '未知')}")
                print(f"    燃料消耗: {fuel_display}")
                print(f"    实际作用时间: {result['actual_duration']:.3f} s")

                if 'swing_angles' in result and result['swing_angles']:
                    print(f"    摆动角度: 俯仰={result['swing_angles'][0]:.1f}°, 偏航={result['swing_angles'][1]:.1f}°")
                if 'pulse_width' in result and result['pulse_width']:
                    print(f"    脉冲宽度: {result['pulse_width']:.3f} s")

        if self.constraints_violated:
            print(f"\n警告 - 违反约束条件:")
            for violation in self.constraints_violated:
                print(f"  • {violation}")

# ==================== 航天器推进系统类 ====================
class ThrusterSystem:
    """航天器推进系统整合管理类"""

    def __init__(self, spacecraft_name: str, center_of_mass: List[float] = None):
        self.spacecraft_name = spacecraft_name
        self.main_thrusters: List[MainThruster] = []
        self.attitude_thrusters: List[AttitudeThruster] = []

        # 航天器参数
        self.center_of_mass = center_of_mass if center_of_mass else [0.0, 0.0, 0.0]  # 质心位置

        # 性能统计
        self.total_fuel_consumed = 0.0
        self.total_operation_time = 0.0
        self.control_history = []

    # ==================== 发动机管理方法 ====================
    def add_main_thruster(self, thruster: MainThruster) -> int:
        """添加主推进器"""
        self.main_thrusters.append(thruster)
        return len(self.main_thrusters) - 1

    def add_attitude_thruster(self, thruster: AttitudeThruster) -> int:
        """添加姿控推进器"""
        self.attitude_thrusters.append(thruster)
        return len(self.attitude_thrusters) - 1

    def create_main_thruster(self, thruster_type: MainThrusterSystem, **kwargs) -> int:
        """创建并添加主推进器"""
        thruster = MainThrusterFactory.create_thruster(thruster_type, **kwargs)
        return self.add_main_thruster(thruster)

    def create_attitude_thruster(self, thruster_type: AttitudeThrusterSystem, **kwargs) -> int:
        """创建并添加姿控推进器"""
        thruster = AttitudeThrusterFactory.create_thruster(thruster_type, **kwargs)
        return self.add_attitude_thruster(thruster)

    def get_thruster_status(self, thruster_type: str, thruster_id: int) -> Optional[Dict]:
        """获取推进器状态"""
        if thruster_type == 'main' and 0 <= thruster_id < len(self.main_thrusters):
            return self.main_thrusters[thruster_id].get_status()
        elif thruster_type == 'attitude' and 0 <= thruster_id < len(self.attitude_thrusters):
            return self.attitude_thrusters[thruster_id].get_status()
        return None

    # ==================== 推力控制方法 ====================
    def execute_control(self,
                       main_commands: Optional[List[MainThrusterCommand]] = None,
                       attitude_commands: Optional[List[AttitudeThrusterCommand]] = None,
                       max_duration: Optional[float] = None,
                       return_individual: bool = True) -> ControlResult:
        """
        执行控制指令

        参数:
            main_commands: 主推进器控制指令列表
            attitude_commands: 姿控推进器控制指令列表
            max_duration: 最大作用时间限制
            return_individual: 是否返回单个发动机的力和力矩

        返回:
            控制计算结果
        """
        main_commands = main_commands or []
        attitude_commands = attitude_commands or []

        # 初始化结果
        individual_results = []
        constraints_violated = []

        main_total_force = [0.0, 0.0, 0.0]
        main_total_torque = [0.0, 0.0, 0.0]
        attitude_total_force = [0.0, 0.0, 0.0]
        attitude_total_torque = [0.0, 0.0, 0.0]

        total_force = [0.0, 0.0, 0.0]
        total_torque = [0.0, 0.0, 0.0]

        # 存储单个发动机的力和力矩
        individual_forces = {}
        individual_torques = {}

        # 存储燃料消耗信息（每个发动机独立）
        individual_fuel_consumption = {}

        # 存储实际作用时间（每个发动机独立）
        individual_durations = {}

        # 存储所有发动机的作用时间，用于计算总运行时间
        all_durations = []

        # 处理主发动机指令
        for cmd in main_commands:
            if not cmd.is_active:
                continue

            if not (0 <= cmd.engine_id < len(self.main_thrusters)):
                constraints_violated.append(f"主发动机ID {cmd.engine_id} 无效")
                continue

            thruster = self.main_thrusters[cmd.engine_id]

            # 检查推力约束
            if cmd.thrust > thruster.max_thrust:
                constraints_violated.append(f"主发动机{cmd.engine_id}推力{cmd.thrust}N超过最大值{thruster.max_thrust}N")
                cmd.thrust = thruster.max_thrust

            # 将指令参数赋值到发动机实例
            thruster.current_thrust = cmd.thrust  # 设置当前推力

            if cmd.swing_angles is not None:
                # 设置摆动角度
                thruster.set_gimbal_angle(cmd.swing_angles[0], cmd.swing_angles[1])

            if cmd.thrust_direction is not None:
                # 设置推力方向
                thruster.set_direction(cmd.thrust_direction[0], cmd.thrust_direction[1], cmd.thrust_direction[2])

            # 计算燃料限制的最大时间
            max_fuel_time = thruster.get_max_operation_time()

            # 记录初始燃料
            initial_fuel = thruster.current_fuel

            # 计算实际作用时间（考虑燃料限制）
            actual_duration = min(cmd.duration, max_fuel_time)
            if cmd.duration > max_fuel_time:
                constraints_violated.append(f"主发动机{cmd.engine_id}燃料不足，从{cmd.duration}s减少到{max_fuel_time}s")

            # 应用最大持续时间限制
            if max_duration is not None and actual_duration > max_duration:
                constraints_violated.append(f"主发动机{cmd.engine_id}超过最大作用时间限制，从{actual_duration}s减少到{max_duration}s")
                actual_duration = max_duration

            # 使用发动机对象的属性计算推力向量
            thrust_vector = thruster.get_thrust_vector()

            # 计算力矩（使用发动机对象的方法）
            torque_vector = thruster.get_torque_vector()

            # 计算燃料消耗
            fuel_consumption, actual_time = thruster.fuel_consumption(actual_duration)

            # 确保实际时间与我们的计算一致
            actual_time = actual_duration

            # 记录作用时间
            all_durations.append(actual_time)

            # 累加结果
            for i in range(3):
                main_total_force[i] += thrust_vector[i]
                main_total_torque[i] += torque_vector[i]
                total_force[i] += thrust_vector[i]
                total_torque[i] += torque_vector[i]

            # 记录单个发动机结果
            engine_key = f"main_{cmd.engine_id}"
            if return_individual:
                individual_forces[engine_key] = thrust_vector.copy()
                individual_torques[engine_key] = torque_vector.copy()

            # 记录燃料消耗信息
            thruster_status = thruster.get_status()
            individual_fuel_consumption[engine_key] = {
                'consumption': fuel_consumption,
                'initial_fuel': initial_fuel,
                'final_fuel': thruster.current_fuel,
                'fuel_type': thruster_status.get('fuel_type', '未知'),
                'engine_type': 'main'
            }

            # 记录作用时间
            individual_durations[engine_key] = actual_time

            # 记录个体详细结果
            individual_results.append({
                'engine_type': 'main',
                'engine_id': cmd.engine_id,
                'engine_name': thruster.name,
                'thrust_vector': thrust_vector.copy(),
                'torque_vector': torque_vector.copy(),
                'fuel_consumption': fuel_consumption,
                'fuel_type': thruster_status.get('fuel_type', '未知'),
                'actual_duration': actual_time,
                'swing_angles': cmd.swing_angles if cmd.swing_angles else [0.0, 0.0]
            })

        # 处理姿控发动机指令
        for cmd in attitude_commands:
            if not cmd.is_active:
                continue

            if not (0 <= cmd.engine_id < len(self.attitude_thrusters)):
                constraints_violated.append(f"姿控发动机ID {cmd.engine_id} 无效")
                continue

            thruster = self.attitude_thrusters[cmd.engine_id]

            # 确定使用的推力值：如果指令中指定了推力则使用，否则使用发动机的额定推力
            thrust_to_use = cmd.thrust if cmd.thrust is not None else thruster.rated_thrust
            # 注意：姿控发动机推力不可调，这里仅用于计算，不修改额定推力
            effective_thrust = thrust_to_use

            # 检查推力约束（如果用户指定推力，确保不超过额定）
            if cmd.thrust is not None and cmd.thrust > thruster.rated_thrust:
                constraints_violated.append(f"姿控发动机{cmd.engine_id}推力{cmd.thrust}N超过额定值{thruster.rated_thrust}N")
                effective_thrust = thruster.rated_thrust

            # 脉冲模式处理
            if cmd.is_pulse_mode and cmd.pulse_width is not None:
                if cmd.pulse_width > cmd.duration:
                    constraints_violated.append(f"脉冲宽度{cmd.pulse_width}s大于作用时间{cmd.duration}s")
                    cmd.pulse_width = cmd.duration

                # 计算占空比和有效推力（用于力矩/力计算，但燃料消耗按脉冲宽度算）
                # 有效推力用于判断是否启动发动机，但实际推力大小不变，只是作用时间不同
                effective_duration = cmd.pulse_width
            else:
                effective_duration = cmd.duration

            # 计算燃料限制的最大时间
            max_fuel_time = thruster.get_max_operation_time()

            # 记录初始燃料
            initial_fuel = thruster.current_fuel

            # 计算实际作用时间（考虑燃料限制）
            actual_duration = min(effective_duration, max_fuel_time)
            if effective_duration > max_fuel_time:
                constraints_violated.append(f"姿控发动机{cmd.engine_id}燃料不足，从{effective_duration}s减少到{max_fuel_time}s")

            # 应用最大持续时间限制
            if max_duration is not None and actual_duration > max_duration:
                constraints_violated.append(f"姿控发动机{cmd.engine_id}超过最大作用时间限制，从{actual_duration}s减少到{max_duration}s")
                actual_duration = max_duration

            # 启动发动机（模拟）
            if effective_thrust > 0 and actual_duration > 0:
                thruster.start_firing()
                # 对于连续模式，我们让发动机在 actual_duration 内持续工作
                # 对于脉冲模式，我们让发动机在脉冲宽度内工作（已在 effective_duration 中体现）
                # 但 start_firing 只是设置状态，后续 get_thrust_vector 会基于 is_active 返回推力

            # 使用发动机对象的属性计算推力向量
            thrust_vector = thruster.get_thrust_vector()  # 如果 is_active=True，返回额定推力方向

            # 计算力矩（使用发动机对象的方法）
            torque_vector = thruster.get_torque_vector()

            # 计算燃料消耗
            flow_rate = thruster.get_fuel_flow_rate()
            if cmd.is_pulse_mode and cmd.pulse_width is not None:
                fuel_consumption = flow_rate * cmd.pulse_width
            else:
                fuel_consumption = flow_rate * actual_duration

            # 确保不超过当前燃料
            fuel_consumption = min(fuel_consumption, thruster.current_fuel)
            thruster.current_fuel -= fuel_consumption
            actual_time = actual_duration

            # 停止发动机
            if effective_thrust > 0:
                thruster.stop_firing()

            # 记录作用时间
            all_durations.append(actual_time)

            # 累加结果
            for i in range(3):
                attitude_total_force[i] += thrust_vector[i]
                attitude_total_torque[i] += torque_vector[i]
                total_force[i] += thrust_vector[i]
                total_torque[i] += torque_vector[i]

            # 记录单个发动机结果
            engine_key = f"attitude_{cmd.engine_id}"
            if return_individual:
                individual_forces[engine_key] = thrust_vector.copy()
                individual_torques[engine_key] = torque_vector.copy()

            # 记录燃料消耗信息
            thruster_status = thruster.get_status()
            individual_fuel_consumption[engine_key] = {
                'consumption': fuel_consumption,
                'initial_fuel': initial_fuel,
                'final_fuel': thruster.current_fuel,
                'fuel_type': thruster_status.get('fuel_type', '未知'),
                'engine_type': 'attitude'
            }

            # 记录作用时间
            individual_durations[engine_key] = actual_time

            # 记录个体详细结果
            individual_results.append({
                'engine_type': 'attitude',
                'engine_id': cmd.engine_id,
                'engine_name': thruster.name,
                'thrust_vector': thrust_vector.copy(),
                'torque_vector': torque_vector.copy(),
                'fuel_consumption': fuel_consumption,
                'fuel_type': thruster_status.get('fuel_type', '未知'),
                'actual_duration': actual_time,
                'pulse_width': cmd.pulse_width if cmd.is_pulse_mode else None,
                'thrust_used': effective_thrust,
                'thrust_source': '指令指定' if cmd.thrust is not None else '额定推力'
            })

        # 计算总运行时间（取所有发动机中的最大值）
        if all_durations:
            total_duration = max(all_durations)
        else:
            total_duration = 0.0

        # 更新统计信息
        self.total_operation_time += total_duration

        # 创建控制结果
        result = ControlResult(
            individual_results=individual_results,
            total_force=total_force,
            total_torque=total_torque,
            main_total_force=main_total_force,
            main_total_torque=main_total_torque,
            attitude_total_force=attitude_total_force,
            attitude_total_torque=attitude_total_torque,
            individual_forces=individual_forces,
            individual_torques=individual_torques,
            individual_fuel_consumption=individual_fuel_consumption,
            individual_durations=individual_durations,
            constraints_violated=constraints_violated,
            total_duration=total_duration
        )

        # 记录控制历史
        self.control_history.append({
            'timestamp': self.total_operation_time,
            'result': result,
            'main_commands': copy.deepcopy(main_commands),
            'attitude_commands': copy.deepcopy(attitude_commands)
        })

        return result

    # ==================== 系统状态方法 ====================
    def get_total_thrust_capability(self) -> Dict[str, float]:
        """获取总共最大推力能力"""
        main_thrust = sum(thruster.max_thrust for thruster in self.main_thrusters)
        attitude_thrust = sum(thruster.rated_thrust for thruster in self.attitude_thrusters)

        return {
            'main': main_thrust,
            'attitude': attitude_thrust,
            'total': main_thrust + attitude_thrust
        }

    def get_fuel_info(self) -> Dict[str, Dict[str, Any]]:
        """获取所有发动机的燃料信息"""
        fuel_info = {}

        for i, thruster in enumerate(self.main_thrusters):
            engine_key = f"main_{i}"
            thruster_status = thruster.get_status()
            fuel_info[engine_key] = {
                'engine_name': thruster.name,
                'fuel_type': thruster_status.get('fuel_type', '未知'),
                'current_fuel': thruster.current_fuel,
                'max_fuel': thruster.max_fuel,
                'fuel_percentage': (thruster.current_fuel / thruster.max_fuel * 100) if thruster.max_fuel > 0 else 0,
                'engine_type': 'main'
            }

        for i, thruster in enumerate(self.attitude_thrusters):
            engine_key = f"attitude_{i}"
            thruster_status = thruster.get_status()
            fuel_info[engine_key] = {
                'engine_name': thruster.name,
                'fuel_type': thruster_status.get('fuel_type', '未知'),
                'current_fuel': thruster.current_fuel,
                'max_fuel': thruster.max_fuel,
                'fuel_percentage': (thruster.current_fuel / thruster.max_fuel * 100) if thruster.max_fuel > 0 else 0,
                'engine_type': 'attitude'
            }

        return fuel_info

    # ==================== 显示方法 ====================
    def display_system_status(self, detail_level: int = 1):
        """显示系统状态"""
        print("=" * 80)
        print(f"航天器: {self.spacecraft_name}")
        print("=" * 80)

        print(f"主推进器数量: {len(self.main_thrusters)}")
        print(f"姿控推进器数量: {len(self.attitude_thrusters)}")

        thrust_cap = self.get_total_thrust_capability()

        print(f"\n推力能力:")
        print(f"  主推进: {thrust_cap['main']/1000:.1f} kN")
        print(f"  姿控推进: {thrust_cap['attitude']:.3f} N")
        print(f"  总计: {(thrust_cap['main'] + thrust_cap['attitude']):.1f} N")

        print(f"\n累计统计:")
        print(f"  总运行时间: {self.total_operation_time:.1f} s")
        print(f"  控制次数: {len(self.control_history)}")

        if detail_level >= 1:
            print(f"\n主推进器详情:")
            for i, thruster in enumerate(self.main_thrusters):
                status = thruster.get_status()
                fuel_display = format_fuel_consumption(status['current_fuel'], 'main')
                max_fuel_display = format_fuel_consumption(status['max_fuel'], 'main')

                print(f"  [{i}] {status['name']}:")
                print(f"     类型: {status['thruster_type']}")
                print(f"     最大推力: {status['max_thrust']/1000:.1f} kN")
                print(f"     比冲: {status['isp']:.0f} s")
                print(f"     燃料类型: {status['fuel_type']}")
                print(f"     燃料: {fuel_display} / {max_fuel_display} ({status['fuel_percentage']:.1f}%)")
                print(f"     位置: [{status['position'][0]:.2f}, {status['position'][1]:.2f}, {status['position'][2]:.2f}] m")
                print(f"     方向: [{status['direction'][0]:.3f}, {status['direction'][1]:.3f}, {status['direction'][2]:.3f}]")
                print(f"     最大摆动: ±{status['max_gimbal_angle']:.1f}°")

        if detail_level >= 2 and self.attitude_thrusters:
            print(f"\n姿控推进器详情:")
            for i, thruster in enumerate(self.attitude_thrusters):
                status = thruster.get_status()
                fuel_display = format_fuel_consumption(status['current_fuel'], 'attitude')
                max_fuel_display = format_fuel_consumption(status['max_fuel'], 'attitude')

                print(f"  [{i}] {status['name']}:")
                print(f"     类型: {status['thruster_type']}")
                print(f"     额定推力: {status['rated_thrust']:.3f} N")
                print(f"     比冲: {status['ips']:.0f} s")
                print(f"     燃料类型: {status['fuel_type']}")
                print(f"     燃料: {fuel_display} / {max_fuel_display} ({status['fuel_percentage']:.1f}%)")
                print(f"     位置: [{status['position'][0]:.2f}, {status['position'][1]:.2f}, {status['position'][2]:.2f}] m")
                print(f"     方向: [{status['direction'][0]:.3f}, {status['direction'][1]:.3f}, {status['direction'][2]:.3f}]")
                print(f"     最小冲量: {status['min_impulse_bit']:.6f} N·s")

        print("=" * 80)

    # ==================== YAML配置读取函数 ====================
    @classmethod
    def read_yaml_config(cls, yaml_file_path: str) -> 'ThrusterSystem':
        """
        从YAML配置文件读取航天器推进系统配置

        参数:
            yaml_file_path: YAML配置文件路径

        返回:
            配置好的ThrusterSystem实例
        """
        try:
            with open(yaml_file_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)

            # 创建航天器实例
            spacecraft_config = config.get('spacecraft', {})
            spacecraft = cls(
                spacecraft_name=spacecraft_config.get('name', '未命名航天器'),
                center_of_mass=spacecraft_config.get('center_of_mass', [0.0, 0.0, 0.0])
            )

            # 字符串到枚举的映射函数
            def get_main_thruster_type(prop_str: str) -> MainThrusterSystem:
                try:
                    return MainThrusterSystem[prop_str.upper()]
                except KeyError:
                    raise ValueError(f"未知的主推进系统类型: {prop_str}")

            def get_chemical_subtype(chem_str: str) -> ChemicalSubtype:
                try:
                    return ChemicalSubtype[chem_str.upper()]
                except KeyError:
                    raise ValueError(f"未知的化学推进子类型: {chem_str}")

            def get_electric_subtype(elec_str: str) -> ElectricSubtype:
                try:
                    return ElectricSubtype[elec_str.upper()]
                except KeyError:
                    raise ValueError(f"未知的电推进子类型: {elec_str}")

            def get_attitude_thruster_type(att_str: str) -> AttitudeThrusterSystem:
                try:
                    return AttitudeThrusterSystem[att_str.upper()]
                except KeyError:
                    raise ValueError(f"未知的姿控推进系统类型: {att_str}")

            def get_monoprop_subtype(mono_str: str) -> MonopropellantSubtype:
                try:
                    return MonopropellantSubtype[mono_str.upper()]
                except KeyError:
                    raise ValueError(f"未知的单组元推进子类型: {mono_str}")

            def get_micro_subtype(micro_str: str) -> MicroElectricSubtype:
                try:
                    return MicroElectricSubtype[micro_str.upper()]
                except KeyError:
                    raise ValueError(f"未知的微电推进子类型: {micro_str}")

            # 创建主推进器
            main_thrusters_config = config.get('main_engines', [])
            for engine_config in main_thrusters_config:
                if engine_config.get('engine_type') != 'main':
                    continue

                thruster_type = get_main_thruster_type(engine_config.get('thruster_type', 'CHEMICAL'))

                # 构建推进器参数

                # kwargs = {
                #     'name': engine_config.get('name', '主推进器'),
                #     'max_thrust': engine_config.get('max_thrust', 1000000.0),
                #     'current_thrust': engine_config.get('current_thrust', 0.0),
                #     'isp': engine_config.get('isp', 300.0),
                #     'fuel_efficiency': engine_config.get('efficiency', 1.00),
                #     'fuel_type': engine_config.get('fuel_type', 'N2H4/N2O4'),
                #     'fuel_density': engine_config.get('fuel_density', 1210.0),
                #     'current_fuel': engine_config.get('current_fuel', 1000.0),
                #     'max_fuel': engine_config.get('max_fuel', 2000.0),
                #     'max_gimbal_angle': engine_config.get('max_gimbal_angle', 5.0),
                #     'position': engine_config.get('position', [0.0, 0.0, 0.0]),
                #     'direction': engine_config.get('direction', [1.0, 0.0, 0.0])
                # }

                # 构建参数字典：只包含存在且值不为None的键
                kwargs = {}
                common_fields = {
                    'name': 'name',
                    'max_thrust': 'max_thrust',
                    'current_thrust': 'current_thrust',
                    'isp': 'isp',
                    'fuel_efficiency': 'fuel_efficiency',
                    'fuel_type': 'fuel_type',
                    'fuel_density': 'fuel_density',
                    'current_fuel': 'current_fuel',
                    'max_fuel': 'max_fuel',
                    'max_gimbal_angle': 'max_gimbal_angle',
                    'position': 'position',
                    'direction': 'direction',
                }
                for yaml_key, param_name in common_fields.items():
                    if yaml_key in engine_config and engine_config[yaml_key] is not None:
                        value = engine_config[yaml_key]
                        # 位置和方向转换为numpy数组
                        if yaml_key in ('position', 'direction'):
                            value = np.array(value)
                        kwargs[param_name] = value

                # 根据推进类型添加特定参数
                if thruster_type == MainThrusterSystem.CHEMICAL:
                    chemical_subtype = get_chemical_subtype(engine_config.get('chemical_subtype', 'STORABLE'))
                    kwargs['chemical_subtype'] = chemical_subtype

                elif thruster_type == MainThrusterSystem.ELECTRIC:
                    electric_subtype = get_electric_subtype(engine_config.get('electric_subtype', 'ION_THRUSTER'))
                    kwargs['electric_subtype'] = electric_subtype

                # 创建并添加主推进器
                try:
                    thruster_id = spacecraft.create_main_thruster(thruster_type, **kwargs)
                    # print(spacecraft.main_thrusters[thruster_id].get_status())
                    print(f"已创建主推进器: {engine_config['name']} (ID: {thruster_id})")
                except Exception as e:
                    print(f"创建主推进器失败: {engine_config['name']}, 错误: {e}")

            # 创建姿控推进器
            attitude_thrusters_config = config.get('attitude_engines', [])
            for engine_config in attitude_thrusters_config:
                if engine_config.get('engine_type') != 'attitude':
                    continue

                thruster_type = get_attitude_thruster_type(engine_config.get('thruster_type', 'MONOPROPELLANT'))

                # 构建推进器参数
                # kwargs = {
                #     'name': engine_config.get('name', '姿控推进器'),
                #     'rated_thrust': engine_config.get('rated_thrust', 1.0),
                #     'ips': engine_config.get('ips', 200.0),
                #     'fuel_efficiency': engine_config.get('efficiency', 1.00),
                #     'fuel_type': engine_config.get('fuel_type', 'N2H4'),
                #     'fuel_density': engine_config.get('fuel_density', 1010.0),
                #     'current_fuel': engine_config.get('current_fuel', 10.0),
                #     'max_fuel': engine_config.get('max_fuel', 20.0),
                #     'min_impulse_bit': engine_config.get('min_impulse_bit', 0.001),
                #     'max_impulse_duration': engine_config.get('max_impulse_duration', 0.5),
                #     'min_impulse_duration': engine_config.get('min_impulse_duration', 0.01),
                #     'position': engine_config.get('position', [0.0, 0.0, 0.0]),
                #     'direction': engine_config.get('direction', [1.0, 0.0, 0.0])
                # }

                kwargs = {}
                att_fields = {
                    'name': 'name',
                    'rated_thrust': 'rated_thrust',
                    'ips': 'ips',
                    'fuel_efficiency': 'fuel_efficiency',
                    'fuel_type': 'fuel_type',
                    'fuel_density': 'fuel_density',
                    'current_fuel': 'current_fuel',
                    'max_fuel': 'max_fuel',
                    'min_impulse_bit': 'min_impulse_bit',
                    'max_impulse_duration': 'max_impulse_duration',
                    'min_impulse_duration': 'min_impulse_duration',
                    'position': 'position',
                    'direction': 'direction',
                }
                for yaml_key, param_name in att_fields.items():
                    if yaml_key in engine_config and engine_config[yaml_key] is not None:
                        value = engine_config[yaml_key]
                        if yaml_key in ('position', 'direction'):
                            value = np.array(value)
                        kwargs[param_name] = value

                # 根据推进类型添加特定参数
                if thruster_type == AttitudeThrusterSystem.MONOPROPELLANT:
                    monoprop_subtype = get_monoprop_subtype(engine_config.get('monoprop_subtype', 'HYDRAZINE'))
                    kwargs['monoprop_subtype'] = monoprop_subtype

                elif thruster_type == AttitudeThrusterSystem.MICRO_ELECTRIC:
                    micro_subtype = get_micro_subtype(engine_config.get('micro_subtype', 'PULSED_PLASMA'))
                    kwargs['micro_subtype'] = micro_subtype

                # 创建并添加姿控推进器
                try:
                    thruster_id = spacecraft.create_attitude_thruster(thruster_type, **kwargs)
                    # print(spacecraft.attitude_thrusters[thruster_id].get_status())
                    print(f"已创建姿控推进器: {engine_config['name']} (ID: {thruster_id})")
                except Exception as e:
                    print(f"创建姿控推进器失败: {engine_config['name']}, 错误: {e}")

            print(f"航天器推进系统初始化完成，共创建 {len(spacecraft.main_thrusters)} 个主推进器和 {len(spacecraft.attitude_thrusters)} 个姿控推进器")
            return spacecraft

        except FileNotFoundError:
            print(f"错误: 配置文件 {yaml_file_path} 未找到")
            return cls("默认航天器")
        except yaml.YAMLError as e:
            print(f"错误: YAML文件解析失败 - {e}")
            return cls("错误配置的航天器")
        except Exception as e:
            print(f"错误: 初始化失败 - {e}")
            return cls("初始化失败的航天器")