import math
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from attitude_thruster import *

# ==================== 演示和测试代码 ====================
def display_attitude_thruster_status(thruster: AttitudeThruster):
    """显示姿控推进器状态"""
    status = thruster.get_status()
    
    print("=" * 70)
    print(f"姿控推进器: {status['name']}")
    print("=" * 70)
    
    print(f"推进类型: {status['thruster_type']}")
    
    if "monoprop_subtype" in status:
        print(f"单组元子类型: {status['monoprop_subtype']}")
    if "micro_subtype" in status:
        print(f"微型电推进子类型: {status['micro_subtype']}")
    
    # 根据推力大小选择合适的显示格式
    if status['rated_thrust'] < 0.01:
        print(f"额定推力: {status['rated_thrust']:.6f} N")
    elif status['rated_thrust'] < 1.0:
        print(f"额定推力: {status['rated_thrust']:.4f} N")
    else:
        print(f"额定推力: {status['rated_thrust']:.2f} N")
    
    print(f"比冲: {status['ips']:.0f} s")
    print(f"燃料效率: {status['fuel_efficiency']:.3f}")
    print(f"燃料类型: {status['fuel_type']}")
    
    if status['fuel_density'] is not None:
        print(f"燃料密度: {status['fuel_density']:.1f} kg/m³")
    else:
        print(f"燃料密度: None")
    
    if status['max_fuel'] > 0:
        print(f"当前燃料: {status['current_fuel']:.3f} kg")
        print(f"最大燃料: {status['max_fuel']:.3f} kg")
        print(f"燃料百分比: {status['fuel_percentage']:.1f}%")
    
    print(f"最小冲量: {status['min_impulse_bit']:.6f} N·s")
    print(f"最小脉冲持续时间: {status['min_impulse_duration']:.4f} s")
    print(f"最大脉冲持续时间: {status['max_impulse_duration']:.1f} s")
    print(f"燃料流量: {status['fuel_flow_rate']:.6f} kg/s")
    print(f"最大工作时间: {status['max_operation_time']:.1f} s")
    
    print(f"安装位置: [{status['position'][0]:.2f}, {status['position'][1]:.2f}, {status['position'][2]:.2f}] m")
    print(f"推力方向: [{status['direction'][0]:.3f}, {status['direction'][1]:.3f}, {status['direction'][2]:.3f}]")
    
    print(f"工作状态: {'工作中' if status['is_active'] else '停止'}")
    print(f"累计点火时间: {status['total_firing_time']:.3f} s")
    print(f"累计总冲量: {status['total_impulse']:.3f} N·s")
    
    if "simple_system" in status:
        print(f"系统简单: {'是' if status['simple_system'] else '否'}")
    if "can_use_residual_gas" in status:
        print(f"可利用残余气体: {'是' if status['can_use_residual_gas'] else '否'}")
    if "power_required" in status:
        print(f"所需功率: {status['power_required']:.1f} W")
    
    print("=" * 70)

def main():
    """主演示程序"""
    print("姿控推进器分类演示")
    print("=" * 70)
    
    # 创建单组元化学推进器（联氨）
    print("\n1. 单组元化学推进器（联氨）")
    thruster1 = MonopropellantThruster(
        name="联氨姿控推进器",
        monoprop_subtype=MonopropellantSubtype.HYDRAZINE,
        fuel_type="N2H4",
        rated_thrust=5.0,
        ips=220.0,
        fuel_efficiency=0.96,
        current_fuel=30.0,
        max_fuel=60.0,
        min_impulse_bit=0.002,
        max_impulse_duration=10.0,
        min_impulse_duration=0.001,
        position=[0.5, 0.3, -0.2],
        direction=[0.0, 1.0, 0.0]
    )
    display_attitude_thruster_status(thruster1)
    
    # 演示脉冲点火
    print("\n演示脉冲点火（脉冲宽度: 0.1s）:")
    impulse1 = thruster1.fire_pulse(0.1)
    print(f"产生的冲量: {impulse1:.4f} N·s")
    
    print("\n演示脉冲点火（脉冲宽度: 0.05s）:")
    impulse2 = thruster1.fire_pulse(0.05)
    print(f"产生的冲量: {impulse2:.4f} N·s")
    
    thruster1.start_firing()
    thrust = thruster1.get_thrust_vector()
    torque = thruster1.get_torque_vector()
    thruster1.stop_firing()
    
    print(f"\n工作时推力向量: [{thrust[0]:.4f}, {thrust[1]:.4f}, {thrust[2]:.4f}] N")
    print(f"工作时力矩向量: [{torque[0]:.4f}, {torque[1]:.4f}, {torque[2]:.4f}] N·m")
    
    # 计算产生期望力矩所需的冲量
    desired_torque = [0.5, 0.3, 0.2]
    required = thruster1.get_impulse_for_rotation(desired_torque, dt=0.5)
    print(f"\n产生期望力矩 {desired_torque} N·m 在0.5秒内所需的冲量: {required:.4f} N·s")
    
    # 创建双组元姿控推进器
    print("\n\n2. 双组元姿控推进器")
    thruster2 = BipropellantThruster(
        name="双组元姿控推进器",
        fuel_type="MMH/N2O4",
        rated_thrust=400.0,
        ips=300.0,
        fuel_efficiency=0.95,
        current_fuel=80.0,
        max_fuel=150.0,
        min_impulse_bit=0.02,
        max_impulse_duration=5.0,
        min_impulse_duration=0.005,
        position=[-1.0, 0.0, 0.0],
        direction=[-1.0, 0.0, 0.0]
    )
    display_attitude_thruster_status(thruster2)
    
    # 创建冷气推进器
    print("\n\n3. 冷气推进器")
    thruster3 = ColdGasThruster(
        name="氮气冷气推进器",
        fuel_type="N2",
        rated_thrust=0.8,
        ips=70.0,
        fuel_efficiency=0.97,
        current_fuel=15.0,
        max_fuel=30.0,
        min_impulse_bit=0.00005,
        max_impulse_duration=15.0,
        min_impulse_duration=0.002,
        position=[0.0, 0.0, 0.5],
        direction=[0.0, 0.0, 1.0]
    )
    display_attitude_thruster_status(thruster3)
    
    # 创建微型电推进器（脉冲等离子）
    print("\n\n4. 微型电推进器（脉冲等离子）")
    thruster4 = MicroElectricThruster(
        name="脉冲等离子推进器",
        micro_subtype=MicroElectricSubtype.PULSED_PLASMA,
        fuel_type="Teflon",
        rated_thrust=0.0012,
        ips=850.0,
        fuel_efficiency=0.32,
        current_fuel=3.0,
        max_fuel=6.0,
        min_impulse_bit=1e-6,
        max_impulse_duration=3600.0,
        min_impulse_duration=0.001,
        power_required=60.0,
        position=[0.1, 0.2, 0.3],
        direction=[0.707, 0.707, 0.0]
    )
    display_attitude_thruster_status(thruster4)
    
    # 演示微型电推进的精确控制
    print("\n演示微型电推进的精确控制:")
    small_pulse = thruster4.fire_pulse(0.01)
    print(f"10ms脉冲产生的冲量: {small_pulse:.8f} N·s")
    
    # 创建微型电推进器（场发射电推进）
    print("\n\n5. 微型电推进器（场发射电推进）")
    thruster5 = MicroElectricThruster(
        name="场发射电推进器",
        micro_subtype=MicroElectricSubtype.FIELD_EMISSION,
        fuel_type="I2",
        rated_thrust=0.00015,
        ips=1200.0,
        fuel_efficiency=0.42,
        current_fuel=2.0,
        max_fuel=4.0,
        min_impulse_bit=1e-7,
        max_impulse_duration=3600.0,
        min_impulse_duration=0.001,
        power_required=40.0,
        position=[-0.1, 0.2, -0.3],
        direction=[0.707, -0.707, 0.0]
    )
    display_attitude_thruster_status(thruster5)
    
    # 使用工厂创建冷气推进器
    print("\n\n6. 使用工厂创建冷气推进器")
    thruster6 = AttitudeThrusterFactory.create_thruster(
        thruster_type=AttitudeThrusterSystem.COLD_GAS,
        name="氦气冷气推进器",
        fuel_type="He",
        rated_thrust=0.5,
        ips=100.0,
        fuel_efficiency=0.98,
        current_fuel=10.0,
        max_fuel=20.0,
        min_impulse_bit=0.0001,
        max_impulse_duration=10.0,
        min_impulse_duration=0.002,
        position=[0.0, -0.5, 0.0],
        direction=[0.0, -1.0, 0.0]
    )
    display_attitude_thruster_status(thruster6)
    
    # 燃料消耗计算演示
    print("\n\n7. 燃料消耗计算演示")
    print(f"单组元推进器 ({thruster1.name}):")
    print(f"  燃料流量: {thruster1.get_fuel_flow_rate():.6f} kg/s")
    print(f"  当前燃料: {thruster1.current_fuel:.3f} kg")
    print(f"  最大工作时间: {thruster1.get_max_operation_time():.1f} s")
    
    print(f"\n微型电推进器 ({thruster4.name}):")
    print(f"  燃料流量: {thruster4.get_fuel_flow_rate():.9f} kg/s")
    print(f"  当前燃料: {thruster4.current_fuel:.3f} kg")
    print(f"  最大工作时间: {thruster4.get_max_operation_time():.1f} s ({thruster4.get_max_operation_time()/3600:.2f} 小时)")
    
    # 姿态控制算法演示
    print("\n\n8. 姿态控制算法演示")
    print("假设需要产生绕Z轴旋转的力矩:")
    
    left = MonopropellantThruster(
        name="左侧姿控推进器",
        rated_thrust=5.0,
        position=[0.0, 1.0, 0.0],
        direction=[1.0, 0.0, 0.0]
    )
    right = MonopropellantThruster(
        name="右侧姿控推进器",
        rated_thrust=5.0,
        position=[0.0, -1.0, 0.0],
        direction=[-1.0, 0.0, 0.0]
    )
    
    left.start_firing()
    torque_left = left.get_torque_vector()
    left.stop_firing()
    
    right.start_firing()
    torque_right = right.get_torque_vector()
    right.stop_firing()
    
    print(f"左侧推进器力矩: [{torque_left[0]:.2f}, {torque_left[1]:.2f}, {torque_left[2]:.2f}] N·m")
    print(f"右侧推进器力矩: [{torque_right[0]:.2f}, {torque_right[1]:.2f}, {torque_right[2]:.2f}] N·m")
    
    net_z = torque_left[2] + torque_right[2]
    print(f"同时点火产生的绕Z轴净力矩: {net_z:.2f} N·m")
    
    desired_z = 0.5
    pulse_needed = desired_z / abs(net_z) if net_z != 0 else 0
    print(f"\n产生 {desired_z} N·m 绕Z轴力矩所需的脉冲宽度: {pulse_needed:.4f} s")
    if pulse_needed < left.min_impulse_duration:
        print(f"  注意: 所需脉冲宽度小于最小脉冲持续时间 {left.min_impulse_duration:.4f} s")
        print(f"  可能需要多次脉冲来实现精确控制")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"运行错误: {e}")
        import traceback
        traceback.print_exc()