import math
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from main_thruster import *

# ==================== 演示和测试函数 ====================
def display_main_thruster_status(thruster: MainThruster):
    """显示推进器状态"""
    status = thruster.get_status()
    
    print("=" * 70)
    print(f"推进器: {status['name']}")
    print("=" * 70)
    
    print(f"推进类型: {status['thruster_type']}")
    
    # 显示子类型信息
    for subtype_key in ["chemical_subtype", "electric_subtype", "nuclear_subtype", "sail_subtype"]:
        if subtype_key in status:
            print(f"{subtype_key.replace('_', ' ').title()}: {status[subtype_key]}")
    
    print(f"最大推力: {status['max_thrust']:.2f} N")
    print(f"当前推力: {status['current_thrust']:.2f} N")
    print(f"比冲: {status['isp']:.0f} s")
    print(f"燃料效率: {status['fuel_efficiency']:.3f}")
    
    print(f"燃料类型: {status['fuel_type']}")
    
    if status['fuel_density'] is not None:
        print(f"燃料密度: {status['fuel_density']:.1f} kg/m³")
    else:
        print(f"燃料密度: None")
    
    if status['max_fuel'] > 0:
        print(f"当前燃料: {status['current_fuel']:.1f} kg")
        print(f"最大燃料: {status['max_fuel']:.1f} kg")
        print(f"燃料百分比: {status['fuel_percentage']:.1f}%")
    
    print(f"最大摆动角度: ±{status['max_gimbal_angle']:.1f}°")
    print(f"当前摆动角度: 俯仰={status['current_gimbal_angle'][0]:.1f}°, 偏航={status['current_gimbal_angle'][1]:.1f}°")
    print(f"安装位置: [{status['position'][0]:.2f}, {status['position'][1]:.2f}, {status['position'][2]:.2f}] m")
    print(f"初始推力方向: [{status['direction'][0]:.3f}, {status['direction'][1]:.3f}, {status['direction'][2]:.3f}]")
    
    # 太阳帆特有信息
    if "sail_area" in status:
        print(f"帆面积: {status['sail_area']:.1f} m²")
        print(f"反射率: {status['reflectivity']:.2f}")
        print(f"面密度: {status['areal_density']:.4f} kg/m²")
        print(f"总质量: {status['total_mass']:.1f} kg")
    
    print(f"可摆动: {'是' if status['can_gimbal'] else '否'}")
    print(f"可节流: {'是' if status['can_throttle'] else '否'}")
    
    print("=" * 70)

def test_thruster_functionality(thruster: MainThruster):
    """测试推进器功能"""
    print(f"\n测试 {thruster.name} 功能:")
    
    # 测试推力向量
    thrust_vector = thruster.get_thrust_vector()
    torque_vector = thruster.get_torque_vector()
    print(f"推力向量: [{thrust_vector[0]:.1f}, {thrust_vector[1]:.1f}, {thrust_vector[2]:.1f}] N")
    print(f"力矩向量: [{torque_vector[0]:.1f}, {torque_vector[1]:.1f}, {torque_vector[2]:.1f}] N·m")
    
    # 测试摆动功能
    if thruster.can_gimbal:
        print(f"\n测试摆动功能 (最大角度: ±{thruster.max_gimbal_angle}°)")
        thruster.set_gimbal_angle(2.0, 1.0)
        new_thrust = thruster.get_thrust_vector()
        print(f"摆动后推力: [{new_thrust[0]:.1f}, {new_thrust[1]:.1f}, {new_thrust[2]:.1f}] N")
        print(f"当前摆动角度: 俯仰={thruster.current_gimbal_angle[0]:.1f}°, 偏航={thruster.current_gimbal_angle[1]:.1f}°")
    
    # 测试燃料消耗（有燃料的推进器）
    if thruster.max_fuel > 0:
        print(f"\n测试燃料消耗:")
        flow_rate = thruster.get_fuel_flow_rate()
        max_time = thruster.get_max_operation_time()
        print(f"燃料流量: {flow_rate:.6f} kg/s")
        print(f"最大工作时间: {max_time:.1f} s ({max_time/3600:.2f} 小时)")
        
        consumption, actual_time = thruster.fuel_consumption(2.0)
        print(f"2秒消耗: {consumption:.6f} kg")
        print(f"剩余燃料: {thruster.current_fuel:.2f} kg")
    elif isinstance(thruster, SolarSail):
        print(f"\n太阳帆特性:")
        print(f"燃料流量: 0 kg/s (无燃料消耗)")
        print(f"最大工作时间: 无限")
    
    print("-" * 50)

def main():
    """主演示程序"""
    print("航天推进系统演示 - 燃料效率影响分析")
    print("=" * 80)
    
    # 创建各种类型的推进器
    thrusters = []
    
    # 1. 化学推进器 - 不同燃料效率对比
    print("\n1. 化学推进器 - 不同燃料效率对比:")
    
    # 高效率化学推进器
    chemical_high_efficiency = ChemicalThruster(
        name="高效率化学推进器",
        chemical_subtype=ChemicalSubtype.STORABLE,
        fuel_type="N2H4/N2O4",
        max_thrust=1200000.0,
        current_thrust=800000.0,
        fuel_efficiency=0.98,  # 高燃料效率
        position=[-2.0, 0.0, 0.0],
        direction=[-1.0, 0.0, 0.0],
        max_gimbal_angle=6.5,
        current_gimbal_angle=[2.0, 1.0]
    )
    thrusters.append(chemical_high_efficiency)
    display_main_thruster_status(chemical_high_efficiency)
    
    # 低效率化学推进器
    chemical_low_efficiency = ChemicalThruster(
        name="低效率化学推进器",
        chemical_subtype=ChemicalSubtype.STORABLE,
        fuel_type="N2H4/N2O4",
        max_thrust=1200000.0,
        current_thrust=800000.0,
        fuel_efficiency=0.85,  # 低燃料效率
        position=[-2.0, 0.0, 0.0],
        direction=[-1.0, 0.0, 0.0],
        max_gimbal_angle=6.5,
        current_gimbal_angle=[2.0, 1.0]
    )
    thrusters.append(chemical_low_efficiency)
    display_main_thruster_status(chemical_low_efficiency)
    
    # 2. 电推进器 - 不同燃料效率对比
    print("\n2. 电推进器 - 不同燃料效率对比:")
    
    # 高效率电推进器
    electric_high_efficiency = ElectricThruster(
        name="高效率霍尔推进器",
        electric_subtype=ElectricSubtype.HALL_THRUSTER,
        fuel_type="Xe",
        max_thrust=0.5,
        current_thrust=0.3,
        fuel_efficiency=0.65,  # 高燃料效率
        position=[0.0, 0.5, 0.0],
        direction=[1.0, -0.1, 0.0],
        current_fuel=80.0,
        max_fuel=120.0
    )
    thrusters.append(electric_high_efficiency)
    display_main_thruster_status(electric_high_efficiency)
    
    # 低效率电推进器
    electric_low_efficiency = ElectricThruster(
        name="低效率霍尔推进器",
        electric_subtype=ElectricSubtype.HALL_THRUSTER,
        fuel_type="Xe",
        max_thrust=0.5,
        current_thrust=0.3,
        fuel_efficiency=0.45,  # 低燃料效率
        position=[0.0, 0.5, 0.0],
        direction=[1.0, -0.1, 0.0],
        current_fuel=80.0,
        max_fuel=120.0
    )
    thrusters.append(electric_low_efficiency)
    display_main_thruster_status(electric_low_efficiency)
    
    # 3. 固体推进器
    print("\n3. 固体推进器:")
    solid = SolidThruster(
        name="固体火箭推进器",
        fuel_type="APCP",
        max_thrust=3000000.0,
        current_thrust=2500000.0,
        fuel_efficiency=0.95,
        position=[0.0, 0.0, -1.5],
        direction=[0.0, 0.0, 1.0],
        current_fuel=8000.0,
        max_fuel=15000.0
    )
    thrusters.append(solid)
    display_main_thruster_status(solid)
    
    # 4. 核热推进器
    print("\n4. 核热推进器:")
    nuclear = NuclearThruster(
        name="核热推进器",
        nuclear_subtype=NuclearSubtype.SOLID_CORE,
        fuel_type="LH2",
        max_thrust=80000.0,
        current_thrust=50000.0,
        fuel_efficiency=0.85,
        position=[3.0, 0.0, 0.0],
        direction=[-1.0, 0.0, 0.0],
        current_fuel=300.0,
        max_fuel=600.0
    )
    thrusters.append(nuclear)
    display_main_thruster_status(nuclear)
    
    # 5. 太阳帆
    print("\n5. 太阳帆:")
    solar_sail = SolarSail(
        name="太阳帆探测器",
        sail_subtype=SailSubtype.FLAT_SAIL,
        sail_area=5000.0,
        reflectivity=0.92,
        areal_density=0.0008,
        position=[0.0, 0.0, 0.0],
        direction=[1.0, 0.0, 0.0]
    )
    thrusters.append(solar_sail)
    display_main_thruster_status(solar_sail)
    
    # 演示工厂创建
    print("\n" + "=" * 80)
    print("推进器工厂演示")
    print("=" * 80)
    
    factory = MainThrusterFactory()
    
    # 使用工厂创建化学推进器
    new_thruster = factory.create_thruster(
        thruster_type=MainThrusterSystem.CHEMICAL,
        name="工厂创建化学推进器",
        chemical_subtype=ChemicalSubtype.CRYOGENIC,
        fuel_type="LOX/LH2",
        max_thrust=1500000.0,
        current_thrust=1000000.0,
        fuel_efficiency=0.96
    )
    
    display_main_thruster_status(new_thruster)
    
    # 燃料效率影响分析
    print("\n" + "=" * 80)
    print("燃料效率影响分析")
    print("=" * 80)
    
    # 对比相同推力下不同效率的燃料消耗
    thrust_to_test = 500000.0  # 500 kN
    
    for thruster in thrusters:
        if thruster.max_fuel > 0:  # 只分析有燃料消耗的推进器
            # 临时设置推力
            original_thrust = thruster.current_thrust
            thruster.current_thrust = thrust_to_test
            
            # 计算燃料流量
            flow_rate = thruster.get_fuel_flow_rate()
            
            # 恢复原始推力
            thruster.current_thrust = original_thrust
            
            print(f"\n{thruster.name}:")
            print(f"  燃料类型: {thruster.fuel_type}")
            print(f"  燃料效率: {thruster.fuel_efficiency:.3f}")
            print(f"  比冲: {thruster.isp:.0f} s")
            print(f"  在 {thrust_to_test/1000:.0f} kN 推力下的燃料流量: {flow_rate:.6f} kg/s")
            print(f"  燃料效率对流量影响: 效率 {thruster.fuel_efficiency:.3f} 导致流量是理想流量的 {1/thruster.fuel_efficiency:.2f} 倍")
    
    # 测试所有推进器的功能
    print("\n" + "=" * 80)
    print("推进器功能测试")
    print("=" * 80)
    
    for i, thruster in enumerate(thrusters):
        print(f"\n测试推进器 {i+1}: {thruster.name}")
        test_thruster_functionality(thruster)
    
    # 性能比较总结
    print("\n" + "=" * 80)
    print("推进器性能比较总结")
    print("=" * 80)
    
    for thruster in thrusters:
        flow_rate = thruster.get_fuel_flow_rate()
        max_time = thruster.get_max_operation_time() if thruster.max_fuel > 0 else float('inf')
        thrust_vector = thruster.get_thrust_vector()
        thrust_magnitude = math.sqrt(sum(t**2 for t in thrust_vector))
        
        print(f"\n{thruster.name}:")
        print(f"  类型: {thruster.thruster_type.value}")
        print(f"  燃料: {thruster.fuel_type}")
        print(f"  推力: {thrust_magnitude:,.1f} N")
        print(f"  比冲: {thruster.isp:.0f} s")
        print(f"  燃料效率: {thruster.fuel_efficiency:.3f}")
        
        if thruster.max_fuel > 0:
            print(f"  燃料流量: {flow_rate:.6f} kg/s")
            if max_time != float('inf'):
                print(f"  最大工作时间: {max_time:.1f} s")
            else:
                print(f"  最大工作时间: 无限")
        else:
            print(f"  特性: 无燃料消耗")
        print(f"  可摆动: {'是' if thruster.can_gimbal else '否'}")
        print(f"  可节流: {'是' if thruster.can_throttle else '否'}")
    
    print("\n演示完成!")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"运行错误: {e}")
        import traceback
        traceback.print_exc()