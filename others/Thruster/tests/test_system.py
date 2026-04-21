import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from thruster_system import *

def main():

    time_start = time.time()

    # 从YAML配置文件创建航天器推进系统
    spacecraft = ThrusterSystem.read_yaml_config("../config/thruster_config.yaml")

    # 显示系统状态
    # spacecraft.display_system_status(detail_level=2)

    # 主发动机指令：推力200kN，持续20秒，摆动角俯仰2度、偏航1度
    main_cmd = MainThrusterCommand(
        engine_id=0,
        duration=20.0,
        thrust=200000,
        swing_angles=[2.0, 1.0],
        is_active=True
    )

    # 姿控发动机1（单组元）连续模式：作用5秒，推力使用额定值20N
    att_cmd1 = AttitudeThrusterCommand(
        engine_id=0,
        duration=5.0,
        is_pulse_mode=False,
        is_active=True
    )

    # 姿控发动机2（冷气）脉冲模式：脉冲宽度0.5秒，总作用时间1秒（实际发动机只工作0.5秒）
    att_cmd2 = AttitudeThrusterCommand(
        engine_id=1,
        duration=1.0,
        pulse_width=0.5,
        is_pulse_mode=True,
        is_active=True
    )

    result = spacecraft.execute_control(main_commands=[main_cmd], attitude_commands=[att_cmd1, att_cmd2], max_duration=None, return_individual=True)
    print(result)
    # print(f'姿控发动机总推力: {result.attitude_total_force}')
    # print(f'姿控发动机总力矩: {result.attitude_total_torque}')
    # print(f'姿控发动机作用时间详情: {result.individual_durations}')
    # print(f'姿控发动机燃料消耗详情: {result.individual_fuel_consumption}')

    time_end = time.time()
    print(f"初始化耗时: {time_end - time_start:.6f} 秒")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"运行错误: {e}")
        import traceback
        traceback.print_exc()