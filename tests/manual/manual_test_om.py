import pathlib
import sys


folder = pathlib.Path(__file__).parent
sys.path.insert(0, str(folder.parent))
sys.path.insert(1, str(folder.parent.parent))
__package__ = folder.name


from src.engine.auto_config import AnyModule


def test2():
    """测试2: 使用位置速度向量初始化并进行多步传播"""
    print("测试2: 位置速度向量初始化 + 多步传播")
    
    # 创建配置字典
    config = {
        "module": "src.modules.sim.orbitalMechanics",
        "name": "OrbitalMechanics",
        'orbit_type': 'rv',
        'time': '2026-01-01 12:00:00',
        'r': [7000, 1431, 4123],  # km，位置向量
        'v': [0, 7.5, 0],   # km/s，速度向量
        'propagate_type': 'multi',
        'delta': 10,  # 10分钟
        'time_unit': 's',
        'steps': 6,  # 1小时内的6个点
        'J2': {'enabled': True},
        'J3': {'enabled': False},
        'drag': {'enabled': False, 'C_D': 2.2, 'A_over_m': 0.01, 'rho0': 1.225},
        'radiation': {'enabled': False, 'C_R': 1.5, 'A_over_m': 0.01, 'Wdivc_s': 4.56e-6, 'star_position_function': 'sun_position'},
        'third_body': []
    }
    
    # try:
        # 创建轨道力学对象
    orb_mech = AnyModule(config)
    print("轨道对象创建成功")
    print(f"轨道类型: {orb_mech.orbit}")
    
    # 执行传播
    result = orb_mech.propagate_with_perturbations()
    
    print(f"传播结果形状: {result.shape}")
    print(f"传播点数: {len(result)}")
    print(f"第一个点位置: {result[0]}")
    print(f"最后一个点位置: {result[-1]}")
    print(result)
    print("测试2通过！\n")
    return True

if __name__ == "__main__":
    test2()