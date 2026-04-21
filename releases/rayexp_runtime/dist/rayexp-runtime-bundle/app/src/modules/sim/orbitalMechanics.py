from astropy import units as u # pip install poliastro

from poliastro.bodies import Earth, Mars, Sun, Moon
from poliastro.twobody import Orbit
from astropy.time import Time
import numpy as np
from poliastro.twobody.propagation import CowellPropagator
from numba import njit
from poliastro.core.propagation import func_twobody
from poliastro.twobody.sampling import EpochsArray, TrueAnomalyBounds, EpochBounds
from poliastro.util import time_range
from poliastro.core.perturbations import J2_perturbation, radiation_pressure, third_body, J3_perturbation, atmospheric_drag
from poliastro.twobody.thrust import change_ecc_inc
from datetime import datetime

from sgp4.api import Satrec

# 假设这些位置函数是已经定义好的
def sun_position(t):
    # 假设太阳在地心参考系中的位置
    return np.array([1.496e8, 0, 0.0])  # 太阳的平均距离（简化版）

def moon_position(t):
    # 假设月球在地心参考系中的位置
    return np.array([384400, 0.0, 0])  # 月球的平均距离（简化版）
 

class OrbitalMechanics:
    '''轨道计算类'''
    def __init__(self, config=None, **kwargs):
        if config is None:
            config = kwargs
        else:
            config.update(kwargs)
        self.config = config
        self.type = config['orbit_type']
        time = config.get('time', '2026-01-01 12:00:00')
        self.epoch = Time(time, scale='utc')

        self._initialize_orbit()
 
    def _initialize_orbit(self):
        config = self.config
        if self.type == 'six_elements':
            # 从六根数初始化轨道
            a = config['a'] << u.AU  
            ecc = config['ecc']  << u.one          
            inc = config['inc'] << u.deg
            raan = config['raan'] << u.deg
            argp = config['argp'] << u.deg  
            nu = config['nu'] << u.deg   
            
            # 创建轨道对象
            self.orbit = Orbit.from_classical(Earth, a, ecc, inc, raan, argp, nu, epoch=self.epoch)
        
        elif self.type == 'rv':
            # 从位置和速度向量初始化轨道
            r = config['r'] * u.km  # 位置向量
            v = config['v'] * u.km / u.s  # 速度向量
            
            # 创建轨道对象
            self.orbit = Orbit.from_vectors(Earth, r, v, epoch=self.epoch)

        elif self.type == 'tle':
            # 从TLE数据初始化轨道
            tle1 = config['tle1']
            tle2 = config['tle2']
            self.satellite = Satrec.twoline2rv(tle1, tle2)
        
        else:
            raise ValueError("不支持的轨道类型！")
       
    def propagate_with_perturbations(self):
        if self.type == 'tle':
            raise ValueError("不支持的轨道类型！")
        config = self.config
        propagate_type = config['propagate_type']
        if propagate_type == 'one':
            propagation_time = config['propagation_time'] << u.Unit(config['time_unit'])
        elif propagate_type == 'multi':
            delta = config['delta'] << u.Unit(config['time_unit'])
            num_values = config['steps']
            propagation_time = (config['steps'] * config['delta']) << u.Unit(config['time_unit'])

        def f(t0, u_, k):
            du_kep = func_twobody(t0, u_, k)
            du_ad = np.array([0, 0, 0, 0, 0, 0])
            if config["J2"]["enabled"]:
                ax, ay, az = J2_perturbation(t0, u_, k, J2=Earth.J2.value, R=Earth.R.to(u.km).value)
                du_ad[3] += ax
                du_ad[4] += ay
                du_ad[5] += az

            if config["J3"]["enabled"]:
                ax, ay, az = J3_perturbation(t0, u_, k, J3=Earth.J3.value, R=Earth.R.to(u.km).value)
                du_ad[3] += ax
                du_ad[4] += ay
                du_ad[5] += az

            if config["drag"]["enabled"]:
                ax, ay, az = atmospheric_drag(
                    t0, u_, k, config["drag"]["C_D"],
                    config["drag"]["A_over_m"], config["drag"]["rho0"]
                )
                du_ad[3] += ax
                du_ad[4] += ay
                du_ad[5] += az

            if config["radiation"]["enabled"]:
                ax, ay, az = radiation_pressure(
                    t0, u_, k, Earth.R.to(u.km).value, config["radiation"]["C_R"],
                    config["radiation"]["A_over_m"], config["radiation"]["Wdivc_s"],
                    sun_position  # 动态调用星体位置函数
                )
                du_ad[3] += ax
                du_ad[4] += ay
                du_ad[5] += az

            for third_body_config in config["third_body"]:
                if third_body_config["name"] == "sun":
                    # 太阳的标准引力参数和位置函数
                    ax, ay, az = third_body(
                        t0, u_, k, 1.32712440018 * 10**20,
                        sun_position  # 太阳的位置函数
                    )
                    du_ad[3] += ax
                    du_ad[4] += ay
                    du_ad[5] += az
                elif third_body_config["name"] == "moon":
                    # 月亮的标准引力参数和位置函数
                    ax, ay, az = third_body(
                        t0, u_, k, 4.9048695 * 10**12,
                        moon_position  # 月亮的位置函数
                    )
                    du_ad[3] += ax
                    du_ad[4] += ay
                    du_ad[5] += az
                elif third_body_config["name"] == "other":
                    # 自定义第三体的参数和位置函数
                    ax, ay, az = third_body(
                        t0, u_, k, third_body_config["k_third"],
                        globals()[third_body_config["perturbation_body_function"]]  # 动态调用自定义的第三体位置函数
                    )
                    du_ad[3] += ax
                    du_ad[4] += ay
                    du_ad[5] += az

            return np.array(du_kep) + np.array(du_ad)
        
        
        orb = self.orbit.propagate(propagation_time, method=CowellPropagator(f=f))

        if config['propagate_type'] == 'one':
            rx, ry, rz = orb.r.value  # 位置向量的 x, y, z 分量
            vx, vy, vz = orb.v.value  # 速度向量的 x, y, z 分量

            # 返回位置和速度的分量
            return rx, ry, rz, vx, vy, vz
        elif config['propagate_type'] == 'multi':
            ephem = orb.to_ephem(strategy=EpochsArray(epochs=time_range(start=self.epoch, periods=num_values, spacing=delta)))
            return ephem.sample(ephem.epochs)._values
    
    def propagate_tle(self):
            """
            """
            config = self.config
            if self.type != 'tle':
                raise ValueError("不支持的轨道类型！")
            # 获取传播类型
            propagate_type = config['propagate_type']

            # 获取起始时间并转换为 Julian Date
            start_time = self.epoch
            jd_start = start_time.jd
            fr_start = jd_start % 1  # 获取小数部分作为分数部分

            # 根据传播类型处理时间传播
            if propagate_type == 'one':
                # 单步传播：直接传播指定的时间间隔
                propagation_time = config['propagation_time'] << u.Unit(config['time_unit'])  # 时间单位转换
                # 计算传播后的位置和速度
                e, r, v = self.satellite.sgp4(jd_start + propagation_time.to('d').value, fr_start)
                if e == 0:
                    print(f"卫星位置：{r} km")
                    print(f"卫星速度：{v} km/s")
                    return r[0], r[1], r[2], v[0], v[1], v[2]
                else:
                    raise RuntimeError(f"轨道传播失败，错误代码：{e}")

            elif propagate_type == 'multi':
                # 多步传播：按时间步长和步数计算轨迹
                delta = config['delta'] << u.Unit(config['time_unit'])  # 时间步长
                num_values = config['steps']  # 步数
                propagation_time = (num_values * delta) << u.Unit(config['time_unit'])  # 总传播时间

                # 初始化轨迹列表
                positions = []
                # velocities = []

                # 循环计算每个时间步的轨迹
                for step in range(num_values):
                    # 当前时间的 Julian Date 和小数部分
                    jd = jd_start + (step * delta.to('d').value)  # 增加步长
                    fr = (jd % 1)  # 获取分数部分
                    # 计算当前位置和速度
                    e, r, v = self.satellite.sgp4(jd, fr)
                    if e == 0:
                        positions.append(r)  # 保存位置向量
                        # velocities.append(v)  # 保存速度向量
                    else:
                        print(f"轨道传播失败，错误代码：{e}")
                        break

                # 返回轨迹的所有位置和速度
                return np.array(positions)

            else:
                raise ValueError("不支持的传播类型！")


def test_tle():
    tle1 = "1 25544U 98067A   20347.71203472  .00002143  00000-0  50875-4 0  9996"
    tle2 = "2 25544  51.6416 167.9893 0003776  85.0812 275.0665 15.49201303233214"

    # 创建 OrbitalMechanics 实例
    input_config = {
        'type': 'tle',
        'tle1': tle1,
        'tle2': tle2,
        'time': '2026-01-01 12:00:00'
    }
    orbital = OrbitalMechanics(input_config)

    # 测试配置：单步传播
    config_one = {
        'propagate_type': 'one',
        'propagation_time': 3600,  # 1小时
        'time_unit': 's'  # 单位为秒
    }

    # 调用 propagate_tle 方法进行单步传播
    print("单步传播结果：")
    r, v = orbital.propagate_tle(config_one)
    print("位置：", r)
    print("速度：", v)

    # 测试配置：多步传播
    config_multi = {
        'propagate_type': 'multi',
        'propagation_time': 3600,  # 1小时
        'time_unit': 's',  # 单位为秒
        'delta': 600,  # 每步 10 分钟
        'steps': 6  # 总共 6 步
    }

    # 调用 propagate_tle 方法进行多步传播
    print("\n多步传播结果：")
    r, _ = orbital.propagate_tle(config_multi)
    print(r)


def test1():
    """测试1: 使用六根数初始化轨道并进行单步传播"""
    print("测试1: 六根数初始化 + 单步传播")
    
    # 创建配置字典
    config = {
        'orbit_type': 'six_elements',
        'time': '2026-01-01 12:00:00',
        'a': 1.523679,  # km，近地轨道
        'ecc': 0.01,
        'inc': 1.85,
        'raan': 49.562,
        'argp': 286.537,
        'nu': 23.33,
        'propagate_type': 'one',
        'propagation_time': 36000,  # 1小时
        'time_unit': 's',
        'J2': {'enabled': False},
        'J3': {'enabled': False},
        'drag': {'enabled': True, 'C_D': 2.2, 'A_over_m': 0.01, 'rho0': 1.225},
        'radiation': {'enabled': False, 'C_R': 1.5, 'A_over_m': 0.01, 'Wdivc_s': 4.56e-6, 'star_position_function': 'sun_position'},
        'third_body': []
    }
    
    # try:
        # 创建轨道力学对象
    orb_mech = OrbitalMechanics(config)
    print("轨道对象创建成功")
    print(f"轨道类型: {orb_mech.orbit}")
    
    # 执行传播
    result = orb_mech.propagate_with_perturbations()
    rx, ry, rz, vx, vy, vz = result
    
    print(f"传播后位置: ({rx:.2f}, {ry:.2f}, {rz:.2f}) km")
    print(f"传播后速度: ({vx:.2f}, {vy:.2f}, {vz:.2f}) km/s")
    print("测试1通过！\n")
    return True
    # except Exception as e:
    #     print(f"测试1失败: {e}")
        # return False

def test2():
    """测试2: 使用位置速度向量初始化并进行多步传播"""
    print("测试2: 位置速度向量初始化 + 多步传播")
    
    # 创建配置字典
    config = {
        'orbit_type': 'rv',
        'time': '2026-01-01 12:00:00',
        'r': [7000, 1431, 4123],  # km，位置向量
        'v': [0, 7.5, 0],   # km/s，速度向量
        'propagate_type': 'multi',
        'delta': 600,  # 10分钟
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
    orb_mech = OrbitalMechanics(config)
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
    # except Exception as e:
    #     print(f"测试2失败: {e}")
    #     return False

def test3():
    """测试3: 使用TLE数据初始化并进行传播"""
    print("测试3: TLE初始化 + 传播")
    
    # 示例TLE数据（国际空间站）
    tle1 = "1 25544U 98067A   20265.59371944  .00002266  00000-0  49748-4 0  9999"
    tle2 = "2 25544  51.6445 216.3854 0001299  94.7741 265.3698 15.48978523253814"
    
    # 创建配置字典
    config = {
        'orbit_type': 'tle',
        'time': '2026-01-01 12:00:00',
        'tle1': tle1,
        'tle2': tle2,
        'propagate_type': 'multi',
        'delta': 600,  # 10分钟
        'time_unit': 's',
        'steps': 3  # 3个点
    }
    
    # try:
        # 创建轨道力学对象
    orb_mech = OrbitalMechanics(config)
    print("TLE卫星对象创建成功")
    
    # 执行传播
    result = orb_mech.propagate_tle()
    
    print(f"传播结果形状: {result.shape}")
    print(f"传播点数: {len(result)}")
    print(f"第一个点位置: {result[0]}")
    print(f"第二个点位置: {result[1]}")
    print("测试3通过！\n")
    return True
    # except Exception as e:
    #     print(f"测试3失败: {e}")
    #     return False

def test4():
    """测试4: 六根数初始化 + 开启多种扰动"""
    print("测试4: 六根数初始化 + 多种扰动")
    
    # 创建配置字典
    config = {
        'orbit_type': 'six_elements',
        'time': '2026-01-01 12:00:00',
        'a': 7000,  # km
        'ecc': 0.01,
        'inc': 45,
        'raan': 30,
        'argp': 60,
        'nu': 90,
        'propagate_type': 'one',
        'propagation_time': 18,  # 30分钟
        'time_unit': 's',
        'J2': {'enabled': True},
        'J3': {'enabled': True},
        'drag': {'enabled': True, 'C_D': 2.2, 'A_over_m': 0.01, 'rho0': 1.225},
        'radiation': {'enabled': True, 'C_R': 1.5, 'A_over_m': 0.01, 'Wdivc_s': 4.56e-6, 'star_position_function': 'sun_position'},
        'third_body': [
            {'name': 'sun', 'enabled': True},
            {'name': 'moon', 'enabled': True}
        ]
    }
    
    # try:
        # 创建轨道力学对象
    orb_mech = OrbitalMechanics(config)
    print("轨道对象创建成功")
    
    # 执行传播
    result = orb_mech.propagate_with_perturbations()
    rx, ry, rz, vx, vy, vz = result
    
    print(f"带扰动传播后位置: ({rx:.2f}, {ry:.2f}, {rz:.2f}) km")
    print(f"带扰动传播后速度: ({vx:.2f}, {vy:.2f}, {vz:.2f}) km/s")
    print("测试4通过！\n")
    return True
    # except Exception as e:
    #     print(f"测试4失败: {e}")
    #     return False



if __name__ == "__main__":
    # test_tle()

    test2()
    pass





