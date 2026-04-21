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
from astropy.coordinates import get_body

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
    def __init__(self, config):
        self.config = config
        self.type = config['orbit_type']
        time = config.get('time', '2026-01-01 12:00:00')
        self.epoch = Time(time, scale='utc')
        self.epoch_tdb = self.epoch.tdb
        self.default_body_position_source = self._normalize_body_position_source(
            config.get("body_position_source", "fixed")
        )

        self._initialize_orbit()

    @staticmethod
    def _normalize_body_position_source(value: str) -> str:
        source = str(value or "fixed").strip().lower()
        if source in {"fixed", "constant", "approx", "approximate"}:
            return "fixed"
        if source in {"ephemeris", "computed", "astropy", "get_body"}:
            return "ephemeris"
        return "fixed"

    def _resolve_named_position_function(
        self,
        function_name: str,
        *,
        source: str | None = None,
    ):
        name = str(function_name or "").strip()
        normalized_source = self._normalize_body_position_source(
            self.default_body_position_source if source is None else source
        )

        builtin_body = None
        if name in {"", "sun_position"}:
            builtin_body = "sun"
        elif name == "moon_position":
            builtin_body = "moon"

        if builtin_body is not None:
            if normalized_source == "ephemeris":
                body_name = builtin_body

                def _position_from_ephemeris(t_sec: float, *, _body_name=body_name):
                    abs_time = self.epoch_tdb + float(t_sec) * u.s
                    body_state = get_body(_body_name, abs_time)
                    return np.asarray(body_state.cartesian.xyz.to_value(u.km), dtype=np.float64)

                return _position_from_ephemeris
            return sun_position if builtin_body == "sun" else moon_position

        candidate = globals().get(name)
        if not callable(candidate):
            raise KeyError(f"unknown position function: {name}")
        return candidate
 
    def _initialize_orbit(self):
        config = self.config
        if self.type == 'six_elements':
            # 从六根数初始化轨道
            a_unit = getattr(u, str(config.get('a_unit', 'km')))
            a = config['a'] << a_unit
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

    def state_vectors(self):
        if self.type == 'tle':
            raise ValueError("TLE 轨道类型不支持直接读取 state vectors")
        return (
            np.asarray(self.orbit.r.to(u.km).value, dtype=np.float64),
            np.asarray(self.orbit.v.to(u.km / u.s).value, dtype=np.float64),
        )
       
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

        radiation_cfg = config.get("radiation", {"enabled": False})
        radiation_position_fn = self._resolve_named_position_function(
            radiation_cfg.get("star_position_function", "sun_position"),
            source=radiation_cfg.get("position_source", config.get("body_position_source", "fixed")),
        )

        third_body_entries = []
        for third_body_config in config.get("third_body", []):
            if not third_body_config.get("enabled", True):
                continue

            body_name = str(third_body_config.get("name", "")).lower()
            body_source = third_body_config.get("position_source", config.get("body_position_source", "fixed"))

            if body_name == "sun":
                third_body_entries.append(
                    (
                        1.32712440018 * 10**20,
                        self._resolve_named_position_function("sun_position", source=body_source),
                    )
                )
            elif body_name == "moon":
                third_body_entries.append(
                    (
                        4.9048695 * 10**12,
                        self._resolve_named_position_function("moon_position", source=body_source),
                    )
                )
            elif body_name == "other":
                third_body_entries.append(
                    (
                        third_body_config["k_third"],
                        self._resolve_named_position_function(
                            third_body_config["perturbation_body_function"],
                            source=body_source,
                        ),
                    )
                )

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
                    radiation_position_fn
                )
                du_ad[3] += ax
                du_ad[4] += ay
                du_ad[5] += az

            thrust_cfg = config.get("thrust", {"enabled": False, "ax": 0.0, "ay": 0.0, "az": 0.0})
            if thrust_cfg.get("enabled", False):
                du_ad[3] += thrust_cfg.get("ax", 0.0)
                du_ad[4] += thrust_cfg.get("ay", 0.0)
                du_ad[5] += thrust_cfg.get("az", 0.0)
                

            for k_third, body_position_fn in third_body_entries:
                ax, ay, az = third_body(
                    t0, u_, k, k_third,
                    body_position_fn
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
            ephem = orb.to_ephem(strategy=EpochsArray(epochs=time_range(start=self.epoch, num_values=num_values+1, spacing=delta)))
            rx, ry, rz = self.orbit.r.value  # 位置向量的 x, y, z 分量
            # result = [(rx, ry, rz, vx, vy, vz)] + ephem.sample(ephem.epochs)._values

            ephem_values = ephem.sample(ephem.epochs)._values

            # 提取 x, y, z 分量并转换成普通的元组列表格式
            ephem_values_list = [(val['x'], val['y'], val['z']) for val in ephem_values]

            # 将位置和速度向量添加到 ephem_values_list 的前面
            # result = [(rx, ry, rz)] + ephem_values_list
            result = ephem_values_list
            result = [list(item) for item in result]

            return np.array(result)
    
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

    def generate_geo_gcrs_state_sequence(self, duration_seconds, step_seconds=60, start_time='2026-01-01 12:00:00'):
        """
        生成 GEO 主星在 GCRS(近似惯性地心系) 下的时间状态序列。

        参数:
            duration_seconds (float): 总时长（秒）
            step_seconds (float): 采样步长（秒）
            start_time (str): 起始 UTC 时间，默认 2026-01-01 12:00:00

        返回:
            list[dict]:
                [
                  {
                    'time_utc': '2026-01-01 12:00:00.000',
                    't_sec': 0.0,
                    'r_km': [x, y, z],
                    'v_km_s': [vx, vy, vz]
                  },
                  ...
                ]
        """
        if duration_seconds < 0:
            raise ValueError("duration_seconds 必须 >= 0")
        if step_seconds <= 0:
            raise ValueError("step_seconds 必须 > 0")

        epoch0 = Time(start_time, scale='utc')

        # GEO 典型圆轨道参数（可按需改）
        # 半长轴约 42164 km, 近圆, 近赤道
        geo_orbit = Orbit.from_classical(
            Earth,
            42164 << u.km,
            0.0 << u.one,
            0.0 << u.deg,
            0.0 << u.deg,
            0.0 << u.deg,
            0.0 << u.deg,
            epoch=epoch0,
        )

        num_steps = int(np.floor(duration_seconds / step_seconds))
        sample_times = [i * step_seconds for i in range(num_steps + 1)]
        if len(sample_times) == 0 or abs(sample_times[-1] - duration_seconds) > 1e-9:
            sample_times.append(float(duration_seconds))

        seq = []
        for t_sec in sample_times:
            orb_t = geo_orbit.propagate(t_sec * u.s)
            r = orb_t.r.to(u.km).value
            v = orb_t.v.to(u.km / u.s).value
            seq.append({
                'time_utc': orb_t.epoch.utc.isot,
                't_sec': float(t_sec),
                'r_km': [float(r[0]), float(r[1]), float(r[2])],
                'v_km_s': [float(v[0]), float(v[1]), float(v[2])],
            })

        return seq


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
    print(result)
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
    
    # print(f"传播结果形状: {result.shape}")
    print(f"传播点数: {len(result)}")
    print(f"第一个点位置: {result[0]}")
    print(f"最后一个点位置: {result[-1]}")
    print(result)
    print("测试2通过！\n")
    return True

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
    print(result)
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

def test1_no_thrust():
    print("测试1: 不启用推力")
    config = {
        'orbit_type': 'six_elements',
        'a': 7000,  # 半长轴
        'ecc': 0.01,  # 偏心率
        'inc': 98.7,  # 倾角
        'raan': 0.0,  # 升交点
        'argp': 0.0,  # 近地点幅角
        'nu': 0.0,  # 平近点角
        'time': '2026-01-01 12:00:00',
        'propagate_type': 'one',
        'propagation_time': 3600,  # 传播1小时
        'time_unit': 's',  # 时间单位是秒
        'J2': {'enabled': True},
        'J3': {'enabled': False},
        'drag': {'enabled': False},
        'radiation': {'enabled': False},
        'thrust': {'enabled': False},  # 不启用推力
        'third_body': []  # 不考虑第三体
    }

    orb_mech = OrbitalMechanics(config)
    rx, ry, rz, vx, vy, vz = orb_mech.propagate_with_perturbations()
    print(f"传播后的位置 (km): {rx}, {ry}, {rz}")
    print(f"传播后的速度 (km/s): {vx}, {vy}, {vz}")

def test2_with_thrust():
    print("测试2: 启用推力")
    config = {
        'orbit_type': 'six_elements',
        'a': 7000,  # 半长轴
        'ecc': 0.01,  # 偏心率
        'inc': 98.7,  # 倾角
        'raan': 0.0,  # 升交点
        'argp': 0.0,  # 近地点幅角
        'nu': 0.0,  # 平近点角
        'time': '2026-01-01 12:00:00',
        'propagate_type': 'one',
        'propagation_time': 3600,  # 传播1小时
        'time_unit': 's',  # 时间单位是秒
        'J2': {'enabled': True},
        'J3': {'enabled': False},
        'drag': {'enabled': False},
        'radiation': {'enabled': False},
        'thrust': {'enabled': True, 'ax': 1, 'ay': 2, 'az': 3},  # 启用推力
        'third_body': []  # 不考虑第三体
    }

    orb_mech = OrbitalMechanics(config)
    rx, ry, rz, vx, vy, vz = orb_mech.propagate_with_perturbations()
    print(f"传播后的位置 (km): {rx}, {ry}, {rz}")
    print(f"传播后的速度 (km/s): {vx}, {vy}, {vz}")

def test3_multi_step_thrust():
    print("测试3: 多步传播并启用推力")
    config = {
        'orbit_type': 'six_elements',
        'a': 7000,  # 半长轴
        'ecc': 0.01,  # 偏心率
        'inc': 98.7,  # 倾角
        'raan': 0.0,  # 升交点
        'argp': 0.0,  # 近地点幅角
        'nu': 0.0,  # 平近点角
        'time': '2026-01-01 12:00:00',
        'propagate_type': 'multi',
        'delta': 600,  # 每个时间步长 600秒（10分钟）
        'steps': 5,  # 计算5步
        'time_unit': 's',  # 时间单位是秒
        'J2': {'enabled': True},
        'J3': {'enabled': False},
        'drag': {'enabled': False},
        'radiation': {'enabled': False},
        'thrust': {'enabled': True, 'ax': 1, 'ay': 2, 'az': 3},  # 启用推力
        'third_body': []  # 不考虑第三体
    }

    orb_mech = OrbitalMechanics(config)
    ephem = orb_mech.propagate_with_perturbations()
    print("每个时间步的轨迹 (位置 km):")
    print(ephem)

def test4_multiple_perturbations_with_thrust():
    print("测试4: 启用多个扰动项（包括推力）")
    config = {
        'orbit_type': 'six_elements',
        'a': 7000,  # 半长轴
        'ecc': 0.01,  # 偏心率
        'inc': 98.7,  # 倾角
        'raan': 0.0,  # 升交点
        'argp': 0.0,  # 近地点幅角
        'nu': 0.0,  # 平近点角
        'time': '2026-01-01 12:00:00',
        'propagate_type': 'one',
        'propagation_time': 3600,  # 传播1小时
        'time_unit': 's',  # 时间单位是秒
        'J2': {'enabled': True},
        'J3': {'enabled': True},
        'drag': {'enabled': True, 'C_D': 2.2, 'A_over_m': 5.0, 'rho0': 3.0e-12},
        'radiation': {'enabled': True, 'C_R': 1.0, 'A_over_m': 5.0, 'Wdivc_s': 1.0, 'star_position_function': 'sun_position'},
        'thrust': {'enabled': True, 'ax': 1, 'ay': 2, 'az': 3},  # 启用推力
        'third_body': []  # 不考虑第三体
    }

    orb_mech = OrbitalMechanics(config)
    rx, ry, rz, vx, vy, vz = orb_mech.propagate_with_perturbations()
    print(f"传播后的位置 (km): {rx}, {ry}, {rz}")
    print(f"传播后的速度 (km/s): {vx}, {vy}, {vz}")




if __name__ == "__main__":
    # test_tle()
    test1_no_thrust()
    test2_with_thrust()
    test3_multi_step_thrust()
    test4_multiple_perturbations_with_thrust()
    # test4()
    pass



