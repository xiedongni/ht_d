def quaternion_rotate(q, v):
    """
    用单位四元数 q 旋转向量 v。
    q: [w, x, y, z] 标量在前
    v: [vx, vy, vz]
    """
    w, x, y, z = q
    vx, vy, vz = v
    # 计算旋转后的向量
    x2 = (w*w + x*x - y*y - z*z) * vx + 2*(x*y - w*z) * vy + 2*(x*z + w*y) * vz
    y2 = 2*(x*y + w*z) * vx + (w*w - x*x + y*y - z*z) * vy + 2*(y*z - w*x) * vz
    z2 = 2*(x*z - w*y) * vx + 2*(y*z + w*x) * vy + (w*w - x*x - y*y + z*z) * vz
    return [x2, y2, z2]


def quaternion_to_body_axes_python(quaternions, from_body_to_ref=True):
    results = []
    for q in quaternions:
        q = [float(x) for x in q]
        # 归一化
        norm = (q[0]**2 + q[1]**2 + q[2]**2 + q[3]**2)**0.5
        q_norm = [x/norm for x in q]
        
        # 根据旋转方向选择使用 q 还是 q_conj
        if from_body_to_ref:
            rot_q = q_norm  # 直接旋转
        else:
            rot_q = [q_norm[0], -q_norm[1], -q_norm[2], -q_norm[3]]  # 共轭
        
        body_axes = [[1,0,0], [0,1,0], [0,0,1]]
        axes_ref = [quaternion_rotate(rot_q, ax) for ax in body_axes]
        
        results.append({
            "x": axes_ref[0],
            "y": axes_ref[1],
            "z": axes_ref[2],
        })
    return results

def test_q4_9():
    import math
    # 绕 X 轴 90°
    q_x90 = [math.cos(math.pi/4), math.sin(math.pi/4), 0, 0]  # [0.7071, 0.7071, 0, 0]
    result = quaternion_to_body_axes_python([q_x90])
    print(result[0])
    # 期望：x=[1,0,0], y=[0,0,1], z=[0,-1,0]

if __name__ == "__main__":
    test_q4_9()
    pass