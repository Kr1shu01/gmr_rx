from scipy.spatial.transform import Rotation as R
import numpy as np


def euler_to_quaternion(roll, pitch, yaw):
    """
    将欧拉角（XYZ 顺序）转换为四元数（wxyz 顺序）

    参数:
    roll (float): 绕 X 轴旋转的角度（单位：度）
    pitch (float): 绕 Y 轴旋转的角度（单位：度）
    yaw (float): 绕 Z 轴旋转的角度（单位：度）

    返回:
    numpy.ndarray: 四元数 [w, x, y, z]（wxyz 顺序）
    """
    # 创建旋转对象，输入欧拉角，指定顺序为 'xyz'
    r = R.from_euler("ZYX", [yaw, pitch, roll], degrees=True)
    # r = R.from_euler("yxz", [pitch, roll, yaw], degrees=True)
    print([yaw, pitch, roll])
    # 返回四元数（wxyz 顺序）
    return r.as_quat(scalar_first=True)


def quaternion_to_euler(quat):
    r = R.from_quat(quat, scalar_first=True)

    euler = r.as_euler("zyx", degrees=True)
    return euler


# 测试用例
roll = 90
pitch = 0
yaw = 90

quaternion = euler_to_quaternion(roll, pitch, yaw)
print("转换后的四元数 (wxyz):", quaternion)

print("=" * 20)

quat = [0.70710678, 0.70710678, 0, 0]
euler_angles = quaternion_to_euler(quat)
print("转换后的欧拉角 (XYZ):", euler_angles)


# 假设：BVH给的关节旋转（wxyz）
quat_h = np.array([0.5, 0.5, 0.5, 0.5], dtype=float)
# quat_h = np.array([0, 0, 0, 1], dtype=float)

# JSON里的偏置（wxyz）
# quat_off = np.array([0.5, 0.5, 0.5, 0.5], dtype=float)
quat_off = np.array([1, 0, 0, 0], dtype=float)

# 组合：先BVH再偏置（右乘）
r_upd = R.from_quat(quat_h, scalar_first=True) * R.from_quat(
    quat_off, scalar_first=True
)

# 看更新后的关节局部单位轴（x̂,ŷ,ẑ）在世界/仿真系中的方向
ex_w = r_upd.apply([1, 0, 0])
ey_w = r_upd.apply([0, 1, 0])
ez_w = r_upd.apply([0, 0, 1])
print("x̂->", ex_w, " ŷ->", ey_w, " ẑ->", ez_w)
