import itertools, math
import numpy as np


def all_right_handed_rot_mats():
    """所有元素在{-1,0,1}且 det=+1 的旋转（列是基向量的像），共24个。"""
    mats = []
    I = np.eye(3, dtype=int)
    for perm in itertools.permutations(range(3)):
        P = I[:, perm]
        for signs in itertools.product([1, -1], repeat=3):
            R = P * np.array(signs)
            if round(np.linalg.det(R)) == 1:
                mats.append(R.astype(float))
    return mats


def mat_to_quat(R):
    """3x3旋转矩阵 -> 四元数 (w,x,y,z)，并归一化。"""
    m00, m01, m02 = R[0]
    m10, m11, m12 = R[1]
    m20, m21, m22 = R[2]
    tr = m00 + m11 + m22
    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2
        w = 0.25 * S
        x = (m21 - m12) / S
        y = (m02 - m20) / S
        z = (m10 - m01) / S
    elif (m00 > m11) and (m00 > m22):
        S = math.sqrt(1.0 + m00 - m11 - m22) * 2
        w = (m21 - m12) / S
        x = 0.25 * S
        y = (m01 + m10) / S
        z = (m02 + m20) / S
    elif m11 > m22:
        S = math.sqrt(1.0 + m11 - m00 - m22) * 2
        w = (m02 - m20) / S
        x = (m01 + m10) / S
        y = 0.25 * S
        z = (m12 + m21) / S
    else:
        S = math.sqrt(1.0 + m22 - m00 - m11) * 2
        w = (m10 - m01) / S
        x = (m02 + m20) / S
        y = (m12 + m21) / S
        z = 0.25 * S
    q = np.array([w, x, y, z], dtype=float)
    q /= np.linalg.norm(q)

    # 规范化 q ≡ -q：优先让 w ≥ 0；若 w≈0，则让第一个非零的 x/y/z ≥ 0
    if abs(q[0]) > 1e-12:
        if q[0] < 0:
            q = -q
    else:
        for i in (1, 2, 3):
            if abs(q[i]) > 1e-12:
                if q[i] < 0:
                    q = -q
                break

    # -0.0 -> 0.0，避免打印假重复
    q[np.abs(q) < 1e-12] = 0.0
    return tuple(q.tolist())


def format_four_lines(q):
    """按你的四行、每行以逗号结尾的格式打印，但最后一行不加逗号"""
    return "\n".join(
        f"{v:.1f}," if i < len(q) - 1 else f"{v:.1f}" for i, v in enumerate(q)
    )


# 生成 & 去重（set去重 + 小数位统一）
mats = all_right_handed_rot_mats()
quats = {tuple(round(v, 8) for v in mat_to_quat(R)) for R in mats}

print("Total unique rotations:", len(quats))  # 应为 24
# 可按数值排序后打印
for i, q in enumerate(sorted(quats)):
    print(f"index: {i}")
    print(format_four_lines(q))
    print("=" * 20)
