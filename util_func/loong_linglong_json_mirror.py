#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import math
import argparse

# ====== 配置区：根据你的机器人定义必要时修改 ======
POS_SIZE = 3
ROT_SIZE = 4

# 20DOF
JOINT_POS_SIZE = 20
TAR_TOE_POS_LOCAL_SIZE = 12
LINEAR_VEL_SIZE = 3
ANGULAR_VEL_SIZE = 3
JOINT_VEL_SIZE = 20
TAR_TOE_VEL_LOCAL_SIZE = 12

# 关节顺序（你给的 motor 顺序）对应索引：
#  0  left_hip_pitch
#  1  left_hip_roll
#  2  left_hip_yaw
#  3  left_knee
#  4  left_ankle_pitch
#  5  left_ankle_roll
#  6  right_hip_pitch
#  7  right_hip_roll
#  8  right_hip_yaw
#  9  right_knee
# 10  right_ankle_pitch
# 11  right_ankle_roll
# 12  left_shoulder_pitch
# 13  left_shoulder_roll
# 14  left_shoulder_yaw
# 15  left_elbow
# 16  right_shoulder_pitch
# 17  right_shoulder_roll
# 18  right_shoulder_yaw
# 19  right_elbow

def build_joint_swap_indices(n=20):
    assert n == 20, f"this mapping is for 20DOF, got n={n}"
    idx = list(range(n))

    # legs: [0..5] <-> [6..11]
    for i in range(6):
        idx[i] = 6 + i
        idx[6 + i] = i

    # arms: [12..15] <-> [16..19]
    for i in range(4):
        idx[12 + i] = 16 + i
        idx[16 + i] = 12 + i

    return idx

JOINT_SWAP = build_joint_swap_indices(JOINT_POS_SIZE)

# 镜像（y -> -y）时，通常需要对 “roll / yaw” 这类左右方向/扭转方向关节取反
# （按“互换前”的原始索引定义；你的 swap_and_flip_joints() 会先 swap，再根据 orig_idx 翻转）
JOINT_ROLL_YAW_INDICES = {
    # hips
    1, 2,   # left_hip_roll, left_hip_yaw
    7, 8,   # right_hip_roll, right_hip_yaw

    # ankles
    5, 11,  # left_ankle_roll, right_ankle_roll

    # shoulders
    13, 14, # left_shoulder_roll, left_shoulder_yaw
    17, 18, # right_shoulder_roll, right_shoulder_yaw
}
# ====== 配置区 end ======


# 脚趾局部 6 维的 roll/yaw 索引（在每只脚的 6 维内的相对位置）
# 默认每脚 6 维顺序：[x, y, z, roll, pitch, yaw] → roll=3, yaw=5
FOOT_BLOCK_SIZE = 6
FOOT_ROLL_IDX = 3
FOOT_YAW_IDX = 5

# 输入输出默认路径（可通过命令行覆盖）
IN_PATH = "/home/user/Downloads/lite_dataset1/lite_dataset/json/r2s1_5755_5850_walk_lite_motion.json"
OUT_PATH = "/home/user/Downloads/lite_dataset1/lite_dataset/json/2.json"
# =====================================================

def quat_to_mat(q):
    # q = [w,x,y,z], 右手系，单位四元数
    w, x, y, z = q
    xx, yy, zz = x*x, y*y, z*z
    wx, wy, wz = w*x, w*y, w*z
    xy, xz, yz = x*y, x*z, y*z

    R = [
        [1 - 2*(yy + zz),     2*(xy - wz),         2*(xz + wy)],
        [    2*(xy + wz),  1 - 2*(xx + zz),        2*(yz - wx)],
        [    2*(xz - wy),     2*(yz + wx),     1 - 2*(xx + yy)],
    ]
    return R

def mat_to_quat(R):
    # 返回 [w,x,y,z]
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

    # 归一化
    n = math.sqrt(w*w + x*x + y*y + z*z) + 1e-12
    return [w/n, x/n, y/n, z/n]

def mirror_quaternion(q):
    """
    左右镜像（关于世界 y 轴取反，即 y -> -y）。
    对旋转矩阵做 R' = S * R * S，S = diag(1, -1, 1)，再转回四元数。
    """
    R = quat_to_mat(q)
    S = [[1,0,0],[0,-1,0],[0,0,1]]
    # S * R
    SR = [
        [S[0][0]*R[0][0] + S[0][1]*R[1][0] + S[0][2]*R[2][0],
         S[0][0]*R[0][1] + S[0][1]*R[1][1] + S[0][2]*R[2][1],
         S[0][0]*R[0][2] + S[0][1]*R[1][2] + S[0][2]*R[2][2]],
        [S[1][0]*R[0][0] + S[1][1]*R[1][0] + S[1][2]*R[2][0],
         S[1][0]*R[0][1] + S[1][1]*R[1][1] + S[1][2]*R[2][1],
         S[1][0]*R[0][2] + S[1][1]*R[1][2] + S[1][2]*R[2][2]],
        [S[2][0]*R[0][0] + S[2][1]*R[1][0] + S[2][2]*R[2][0],
         S[2][0]*R[0][1] + S[2][1]*R[1][1] + S[2][2]*R[2][1],
         S[2][0]*R[0][2] + S[2][1]*R[1][2] + S[2][2]*R[2][2]],
    ]
    # (S*R)*S
    Rm = [
        [SR[0][0]*S[0][0] + SR[0][1]*S[1][0] + SR[0][2]*S[2][0],
         SR[0][0]*S[0][1] + SR[0][1]*S[1][1] + SR[0][2]*S[2][1],
         SR[0][0]*S[0][2] + SR[0][1]*S[1][2] + SR[0][2]*S[2][2]],
        [SR[1][0]*S[0][0] + SR[1][1]*S[1][0] + SR[1][2]*S[2][0],
         SR[1][0]*S[0][1] + SR[1][1]*S[1][1] + SR[1][2]*S[2][1],
         SR[1][0]*S[0][2] + SR[1][1]*S[1][2] + SR[1][2]*S[2][2]],
        [SR[2][0]*S[0][0] + SR[2][1]*S[1][0] + SR[2][2]*S[2][0],
         SR[2][0]*S[0][1] + SR[2][1]*S[1][1] + SR[2][2]*S[2][1],
         SR[2][0]*S[0][2] + SR[2][1]*S[1][2] + SR[2][2]*S[2][2]],
    ]
    return mat_to_quat(Rm)

def swap_and_flip_joints(vec, swap_idx_map, flip_set):
    """对 14 维关节向量做互换与符号翻转（翻转基于原始索引定义）"""
    # 先互换
    swapped = [None]*len(vec)
    for i, j in enumerate(swap_idx_map):
        swapped[i] = vec[j]
    # 再取反：原始索引 k 被放到 i，使 swapped[i]=vec[k]。如果 k 在 flip_set，则 swapped[i]*=-1
    for i, j in enumerate(swap_idx_map):
        orig_idx = j
        if orig_idx in flip_set:
            swapped[i] = -swapped[i]
    return swapped

def swap_and_flip_feet_12(vec12):
    """
    长度为12的脚趾局部(位置/速度)向量：
    - 左脚(0..5)：(0..2) 与 (3..5) 互换，并将全局索引1与4取反
    - 右脚(6..11)：(6..8) 与 (9..11) 互换，并将全局索引7与10取反
    """
    assert len(vec12) == 12, f"expect len=12, got {len(vec12)}"
    v = list(vec12)  # 复制，避免原地改

    # 先取反需要取反的分量
    for idx in (1, 4, 7, 10):
        v[idx] = -v[idx]

    # 再做区间互换
    L1 = v[0:3]   # 0..2
    L2 = v[3:6]   # 3..5
    R1 = v[6:9]   # 6..8
    R2 = v[9:12]  # 9..11

    return L2 + L1 + R2 + R1

def quat_wxyz_to_xyzw(q):
    """把 [w, x, y, z] 换成 [x, y, z, w]"""
    assert len(q) == 4
    w, x, y, z = q
    return [x, y, z, w]

def mirror_frame(frame):
    # 切片位置
    i0 = 0
    pos = frame[i0:i0+POS_SIZE];            i0 += POS_SIZE
    rot = frame[i0:i0+ROT_SIZE];            i0 += ROT_SIZE
    jpos = frame[i0:i0+JOINT_POS_SIZE];     i0 += JOINT_POS_SIZE
    toe_pos = frame[i0:i0+TAR_TOE_POS_LOCAL_SIZE]; i0 += TAR_TOE_POS_LOCAL_SIZE
    lin = frame[i0:i0+LINEAR_VEL_SIZE];     i0 += LINEAR_VEL_SIZE
    ang = frame[i0:i0+ANGULAR_VEL_SIZE];    i0 += ANGULAR_VEL_SIZE
    jvel = frame[i0:i0+JOINT_VEL_SIZE];     i0 += JOINT_VEL_SIZE
    toe_vel = frame[i0:i0+TAR_TOE_VEL_LOCAL_SIZE]; # i0 += TAR_TOE_VEL_LOCAL_SIZE

    # 1) POS: y 取反
    pos_m = [pos[0], -pos[1], pos[2]]

    # 2) ROT: 四元数镜像（内部用 [w,x,y,z]），写出前转为 [x,y,z,w]
    rot_m = mirror_quaternion(rot)
   

    # 3) JOINT_POS: 互换 + 对 roll/yaw 轴取反
    jpos_m = swap_and_flip_joints(jpos, JOINT_SWAP, JOINT_ROLL_YAW_INDICES)

    # 4) TAR_TOE_POS_LOCAL(12): 原镜像逻辑 + 左右块互换，再前 6 / 后 6 对调
    toe_pos_m = swap_and_flip_feet_12(toe_pos)


    # 5) LINEAR_VEL: y 取反
    lin_m = [lin[0], -lin[1], lin[2]]

    # 6) ANGULAR_VEL: x,z 取反，y 保持
    ang_m = [-ang[0], ang[1], -ang[2]]

    # 7) JOINT_VEL: 互换 + 对 roll/yaw 轴取反
    jvel_m = swap_and_flip_joints(jvel, JOINT_SWAP, JOINT_ROLL_YAW_INDICES)

    # 8) TAR_TOE_VEL_LOCAL(12): 同上，先镜像 + 左右互换，再前 6 / 后 6 对调
    toe_vel_m = swap_and_flip_feet_12(toe_vel)

    return pos_m + rot_m + jpos_m + toe_pos_m + lin_m + ang_m + jvel_m + toe_vel_m

def parse_args():
    parser = argparse.ArgumentParser(description="镜像 motion + 末端 12 维块交换 + 四元数输出为 [x,y,z,w]")
    parser.add_argument(
        "--in_path", "-i",
        type=str,
        default=IN_PATH,
        help=f"输入 JSON 路径（默认: {IN_PATH})"
    )
    parser.add_argument(
        "--out_path", "-o",
        type=str,
        default=OUT_PATH,
        help=f"输出 JSON 路径（默认: {OUT_PATH})"
    )
    return parser.parse_args()

def main():
    args = parse_args()
    in_path = args.in_path
    out_path = args.out_path

    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    frames = data.get("Frames", [])
    out_frames = [mirror_frame(list(map(float, fr))) for fr in frames]

    # 保持其余元数据不变
    out = dict(data)
    out["Frames"] = out_frames

    # 自定义 JSON 输出：Frames 每帧单行
    def dumps_one_line_frames(d):
        # 手工构建 JSON，确保 Frames 里的每个子数组在同一行
        header_keys = [k for k in d.keys() if k != "Frames"]
        lines = ["{"]

        # 先写非 Frames
        for k in header_keys:
            v = d[k]
            lines.append(f'  "{k}": {json.dumps(v, ensure_ascii=False)},')

        # 写 Frames
        lines.append('  "Frames": [')
        for i, fr in enumerate(d["Frames"]):
            # 单行数组字符串
            fr_str = "[" + ", ".join(f"{x:.6g}" for x in fr) + "]"
            comma = "," if i < len(d["Frames"]) - 1 else ""
            lines.append(f"    {fr_str}{comma}")
        lines.append("  ]")
        lines.append("}")
        return "\n".join(lines)

    out_text = dumps_one_line_frames(out)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(out_text)

    print(f"Done. Wrote mirrored motion to: {out_path}")

if __name__ == "__main__":
    main()