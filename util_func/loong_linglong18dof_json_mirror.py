#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import math
import argparse

# ====== 配置区：18DOF + 当前 lite18dof motion 格式 ======
POS_SIZE = 3
ROT_SIZE = 4  # root quat: xyzw

# 18DOF：12腿 + 6臂（无 elbow）
JOINT_POS_SIZE = 18
END_POS_LOCAL_SIZE = 12   # toeL3 + toeR3 + tarL3 + tarR3
LINEAR_VEL_SIZE = 3
ANGULAR_VEL_SIZE = 3
JOINT_VEL_SIZE = 18
END_VEL_LOCAL_SIZE = 12

# 关节顺序（假设与你生成 PKL/JSON 的 dof_pos 顺序一致）：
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
# 15  right_shoulder_pitch
# 16  right_shoulder_roll
# 17  right_shoulder_yaw

def build_joint_swap_indices(n=18):
    assert n == 18, f"this mapping is for 18DOF, got n={n}"
    idx = list(range(n))

    # legs: [0..5] <-> [6..11]
    for i in range(6):
        idx[i] = 6 + i
        idx[6 + i] = i

    # arms: [12..14] <-> [15..17]
    for i in range(3):
        idx[12 + i] = 15 + i
        idx[15 + i] = 12 + i

    return idx

JOINT_SWAP = build_joint_swap_indices(JOINT_POS_SIZE)

# 镜像（y -> -y）时，通常需要对 roll/yaw 这类方向相关关节取反
JOINT_ROLL_YAW_INDICES = {
    # hips
    1, 2,   # left_hip_roll, left_hip_yaw
    7, 8,   # right_hip_roll, right_hip_yaw

    # ankles
    5, 11,  # left_ankle_roll, right_ankle_roll

    # shoulders
    13, 14, # left_shoulder_roll, left_shoulder_yaw
    16, 17, # right_shoulder_roll, right_shoulder_yaw
}

# 输入输出默认路径（可通过命令行覆盖）
IN_PATH = "in.json"
OUT_PATH = "out_mirror.json"
# ====== 配置区 end ======


# ---------------- Quaternion utils (mirror about y -> -y) ----------------
def quat_to_mat_wxyz(q):
    # q = [w,x,y,z], 右手系，单位四元数
    w, x, y, z = q
    xx, yy, zz = x*x, y*y, z*z
    wx, wy, wz = w*x, w*y, w*z
    xy, xz, yz = x*y, x*z, y*z

    Rm = [
        [1 - 2*(yy + zz),     2*(xy - wz),         2*(xz + wy)],
        [    2*(xy + wz),  1 - 2*(xx + zz),        2*(yz - wx)],
        [    2*(xz - wy),     2*(yz + wx),     1 - 2*(xx + yy)],
    ]
    return Rm

def mat_to_quat_wxyz(Rm):
    # 返回 [w,x,y,z]
    m00, m01, m02 = Rm[0]
    m10, m11, m12 = Rm[1]
    m20, m21, m22 = Rm[2]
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

def mirror_quaternion_xyzw(q_xyzw):
    """
    对 root quat（xyzw）做左右镜像：关于 y 轴取反（y -> -y）
    实现：R' = S * R * S, S = diag(1, -1, 1)
    """
    x, y, z, w = q_xyzw
    q_wxyz = [w, x, y, z]

    Rm = quat_to_mat_wxyz(q_wxyz)
    S = [[1,0,0],[0,-1,0],[0,0,1]]

    # SR = S * R
    SR = [
        [S[0][0]*Rm[0][0] + S[0][1]*Rm[1][0] + S[0][2]*Rm[2][0],
         S[0][0]*Rm[0][1] + S[0][1]*Rm[1][1] + S[0][2]*Rm[2][1],
         S[0][0]*Rm[0][2] + S[0][1]*Rm[1][2] + S[0][2]*Rm[2][2]],
        [S[1][0]*Rm[0][0] + S[1][1]*Rm[1][0] + S[1][2]*Rm[2][0],
         S[1][0]*Rm[0][1] + S[1][1]*Rm[1][1] + S[1][2]*Rm[2][1],
         S[1][0]*Rm[0][2] + S[1][1]*Rm[1][2] + S[1][2]*Rm[2][2]],
        [S[2][0]*Rm[0][0] + S[2][1]*Rm[1][0] + S[2][2]*Rm[2][0],
         S[2][0]*Rm[0][1] + S[2][1]*Rm[1][1] + S[2][2]*Rm[2][1],
         S[2][0]*Rm[0][2] + S[2][1]*Rm[1][2] + S[2][2]*Rm[2][2]],
    ]
    # R' = (S*R)*S
    Rm2 = [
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

    w2, x2, y2, z2 = mat_to_quat_wxyz(Rm2)
    return [x2, y2, z2, w2]  # back to xyzw


# ---------------- Mirror utils for joints and end-effectors ----------------
def swap_and_flip_joints(vec, swap_idx_map, flip_set):
    """对关节向量做互换与符号翻转（翻转基于原始索引定义）"""
    swapped = [None] * len(vec)
    for i, j in enumerate(swap_idx_map):
        swapped[i] = vec[j]
    for i, j in enumerate(swap_idx_map):
        orig_idx = j
        if orig_idx in flip_set:
            swapped[i] = -swapped[i]
    return swapped

def mirror_vec3(v3):
    """关于 y 镜像：x,z 不变，y 取反"""
    return [v3[0], -v3[1], v3[2]]

def mirror_and_swap_end12(vec12):
    """
    你的 lite18dof json 中 end12 的含义/顺序是：
      [toeL(0:3), toeR(3:6), tarL(6:9), tarR(9:12)]
    镜像后需要：
      - 每个 3D 向量做 y 取反
      - 左右互换：toeL <-> toeR, tarL <-> tarR
    """
    assert len(vec12) == 12, f"expect len=12, got {len(vec12)}"
    toeL = vec12[0:3]
    toeR = vec12[3:6]
    tarL = vec12[6:9]
    tarR = vec12[9:12]

    toeL_m = mirror_vec3(toeL)
    toeR_m = mirror_vec3(toeR)
    tarL_m = mirror_vec3(tarL)
    tarR_m = mirror_vec3(tarR)

    # swap left/right
    return toeR_m + toeL_m + tarR_m + tarL_m


# ---------------- Frame mirror ----------------
def mirror_frame(frame):
    expected_len = (
        POS_SIZE + ROT_SIZE +
        JOINT_POS_SIZE + END_POS_LOCAL_SIZE +
        LINEAR_VEL_SIZE + ANGULAR_VEL_SIZE +
        JOINT_VEL_SIZE + END_VEL_LOCAL_SIZE
    )
    if len(frame) != expected_len:
        raise ValueError(f"frame dim mismatch: got {len(frame)} but expected {expected_len} (18DOF should be 73)")

    i0 = 0
    pos = frame[i0:i0+POS_SIZE];                 i0 += POS_SIZE
    rot = frame[i0:i0+ROT_SIZE];                 i0 += ROT_SIZE  # xyzw
    jpos = frame[i0:i0+JOINT_POS_SIZE];          i0 += JOINT_POS_SIZE
    end_pos = frame[i0:i0+END_POS_LOCAL_SIZE];   i0 += END_POS_LOCAL_SIZE
    lin = frame[i0:i0+LINEAR_VEL_SIZE];          i0 += LINEAR_VEL_SIZE
    ang = frame[i0:i0+ANGULAR_VEL_SIZE];         i0 += ANGULAR_VEL_SIZE
    jvel = frame[i0:i0+JOINT_VEL_SIZE];          i0 += JOINT_VEL_SIZE
    end_vel = frame[i0:i0+END_VEL_LOCAL_SIZE];   i0 += END_VEL_LOCAL_SIZE

    # 1) POS: y 取反
    pos_m = [pos[0], -pos[1], pos[2]]

    # 2) ROT: quat(xyzw) 镜像
    rot_m = mirror_quaternion_xyzw(rot)

    # 3) JOINT_POS: swap + flip roll/yaw
    jpos_m = swap_and_flip_joints(jpos, JOINT_SWAP, JOINT_ROLL_YAW_INDICES)

    # 4) END_POS_LOCAL(12): toeL/toeR + tarL/tarR 镜像并互换
    end_pos_m = mirror_and_swap_end12(end_pos)

    # 5) LINEAR_VEL: y 取反
    lin_m = [lin[0], -lin[1], lin[2]]

    # 6) ANGULAR_VEL: x,z 取反，y 保持（关于 y 镜像的标准变换）
    ang_m = [-ang[0], ang[1], -ang[2]]

    # 7) JOINT_VEL: swap + flip roll/yaw
    jvel_m = swap_and_flip_joints(jvel, JOINT_SWAP, JOINT_ROLL_YAW_INDICES)

    # 8) END_VEL_LOCAL(12): 同 end_pos
    end_vel_m = mirror_and_swap_end12(end_vel)

    return pos_m + rot_m + jpos_m + end_pos_m + lin_m + ang_m + jvel_m + end_vel_m


def parse_args():
    parser = argparse.ArgumentParser(description="Mirror lite18dof motion JSON (quat xyzw, joint=18, end=12)")
    parser.add_argument("--in_path", "-i", type=str, default=IN_PATH, help=f"输入 JSON 路径（默认: {IN_PATH}）")
    parser.add_argument("--out_path", "-o", type=str, default=OUT_PATH, help=f"输出 JSON 路径（默认: {OUT_PATH}）")
    return parser.parse_args()

def main():
    args = parse_args()

    with open(args.in_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    frames = data.get("Frames", [])
    out_frames = [mirror_frame(list(map(float, fr))) for fr in frames]

    out = dict(data)
    out["Frames"] = out_frames

    # Frames 每帧单行
    def dumps_one_line_frames(d):
        header_keys = [k for k in d.keys() if k != "Frames"]
        lines = ["{"]

        for k in header_keys:
            v = d[k]
            lines.append(f'  "{k}": {json.dumps(v, ensure_ascii=False)},')

        lines.append('  "Frames": [')
        for i, fr in enumerate(d["Frames"]):
            fr_str = "[" + ", ".join(f"{x:.6g}" for x in fr) + "]"
            comma = "," if i < len(d["Frames"]) - 1 else ""
            lines.append(f"    {fr_str}{comma}")
        lines.append("  ]")
        lines.append("}")
        return "\n".join(lines)

    out_text = dumps_one_line_frames(out)
    with open(args.out_path, "w", encoding="utf-8") as f:
        f.write(out_text)

    print(f"Done. Wrote mirrored motion to: {args.out_path}")

if __name__ == "__main__":
    main()