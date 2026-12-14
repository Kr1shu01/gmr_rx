#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Mirror linglong2_arm4dof motion JSON (22 DoF, quat xyzw, end=12)."""

import json
import math
import argparse

# ====== 配置区：22DOF = 12腿 + 2腰 + 8臂 ======
POS_SIZE = 3
ROT_SIZE = 4  # root quat: xyzw

JOINT_POS_SIZE = 22
END_POS_LOCAL_SIZE = 12  # toeL3 + toeR3 + tarL3 + tarR3
LINEAR_VEL_SIZE = 3
ANGULAR_VEL_SIZE = 3
JOINT_VEL_SIZE = 22
END_VEL_LOCAL_SIZE = 12

# 关节顺序（与 linglong2_arm4dof actuator / dof_pos 一致）：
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
# 12  waist_yaw
# 13  waist_pitch
# 14  left_shoulder_pitch
# 15  left_shoulder_roll
# 16  left_shoulder_yaw
# 17  left_elbow
# 18  right_shoulder_pitch
# 19  right_shoulder_roll
# 20  right_shoulder_yaw
# 21  right_elbow


def build_joint_swap_indices(n=22):
    assert n == 22, f"this mapping is for 22DOF, got n={n}"
    idx = list(range(n))

    # legs: [0..5] <-> [6..11]
    for i in range(6):
        idx[i] = 6 + i
        idx[6 + i] = i

    # waist stays at 12, 13 (no left/right swap)

    # arms: [14..17] <-> [18..21]
    for i in range(4):
        idx[14 + i] = 18 + i
        idx[18 + i] = 14 + i

    return idx


JOINT_SWAP = build_joint_swap_indices(JOINT_POS_SIZE)

# 镜像（y -> -y）时，对 roll / yaw 类关节取反（按互换前原始索引）
JOINT_ROLL_YAW_INDICES = {
    # hips
    1, 2,  # left_hip_roll, left_hip_yaw
    7, 8,  # right_hip_roll, right_hip_yaw
    # ankles
    5, 11,  # left_ankle_roll, right_ankle_roll
    # waist
    12,  # waist_yaw
    # shoulders
    15, 16,  # left_shoulder_roll, left_shoulder_yaw
    19, 20,  # right_shoulder_roll, right_shoulder_yaw
}

IN_PATH = "in.json"
OUT_PATH = "out_mirror.json"
# ====== 配置区 end ======


def quat_to_mat_wxyz(q):
    w, x, y, z = q
    xx, yy, zz = x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z
    return [
        [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
        [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
        [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
    ]


def mat_to_quat_wxyz(Rm):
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
    n = math.sqrt(w * w + x * x + y * y + z * z) + 1e-12
    return [w / n, x / n, y / n, z / n]


def mirror_quaternion_xyzw(q_xyzw):
    x, y, z, w = q_xyzw
    q_wxyz = [w, x, y, z]
    Rm = quat_to_mat_wxyz(q_wxyz)
    S = [[1, 0, 0], [0, -1, 0], [0, 0, 1]]
    SR = [
        [
            S[0][0] * Rm[0][0] + S[0][1] * Rm[1][0] + S[0][2] * Rm[2][0],
            S[0][0] * Rm[0][1] + S[0][1] * Rm[1][1] + S[0][2] * Rm[2][1],
            S[0][0] * Rm[0][2] + S[0][1] * Rm[1][2] + S[0][2] * Rm[2][2],
        ],
        [
            S[1][0] * Rm[0][0] + S[1][1] * Rm[1][0] + S[1][2] * Rm[2][0],
            S[1][0] * Rm[0][1] + S[1][1] * Rm[1][1] + S[1][2] * Rm[2][1],
            S[1][0] * Rm[0][2] + S[1][1] * Rm[1][2] + S[1][2] * Rm[2][2],
        ],
        [
            S[2][0] * Rm[0][0] + S[2][1] * Rm[1][0] + S[2][2] * Rm[2][0],
            S[2][0] * Rm[0][1] + S[2][1] * Rm[1][1] + S[2][2] * Rm[2][1],
            S[2][0] * Rm[0][2] + S[2][1] * Rm[1][2] + S[2][2] * Rm[2][2],
        ],
    ]
    Rm2 = [
        [
            SR[0][0] * S[0][0] + SR[0][1] * S[1][0] + SR[0][2] * S[2][0],
            SR[0][0] * S[0][1] + SR[0][1] * S[1][1] + SR[0][2] * S[2][1],
            SR[0][0] * S[0][2] + SR[0][1] * S[1][2] + SR[0][2] * S[2][2],
        ],
        [
            SR[1][0] * S[0][0] + SR[1][1] * S[1][0] + SR[1][2] * S[2][0],
            SR[1][0] * S[0][1] + SR[1][1] * S[1][1] + SR[1][2] * S[2][1],
            SR[1][0] * S[0][2] + SR[1][1] * S[1][2] + SR[1][2] * S[2][2],
        ],
        [
            SR[2][0] * S[0][0] + SR[2][1] * S[1][0] + SR[2][2] * S[2][0],
            SR[2][0] * S[0][1] + SR[2][1] * S[1][1] + SR[2][2] * S[2][1],
            SR[2][0] * S[0][2] + SR[2][1] * S[1][2] + SR[2][2] * S[2][2],
        ],
    ]
    w2, x2, y2, z2 = mat_to_quat_wxyz(Rm2)
    return [x2, y2, z2, w2]


def swap_and_flip_joints(vec, swap_idx_map, flip_set):
    swapped = [None] * len(vec)
    for i, j in enumerate(swap_idx_map):
        swapped[i] = vec[j]
    for i, j in enumerate(swap_idx_map):
        if j in flip_set:
            swapped[i] = -swapped[i]
    return swapped


def mirror_vec3(v3):
    return [v3[0], -v3[1], v3[2]]


def mirror_and_swap_end12(vec12):
    """end12 = [toeL3, toeR3, tarL3, tarR3]"""
    assert len(vec12) == 12, f"expect len=12, got {len(vec12)}"
    toeL, toeR = vec12[0:3], vec12[3:6]
    tarL, tarR = vec12[6:9], vec12[9:12]
    return (
        mirror_vec3(toeR)
        + mirror_vec3(toeL)
        + mirror_vec3(tarR)
        + mirror_vec3(tarL)
    )


def mirror_frame(frame):
    expected_len = (
        POS_SIZE
        + ROT_SIZE
        + JOINT_POS_SIZE
        + END_POS_LOCAL_SIZE
        + LINEAR_VEL_SIZE
        + ANGULAR_VEL_SIZE
        + JOINT_VEL_SIZE
        + END_VEL_LOCAL_SIZE
    )
    if len(frame) != expected_len:
        raise ValueError(
            f"frame dim mismatch: got {len(frame)} but expected {expected_len} "
            f"(22DOF should be 81)"
        )

    i0 = 0
    pos = frame[i0 : i0 + POS_SIZE]
    i0 += POS_SIZE
    rot = frame[i0 : i0 + ROT_SIZE]
    i0 += ROT_SIZE
    jpos = frame[i0 : i0 + JOINT_POS_SIZE]
    i0 += JOINT_POS_SIZE
    end_pos = frame[i0 : i0 + END_POS_LOCAL_SIZE]
    i0 += END_POS_LOCAL_SIZE
    lin = frame[i0 : i0 + LINEAR_VEL_SIZE]
    i0 += LINEAR_VEL_SIZE
    ang = frame[i0 : i0 + ANGULAR_VEL_SIZE]
    i0 += ANGULAR_VEL_SIZE
    jvel = frame[i0 : i0 + JOINT_VEL_SIZE]
    i0 += JOINT_VEL_SIZE
    end_vel = frame[i0 : i0 + END_VEL_LOCAL_SIZE]

    pos_m = [pos[0], -pos[1], pos[2]]
    rot_m = mirror_quaternion_xyzw(rot)
    jpos_m = swap_and_flip_joints(jpos, JOINT_SWAP, JOINT_ROLL_YAW_INDICES)
    end_pos_m = mirror_and_swap_end12(end_pos)
    lin_m = [lin[0], -lin[1], lin[2]]
    ang_m = [-ang[0], ang[1], -ang[2]]
    jvel_m = swap_and_flip_joints(jvel, JOINT_SWAP, JOINT_ROLL_YAW_INDICES)
    end_vel_m = mirror_and_swap_end12(end_vel)

    return pos_m + rot_m + jpos_m + end_pos_m + lin_m + ang_m + jvel_m + end_vel_m


def parse_args():
    parser = argparse.ArgumentParser(
        description="Mirror linglong2_arm4dof motion JSON (quat xyzw, joint=22, end=12)"
    )
    parser.add_argument("--in_path", "-i", type=str, default=IN_PATH)
    parser.add_argument("--out_path", "-o", type=str, default=OUT_PATH)
    return parser.parse_args()


def dumps_one_line_frames(d):
    header_keys = [k for k in d.keys() if k != "Frames"]
    lines = ["{"]
    for k in header_keys:
        lines.append(f'  "{k}": {json.dumps(d[k], ensure_ascii=False)},')
    lines.append('  "Frames": [')
    for i, fr in enumerate(d["Frames"]):
        fr_str = "[" + ", ".join(f"{x:.6g}" for x in fr) + "]"
        comma = "," if i < len(d["Frames"]) - 1 else ""
        lines.append(f"    {fr_str}{comma}")
    lines.append("  ]")
    lines.append("}")
    return "\n".join(lines)


def main():
    args = parse_args()
    with open(args.in_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    out = dict(data)
    out["Frames"] = [mirror_frame(list(map(float, fr))) for fr in data.get("Frames", [])]

    with open(args.out_path, "w", encoding="utf-8") as f:
        f.write(dumps_one_line_frames(out))

    print(f"Done. Wrote mirrored motion to: {args.out_path}")


if __name__ == "__main__":
    main()
