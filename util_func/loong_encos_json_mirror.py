#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import math
import argparse

# ====== encos ???????? XML?======
POS_SIZE = 3
ROT_SIZE = 4

# encos: 18DOF = ??5 + ??5 + ??4 + ??4
JOINT_POS_SIZE = 18
END_POS_BODY_SIZE = 12        # toe_L3 + toe_R3 + hand_L3 + hand_R3
LINEAR_VEL_SIZE = 3
ANGULAR_VEL_SIZE = 3
JOINT_VEL_SIZE = 18
END_VEL_BODY_SIZE = 12

# ??????????? JSON ? dof_pos ?????
#  0  left_hip_pitch
#  1  left_hip_roll
#  2  left_hip_yaw
#  3  left_knee
#  4  left_ankle      (XML: left_ankle_joint, axis=0 1 0)
#  5  right_hip_pitch
#  6  right_hip_roll
#  7  right_hip_yaw
#  8  right_knee
#  9  right_ankle
# 10  left_shoulder_pitch
# 11  left_shoulder_roll
# 12  left_shoulder_yaw
# 13  left_elbow
# 14  right_shoulder_pitch
# 15  right_shoulder_roll
# 16  right_shoulder_yaw
# 17  right_elbow

def build_joint_swap_indices_encos(n=18):
    assert n == 18, f"this mapping is for encos 18DOF, got n={n}"
    idx = list(range(n))

    # legs: [0..4] <-> [5..9]
    for i in range(5):
        idx[i] = 5 + i
        idx[5 + i] = i

    # arms: [10..13] <-> [14..17]
    for i in range(4):
        idx[10 + i] = 14 + i
        idx[14 + i] = 10 + i

    return idx

JOINT_SWAP = build_joint_swap_indices_encos(JOINT_POS_SIZE)

# ???y -> -y??????????????????????????
# encos ?? ankle_roll??????? roll
JOINT_ROLL_YAW_INDICES = {
    # hips
    1, 2,   # left_hip_roll, left_hip_yaw
    6, 7,   # right_hip_roll, right_hip_yaw

    # shoulders
    11, 12, # left_shoulder_roll, left_shoulder_yaw
    15, 16, # right_shoulder_roll, right_shoulder_yaw
}

# ??????????????
IN_PATH = "input.json"
OUT_PATH = "output_mirrored.json"
# =========================================


# --------- quaternion / matrix helpers (wxyz) ---------
def quat_to_mat(q_wxyz):
    w, x, y, z = q_wxyz
    xx, yy, zz = x*x, y*y, z*z
    wx, wy, wz = w*x, w*y, w*z
    xy, xz, yz = x*y, x*z, y*z
    return [
        [1 - 2*(yy + zz),     2*(xy - wz),         2*(xz + wy)],
        [    2*(xy + wz),  1 - 2*(xx + zz),        2*(yz - wx)],
        [    2*(xz - wy),     2*(yz + wx),     1 - 2*(xx + yy)],
    ]

def mat_to_quat(R):
    # ?? [w,x,y,z]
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

    n = math.sqrt(w*w + x*x + y*y + z*z) + 1e-12
    return [w/n, x/n, y/n, z/n]

def mirror_quaternion_wxyz(q_wxyz):
    """
    ???? y ????y -> -y?????
    R' = S * R * S, S = diag(1, -1, 1)
    """
    Rm = quat_to_mat(q_wxyz)
    S = [[1,0,0],[0,-1,0],[0,0,1]]

    # SR = S*R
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
    R2 = [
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
    return mat_to_quat(R2)

def xyzw_to_wxyz(q_xyzw):
    x, y, z, w = q_xyzw
    return [w, x, y, z]

def wxyz_to_xyzw(q_wxyz):
    w, x, y, z = q_wxyz
    return [x, y, z, w]
# -----------------------------------------------------


def swap_and_flip_joints(vec, swap_idx_map, flip_set):
    """? D ??????????? + ????????flip_set ????????"""
    swapped = [None] * len(vec)
    for i, j in enumerate(swap_idx_map):
        swapped[i] = vec[j]
    for i, j in enumerate(swap_idx_map):
        if j in flip_set:
            swapped[i] = -swapped[i]
    return swapped

def mirror_vec3_body(v3):
    """3D ??????????y ??"""
    return [v3[0], -v3[1], v3[2]]

def mirror_and_swap_end12(end12):
    """
    encos ?? end_pos_body(12) ???
      [toe_L(3), toe_R(3), hand_L(3), hand_R(3)]
    ????? 3D ?? y->-y????????
      toe_L <-> toe_R
      hand_L <-> hand_R
    """
    assert len(end12) == 12, f"expect len=12, got {len(end12)}"
    pts = [end12[0:3], end12[3:6], end12[6:9], end12[9:12]]
    pts_m = [mirror_vec3_body(p) for p in pts]
    # swap left/right
    pts_m[0], pts_m[1] = pts_m[1], pts_m[0]
    pts_m[2], pts_m[3] = pts_m[3], pts_m[2]
    return pts_m[0] + pts_m[1] + pts_m[2] + pts_m[3]


def mirror_frame(frame):
    # ??
    i0 = 0
    pos = frame[i0:i0+POS_SIZE]; i0 += POS_SIZE
    rot_xyzw = frame[i0:i0+ROT_SIZE]; i0 += ROT_SIZE
    jpos = frame[i0:i0+JOINT_POS_SIZE]; i0 += JOINT_POS_SIZE
    end_pos = frame[i0:i0+END_POS_BODY_SIZE]; i0 += END_POS_BODY_SIZE
    lin = frame[i0:i0+LINEAR_VEL_SIZE]; i0 += LINEAR_VEL_SIZE
    ang = frame[i0:i0+ANGULAR_VEL_SIZE]; i0 += ANGULAR_VEL_SIZE
    jvel = frame[i0:i0+JOINT_VEL_SIZE]; i0 += JOINT_VEL_SIZE
    end_vel = frame[i0:i0+END_VEL_BODY_SIZE]; i0 += END_VEL_BODY_SIZE

    # 1) root pos: y ??
    pos_m = [pos[0], -pos[1], pos[2]]

    # 2) root rot: ??/???? xyzw???? wxyz ???
    rot_wxyz = xyzw_to_wxyz(rot_xyzw)
    rot_m_xyzw = wxyz_to_xyzw(mirror_quaternion_wxyz(rot_wxyz))

    # 3) joints: swap + flip roll/yaw
    jpos_m = swap_and_flip_joints(jpos, JOINT_SWAP, JOINT_ROLL_YAW_INDICES)

    # 4) end_pos_body(12): 4?3D?? y ?? + ????
    end_pos_m = mirror_and_swap_end12(end_pos)

    # 5) linear vel: y ??
    lin_m = [lin[0], -lin[1], lin[2]]

    # 6) angular vel (???): x,z ???y ??
    ang_m = [-ang[0], ang[1], -ang[2]]

    # 7) joint vel: swap + flip roll/yaw
    jvel_m = swap_and_flip_joints(jvel, JOINT_SWAP, JOINT_ROLL_YAW_INDICES)

    # 8) end_vel_body(12): ? end_pos_body ???
    end_vel_m = mirror_and_swap_end12(end_vel)

    return pos_m + rot_m_xyzw + jpos_m + end_pos_m + lin_m + ang_m + jvel_m + end_vel_m


def parse_args():
    p = argparse.ArgumentParser(description="encos motion ???18DOF + end_pos_body(12)?")
    p.add_argument("--in_path", "-i", type=str, default=IN_PATH, help="?? JSON ??")
    p.add_argument("--out_path", "-o", type=str, default=OUT_PATH, help="?? JSON ??")
    return p.parse_args()

def main():
    args = parse_args()
    with open(args.in_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    frames = data.get("Frames", [])
    out_frames = [mirror_frame(list(map(float, fr))) for fr in frames]

    out = dict(data)
    out["Frames"] = out_frames

    # Frames ??????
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
