#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Convert LAFAN1-style CSV to humanoidGym/GMR npz using MuJoCo forward kinematics.

CSV format (no header):
  [0:3]   root position xyz (meters, world)
  [3:7]   root quaternion xyzw
  [7:7+26] 26 dof positions in the order of `MOTION_JOINT_NAMES`

Outputs npz keys (float32):
  joint_pos:       [T, 26]
  joint_vel:       [T, 26]
  body_pos_w:      [T, B, 3]
  body_quat_w:     [T, B, 4]   (wxyz)
  body_lin_vel_w:  [T, B, 3]
  body_ang_vel_w:  [T, B, 3]
  fps:             scalar (output_fps)
  body_names:      [B] (np.str_)
  joint_names:     [26] (np.str_)
"""

import argparse
import numpy as np

import mujoco
from mujoco import mj_forward


# ----------------------------
# User-defined order (26DoF)
# ----------------------------
BODY_NAMES = [
    "base_link",
    "left_hip_pitch_link",
    "left_hip_roll_link",
    "left_hip_yaw_link",
    "left_knee_link",
    "left_ankle_pitch_link",
    "left_ankle_roll_link",
    "right_hip_pitch_link",
    "right_hip_roll_link",
    "right_hip_yaw_link",
    "right_knee_link",
    "right_ankle_pitch_link",
    "right_ankle_roll_link",
    "left_shoulder_pitch_link",
    "left_shoulder_roll_link",
    "left_shoulder_yaw_link",
    "left_elbow_link",
    "left_wrist_roll_link",
    "left_wrist_pitch_link",
    "left_wrist_yaw_link",
    "right_shoulder_pitch_link",
    "right_shoulder_roll_link",
    "right_shoulder_yaw_link",
    "right_elbow_link",
    "right_wrist_roll_link",
    "right_wrist_pitch_link",
    "right_wrist_yaw_link",
]

MOTION_JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",

    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",

    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",

    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]


# ----------------------------
# Quaternion helpers (wxyz)
# ----------------------------
def quat_normalize(q):
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / (n + 1e-12)

def quat_conj(q):
    # q: (...,4) wxyz
    out = q.copy()
    out[..., 1:] *= -1.0
    return out

def quat_mul(q1, q2):
    # Hamilton product, both wxyz
    w1, x1, y1, z1 = np.split(q1, 4, axis=-1)
    w2, x2, y2, z2 = np.split(q2, 4, axis=-1)
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    return np.concatenate([w, x, y, z], axis=-1)

def quat_fix_sign_continuity(q_wxyz):
    # make quaternion time-continuous (avoid sign flips)
    q = q_wxyz.copy()
    for i in range(1, q.shape[0]):
        if np.dot(q[i-1], q[i]) < 0:
            q[i] *= -1.0
    return q

def slerp(q0, q1, t):
    # q0,q1: (...,4) wxyz, t: (...,)
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)
    dot = np.sum(q0*q1, axis=-1, keepdims=True)

    # flip to take shortest path
    flip = dot < 0.0
    q1 = np.where(flip, -q1, q1)
    dot = np.abs(dot)

    dot = np.clip(dot, -1.0, 1.0)
    omega = np.arccos(dot)  # (...,1)
    sin_omega = np.sin(omega)

    t_ = t[..., None]
    small = sin_omega < 1e-8
    a = np.sin((1.0 - t_) * omega) / (sin_omega + 1e-12)
    b = np.sin(t_ * omega) / (sin_omega + 1e-12)

    out = a*q0 + b*q1
    out = np.where(small, (1.0 - t_)*q0 + t_*q1, out)
    return quat_normalize(out)

def quat_to_angvel_w(q_wxyz, dt):
    """
    Estimate angular velocity from quaternion trajectory (wxyz), world frame.
    Use relative quaternion dq = q_next * conj(q_cur), convert to axis-angle.
    """
    q = quat_fix_sign_continuity(quat_normalize(q_wxyz))
    T = q.shape[0]
    w = np.zeros((T, 3), dtype=np.float32)

    for i in range(T-1):
        dq = quat_mul(q[i+1:i+2], quat_conj(q[i:i+1]))[0]
        dq = quat_normalize(dq)
        qw = np.clip(dq[0], -1.0, 1.0)
        angle = 2.0 * np.arccos(qw)
        s = np.sqrt(max(1e-12, 1.0 - qw*qw))
        axis = dq[1:] / s
        w[i] = (axis * angle / dt).astype(np.float32)
    w[-1] = w[-2]
    return w


# ----------------------------
# Resampling helpers
# ----------------------------
def lerp(a, b, t):
    return (1.0 - t)[..., None] * a + t[..., None] * b

def resample_motion(base_pos, base_quat_wxyz, dof_pos, input_fps, output_fps):
    dt_in = 1.0 / input_fps
    dt_out = 1.0 / output_fps
    T_in = base_pos.shape[0]
    duration = (T_in - 1) * dt_in

    # output times: include last frame
    times_out = np.arange(0.0, duration + 1e-9, dt_out, dtype=np.float32)
    T_out = times_out.shape[0]

    idx0 = np.floor(times_out / dt_in).astype(np.int64)
    idx1 = np.clip(idx0 + 1, 0, T_in - 1)
    idx0 = np.clip(idx0, 0, T_in - 1)
    t = (times_out - idx0 * dt_in) / dt_in
    t = np.clip(t, 0.0, 1.0).astype(np.float32)

    pos_out = lerp(base_pos[idx0], base_pos[idx1], t)
    dof_out = lerp(dof_pos[idx0], dof_pos[idx1], t)
    quat_out = slerp(base_quat_wxyz[idx0], base_quat_wxyz[idx1], t)

    return pos_out.astype(np.float32), quat_out.astype(np.float32), dof_out.astype(np.float32), dt_out


# ----------------------------
# MuJoCo mapping helpers
# ----------------------------
def get_freejoint_name(model, preferred=None):
    if preferred is not None:
        try:
            _ = model.joint(preferred)
            j_id = model.joint(preferred).id
            if model.jnt_type[j_id] == mujoco.mjtJoint.mjJNT_FREE:
                return preferred
        except Exception:
            pass

    free_ids = [i for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE]
    if len(free_ids) != 1:
        raise RuntimeError(
            f"Cannot uniquely determine freejoint. Found {len(free_ids)} free joints. "
            f"Please pass --root_joint_name explicitly."
        )
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, free_ids[0])

def build_joint_qposadr_map(model, joint_names):
    qposadr = []
    for jn in joint_names:
        try:
            j = model.joint(jn)
        except Exception as e:
            raise RuntimeError(f"[JOINT NOT FOUND] '{jn}' not in xml. Error: {e}")
        j_id = j.id
        if model.jnt_qposadr[j_id] < 0:
            raise RuntimeError(f"[BAD JOINT] '{jn}' has invalid qpos address.")
        # hinge/slide => 1 dof in qpos
        qposadr.append(int(model.jnt_qposadr[j_id]))
    return np.array(qposadr, dtype=np.int64)

def build_body_id_map(model, body_names):
    ids = []
    for bn in body_names:
        try:
            b = model.body(bn)
        except Exception as e:
            raise RuntimeError(f"[BODY NOT FOUND] '{bn}' not in xml. Error: {e}")
        ids.append(int(b.id))
    return np.array(ids, dtype=np.int64)


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, required=True, help="LAFAN1-style csv file (no header).")
    ap.add_argument("--xml", type=str, required=True, help="MuJoCo xml path.")
    ap.add_argument("--out", type=str, required=True, help="Output npz path.")
    ap.add_argument("--input_fps", type=int, default=30)
    ap.add_argument("--output_fps", type=int, default=50)
    ap.add_argument("--frame_range", nargs=2, type=int, metavar=("START", "END"),
                    help="1-based inclusive frame range, like: 1 3000")

    # ====== 新增：0-based inclusive 选取 CSV 帧区间 ======
    ap.add_argument("--start_frame", type=int, default=None, help="保存的起始帧（含，0-based）")
    ap.add_argument("--end_frame", type=int, default=None, help="保存的结束帧（含，0-based）")
    # ===============================================

    ap.add_argument("--root_joint_name", type=str, default=None,
                    help="Name of freejoint in xml (optional). If omitted, auto-detect when unique.")
    args = ap.parse_args()

    # load csv
    # 优先使用 start_frame/end_frame（0-based inclusive），否则用原来的 frame_range（1-based inclusive），否则全读
    if args.start_frame is not None or args.end_frame is not None:
        s = 0 if args.start_frame is None else int(args.start_frame)
        e = None if args.end_frame is None else int(args.end_frame)

        if s < 0:
            raise RuntimeError(f"--start_frame must be >= 0, got {s}")
        if e is not None and e < s:
            raise RuntimeError(f"--end_frame must be >= start_frame, got start={s}, end={e}")

        skip = s
        if e is None:
            motion = np.loadtxt(args.csv, delimiter=",", dtype=np.float32, skiprows=skip)
        else:
            rows = e - s + 1
            motion = np.loadtxt(args.csv, delimiter=",", dtype=np.float32, skiprows=skip, max_rows=rows)

    elif args.frame_range is None:
        motion = np.loadtxt(args.csv, delimiter=",", dtype=np.float32)
    else:
        s, e = args.frame_range
        # 1-based -> 0-based in file lines
        skip = max(0, s - 1)
        rows = max(0, e - s + 1)
        motion = np.loadtxt(args.csv, delimiter=",", dtype=np.float32, skiprows=skip, max_rows=rows)

    if motion.ndim != 2:
        raise RuntimeError(f"CSV should be 2D array, got shape={motion.shape}")

    expected_cols = 3 + 4 + len(MOTION_JOINT_NAMES)
    if motion.shape[1] != expected_cols:
        raise RuntimeError(f"CSV cols mismatch: got {motion.shape[1]}, expected {expected_cols} (=3+4+26)")

    base_pos_in = motion[:, 0:3].astype(np.float32)
    base_quat_xyzw = motion[:, 3:7].astype(np.float32)
    # xyzw -> wxyz
    base_quat_in = base_quat_xyzw[:, [3, 0, 1, 2]].astype(np.float32)
    dof_pos_in = motion[:, 7:7+len(MOTION_JOINT_NAMES)].astype(np.float32)

    # resample
    base_pos, base_quat, dof_pos, dt = resample_motion(
        base_pos_in, base_quat_in, dof_pos_in, args.input_fps, args.output_fps
    )
    T = base_pos.shape[0]

    # joint vel by finite diff
    dof_vel = np.gradient(dof_pos, dt, axis=0).astype(np.float32)

    # load mujoco model
    model = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(model)

    root_joint = get_freejoint_name(model, preferred=args.root_joint_name)
    root_jid = model.joint(root_joint).id
    root_qposadr = int(model.jnt_qposadr[root_jid])

    joint_qposadr = build_joint_qposadr_map(model, MOTION_JOINT_NAMES)
    body_ids = build_body_id_map(model, BODY_NAMES)

    B = len(BODY_NAMES)
    body_pos_w = np.zeros((T, B, 3), dtype=np.float32)
    body_quat_w = np.zeros((T, B, 4), dtype=np.float32)

    # forward kinematics per frame
    for i in range(T):
        # set freejoint qpos: [x y z qw qx qy qz]
        data.qpos[root_qposadr:root_qposadr+3] = base_pos[i]
        data.qpos[root_qposadr+3:root_qposadr+7] = base_quat[i]

        # set 26 joints
        data.qpos[joint_qposadr] = dof_pos[i]

        mj_forward(model, data)

        body_pos_w[i] = data.xpos[body_ids]
        body_quat_w[i] = data.xquat[body_ids]  # wxyz

    # body vels (finite diff)
    body_lin_vel_w = np.gradient(body_pos_w, dt, axis=0).astype(np.float32)

    body_ang_vel_w = np.zeros((T, B, 3), dtype=np.float32)
    for b in range(B):
        body_ang_vel_w[:, b, :] = quat_to_angvel_w(body_quat_w[:, b, :], dt)

    np.savez(
        args.out,
        joint_pos=dof_pos.astype(np.float32),
        joint_vel=dof_vel.astype(np.float32),
        body_pos_w=body_pos_w,
        body_quat_w=body_quat_w,
        body_lin_vel_w=body_lin_vel_w,
        body_ang_vel_w=body_ang_vel_w,
        fps=np.array(args.output_fps, dtype=np.int32),
        body_names=np.array(BODY_NAMES, dtype=np.str_),
        joint_names=np.array(MOTION_JOINT_NAMES, dtype=np.str_),
    )
    print(f"[OK] Saved npz: {args.out}")
    print(f"     T={T}, B={B}, dof={len(MOTION_JOINT_NAMES)}, fps={args.output_fps}")
    print(f"     freejoint='{root_joint}'")


if __name__ == "__main__":
    main()
