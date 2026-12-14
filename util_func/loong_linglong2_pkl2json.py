#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, json, argparse
import numpy as np
from scipy.spatial.transform import Rotation as R

# ====== 按要求保留的工具函数 ======
def fwd_diff(arr, dt):
    """前向差分；最后一帧复用倒数第二帧的速度。arr: (N, D) -> (N, D)"""
    if len(arr) < 2:
        return np.zeros_like(arr)
    d = (arr[1:] - arr[:-1]) / dt
    return np.vstack([d, d[-1:]])

def normalize_xyzw_quat(q):
    q = np.asarray(q, dtype=np.float64)
    return q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-12)

def round6(x):
    """数值四舍五入到6位小数（不转成字符串）"""
    return float(f"{x:.6f}")

def round6_list(seq):
    return [round6(v) for v in seq]
# =================================

def to_body_frame_vectors(vec_world_rel, base_quat_xyzw):
    """把世界轴向表达的相对位移 vec_world_rel (N,3) 转到机体系"""
    rot = R.from_quat(base_quat_xyzw)  # xyzw
    out = np.empty_like(vec_world_rel)
    for i in range(len(vec_world_rel)):
        out[i] = rot[i].inv().apply(vec_world_rel[i])
    return out

def compute_body_twist(root_pos, root_quat_xyzw, dt):
    """由根的世界位姿计算机体线速度/角速度（机体系）"""
    rot = R.from_quat(root_quat_xyzw)
    lin_vel_world = fwd_diff(root_pos, dt)
    lin_vel_body = np.empty_like(lin_vel_world)
    for i in range(len(root_pos)):
        lin_vel_body[i] = rot[i].inv().apply(lin_vel_world[i])
    if len(root_pos) >= 2:
        rel = rot[:-1].inv() * rot[1:]
        rotvec = rel.as_rotvec()
        ang_vel_body = np.vstack([rotvec, rotvec[-1:]]) / dt
    else:
        ang_vel_body = np.zeros_like(root_pos)
    return lin_vel_body, ang_vel_body

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True, help="输入 PKL（含 fps/root_pos/root_rot/dof_pos/local_toe_pos/local_tar_pos）")
    ap.add_argument("--out", default="dataset/json/linglong2_arm4dof/motion.json", help="输出 JSON 路径")
    ap.add_argument("--expect_dof", type=int, default=22, help="期望关节自由度数（linglong2_arm4dof=22）")
    args = ap.parse_args()

    # 读取 PKL
    try:
        import joblib
        data = joblib.load(args.pkl)
    except Exception:
        import pickle
        with open(args.pkl, "rb") as f:
            data = pickle.load(f)

    # 必要字段
    for k in ["fps", "root_pos", "root_rot", "dof_pos", "local_toe_pos", "local_tar_pos"]:
        if k not in data:
            raise KeyError(f"PKL 缺少关键字段: {k}")

    fps = float(data["fps"])
    dt = 1.0 / fps

    root_pos = np.asarray(data["root_pos"], dtype=np.float64)         # (N,3)
    root_rot_xyzw = normalize_xyzw_quat(np.asarray(data["root_rot"], dtype=np.float64))  # (N,4) xyzw
    dof_pos = np.asarray(data["dof_pos"], dtype=np.float64)           # (N,D) —— 本次改为使用全部列
    toe_pos_worldrel = np.asarray(data["local_toe_pos"], dtype=np.float64)  # (N,6) [L3, R3]
    tar_pos_worldrel = np.asarray(data["local_tar_pos"], dtype=np.float64)  # (N,6) [L3, R3]

    N = root_pos.shape[0]
    D = dof_pos.shape[1]  # linglong2_arm4dof 期望 22
    if D != args.expect_dof:
        print(f"⚠ dof_pos 列数 D={D}，与 --expect_dof={args.expect_dof} 不一致，仍按实际 D 导出。")

    # 使用全部关节位姿/速度
    joint_pos = dof_pos                              # (N,D)
    joint_vel = fwd_diff(joint_pos, dt)              # (N,D)

    # 末端相对位移 -> 机体系
    toe_L_body = to_body_frame_vectors(toe_pos_worldrel[:, 0:3], root_rot_xyzw)
    toe_R_body = to_body_frame_vectors(toe_pos_worldrel[:, 3:6], root_rot_xyzw)
    tar_L_body = to_body_frame_vectors(tar_pos_worldrel[:, 0:3], root_rot_xyzw)
    tar_R_body = to_body_frame_vectors(tar_pos_worldrel[:, 3:6], root_rot_xyzw)

    # 12 维末端机体系位置：左脚3 + 右脚3 + 左手3 + 右手3
    end_pos_body = np.concatenate([toe_L_body, toe_R_body, tar_L_body, tar_R_body], axis=1)  # (N,12)

    # 机体线/角速度（机体系）
    lin_vel_body, ang_vel_body = compute_body_twist(root_pos, root_rot_xyzw, dt)  # (N,3), (N,3)

    # 末端机体系速度（对 end_pos_body 做前向差分）
    end_vel_body = fwd_diff(end_pos_body, dt)  # (N,12)

    # 组装每帧向量：3+4+D+12+3+3+D+12
    frames = []
    for i in range(N):
        flat = []
        flat.extend(round6_list(root_pos[i].tolist()))        # 3
        flat.extend(round6_list(root_rot_xyzw[i].tolist()))   # 4 (xyzw)
        flat.extend(round6_list(joint_pos[i].tolist()))       # D (期望14)
        flat.extend(round6_list(end_pos_body[i].tolist()))    # 12
        flat.extend(round6_list(lin_vel_body[i].tolist()))    # 3
        flat.extend(round6_list(ang_vel_body[i].tolist()))    # 3
        flat.extend(round6_list(joint_vel[i].tolist()))       # D (期望14)
        flat.extend(round6_list(end_vel_body[i].tolist()))    # 12
        frames.append(flat)
    # ========= 新增：导出前去掉前两帧 =========
    N_out = len(frames)
    if N_out > 2:
        frames = frames[2:]
        N_out = len(frames)
    # =====================================

    # 确保输出目录存在
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(args.out, "w", encoding="utf-8") as f:
        f.write('{\n')
        f.write('  "LoopMode": "Wrap",\n')
        f.write(f'  "FrameDuration": {round6(dt)},\n')
        f.write('  "EnableCycleOffsetPosition": true,\n')
        f.write('  "EnableCycleOffsetRotation": true,\n')
        f.write('  "MotionWeight": 1,\n')
        f.write('  "Frames": [\n')
        for i, frame in enumerate(frames):
            line = json.dumps(frame, ensure_ascii=False, separators=(", ", ": "))
            comma = "," if i < len(frames) - 1 else ""
            f.write(f"    {line}{comma}\n")
        f.write('  ]\n')
        f.write('}\n')

    per_dim = len(frames[0]) if frames else 0
    expected = 3 + 4 + D + 12 + 3 + 3 + D + 12
    print(f"✔ 导出完成：{args.out}")
    print(f"  帧数 N={N_out}，每帧维度={per_dim}（期望 {expected}；当 D=22 时应为 81）")
    print(f"  关节总数 D={D}（本次使用 dof_pos 的全部列）")
    print("  布局: root_pos3 + root_rot_xyzw4 + joint_posD + end12 + lin3 + ang3 + joint_velD + end_vel12")
    if per_dim != expected:
        print("  ⚠ 维度与期望不一致，请检查输入数据。")

if __name__ == "__main__":
    main()