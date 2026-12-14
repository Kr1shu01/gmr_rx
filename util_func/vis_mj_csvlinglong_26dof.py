#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
import json
import joblib
import numpy as np
import mujoco
import mujoco.viewer

# -------------------------------
# 交互按键（保留）
# R: 重置到第一帧
# Space: 暂停/继续
# ESC/Q: 退出
# L/K: 加/减速
# J: 倒放切换
# ←/→: 单步
# -------------------------------
def _key_callback(keycode):
    global _time_step, _dt, _speed, _paused, _rewind
    c = chr(keycode) if 0 <= keycode < 256 else ""
    if c == "R":
        print("Reset"); _time_step = 0.0
    elif c == " ":
        _paused = not _paused; print("Paused:", _paused)
    elif keycode == 256 or c == "Q":
        print("Exit"); os._exit(0)
    elif c == "L":
        _speed *= 1.5; print("Speed:", _speed)
    elif c == "K":
        _speed /= 1.5; print("Speed:", _speed)
    elif c == "J":
        _rewind = not _rewind; print("Rewind:", _rewind)
    elif keycode == 262:  # →
        _time_step += _dt
    elif keycode == 263:  # ←
        _time_step -= _dt
    else:
        # 未映射键
        pass


# ========= 新增：四元数 wxyz -> 旋转矩阵 =========
def quat_wxyz_to_mat3(q):
    """q: [w, x, y, z] -> 3x3 旋转矩阵"""
    w, x, y, z = q
    xx, yy, zz = x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z
    R = np.array(
        [
            [1 - 2 * (yy + zz),     2 * (xy - wz),         2 * (xz + wy)],
            [    2 * (xy + wz),  1 - 2 * (xx + zz),        2 * (yz - wx)],
            [    2 * (xz - wy),     2 * (yz + wx),     1 - 2 * (xx + yy)],
        ],
        dtype=np.float32,
    )
    return R


# ========= 新增：在 viewer.user_scn 里画小球 =========
def clear_user_markers(viewer):
    """清空自定义几何（每帧调用一次）"""
    viewer.user_scn.ngeom = 0


def add_sphere_marker(viewer, pos, radius, rgba):
    """在 world 中添加一个球标记"""
    scn = viewer.user_scn
    if scn.ngeom >= scn.maxgeom:
        return  # 超过上限就不画了

    geom = scn.geoms[scn.ngeom]
    geom.type = mujoco.mjtGeom.mjGEOM_SPHERE

    # 对于球，size[0] 是半径，其余可以为 0，这里统一赋值
    geom.size[:] = radius  # radius 是标量，比如 0.03

    geom.pos[:] = pos          # 3 维坐标
    geom.rgba[:] = rgba        # 4 维颜色

    # ✅ 这里用 3x3 单位矩阵，不要 reshape(-1)
    geom.mat[:] = np.eye(3, dtype=np.float32)

    # ❌ 这一行删掉：新版本 MjvGeom 没有 flags 字段
    # geom.flags = 0

    scn.ngeom += 1




def draw_end_markers_from_body(mj_data, viewer, end_pos_body_12, radius=0.03):
    """
    end_pos_body_12: 长度 12 的向量，4 个末端在机体系下的坐标:
      [p1(3), p2(3), p3(3), p4(3)]
    这里约定顺序就是你导出 JSON 里的 12 维，
    我们依次用 红、黄、蓝、绿 四个球渲染。
    """
    # 根在世界下的位姿
    root_pos = mj_data.qpos[:3].copy()
    root_quat_wxyz = mj_data.qpos[3:7].copy()

    # 机体 -> 世界 的旋转矩阵
    R_wb = quat_wxyz_to_mat3(root_quat_wxyz)  # (3,3)

    pts_body = np.array(end_pos_body_12, dtype=np.float32).reshape(4, 3)   # (4,3)
    # p_world = R * p_body + root_pos
    pts_world = (R_wb @ pts_body.T).T + root_pos[None, :]

    colors = [
        np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32),  # 红
        np.array([1.0, 1.0, 0.0, 1.0], dtype=np.float32),  # 黄
        np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32),  # 蓝
        np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32),  # 绿
    ]
    rad_vec = np.array([radius, radius, radius], dtype=np.float32)

    # 每帧清空再画
    clear_user_markers(viewer)
    for p, c in zip(pts_world, colors):
        add_sphere_marker(viewer, p, rad_vec, c)


def _load_motion(file_path):
    """
    兼容两种输入：
    1) 你的新 JSON（含 Frames, FrameDuration）：
       [0:3] root_pos,
       [3:7] root_rot(xyzw),
       [7:21] dof_pos(14),
       [21:33] end_pos_body(12)，其余忽略
    2) 老的 PKL：包含 'fps', 'root_pos', 'root_rot(xyzw)', 'dof_pos'
    返回: dict(root_pos, root_rot, dof_pos, fps, end_pos_body or None)
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".json":
        with open(file_path, "r") as f:
            data = json.load(f)
        frames = np.asarray(data["Frames"], dtype=np.float32)

        root_pos = frames[:, 0:3]        # (N,3)
        root_rot = frames[:, 3:7]        # (N,4) xyzw
        dof_pos  = frames[:, 7:27]       # (N,14)
        # 这里就是 4 个末端在机体系下的 12 维
        end_pos_body = frames[:, 27:39]  # (N,12)

        fps = 1.0 / float(data["FrameDuration"])
        return dict(
            root_pos=root_pos,
            root_rot=root_rot,
            dof_pos=dof_pos,
            end_pos_body=end_pos_body,
            fps=fps,
        )
    else:
        md = joblib.load(file_path)
        return dict(
            root_pos=np.asarray(md["root_pos"], dtype=np.float32),
            root_rot=np.asarray(md["root_rot"], dtype=np.float32),  # xyzw
            dof_pos=np.asarray(md["dof_pos"], dtype=np.float32),
            end_pos_body=None,  # 老 PKL 没有 12 维末端
            fps=float(md["fps"]),
        )


def visualize_motion(
    motion_file: str,
    humanoid_xml: str = "./description/robots/miniloong/xml/miniloong.xml",
    lookat=(0, 0, 0.7), distance=3.0, azimuth=180, elevation=-30,
):
    """
    只做 MuJoCo 可视化 + 基础交互按键（见上）。
    支持你的新 JSON 或原始 PKL。
    若 JSON 中包含 12 维 end_pos_body，则渲染 4 个彩色球。
    """
    global _time_step, _dt, _speed, _paused, _rewind

    motion = _load_motion(motion_file)
    fps = motion["fps"]
    _dt = 1.0 / fps
    _time_step = 0.0
    _speed = 1.0
    _paused = False
    _rewind = False

    mj_model = mujoco.MjModel.from_xml_path(humanoid_xml)
    mj_data = mujoco.MjData(mj_model)
    mj_model.opt.timestep = _dt

    nframes = motion["dof_pos"].shape[0]

    print(
        "Init qpos (root xyz + quat wxyz + dof):",
        np.concatenate(
            [
                motion["root_pos"][0],
                motion["root_rot"][0][[3, 0, 1, 2]],  # xyzw -> wxyz
                motion["dof_pos"][0],
            ]
        ).astype(np.float32),
    )

    with mujoco.viewer.launch_passive(mj_model, mj_data, key_callback=_key_callback) as viewer:
        viewer.cam.lookat[:] = np.array(lookat, dtype=np.float32)
        viewer.cam.distance = float(distance)
        viewer.cam.azimuth = float(azimuth)
        viewer.cam.elevation = float(elevation)

        end_pos_body_all = motion.get("end_pos_body", None)

        while viewer.is_running():
            t0 = time.time()

            if _time_step >= nframes * _dt:
                _time_step -= nframes * _dt
            if _time_step < 0:
                _time_step += nframes * _dt
            curr = int(round(_time_step / _dt)) % nframes

            mj_data.qpos[:3] = motion["root_pos"][curr]
            mj_data.qpos[3:7] = motion["root_rot"][curr][[3, 0, 1, 2]]  # xyzw -> wxyz
            mj_data.qpos[7:] = motion["dof_pos"][curr]

            mujoco.mj_forward(mj_model, mj_data)

            # 如果有 12 维末端，就画红黄蓝绿 4 个球
            if end_pos_body_all is not None:
                draw_end_markers_from_body(
                    mj_data,
                    viewer,
                    end_pos_body_all[curr],
                    radius=0.06,
                )

            if not _paused:
                _time_step += _dt * (_speed if not _rewind else -_speed)

            viewer.sync()

            remain = mj_model.opt.timestep - (time.time() - t0)
            if remain > 0:
                time.sleep(remain)

            print(f"Frame: {curr:5d} | t={_time_step:.4f}", end="\r")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--motion_file", type=str, required=True,
        help="支持新 JSON（含 12 维末端）或旧 PKL"
    )
    parser.add_argument(
        "--xml", type=str,
        default="/home/user/Humanoid Project/GMR/dataset/lite_dataset/model/lite.xml"
    )
    args = parser.parse_args()
    visualize_motion(args.motion_file, humanoid_xml=args.xml)
