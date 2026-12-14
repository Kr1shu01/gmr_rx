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
# ????????
# R: ??????
# Space: ??/??
# ESC/Q: ??
# L/K: ?/??
# J: ????
# ?/?: ??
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
    elif keycode == 262:  # ?
        _time_step += _dt
    elif keycode == 263:  # ?
        _time_step -= _dt
    else:
        pass


# ========= ?????? wxyz -> ???? =========
def quat_wxyz_to_mat3(q):
    """q: [w, x, y, z] -> 3x3 ????"""
    w, x, y, z = q
    xx, yy, zz = x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z
    Rm = np.array(
        [
            [1 - 2 * (yy + zz),     2 * (xy - wz),         2 * (xz + wy)],
            [    2 * (xy + wz),  1 - 2 * (xx + zz),        2 * (yz - wx)],
            [    2 * (xz - wy),     2 * (yz + wx),     1 - 2 * (xx + yy)],
        ],
        dtype=np.float32,
    )
    return Rm


# ========= ???? viewer.user_scn ???? =========
def clear_user_markers(viewer):
    """???????????????"""
    viewer.user_scn.ngeom = 0


def add_sphere_marker(viewer, pos, radius_xyz, rgba):
    """? world ????????"""
    scn = viewer.user_scn
    if scn.ngeom >= scn.maxgeom:
        return

    geom = scn.geoms[scn.ngeom]
    geom.type = mujoco.mjtGeom.mjGEOM_SPHERE
    geom.size[:] = radius_xyz          # (3,)?? sphere ??? size[0]
    geom.pos[:] = pos                  # (3,)
    geom.rgba[:] = rgba                # (4,)
    geom.mat[:] = np.eye(3, dtype=np.float32)
    scn.ngeom += 1


def draw_end_markers_from_body(mj_data, viewer, end_pos_body_12, radius=0.03):
    """
    end_pos_body_12: ?? 12 ????4 ???????????:
      [p1(3), p2(3), p3(3), p4(3)]
    """
    root_pos = mj_data.qpos[:3].copy()
    root_quat_wxyz = mj_data.qpos[3:7].copy()

    R_wb = quat_wxyz_to_mat3(root_quat_wxyz)  # (3,3)

    pts_body = np.asarray(end_pos_body_12, dtype=np.float32).reshape(4, 3)
    pts_world = (R_wb @ pts_body.T).T + root_pos[None, :]

    colors = [
        np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32),  # ?
        np.array([1.0, 1.0, 0.0, 1.0], dtype=np.float32),  # ?
        np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32),  # ?
        np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32),  # ?
    ]
    rad_vec = np.array([radius, radius, radius], dtype=np.float32)

    clear_user_markers(viewer)
    for p, c in zip(pts_world, colors):
        add_sphere_marker(viewer, p, rad_vec, c)


def _infer_dof_from_frame_dim(M: int):
    """
    ? JSON ?????
    3 + 4 + D + 12 + 3 + 3 + D + 12 = 37 + 2D
    => D = (M - 37) / 2
    """
    if M < 37:
        return None
    x = M - 37
    if x % 2 != 0:
        return None
    D = x // 2
    if D <= 0:
        return None
    return int(D)


def _load_motion(file_path, expected_dof=None):
    """
    ???
    1) ? JSON?? Frames, FrameDuration??
       root_pos(3), root_rot(xyzw)(4), dof_pos(D), end_pos_body(12), ...??????
    2) ? PKL??? 'fps', 'root_pos', 'root_rot(xyzw)', 'dof_pos'
    ??: dict(root_pos, root_rot, dof_pos, fps, end_pos_body or None, dof=D)
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".json":
        with open(file_path, "r") as f:
            data = json.load(f)
        frames = np.asarray(data["Frames"], dtype=np.float32)  # (N,M)

        N, M = frames.shape
        D = _infer_dof_from_frame_dim(M)
        if D is None:
            raise ValueError(f"??? JSON ??? M={M} ?? DOF????? M=37+2D?")

        if expected_dof is not None and D != expected_dof:
            print(f"? JSON ?? DOF={D}?? expected_dof={expected_dof}??????")

        root_pos = frames[:, 0:3]            # (N,3)
        root_rot = frames[:, 3:7]            # (N,4) xyzw
        dof_pos  = frames[:, 7:7 + D]        # (N,D)

        # end_pos_body ??? dof_pos ??
        end0 = 7 + D
        end_pos_body = frames[:, end0:end0 + 12]  # (N,12)

        fps = 1.0 / float(data["FrameDuration"])
        return dict(
            root_pos=root_pos,
            root_rot=root_rot,
            dof_pos=dof_pos,
            end_pos_body=end_pos_body,
            fps=fps,
            dof=D,
        )
    else:
        md = joblib.load(file_path)
        root_pos = np.asarray(md["root_pos"], dtype=np.float32)
        root_rot = np.asarray(md["root_rot"], dtype=np.float32)  # xyzw
        dof_pos  = np.asarray(md["dof_pos"], dtype=np.float32)
        D = int(dof_pos.shape[1])

        if expected_dof is not None and D != expected_dof:
            print(f"? PKL ? dof_pos ?? D={D}?? expected_dof={expected_dof}??????")

        # ????? PKL ??? end_pos_body?????????
        end_pos_body = None
        if "end_pos_body" in md:
            ep = np.asarray(md["end_pos_body"], dtype=np.float32)
            if ep.shape[0] == dof_pos.shape[0] and ep.shape[1] == 12:
                end_pos_body = ep

        return dict(
            root_pos=root_pos,
            root_rot=root_rot,
            dof_pos=dof_pos,
            end_pos_body=end_pos_body,
            fps=float(md["fps"]),
            dof=D,
        )


def visualize_motion(
    motion_file: str,
    humanoid_xml: str = "./description/robots/miniloong/xml/miniloong.xml",
    lookat=(0, 0, 0.7), distance=3.0, azimuth=180, elevation=-30,
    expected_dof: int = 18,
):
    """
    MuJoCo ??? + ???????
    ??? JSON????? DOF??? PKL?
    ??? end_pos_body(12)???? 4 ?????
    """
    global _time_step, _dt, _speed, _paused, _rewind

    motion = _load_motion(motion_file, expected_dof=expected_dof)
    fps = motion["fps"]
    _dt = 1.0 / fps
    _time_step = 0.0
    _speed = 1.0
    _paused = False
    _rewind = False

    mj_model = mujoco.MjModel.from_xml_path(humanoid_xml)
    mj_data = mujoco.MjData(mj_model)
    mj_model.opt.timestep = _dt

    D = motion["dof"]
    nframes = motion["dof_pos"].shape[0]

    # ??????? nq ????? free(7) + D
    if mj_model.nq < 7 + D:
        raise RuntimeError(f"?? nq={mj_model.nq}?? motion ???? {7 + D}?free7 + D={D}?")

    init_qpos = np.concatenate(
        [
            motion["root_pos"][0],
            motion["root_rot"][0][[3, 0, 1, 2]],  # xyzw -> wxyz
            motion["dof_pos"][0],
        ]
    ).astype(np.float32)

    print(f"Motion DOF D={D}, FPS={fps:.3f}, frames={nframes}")
    print("Init qpos (root xyz + quat wxyz + dof):", init_qpos)

    with mujoco.viewer.launch_passive(mj_model, mj_data, key_callback=_key_callback) as viewer:
        viewer.cam.lookat[:] = np.array(lookat, dtype=np.float32)
        viewer.cam.distance = float(distance)
        viewer.cam.azimuth = float(azimuth)
        viewer.cam.elevation = float(elevation)

        end_pos_body_all = motion.get("end_pos_body", None)

        while viewer.is_running():
            t0 = time.time()

            # ????
            if _time_step >= nframes * _dt:
                _time_step -= nframes * _dt
            if _time_step < 0:
                _time_step += nframes * _dt

            curr = int(round(_time_step / _dt)) % nframes

            # ?? qpos?free + D
            mj_data.qpos[:3] = motion["root_pos"][curr]
            mj_data.qpos[3:7] = motion["root_rot"][curr][[3, 0, 1, 2]]  # xyzw -> wxyz
            mj_data.qpos[7:7 + D] = motion["dof_pos"][curr]

            # ???????????>D???????????????????
            mujoco.mj_forward(mj_model, mj_data)

            # ????
            if end_pos_body_all is not None:
                draw_end_markers_from_body(
                    mj_data,
                    viewer,
                    end_pos_body_all[curr],
                    radius=0.06,
                )
            else:
                # ???????????????????
                clear_user_markers(viewer)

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
    parser.add_argument("--motion_file", type=str, required=True,
                        help="??? JSON????? DOF??? PKL")
    parser.add_argument("--xml", type=str,
                        default="/home/user/Humanoid Project/GMR/dataset/lite_dataset/model/lite.xml")
    parser.add_argument("--expected_dof", type=int, default=18,
                        help="????????? 18??????????")
    args = parser.parse_args()

    visualize_motion(args.motion_file, humanoid_xml=args.xml, expected_dof=args.expected_dof)
