# util_func/vis_mj_linglong_csv_npz_2.py
# 可整文件替换：只在播放 NPZ 且存在 body_pos_w/body_quat_w 时，用 viewer.user_scn 画“方块”
# - CSV 播放逻辑不变（不画方块）
# - 不修改 MuJoCo XML（不注入 mocap body）
# - 兼容：npz 里是 joint_pos(可选) / dof_pos(可选) / body_pos_w/body_quat_w(可选)
# - npz 默认 fps=50（与你现有 pipeline 一致），csv fps 用 --fps

import os
import time
import joblib
import numpy as np
import mujoco
import mujoco.viewer

# robot_config: 用于 joint_pos(isaac 顺序) -> mujoco qpos 顺序 的重排（可选）
try:
    from robot_config import get_robot_config  # type: ignore
    HAS_ROBOT_CONFIG = True
except Exception:
    get_robot_config = None
    HAS_ROBOT_CONFIG = False

# （可选）第三方 viewer，不保证有 user_scn
try:
    import mujoco_viewer  # type: ignore
    HAS_MUJOCO_VIEWER = True
except Exception:
    mujoco_viewer = None
    HAS_MUJOCO_VIEWER = False

# （可选）glfw 用于第三方 viewer 键盘
try:
    import glfw  # type: ignore
    HAS_GLFW = True
except Exception:
    HAS_GLFW = False


# ========= Playback controls =========
_time_step = 0.0
_dt = 1 / 50.0
_speed = 1.0
_paused = False
_rewind = False

def _key_callback(keycode):
    global _time_step, _dt, _speed, _paused, _rewind
    c = chr(keycode) if 0 <= keycode < 256 else ""
    if c == "R":
        print("Reset")
        _time_step = 0.0
    elif c == " ":
        _paused = not _paused
        print("Paused:", _paused)
    elif keycode == 256 or c == "Q":  # ESC or Q
        print("Exit")
        os._exit(0)
    elif c == "L":
        _speed *= 1.5
        print("Speed:", _speed)
    elif c == "K":
        _speed /= 1.5
        print("Speed:", _speed)
    elif c == "J":
        _rewind = not _rewind
        print("Rewind:", _rewind)
    elif keycode == 262:  # →
        _time_step += _dt
    elif keycode == 263:  # ←
        _time_step -= _dt


def _as_2d(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    if a.ndim == 1:
        return a[None, :]
    return a


def _reorder_dof_to_mujoco(dof_pos_src: np.ndarray, robot_name: str) -> np.ndarray:
    """
    如果 npz 中 joint_pos 是 Isaac 顺序，用 robot_config.mujoco_to_isaac_idx 转为 MuJoCo 顺序。
    如果没有 robot_config，则原样返回。
    """
    if not HAS_ROBOT_CONFIG or get_robot_config is None:
        return dof_pos_src

    cfg = get_robot_config(robot_name)
    dof_pos_src = _as_2d(dof_pos_src)

    if dof_pos_src.shape[1] != cfg.num_joints:
        raise ValueError(
            f"[vis_mj] dof dim mismatch: file={dof_pos_src.shape[1]} != cfg.num_joints={cfg.num_joints}"
        )
    # dof_mj[j] = dof_isaac[mujoco_to_isaac_idx[j]]
    return dof_pos_src[:, cfg.mujoco_to_isaac_idx]


# =========================
#  NPZ overlay: draw boxes using viewer.user_scn (no xml change)
# =========================
def quat_wxyz_to_mat3(q_wxyz: np.ndarray) -> np.ndarray:
    """q: [w, x, y, z] -> (3,3) rotation matrix"""
    w, x, y, z = [float(v) for v in q_wxyz]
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


def clear_user_markers(viewer) -> None:
    if hasattr(viewer, "user_scn"):
        viewer.user_scn.ngeom = 0


def add_box_marker(viewer, pos_xyz, half_size_xyz, rgba, R_w=None) -> None:
    """
    在 viewer.user_scn 里画一个 box。
    注意：本版本 mujoco python 的 geom.mat 是 (3,3)，所以必须写 3x3。
    """
    if not hasattr(viewer, "user_scn"):
        return
    scn = viewer.user_scn
    if scn.ngeom >= scn.maxgeom:
        return
    geom = scn.geoms[scn.ngeom]
    geom.type = mujoco.mjtGeom.mjGEOM_BOX
    geom.size[:] = np.asarray(half_size_xyz, dtype=np.float32)
    geom.pos[:] = np.asarray(pos_xyz, dtype=np.float32)
    geom.rgba[:] = np.asarray(rgba, dtype=np.float32)
    if R_w is None:
        geom.mat[:] = np.eye(3, dtype=np.float32)
    else:
        geom.mat[:] = np.asarray(R_w, dtype=np.float32)  # ✅ 3x3
    scn.ngeom += 1


def draw_npz_body_boxes(viewer, body_pos_w_t, body_quat_w_t,
                        half_size=0.02, rgba=(1.0, 1.0, 1.0, 0.6),
                        max_bodies=None) -> None:
    """
    body_pos_w_t: (B,3)
    body_quat_w_t: (B,4) wxyz
    """
    if not hasattr(viewer, "user_scn"):
        return

    body_pos_w_t = np.asarray(body_pos_w_t, dtype=np.float32)
    body_quat_w_t = np.asarray(body_quat_w_t, dtype=np.float32)

    B = int(body_pos_w_t.shape[0])
    if max_bodies is not None:
        B = min(B, int(max_bodies))

    clear_user_markers(viewer)
    half = (half_size, half_size, half_size)

    for i in range(B):
        R = quat_wxyz_to_mat3(body_quat_w_t[i, :4])
        add_box_marker(viewer, body_pos_w_t[i, :3], half, rgba, R_w=R)


# =========================
# Motion loading
# =========================
def _load_motion(file_path: str, robot_name: str, csv_fps: int):
    """
    Returns dict with:
      root_pos: (T,3)
      root_rot: (T,4) xyzw (internal)
      dof_pos:  (T,dof)
      fps: float

    NPZ extra (only if present):
      viz_body_pos_w: (T,B,3)
      viz_body_quat_w:(T,B,4) wxyz
    """
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".csv":
        frames = np.loadtxt(file_path, delimiter=",", dtype=np.float32)
        frames = _as_2d(frames)
        root_pos = frames[:, 0:3]
        root_rot = frames[:, 3:7]  # xyzw
        dof_pos = frames[:, 7:]
        return dict(
            source_ext=ext,
            root_pos=root_pos.astype(np.float32),
            root_rot=root_rot.astype(np.float32),
            dof_pos=dof_pos.astype(np.float32),
            fps=float(csv_fps),
        )

    if ext == ".npz":
        data = np.load(file_path, allow_pickle=True)
        keys = set(data.files)

        fps = 50.0  # npz 默认 50（与你要求一致）

        viz_body_pos_w = None
        viz_body_quat_w = None
        if "body_pos_w" in keys and "body_quat_w" in keys:
            viz_body_pos_w = np.asarray(data["body_pos_w"], dtype=np.float32)    # (T,B,3)
            viz_body_quat_w = np.asarray(data["body_quat_w"], dtype=np.float32)  # (T,B,4) wxyz

        # root
        if "root_pos" in keys and "root_rot" in keys:
            root_pos = _as_2d(data["root_pos"]).astype(np.float32)
            root_rot = _as_2d(data["root_rot"]).astype(np.float32)  # xyzw
        elif viz_body_pos_w is not None and viz_body_quat_w is not None:
            # 用 body 0 作为 root
            root_pos = viz_body_pos_w[:, 0, :3].astype(np.float32)
            root_quat_wxyz = viz_body_quat_w[:, 0, :4].astype(np.float32)
            root_rot = root_quat_wxyz[:, [1, 2, 3, 0]].astype(np.float32)  # wxyz -> xyzw
        else:
            raise ValueError("[vis_mj] npz missing root pose (need root_pos/root_rot or body_pos_w/body_quat_w).")

        # dof
        if "dof_pos" in keys:
            dof_pos = _as_2d(data["dof_pos"]).astype(np.float32)
        elif "joint_pos" in keys:
            joint_pos = _as_2d(data["joint_pos"]).astype(np.float32)
            dof_pos = _reorder_dof_to_mujoco(joint_pos, robot_name).astype(np.float32)
        else:
            raise ValueError("[vis_mj] npz missing dof (need dof_pos or joint_pos).")

        out = dict(
            source_ext=ext,
            root_pos=root_pos,
            root_rot=root_rot,
            dof_pos=dof_pos,
            fps=float(fps),
        )
        if viz_body_pos_w is not None and viz_body_quat_w is not None:
            out["viz_body_pos_w"] = viz_body_pos_w
            out["viz_body_quat_w"] = viz_body_quat_w
        return out

    # default: pkl
    md = joblib.load(file_path)
    return dict(
        source_ext=ext,
        root_pos=np.asarray(md["root_pos"], dtype=np.float32),
        root_rot=np.asarray(md["root_rot"], dtype=np.float32),  # xyzw
        dof_pos=np.asarray(md["dof_pos"], dtype=np.float32),
        fps=float(md["fps"]),
    )


# =========================
# Visualize
# =========================
def visualize_motion(motion_file: str, humanoid_xml: str, robot_name: str, csv_fps: int,
                     box_half_size: float, box_rgba):
    global _time_step, _dt, _speed, _paused, _rewind

    motion = _load_motion(motion_file, robot_name=robot_name, csv_fps=csv_fps)
    fps = float(motion["fps"])
    _dt = 1.0 / fps
    _time_step = 0.0
    _speed = 1.0
    _paused = False
    _rewind = False

    mj_model = mujoco.MjModel.from_xml_path(humanoid_xml)
    mj_data = mujoco.MjData(mj_model)
    mj_model.opt.timestep = _dt

    nframes = int(motion["dof_pos"].shape[0])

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

    # 只在 npz 且有 body_* 时画方块
    want_boxes = (
        str(motion.get("source_ext", "")).lower() == ".npz"
        and ("viz_body_pos_w" in motion)
        and ("viz_body_quat_w" in motion)
    )

    # ---------------------------
    # 优先第三方 viewer（如果你装了）
    # 注意：第三方 viewer 未必支持 user_scn；所以 box 只保证在 launch_passive 下稳定。
    # ---------------------------
    if HAS_MUJOCO_VIEWER:
        print("[INFO] 使用 mujoco-python-viewer (MujocoViewer) 进行可视化")
        viewer = mujoco_viewer.MujocoViewer(mj_model, mj_data)

        if HAS_GLFW:
            try:
                orig_key_callback = getattr(viewer, "_key_callback", None)

                def combined_key_callback(window, key, scancode, action, mods):
                    if orig_key_callback is not None:
                        orig_key_callback(window, key, scancode, action, mods)
                    if action == glfw.PRESS and 0 <= key < 256:
                        _key_callback(key)

                glfw.set_key_callback(viewer.window, combined_key_callback)
            except Exception:
                pass

        while viewer.is_alive:
            t0 = time.time()

            if _time_step >= nframes * _dt:
                _time_step -= nframes * _dt
            if _time_step < 0:
                _time_step += nframes * _dt
            curr = int(round(_time_step / _dt)) % nframes

            mj_data.qpos[:3] = motion["root_pos"][curr]
            mj_data.qpos[3:7] = motion["root_rot"][curr][[3, 0, 1, 2]]
            mj_data.qpos[7:] = motion["dof_pos"][curr]
            mujoco.mj_forward(mj_model, mj_data)

            # 第三方 viewer 大概率没有 user_scn，这里不强求（不会报错）
            if want_boxes and hasattr(viewer, "user_scn"):
                draw_npz_body_boxes(
                    viewer,
                    motion["viz_body_pos_w"][curr],
                    motion["viz_body_quat_w"][curr],
                    half_size=box_half_size,
                    rgba=box_rgba,
                )

            if not _paused:
                _time_step += _dt * (_speed if not _rewind else -_speed)

            viewer.render()

            remain = mj_model.opt.timestep - (time.time() - t0)
            if remain > 0:
                time.sleep(remain)

            print(f"Frame: {curr:5d} | t={_time_step:.4f}", end="\r")
        return

    # ---------------------------
    # 官方 viewer：launch_passive（这里一定有 user_scn，box 画得最稳）
    # ---------------------------
    print("[INFO] 未找到 mujoco-python-viewer，回退到 mujoco.viewer.launch_passive")
    with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
        while viewer.is_running():
            t0 = time.time()

            if _time_step >= nframes * _dt:
                _time_step -= nframes * _dt
            if _time_step < 0:
                _time_step += nframes * _dt
            curr = int(round(_time_step / _dt)) % nframes

            mj_data.qpos[:3] = motion["root_pos"][curr]
            mj_data.qpos[3:7] = motion["root_rot"][curr][[3, 0, 1, 2]]
            mj_data.qpos[7:] = motion["dof_pos"][curr]
            mujoco.mj_forward(mj_model, mj_data)

            # ✅ 只在 NPZ 且存在 body_pos_w/body_quat_w 时画方块
            if want_boxes:
                draw_npz_body_boxes(
                    viewer,
                    motion["viz_body_pos_w"][curr],
                    motion["viz_body_quat_w"][curr],
                    half_size=box_half_size,
                    rgba=box_rgba,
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
    parser.add_argument("--motion_file", type=str, required=True)
    parser.add_argument("--xml", type=str, required=True)
    parser.add_argument("--robot", type=str, default="linglong")
    parser.add_argument("--fps", type=int, default=30, help="仅 CSV 生效；NPZ 固定按 50")
    parser.add_argument("--box_half", type=float, default=0.05, help="方块半边长（米）")
    parser.add_argument("--box_rgba", type=float, nargs=4, default=[1.0, 1.0, 1.0, 0.6], help="方块颜色 RGBA")
    args = parser.parse_args()

    visualize_motion(
        motion_file=args.motion_file,
        humanoid_xml=args.xml,
        robot_name=args.robot,
        csv_fps=args.fps,
        box_half_size=args.box_half,
        box_rgba=tuple(args.box_rgba),
    )
