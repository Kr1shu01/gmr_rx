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


def _load_motion(file_path):
    """
    兼容两种输入：
    1) 你的新 JSON（含 Frames, FrameDuration），每帧 83 维：
       0:3 root_pos, 3:7 root_rot(xyzw), 7:30 dof_pos, 其余忽略
    2) 老的 PKL：包含 'fps', 'root_pos', 'root_rot(xyzw)', 'dof_pos'
    返回: dict(root_pos, root_rot, dof_pos, fps)
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".json":
        with open(file_path, "r") as f:
            data = json.load(f)
        frames = np.asarray(data["Frames"], dtype=np.float32)
        # 按你给的布局切片
        root_pos = frames[:, 0:3]
        root_rot = frames[:, 3:7]        # xyzw
        dof_pos  = frames[:, 7:30]       # 23 维
        fps = 1.0 / float(data["FrameDuration"])
        return dict(root_pos=root_pos, root_rot=root_rot, dof_pos=dof_pos, fps=fps)
    else:
        md = joblib.load(file_path)
        return dict(
            root_pos=np.asarray(md["root_pos"], dtype=np.float32),
            root_rot=np.asarray(md["root_rot"], dtype=np.float32),  # xyzw
            dof_pos =np.asarray(md["dof_pos"],  dtype=np.float32),
            fps=float(md["fps"])
        )


def visualize_motion(
    motion_file: str,
    humanoid_xml: str = "./description/robots/miniloong/xml/miniloong.xml",
    lookat=(0, 0, 0.7), distance=3.0, azimuth=180, elevation=-30,
):
    """
    只做 MuJoCo 可视化 + 基础交互按键（见上），其余功能一律移除。
    支持你的新 JSON（83维 Frames）或原始 PKL。
    """
    global _time_step, _dt, _speed, _paused, _rewind

    motion = _load_motion(motion_file)
    fps = motion["fps"]
    _dt = 1.0 / fps
    _time_step = 0.0
    _speed = 1.0
    _paused = False
    _rewind = False

    # MuJoCo 初始化
    mj_model = mujoco.MjModel.from_xml_path(humanoid_xml)
    mj_data = mujoco.MjData(mj_model)
    mj_model.opt.timestep = _dt

    nframes = motion["dof_pos"].shape[0]

    # 打印初始状态（xyzw -> wxyz）
    print("Init qpos (root xyz + quat wxyz + dof):",
          np.concatenate([motion["root_pos"][0],
                          motion["root_rot"][0][[3,0,1,2]],
                          motion["dof_pos"][0]]).astype(np.float32))

    # 启动可视化
    with mujoco.viewer.launch_passive(mj_model, mj_data, key_callback=_key_callback) as viewer:
        # 相机
        viewer.cam.lookat[:] = np.array(lookat, dtype=np.float32)
        viewer.cam.distance = float(distance)
        viewer.cam.azimuth = float(azimuth)
        viewer.cam.elevation = float(elevation)

        while viewer.is_running():
            t0 = time.time()

            # 循环播放
            if _time_step >= nframes * _dt:
                _time_step -= nframes * _dt
            if _time_step < 0:
                _time_step += nframes * _dt
            curr = int(round(_time_step / _dt)) % nframes

            # 写入 qpos：世界平移(3) + 四元数(4, wxyz) + 关节
            mj_data.qpos[:3] = motion["root_pos"][curr]
            mj_data.qpos[3:7] = motion["root_rot"][curr][[3, 0, 1, 2]]  # xyzw -> wxyz
            mj_data.qpos[7:]  = motion["dof_pos"][curr]

            mujoco.mj_forward(mj_model, mj_data)

            if not _paused:
                _time_step += _dt * (_speed if not _rewind else -_speed)

            viewer.sync()

            # 保持仿真步长
            remain = mj_model.opt.timestep - (time.time() - t0)
            if remain > 0:
                time.sleep(remain)

            print(f"Frame: {curr:5d} | t={_time_step:.4f}", end="\r")


# 直接运行
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--motion_file", type=str, required=True,
                        help="支持新JSON(83维Frames)或旧PKL")
    parser.add_argument("--xml", type=str, default="/home/user/Humanoid Project/GMR/dataset/v3_dataset/model/v3/v3.xml")
    args = parser.parse_args()
    visualize_motion(args.motion_file, humanoid_xml=args.xml)
