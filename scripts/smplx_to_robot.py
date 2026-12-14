import argparse
import pathlib
import os
import time

import numpy as np

from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting import RobotMotionViewer
from general_motion_retargeting.utils.smpl import load_smplx_file, get_smplx_data_offline_fast
from tqdm import tqdm
from rich import print

if __name__ == "__main__":

    HERE = pathlib.Path(__file__).parent

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smplx_file",
        help="SMPLX motion file to load.",
        required=True,
        type=str,
    )

    parser.add_argument(
        "--robot",
        choices=["v3",
                "unitree_g1",
                "unitree_g1_with_hands",
                "unitree_h1",
                "unitree_h1_2",
                "booster_t1",
                "booster_t1_29dof",
                "stanford_toddy",
                "fourier_n1",
                "engineai_pm01",
                "kuavo_s45",
                "hightorque_hi",
                "galaxea_r1pro",
                "berkeley_humanoid_lite",
                "booster_k1",
                "pnd_adam_lite",
                "openloong",
                "tienkung"],
        default="unitree_g1",
    )

    parser.add_argument(
        "--save_path",
        default=None,
        help="Path to save the robot motion.",
    )

    # parser.add_argument(
    #     "--loop",
    #     default=False,
    #     action="store_true",
    #     help="Loop the motion.",
    # )

    parser.add_argument(
        "--record_video",
        default=False,
        action="store_true",
        help="Record the video.",
    )

    parser.add_argument(
        "--video_path",
        type=str,
        default="videos/example.mp4",
    )

    parser.add_argument(
        "--rate_limit",
        default=False,
        action="store_true",
        help="Limit the rate of the retargeted robot motion to keep the same as the human motion.",
    )

    parser.add_argument(
        "--start_frame", type=int, default=None, help="保存的起始帧（含）"
    )
    parser.add_argument(
        "--end_frame", type=int, default=None, help="保存的结束帧（含）"
    )

    parser.add_argument(
        "--render",
        action="store_true",
        default=False,
    )

    args = parser.parse_args()
    if args.save_path is not None:
        save_dir = os.path.dirname(args.save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        qpos_list = []


    SMPLX_FOLDER = HERE / ".." / "assets" / "body_models"


    # Load SMPLX trajectory
    smplx_data, body_model, smplx_output, actual_human_height = load_smplx_file(
        args.smplx_file, SMPLX_FOLDER
    )

    # align fps
    tgt_fps = 30
    smplx_data_frames, aligned_fps = get_smplx_data_offline_fast(smplx_data, body_model, smplx_output, tgt_fps=tgt_fps)
    total_frames = len(smplx_data_frames)

    start_frame = 0 if args.start_frame is None else args.start_frame
    end_frame = (total_frames - 1) if args.end_frame is None else args.end_frame

    # 边界检查
    start_frame = max(0, min(start_frame, total_frames - 1))
    end_frame = max(0, min(end_frame, total_frames - 1))
    if end_frame < start_frame:
        raise ValueError(f"end_frame({end_frame}) 不能小于 start_frame({start_frame})")

    # 播放/显示的帧范围（与保存一致）
    display_start = start_frame
    display_end = end_frame

    print(
        f"[播放/保存区间] {display_start} -> {display_end}（含端点），总帧数={total_frames}"
    )

    # Initialize the retargeting system
    retarget = GMR(
        actual_human_height=actual_human_height,
        src_human="smplx",
        tgt_robot=args.robot,
    )

    # Step 1: Retarget once and collect qpos_list

    qpos_list = []
    human_motion_data_list = []

    print(f"开始预处理 BVH → Robot motion 数据（帧 {start_frame} 到 {end_frame}）...")
    for idx in tqdm(range(start_frame, end_frame+1), desc="SMPLX Retargeting"):
        smplx_data = smplx_data_frames[idx]
        qpos = retarget.retarget(smplx_data)
        qpos_list.append(qpos)
        # 保存对应帧的坐标系数据（用于 draw_frame）
        human_motion_data_list.append(retarget.scaled_human_data.copy())


    robot_motion_viewer = RobotMotionViewer(robot_type=args.robot,
                                            motion_fps=aligned_fps,
                                            transparent_robot=0,
                                            record_video=args.record_video,
                                            video_path=args.video_path,)

    if args.save_path is not None:
        import pickle
        root_pos = np.array([qpos[:3] for qpos in qpos_list])
        # save from wxyz to xyzw
        root_rot = np.array([qpos[3:7][[1,2,3,0]] for qpos in qpos_list])
        dof_pos = np.array([qpos[7:] for qpos in qpos_list])
        local_body_pos = None
        body_names = None

        motion_data = {
            "fps": aligned_fps,
            "root_pos": root_pos,
            "root_rot": root_rot,
            "dof_pos": dof_pos,
            "local_body_pos": local_body_pos,
            "link_body_list": body_names,
        }
        with open(args.save_path, "wb") as f:
            pickle.dump(motion_data, f)
        print(f"Saved to {args.save_path}")



    if args.render:
        # FPS measurement variables
        fps_counter = 0
        fps_start_time = time.time()
        fps_display_interval = 2.0  # Display FPS every 2 seconds
        print(f"mocap_frame_rate: {tgt_fps}")

        # Start the viewer
        i = display_start

        last_paused_frame = -1  # 用于暂停状态下只打印一次
        frame_control = {"step": 0}  # -1表示上一帧, 1表示下一帧

        while i <= display_end:
            # if args.loop:
            #     i = (i + 1) % len(display_end - display_start)
            # else:
            #     i += 1
            #     if i >= len(smplx_data_frames):
            #         break

            # FPS measurement
            fps_counter += 1
            current_time = time.time()
            frame_control = robot_motion_viewer.frame_control
            if current_time - fps_start_time >= fps_display_interval:
                actual_fps = fps_counter / (current_time - fps_start_time)
                print(f"Actual rendering FPS: {actual_fps:.2f}")
                fps_counter = 0
                fps_start_time = current_time

            qpos = qpos_list[i - display_start]

            if robot_motion_viewer.reset_requested:
                i = display_start
                robot_motion_viewer.reset_requested = False
                continue

            if robot_motion_viewer.paused:
                if i != last_paused_frame:
                    print("当前为第", i, "帧，暂停中...")
                    last_paused_frame = i

                # 处理帧步进
                if frame_control["step"] != 0:
                    i = max(display_start, min(display_end, i + frame_control["step"]))

                    frame_control["step"] = 0
                    last_paused_frame = -1

                    # ⬇️ 获取当前帧数据，重定向并渲染一次
                    qpos = qpos_list[i - display_start]
                    human_motion_data = human_motion_data_list[i - display_start]

                    robot_motion_viewer.step(
                        root_pos=qpos[:3],
                        root_rot=qpos[3:7],
                        dof_pos=qpos[7:],
                        human_motion_data=human_motion_data,
                        rate_limit=args.rate_limit,  # ⬅️不需要 sleep 限速
                    )

                robot_motion_viewer.viewer.sync()
                time.sleep(0.01)
                continue
            else:
                last_paused_frame = -1  # 触发再次打印帧号

            # visualize
            qpos = qpos_list[i - display_start]
            human_motion_data = human_motion_data_list[i - display_start]

            # visualize
            robot_motion_viewer.step(
                root_pos=qpos[:3],
                root_rot=qpos[3:7],
                dof_pos=qpos[7:],
                human_motion_data=human_motion_data,
                # human_motion_data=smplx_data,
                human_pos_offset=np.array([0.0, 0.0, 0.0]),
                show_human_body_name=False,
                rate_limit=args.rate_limit,
            )

            i += 1
            if i > display_end:
                i = display_start  # ✅ 循环回到起始帧

    robot_motion_viewer.close()
