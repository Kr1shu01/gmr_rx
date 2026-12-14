import argparse
import pathlib
import time
import glfw
import mujoco as mj
from scipy.spatial.transform import Rotation as R
from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting import RobotMotionViewer
from general_motion_retargeting.utils.yuhanbvh import load_yuhanbvh_file
from rich import print
from tqdm import tqdm
import os
import numpy as np




def get_relative_pose(target_body_name):
    base_id = robot_motion_viewer.model.body(robot_motion_viewer.robot_base).id
    target_id = robot_motion_viewer.model.body(target_body_name).id

    base_pos = robot_motion_viewer.data.xpos[base_id]
    base_quat = robot_motion_viewer.data.xquat[base_id]
    target_pos = robot_motion_viewer.data.xpos[target_id]
    target_quat = robot_motion_viewer.data.xquat[target_id]

    rel_pos = target_pos - base_pos

    base_rot = R.from_quat(base_quat[[1,2,3,0]])  # wxyz -> xyzw
    target_rot = R.from_quat(target_quat[[1,2,3,0]])
    rel_rot = target_rot * base_rot.inv()
    rel_rot_quat = rel_rot.as_quat()  # xyzw

    return rel_pos, rel_rot_quat



if __name__ == "__main__":
    HERE = pathlib.Path(__file__).parent

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--bvh_file",
        help="BVH motion file to load.",
        required=True,
        type=str,
    )

    parser.add_argument(
        "--robot",
        choices=[
            "unitree_g1",
            "unitree_g1_with_hands",
            "booster_t1",
            "stanford_toddy",
            "fourier_n1",
            "engineai_pm01",
            "v3",
            "v3_bvh",
            "miniloong",
            "miniloong_bvh",
            "lite",
            "lite_r",
            "linglong",
            "linglong_xsens",
            "linglong2",
            "linglong2_xsens",
        ],
        default="unitree_g1",
    )

    parser.add_argument(
        "--record_video",
        action="store_true",
        default=False,
    )

    parser.add_argument(
        "--video_path",
        type=str,
        default="videos/example.mp4",
    )

    parser.add_argument(
        "--rate_limit",
        action="store_true",
        default=False,
    )

    parser.add_argument(
        "--save_path",
        default=None,
        help="Path to save the robot motion.",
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
        if save_dir:  # Only create directory if it's not empty
            os.makedirs(save_dir, exist_ok=True)
        qpos_list = []

    # Load LAFAN1 trajectory
    lafan1_data_frames, actual_human_height = load_yuhanbvh_file(args.bvh_file, args.robot)
    total_frames = len(lafan1_data_frames)

    # 若未指定则默认全序列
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
    retargeter = GMR(
        src_human="bvh",
        tgt_robot=args.robot,
        actual_human_height=actual_human_height,
    )

    motion_fps = 40

    # Step 1: Retarget once and collect qpos_list

    qpos_list = []
    human_motion_data_list = []  # 新增

    print(f"开始预处理 BVH → Robot motion 数据（帧 {start_frame} 到 {end_frame}）...")
    for idx in tqdm(range(start_frame, end_frame + 1), desc="Retargeting"):
        smplx_data = lafan1_data_frames[idx]
        qpos = retargeter.retarget(smplx_data)
        qpos_list.append(qpos)
        # 保存对应帧的坐标系数据（用于 draw_frame）
        human_motion_data_list.append(retargeter.scaled_human_data.copy())

    robot_motion_viewer = RobotMotionViewer(
        robot_type=args.robot,
        motion_fps=motion_fps,
        transparent_robot=0,
        record_video=args.record_video,
        video_path=args.video_path,
        # video_width=2080,
        # video_height=1170
    )

    
    # ========== 独立保存逻辑（不受显示影响） ==========
    if args.save_path is not None:
        print(f"预处理保存用 motion 数据（帧 {start_frame} 到 {end_frame}）...")
        qpos_list = []
        local_toe_pos_list = []
        local_toe_rot_list = []
        local_tar_pos_list = []
        local_tar_rot_list = []
        joint_velocity_list = []
        base_linvel_list = []
        base_angvel_list = []

        for idx in tqdm(range(start_frame, end_frame + 1), desc="Saving Qpos"):
            smplx_data = lafan1_data_frames[idx]
            qpos = retargeter.retarget(smplx_data)
            qpos_list.append(qpos)
            
            # 设置 qpos 到 viewer 的 model 中
            robot_motion_viewer.data.qpos[:3] = qpos[:3]
            robot_motion_viewer.data.qpos[3:7] = qpos[3:7]
            robot_motion_viewer.data.qpos[7:] = qpos[7:]
            mj.mj_forward(robot_motion_viewer.model, robot_motion_viewer.data)
            
            # ===== 计算 toe 相对位姿 =====
            left_toe_pos, left_toe_rot = get_relative_pose("left_ankle_roll_link")
            right_toe_pos, right_toe_rot = get_relative_pose("right_ankle_roll_link")
            local_toe_pos_list.append(np.concatenate([left_toe_pos, right_toe_pos]))   # shape (6,)
            local_toe_rot_list.append(np.concatenate([left_toe_rot, right_toe_rot]))   # shape (8,)

            # ==== 计算 tar 相对位姿 ====
            # left_tar_pos, left_tar_rot = get_relative_pose("arm_l_03_link")
            # right_tar_pos, right_tar_rot = get_relative_pose("arm_r_03_link")
            left_tar_pos, left_tar_rot = get_relative_pose("left_wrist_yaw_link")
            right_tar_pos, right_tar_rot = get_relative_pose("right_wrist_yaw_link")
            local_tar_pos_list.append(np.concatenate([left_tar_pos, right_tar_pos]))   # shape (6,)
            local_tar_rot_list.append(np.concatenate([left_tar_rot, right_tar_rot]))   # shape (8,)

    if args.save_path is not None:
        import joblib

        root_pos = np.array([qpos[:3] for qpos in qpos_list])
        # save from wxyz to xyzw
        root_rot = np.array([qpos[3:7][[1, 2, 3, 0]] for qpos in qpos_list])
        dof_pos = np.array([qpos[7:] for qpos in qpos_list])
        local_toe_pos = np.array(local_toe_pos_list)
        local_toe_rot = np.array([local_toe_rot[[1, 2, 3, 0, 5, 6, 7, 4]] for local_toe_rot in local_toe_rot_list])
        local_tar_pos = np.array(local_tar_pos_list)

        local_body_pos = None
        body_names = None
        joint_names = [
        mj.mj_id2name(robot_motion_viewer.model, mj.mjtObj.mjOBJ_JOINT, i)
        for i in range(robot_motion_viewer.model.njnt)
        ]

        motion_data = {
            "fps": motion_fps,
            "root_pos": root_pos,
            "root_rot": root_rot,
            "dof_pos": dof_pos,
            "local_toe_pos": local_toe_pos,
            "local_tar_pos": local_tar_pos,
            "joint_list": joint_names
        }
        joblib.dump(motion_data, args.save_path)
        
        print(f"Saved to {args.save_path}")

    if args.render:
        # FPS measurement variables
        fps_counter = 0
        fps_start_time = time.time()
        fps_display_interval = 2.0  # Display FPS every 2 seconds

        print(f"mocap_frame_rate: {motion_fps}")

        # Create tqdm progress bar for the total number of frames
        # pbar = tqdm(total=(display_end - display_start), desc="Retargeting")

        # Start the viewer
        i = display_start

        last_paused_frame = -1  # 用于暂停状态下只打印一次
        frame_control = {"step": 0}  # -1表示上一帧, 1表示下一帧

        while i <= display_end:

            # FPS measurement
            fps_counter += 1
            current_time = time.time()
            frame_control = robot_motion_viewer.frame_control

            if current_time - fps_start_time >= fps_display_interval:
                actual_fps = fps_counter / (current_time - fps_start_time)
                # print(f"Actual rendering FPS: {actual_fps:.2f}")
                fps_counter = 0
                fps_start_time = current_time

            # Update progress bar
            # pbar.update(1)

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

                    #  获取当前帧数据，重定向并渲染一次
                    qpos = qpos_list[i - display_start]
                    human_motion_data = human_motion_data_list[i - display_start]
                    
                    robot_motion_viewer.step(
                        root_pos=qpos[:3],
                        root_rot=qpos[3:7],
                        dof_pos=qpos[7:],
                        human_motion_data=human_motion_data,
                        rate_limit=False,  # 不需要 sleep 限速
                    )

                robot_motion_viewer.viewer.sync()
                time.sleep(0.01)
                continue
            else:
                last_paused_frame = -1  # 触发再次打印帧号

            # visualize
            qpos = qpos_list[i - display_start]
            human_motion_data = human_motion_data_list[i - display_start]
            
            robot_motion_viewer.step(
                root_pos=qpos[:3],
                root_rot=qpos[3:7],
                dof_pos=qpos[7:],
                human_motion_data=human_motion_data,
                rate_limit=args.rate_limit,
                # human_pos_offset=np.array([0.0, 0.0, 0.0])
            )

            i += 1
            if i > display_end:
                i = display_start  #  循环回到起始帧


    # Close progress bar
    # pbar.close()

    robot_motion_viewer.close()
