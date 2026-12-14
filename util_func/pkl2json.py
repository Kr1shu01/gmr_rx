import joblib
import numpy as np
import json
from scipy.spatial.transform import Rotation as R

# 计算线速度的函数
def compute_linear_velocity_local(root_pos: np.ndarray, root_rot: np.ndarray, fps: int) -> np.ndarray:
    dt = 1.0 / fps
    world_vel = np.zeros_like(root_pos)
    world_vel[1:] = (root_pos[1:] - root_pos[:-1]) / dt
    world_vel[0] = world_vel[1]

    linear_vel_local = []
    for i in range(len(root_rot)):
        r = R.from_quat(root_rot[i])  # xyzw
        vel_local = r.inv().apply(world_vel[i])
        linear_vel_local.append(vel_local)

    return np.array(linear_vel_local)

# 计算角速度的函数
def compute_angular_velocity_local(root_rot: np.ndarray, fps: int) -> np.ndarray:
    dt = 1.0 / fps
    angular_vel_local = [np.zeros(3)]

    for i in range(1, len(root_rot)):
        q_prev = R.from_quat(root_rot[i - 1])
        q_curr = R.from_quat(root_rot[i])
        q_delta = q_prev.inv() * q_curr
        rotvec = q_delta.as_rotvec() / dt
        angular_vel_local.append(rotvec)

    return np.array(angular_vel_local)

# 计算关节速度的函数
def compute_joint_velocities(dof_pos: np.ndarray, fps: int) -> np.ndarray:
    dt = 1.0 / fps
    joint_vel = np.zeros_like(dof_pos)
    joint_vel[1:] = (dof_pos[1:] - dof_pos[:-1]) / dt
    joint_vel[0] = joint_vel[1]  # 第一帧用第二帧的值补充
    return joint_vel

# 计算 tar_toe_pos_local 的速度
def compute_tar_toe_velocities(tar_toe_pos_local: np.ndarray, fps: int) -> np.ndarray:
    dt = 1.0 / fps
    tar_toe_vel_local = np.zeros_like(tar_toe_pos_local)
    tar_toe_vel_local[1:] = (tar_toe_pos_local[1:] - tar_toe_pos_local[:-1]) / dt
    tar_toe_vel_local[0] = tar_toe_vel_local[1]  # 第一帧用第二帧的值补充

    return tar_toe_vel_local

# 转换 pkl 数据并保存为 JSON
def convert_pkl_to_json(pkl_file_path: str, json_file_path: str):
    # 从 pkl 文件中加载数据
    motion_data = joblib.load(pkl_file_path)

    # 从数据中提取各项信息
    motion_fps = motion_data['fps']
    root_pos = motion_data['root_pos']
    root_rot = motion_data['root_rot']
    dof_pos = motion_data['dof_pos']
    local_toe_pos = motion_data['local_toe_pos']
    local_tar_pos = motion_data['local_tar_pos']
    joint_list = motion_data['joint_list']
    print("joint_list:", joint_list)

    # 计算需要的速度数据
    linear_vel = compute_linear_velocity_local(root_pos, root_rot, motion_fps)
    angular_vel = compute_angular_velocity_local(root_rot, motion_fps)
    joint_vel = compute_joint_velocities(dof_pos, motion_fps)
    
    # 计算 tar_toe_pos_local 和 tar_toe_vel_local
    tar_toe_pos_local = np.concatenate([local_toe_pos, local_tar_pos], axis=1)
    tar_toe_vel_local = compute_tar_toe_velocities(tar_toe_pos_local, motion_fps)

    # 创建 JSON 数据结构
    json_data = {
        "LoopMode": "Wrap",
        "FrameDuration": 1.0 / motion_fps,
        "EnableCycleOffsetPosition": True,
        "EnableCycleOffsetRotation": True,
        "MotionWeight": 1,
        "Frames": [],
        "Layouts": {
            "TarToeOrder": [
                "left_ankle_roll_Link",
                "right_ankle_roll_Link",
                "link_arm_l_05",
                "link_arm_r_05"
            ],
            "ArmPosLocalLayout": [
                "Lx", "Ly", "Lz", "Rx", "Ry", "Rz"
            ],
            "ArmVelLocalLayout": [
                "Lvx", "Lvy", "Lvz", "Rvx", "Rvy", "Rvz"
            ]
        },
        "Columns": {
            "tar_toe_pos_local": {"start": 21, "size": 12},
            "root_lin_vel_local": {"start": 33, "size": 3},
            "root_ang_vel_local": {"start": 36, "size": 3},
            "joint_vel": {"start": 39, "size": 14},
            "tar_toe_vel_local": {"start": 53, "size": 12}
        }
    }

    # 构建每一帧的数据
    for i in range(len(root_pos)):
        frame = np.concatenate([
            root_pos[i],  # root_pos 3
            root_rot[i],  # root_rot 4
            dof_pos[i],  # joint_pos 14
            tar_toe_pos_local[i],  # tar_toe_pos_local
            linear_vel[i],  # root_lin_vel_local
            angular_vel[i],  # root_ang_vel_local
            joint_vel[i],  # joint_vel
            tar_toe_vel_local[i]  # tar_toe_vel_local
        ])

        json_data["Frames"].append(frame.tolist())

    # 将 JSON 数据保存到文件
    with open(json_file_path, 'w') as json_file:
        json.dump(json_data, json_file, indent=2)

# 示例使用
pkl_file_path = '/home/user/Humanoid Project/GMR/dataset/lite_dataset/pkl/run_3.pkl'
json_file_path = '/home/user/Humanoid Project/GMR/dataset/lite_dataset/json/run_3.json'
convert_pkl_to_json(pkl_file_path, json_file_path)
