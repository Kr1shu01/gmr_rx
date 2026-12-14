# convert.py
import numpy as np
import joblib
import argparse
from pathlib import Path
from typing import Iterable, Tuple
from scipy.spatial.transform import Rotation as R

def quat_to_rpy(quat_xyzw):
    r = R.from_quat(quat_xyzw)
    return r.as_euler('xyz', degrees=False)

def compute_linear_velocity_local(root_pos: np.ndarray, root_rot: np.ndarray, fps: int) -> np.ndarray:
    """
    计算 base_link 坐标系下的线速度。
    """
    dt = 1.0 / fps
    world_vel = np.zeros_like(root_pos)
    world_vel[1:] = (root_pos[1:] - root_pos[:-1]) / dt
    world_vel[0] = world_vel[1]

    linear_vel_local = []
    for i in range(len(root_rot)):
        r = R.from_quat(root_rot[i])      # xyzw
        vel_local = r.inv().apply(world_vel[i])
        linear_vel_local.append(vel_local)

    return np.array(linear_vel_local)

def compute_angular_velocity_local(root_rot: np.ndarray, fps: int) -> np.ndarray:
    """
    使用四元数差分计算 base_link 坐标系下的角速度。
    """
    dt = 1.0 / fps
    angular_vel_local = [np.zeros(3)]

    for i in range(1, len(root_rot)):
        q_prev = R.from_quat(root_rot[i - 1])
        q_curr = R.from_quat(root_rot[i])
        q_delta = q_prev.inv() * q_curr  # 当前相对前一帧的旋转
        rotvec = q_delta.as_rotvec() / dt
        angular_vel_local.append(rotvec)

    return np.array(angular_vel_local)

def compute_projected_gravity(root_rot: np.ndarray) -> np.ndarray:
    """
    计算每一帧中重力在 base_link 坐标系下的投影向量。
    """
    g_world = np.array([0.0, 0.0, -1.0])
    projected_gravity = []

    for quat_xyzw in root_rot:
        r = R.from_quat(quat_xyzw)
        g_local = r.inv().apply(g_world)  # 转换为 base_link 坐标系下的向量
        projected_gravity.append(g_local)

    return np.array(projected_gravity)

def compute_joint_velocities(dof_pos: np.ndarray, fps: int) -> np.ndarray:
    """
    计算关节速度，使用一阶差分除以时间间隔。
    """
    dt = 1.0 / fps
    joint_vel = np.zeros_like(dof_pos)
    joint_vel[1:] = (dof_pos[1:] - dof_pos[:-1]) / dt
    joint_vel[0] = joint_vel[1]  # 第一帧用第二帧补
    return joint_vel

def convert_single(pkl_path: Path, out_path: Path) -> Tuple[int, Path]:
    """
    将单个 pkl 转 txt。返回 (帧数, 输出路径)。
    """
    data = joblib.load(pkl_path)
    fps = int(data.get('fps', 30))

    root_pos = np.array(data['root_pos'][1:])              # [N, 3]
    root_rot = np.array(data['root_rot'][1:])              # [N, 4]
    joint_pos = np.array(data['dof_pos'][1:])              # [N, 22]
    toe_pos = np.array(data['local_toe_pos'][1:])          # [N, 6]
    toe_rot = np.array(data['local_toe_rot'][1:])          # [N, 8]
    joint_list = data.get('joint_list', [f'joint_{i}' for i in range(joint_pos.shape[1])])  # fallback

    # 使用真实 fps
    linear_vel = compute_linear_velocity_local(root_pos, root_rot, fps=fps)
    angular_vel = compute_angular_velocity_local(root_rot, fps=fps)
    projected_gravity = compute_projected_gravity(root_rot)           # (N, 3)
    joint_vel = compute_joint_velocities(joint_pos, fps=fps)          # (N, 22)
    base_height = root_pos[:, 2:3]

    toe_rpy = []
    for i in range(len(toe_rot)):
        left_q = toe_rot[i][:4]
        right_q = toe_rot[i][4:]
        left_rpy = quat_to_rpy(left_q)
        right_rpy = quat_to_rpy(right_q)
        toe_rpy.append(np.concatenate([left_rpy, right_rpy]))
    toe_rpy = np.array(toe_rpy)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        # 写入注释行
        f.write("# root_pos(3), root_rot(4), joint_positions(22), toe_pos_local(6), linear_vel(3), angular_vel(3), joint_vel(22), projected_gravity(3), base_height(1), toe_rpy_local(6)\n")
        f.write("# joint_names: " + ', '.join(joint_list) + "\n")
        f.write(f"# fps: {fps}\n")

        for i in range(len(root_pos)):
            row = np.concatenate([
                root_pos[i],          # 3
                root_rot[i],          # 4
                joint_pos[i],         # 22
                toe_pos[i],           # 6
                linear_vel[i],        # 3
                angular_vel[i],       # 3
                joint_vel[i],         # 22
                projected_gravity[i], # 3
                base_height[i],       # 1
                toe_rpy[i],           # 6
            ])
            row_str = ', '.join(f"{x:.6f}" for x in row.tolist())
            f.write(row_str + '\n')

    return len(root_pos), out_path

def iter_pkls_in_dir(pkl_dir: Path, recursive: bool) -> Iterable[Path]:
    pattern = "**/*.pkl" if recursive else "*.pkl"
    yield from pkl_dir.glob(pattern)

def main():
    parser = argparse.ArgumentParser(description="将 pkl 转为 txt（支持单文件或整目录遍历）")
    # 单文件模式
    parser.add_argument('--pkl', help='输入的 .pkl 文件路径（单文件模式）')
    parser.add_argument('--out', help='输出的 .txt 文件路径（单文件模式）')
    # 目录模式
    parser.add_argument('--pkl_dir', help='输入 .pkl 文件所在文件夹（目录模式）')
    parser.add_argument('--out_dir', help='输出 .txt 文件保存文件夹（目录模式）')
    parser.add_argument('--recursive', action='store_true', help='递归遍历子目录（目录模式）')

    args = parser.parse_args()

    # 模式判断
    single_mode = args.pkl is not None and args.out is not None
    dir_mode = args.pkl_dir is not None and args.out_dir is not None

    if not (single_mode or dir_mode):
        raise SystemExit("请使用单文件模式(--pkl --out) 或 目录模式(--pkl_dir --out_dir [--recursive])")

    if single_mode:
        pkl_path = Path(args.pkl)
        out_path = Path(args.out)
        n, outp = convert_single(pkl_path, out_path)
        print(f"✅ 写入完成（单文件），共 {n} 帧，保存至 {outp}")
        return

    # 目录模式
    pkl_dir = Path(args.pkl_dir)
    out_dir = Path(args.out_dir)
    pkls = list(iter_pkls_in_dir(pkl_dir, args.recursive))

    if not pkls:
        raise SystemExit("未在指定目录中找到任何 .pkl 文件。")

    total_files = 0
    total_frames = 0
    for p in pkls:
        # 生成对应的输出路径（保持相对层级）
        rel = p.relative_to(pkl_dir) if p.is_relative_to(pkl_dir) else p.name
        rel_txt = Path(rel).with_suffix(".txt")
        out_path = out_dir / rel_txt

        try:
            n, outp = convert_single(p, out_path)
            print(f"✅ {p} -> {outp}（{n} 帧）")
            total_files += 1
            total_frames += n
        except KeyError as e:
            print(f"❌ 跳过 {p}：缺少关键字段 {e}")
        except Exception as e:
            print(f"❌ 跳过 {p}：{e}")

    print(f"\n🎉 完成！成功转换 {total_files} 个文件，共 {total_frames} 帧。输出目录：{out_dir}")

if __name__ == '__main__':
    main()
