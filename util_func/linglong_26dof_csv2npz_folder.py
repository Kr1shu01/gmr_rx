"""
This script replays motions from ALL csv files in a folder (recursively)
and outputs them as npz files, using the same Linglong Isaac Lab pipeline
as `csv_to_npz_linglong.py`.

Example usage:

    python csv_to_npz_linglong_folder.py \
        --input_folder ./LAFAN \
        --input_fps 30 \
        --output_folder ./motions \
        --output_fps 50
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import os
import numpy as np

from isaaclab.app import AppLauncher

# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Replay motions from ALL csv files in a folder and output to npz files."
)

parser.add_argument(
    "--input_folder",
    type=str,
    required=True,
    help="Root folder that contains csv motion files (recursively).",
)
parser.add_argument(
    "--output_folder",
    type=str,
    required=True,
    help="Root folder to save npz motion files. Folder structure will mirror input_folder.",
)

parser.add_argument("--input_fps", type=int, default=30, help="The fps of the input motions.")
parser.add_argument(
    "--frame_range",
    nargs=2,
    type=int,
    metavar=("START", "END"),
    help=(
        "frame range: START END (both inclusive). The frame index starts from 1. "
        "If not provided, all frames will be loaded."
    ),
)
parser.add_argument(
    "--output_fps", type=int, default=50, help="The fps of the output motions."
)

# 保留 AppLauncher 的参数
AppLauncher.add_app_launcher_args(parser)

# parse args
args_cli = parser.parse_args()

if not hasattr(args_cli, "kit_args") or args_cli.kit_args in (None, ""):
    # 静音日志输出
    args_cli.kit_args = "--/log/level=error --/log/fileLogLevel=error --/log/outputStreamLevel=error"

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows (copied / adapted from csv_to_npz_linglong.py)."""

# -----------------------------------------------------------------------------
# Isaac Lab / Linglong imports
# -----------------------------------------------------------------------------
import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import axis_angle_from_quat, quat_conjugate, quat_mul, quat_slerp

from whole_body_tracking.robots.linglong import Linglong_CYLINDER_CFG


# -----------------------------------------------------------------------------
# Scene config (same as原始脚本)
# -----------------------------------------------------------------------------
@configclass
class ReplayMotionsSceneCfg(InteractiveSceneCfg):
    """Configuration for a replay motions scene."""

    # ground plane
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())

    # lights
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/"
            "kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )

    # articulation
    robot: ArticulationCfg = Linglong_CYLINDER_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot"
    )  # type: ignore


# -----------------------------------------------------------------------------
# Motion loader (保持与原脚本一致)
# -----------------------------------------------------------------------------
class MotionLoader:
    def __init__(
        self,
        motion_file: str,
        input_fps: int,
        output_fps: int,
        device: torch.device,
        frame_range: tuple[int, int] | None,
    ):
        self.motion_file = motion_file  # 输入的 CSV 文件路径
        self.input_fps = input_fps  # 输入动作帧率
        self.output_fps = output_fps  # 输出动作帧率
        self.input_dt = 1.0 / self.input_fps
        self.output_dt = 1.0 / self.output_fps
        self.current_idx = 0
        self.device = device
        self.frame_range = frame_range  # 指定加载某一段帧区间

        # 加载并处理动作
        self._load_motion()
        self._interpolate_motion()
        self._compute_velocities()

    def _load_motion(self):
        """Loads the motion from the csv file."""
        # 加载整个 CSV
        if self.frame_range is None:
            motion = torch.from_numpy(np.loadtxt(self.motion_file, delimiter=","))
        # 按帧区间加载指定范围
        else:
            motion = torch.from_numpy(
                np.loadtxt(
                    self.motion_file,
                    delimiter=",",
                    skiprows=self.frame_range[0] - 1,
                    max_rows=self.frame_range[1] - self.frame_range[0] + 1,
                )
            )
        # 转为 float32 并放到指定 device
        motion = motion.to(torch.float32).to(self.device)

        # 前三列为基座位置
        self.motion_base_poss_input = motion[:, :3]

        # 后四列为四元数旋转(xyzw) --> 转换为(wxyz)
        self.motion_base_rots_input = motion[:, 3:7]
        self.motion_base_rots_input = self.motion_base_rots_input[:, [3, 0, 1, 2]]  # convert to wxyz

        # 余下的为机器人各关节角度
        self.motion_dof_poss_input = motion[:, 7:]

        # 统计输入帧数与时长
        self.input_frames = motion.shape[0]
        self.duration = (self.input_frames - 1) * self.input_dt
        print(
            f"Motion loaded ({self.motion_file}), duration: {self.duration} sec, "
            f"frames: {self.input_frames}"
        )

    def _interpolate_motion(self):
        """Interpolates the motion to the output fps."""
        times = torch.arange(0, self.duration, self.output_dt, device=self.device, dtype=torch.float32)
        self.output_frames = times.shape[0]

        # 找到每个输出帧在输入帧中的索引以及混合比例
        index_0, index_1, blend = self._compute_frame_blend(times)

        # 基座位置线性插值
        self.motion_base_poss = self._lerp(
            self.motion_base_poss_input[index_0],
            self.motion_base_poss_input[index_1],
            blend.unsqueeze(1),
        )

        # 基座旋转球面插值
        self.motion_base_rots = self._slerp(
            self.motion_base_rots_input[index_0],
            self.motion_base_rots_input[index_1],
            blend,
        )

        # 关节角度线性插值
        self.motion_dof_poss = self._lerp(
            self.motion_dof_poss_input[index_0],
            self.motion_dof_poss_input[index_1],
            blend.unsqueeze(1),
        )
        print(
            f"Motion interpolated, input frames: {self.input_frames}, input fps: {self.input_fps}, "
            f"output frames: {self.output_frames}, output fps: {self.output_fps}"
        )

    def _lerp(self, a: torch.Tensor, b: torch.Tensor, blend: torch.Tensor) -> torch.Tensor:
        """Linear interpolation between two tensors."""
        return a * (1 - blend) + b * blend

    def _slerp(self, a: torch.Tensor, b: torch.Tensor, blend: torch.Tensor) -> torch.Tensor:
        """Spherical linear interpolation between two quaternions."""
        slerped_quats = torch.zeros_like(a)
        for i in range(a.shape[0]):
            slerped_quats[i] = quat_slerp(a[i], b[i], blend[i])  # type: ignore
        return slerped_quats

    def _compute_frame_blend(self, times: torch.Tensor) -> torch.Tensor:
        """Computes the frame blend for the motion."""
        phase = times / self.duration
        index_0 = (phase * (self.input_frames - 1)).floor().long()
        index_1 = torch.minimum(index_0 + 1, torch.tensor(self.input_frames - 1))
        blend = phase * (self.input_frames - 1) - index_0
        return index_0, index_1, blend  # type: ignore

    def _compute_velocities(self):
        """Computes the velocities of the motion."""
        # 基座线速度 = 位移梯度
        self.motion_base_lin_vels = torch.gradient(
            self.motion_base_poss, spacing=self.output_dt, dim=0
        )[0]
        # 关节速度
        self.motion_dof_vels = torch.gradient(
            self.motion_dof_poss, spacing=self.output_dt, dim=0
        )[0]
        # 基座角速度 (四元数 --> so(3))
        self.motion_base_ang_vels = self._so3_derivative(self.motion_base_rots, self.output_dt)


    def _so3_derivative(self, rotations: torch.Tensor, dt: float) -> torch.Tensor:
        """Computes the derivative of a sequence of SO3 rotations.

        Args:
            rotations: shape (B, 4).
            dt: time step.
        Returns:
            shape (B, 3).
        """
        q_prev, q_next = rotations[:-2], rotations[2:]
        q_rel = quat_mul(q_next, quat_conjugate(q_prev))  # shape (B−2, 4)

        omega = axis_angle_from_quat(q_rel) / (2.0 * dt)  # shape (B−2, 3)
        omega = torch.cat([omega[:1], omega, omega[-1:]], dim=0)  # repeat first and last sample
        return omega

    # 逐帧获取下一个动作状态
    def get_next_state(
        self,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Gets the next state of the motion."""
        state = (
            self.motion_base_poss[self.current_idx : self.current_idx + 1],
            self.motion_base_rots[self.current_idx : self.current_idx + 1],
            self.motion_base_lin_vels[self.current_idx : self.current_idx + 1],
            self.motion_base_ang_vels[self.current_idx : self.current_idx + 1],
            self.motion_dof_poss[self.current_idx : self.current_idx + 1],
            self.motion_dof_vels[self.current_idx : self.current_idx + 1],
        )
        self.current_idx += 1
        reset_flag = False
        if self.current_idx >= self.output_frames:
            self.current_idx = 0
            reset_flag = True
        return state, reset_flag  # type: ignore


# -----------------------------------------------------------------------------
# 单个 CSV -> NPZ 的模拟与保存（关键改动：output_path 由外部传入）
# -----------------------------------------------------------------------------
def run_simulator_for_file(
    sim: SimulationContext,
    scene: InteractiveScene,
    joint_names: list[str],
    input_file: str,
    output_path: str,
):
    """Runs the simulation loop for ONE csv file, and saves to output_path."""
    print(f"[INFO]: Processing csv: {input_file}")
    print(f"[INFO]: Will save to: {output_path}")

    # Load motion
    motion = MotionLoader(
        motion_file=input_file,
        input_fps=args_cli.input_fps,
        output_fps=args_cli.output_fps,
        device=sim.device,
        frame_range=tuple(args_cli.frame_range) if args_cli.frame_range is not None else None,
    )

    # Extract scene entities
    robot = scene["robot"]
    robot_joint_indexes = robot.find_joints(joint_names, preserve_order=True)[0]
    link_names = robot.data.body_names

    # # 打印一次 body 名字及其索引（可选，可注释掉）
    # print("=== body names (index -> name) ===")
    # for i, name in enumerate(link_names):
    #     print(i, name)

    num_dofs = robot.data.default_joint_pos.shape[1]
    # print("num_dofs:", num_dofs)
    isaac_sim_joint_names = [None] * num_dofs

    for name, idx in zip(joint_names, robot_joint_indexes):
        isaac_sim_joint_names[idx] = name

    # print("isaac_sim_joint_names:", isaac_sim_joint_names)

    # 数据日志，准备输出 npz
    log = {
        "fps": [args_cli.output_fps],
        "joint_pos": [],
        "joint_vel": [],
        "body_pos_w": [],
        "body_quat_w": [],
        "body_lin_vel_w": [],
        "body_ang_vel_w": [],
    }
    file_saved = False

    # 这里不再依赖 simulation_app.is_running()，而是只循环一遍完整 motion
    while not file_saved:
        (
            (
                motion_base_pos,
                motion_base_rot,
                motion_base_lin_vel,
                motion_base_ang_vel,
                motion_dof_pos,
                motion_dof_vel,
            ),
            reset_flag,
        ) = motion.get_next_state()  # type: ignore

        # 设置机器人根节点状态（位置、姿态、速度）
        root_states = robot.data.default_root_state.clone()
        root_states[:, :3] = motion_base_pos
        root_states[:, :2] += scene.env_origins[:, :2]
        root_states[:, 3:7] = motion_base_rot
        root_states[:, 7:10] = motion_base_lin_vel
        root_states[:, 10:] = motion_base_ang_vel
        robot.write_root_state_to_sim(root_states)

        # 设置机器人关节状态
        joint_pos = robot.data.default_joint_pos.clone()
        joint_vel = robot.data.default_joint_vel.clone()
        joint_pos[:, robot_joint_indexes] = motion_dof_pos
        joint_vel[:, robot_joint_indexes] = motion_dof_vel
        robot.write_joint_state_to_sim(joint_pos, joint_vel)

        # 只渲染，不做物理步进
        sim.render()
        scene.update(sim.get_physics_dt())

        # 相机跟随
        pos_lookat = root_states[0, :3].cpu().numpy()
        sim.set_camera_view(pos_lookat + np.array([2.0, 2.0, 0.5]), pos_lookat)

        # 日志数据记录
        log["joint_pos"].append(robot.data.joint_pos[0, :].cpu().numpy().copy())
        log["joint_vel"].append(robot.data.joint_vel[0, :].cpu().numpy().copy())
        log["body_pos_w"].append(robot.data.body_pos_w[0, :].cpu().numpy().copy())
        log["body_quat_w"].append(robot.data.body_quat_w[0, :].cpu().numpy().copy())
        log["body_lin_vel_w"].append(robot.data.body_lin_vel_w[0, :].cpu().numpy().copy())
        log["body_ang_vel_w"].append(robot.data.body_ang_vel_w[0, :].cpu().numpy().copy())

        # 当动作序列播放完毕时，保存 npz 文件到指定路径
        if reset_flag and not file_saved:
            file_saved = True
            for k in (
                "joint_pos",
                "joint_vel",
                "body_pos_w",
                "body_quat_w",
                "body_lin_vel_w",
                "body_ang_vel_w",
            ):
                log[k] = np.stack(log[k], axis=0)

            # 创建保存路径
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            np.savez(output_path, **log)
            print(f"[INFO]: Motion saved locally to: {output_path}")


# -----------------------------------------------------------------------------
# Main: 批量遍历 input_folder
# -----------------------------------------------------------------------------
def main():
    """Main function: set up simulator and batch-convert a folder."""

    # Load kit helper
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim_cfg.dt = 1.0 / args_cli.output_fps
    sim = SimulationContext(sim_cfg)

    # Design scene
    scene_cfg = ReplayMotionsSceneCfg(num_envs=1, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)

    # Reset simulation
    sim.reset()
    print("[INFO]: Setup complete...")

    # 收集所有 csv 文件（递归）
    csv_files: list[str] = []
    input_root = os.path.abspath(args_cli.input_folder)
    output_root = os.path.abspath(args_cli.output_folder)

    for root, _, files in os.walk(input_root):
        for fname in files:
            if fname.lower().endswith(".csv"):
                csv_files.append(os.path.join(root, fname))

    if not csv_files:
        print(f"[WARN]: No csv files found under folder: {input_root}")
        return

    csv_files.sort()
    print(f"[INFO]: Found {len(csv_files)} csv file(s).")
    total_files = len(csv_files)  # 新增：记录总文件数，方便后面打印进度


    joint_names = [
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

    # 逐个文件处理
    for idx, csv_path in enumerate(csv_files, start=1):  # 新增：带索引，方便打印进度
        rel_dir = os.path.relpath(os.path.dirname(csv_path), input_root)
        if rel_dir == ".":
            rel_dir = ""

        base_name = os.path.splitext(os.path.basename(csv_path))[0]

        if rel_dir:
            out_dir = os.path.join(output_root, rel_dir)
        else:
            out_dir = output_root

        out_path = os.path.join(out_dir, base_name + ".npz")

        # 新增：打印当前进度
        print(f"[INFO]: ({idx}/{total_files}) Processing: {csv_path}")

        run_simulator_for_file(
            sim=sim,
            scene=scene,
            joint_names=joint_names,
            input_file=csv_path,
            output_path=out_path,
        )



if __name__ == "__main__":
    main()
    simulation_app.close()
