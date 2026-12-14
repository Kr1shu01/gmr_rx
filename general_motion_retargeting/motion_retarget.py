import mink
import mujoco as mj
import numpy as np
import json
from scipy.spatial.transform import Rotation as R
from .params import ROBOT_XML_DICT, IK_CONFIG_DICT
from rich import print


class GeneralMotionRetargeting:
    """General Motion Retargeting (GMR)."""

    def __init__(
        self,
        src_human: str,
        tgt_robot: str,
        actual_human_height: float = None,
        solver: str = "daqp",  # change from "quadprog" to "daqp". # IK QP求解器
        damping: float = 5e-1,  # change from 1e-1 to 1e-2. # LM 阻尼系数
        verbose: bool = False,
        use_velocity_limit: bool = False,
    ) -> None:

        # 加载机器人模型
        self.xml_file = str(ROBOT_XML_DICT[tgt_robot])
        if verbose:
            print("Use robot model: ", self.xml_file)
        self.model = mj.MjModel.from_xml_path(self.xml_file)

        # 加载 IK 配置
        with open(IK_CONFIG_DICT[src_human][tgt_robot]) as f:
            ik_config = json.load(f)
        if verbose:
            print("Use IK config: ", IK_CONFIG_DICT[src_human][tgt_robot])

        # 依照实际身高进行全局尺度匹配
        if actual_human_height is not None:
            ratio = actual_human_height / ik_config["human_height_assumption"]
        else:
            ratio = 1.0

        # 按照比例缩放每个 body 的尺寸
        for key in ik_config["human_scale_table"].keys():
            ik_config["human_scale_table"][key] = (
                ik_config["human_scale_table"][key] * ratio
            )

        # 从 IK 配置中提取出关键字段
        self.ik_match_table1 = ik_config["ik_match_table1"]
        self.ik_match_table2 = ik_config["ik_match_table2"]
        self.human_root_name = ik_config["human_root_name"]
        self.robot_root_name = ik_config["robot_root_name"]
        self.use_ik_match_table1 = ik_config["use_ik_match_table1"]
        self.use_ik_match_table2 = ik_config["use_ik_match_table2"]
        self.human_scale_table = ik_config["human_scale_table"]
        self.ground = ik_config["ground_height"] * np.array([0, 0, 1])

        # IK 迭代次数上限
        self.max_iter = 10

        # IK 求解相关参数
        self.solver = solver
        self.damping = damping

        self.human_body_to_task1 = {}
        self.human_body_to_task2 = {}
        self.pos_offsets1 = {}
        self.rot_offsets1 = {}
        self.pos_offsets2 = {}
        self.rot_offsets2 = {}

        self.task_errors1 = {}
        self.task_errors2 = {}

        self.ik_limits = [mink.ConfigurationLimit(self.model)]
        if use_velocity_limit:
            VELOCITY_LIMITS = {k: 3*np.pi for k in self.robot_motor_names.keys()}
            self.ik_limits.append(mink.VelocityLimit(self.model, VELOCITY_LIMITS)) 
        
        # 初始化 Mink 配置与任务
        self.setup_retarget_configuration()
        
        self.ground_offset = 0.0

    def setup_retarget_configuration(self):
        """
        根据机器人模型构造 Mink Configuration, 并依据映射表创建两阶段 FrameTask
        """
        self.configuration = mink.Configuration(self.model)

        self.tasks1 = []
        self.tasks2 = []

        # 一阶段： 粗配准
        for frame_name, entry in self.ik_match_table1.items():
            body_name, pos_weight, rot_weight, pos_offset, rot_offset = entry
            if pos_weight != 0 or rot_weight != 0:
                task = mink.FrameTask(
                    frame_name=frame_name,
                    frame_type="body",  # 以Mujoco Body为参照系
                    position_cost=pos_weight,  # 位置误差权重
                    orientation_cost=rot_weight,  # 姿态误差权重
                    lm_damping=1,  # LM 阻尼
                )
                # 人体 body —> 对应的任务对象
                self.human_body_to_task1[body_name] = task
                # 位置偏置： 减去“地面高度”向量，将脚等部位基于地面做对齐
                self.pos_offsets1[body_name] = np.array(pos_offset) - self.ground

                # 旋转偏置： 显式声明四元数为 wxyz
                self.rot_offsets1[body_name] = R.from_quat(
                    rot_offset, scalar_first=True
                )
                rot = self.rot_offsets1[body_name]
                euler_angles = rot.as_euler(
                    "xyz", degrees=True
                )  # 这里 'xyz' 是旋转顺序，degrees=True 表示角度为度数
                # print(f"body_names: {body_name} euler_angles, X Y Z {euler_angles}")
                # print(f"rot:\n{rot.as_matrix()}")
                self.tasks1.append(task)
                self.task_errors1[task] = []
        for frame_name, entry in self.ik_match_table2.items():
            body_name, pos_weight, rot_weight, pos_offset, rot_offset = entry
            if pos_weight != 0 or rot_weight != 0:
                task = mink.FrameTask(
                    frame_name=frame_name,
                    frame_type="body",
                    position_cost=pos_weight,
                    orientation_cost=rot_weight,
                    lm_damping=1,
                )
                self.human_body_to_task2[body_name] = task
                self.pos_offsets2[body_name] = np.array(pos_offset) - self.ground
                self.rot_offsets2[body_name] = R.from_quat(
                    rot_offset, scalar_first=True
                )
                self.tasks2.append(task)
                self.task_errors2[task] = []

    def update_targets(self, human_data, offset_to_ground=False):
        """
        将人体逐帧数据缩放/偏置后,写入FrameTask的目标
        human_data : Dict[str. Turple[pos(3,), quat(4,)]
        """
        # 类型/尺度预处理
        human_data = self.to_numpy(human_data)
        human_data = self.scale_human_data(
            human_data, self.human_root_name, self.human_scale_table
        )
        human_data = self.offset_human_data(
            human_data, self.pos_offsets1, self.rot_offsets1
        )
        human_data = self.apply_ground_offset(human_data)
        if offset_to_ground:
            human_data = self.offset_human_data_to_ground(human_data)
        self.scaled_human_data = human_data

        # 写入阶段一任务目标
        if self.use_ik_match_table1:
            for body_name in self.human_body_to_task1.keys():
                task = self.human_body_to_task1[body_name]
                pos, rot = human_data[body_name]
                task.set_target(
                    mink.SE3.from_rotation_and_translation(mink.SO3(rot), pos)
                )
                euler_angles = R.from_quat(rot).as_euler("xyz", degrees=True)
        if self.use_ik_match_table2:
            for body_name in self.human_body_to_task2.keys():
                task = self.human_body_to_task2[body_name]
                pos, rot = human_data[body_name]
                task.set_target(
                    mink.SE3.from_rotation_and_translation(mink.SO3(rot), pos)
                )

    def retarget(self, human_data, offset_to_ground=False):
        """
        重定向主入口： 更新目标 ——> 分阶段 IK ——> 返回当前 qpos
        """
        # 写入任务目标
        self.update_targets(human_data, offset_to_ground)

        if self.use_ik_match_table1:
            # 阶段一 IK
            curr_error = self.error1()
            dt = self.configuration.model.opt.timestep
            vel1 = mink.solve_ik(
                self.configuration, self.tasks1, dt, self.solver, self.damping
            )
            self.configuration.integrate_inplace(vel1, dt)
            next_error = self.error1()

            # 若误差显著下降则继续迭代，直到下降不足阈值或到达上限
            num_iter = 0
            while curr_error - next_error > 0.001 and num_iter < self.max_iter:
                curr_error = next_error
                dt = self.configuration.model.opt.timestep
                vel1 = mink.solve_ik(
                    self.configuration, self.tasks1, dt, self.solver, self.damping, self.ik_limits
                )
                self.configuration.integrate_inplace(vel1, dt)
                next_error = self.error1()
                num_iter += 1
        qpos = self.configuration.data.qpos

        if self.use_ik_match_table2:
            # 阶段二 IK
            curr_error = self.error2()
            dt = self.configuration.model.opt.timestep
            vel2 = mink.solve_ik(
                self.configuration, self.tasks2, dt, self.solver, self.damping, self.ik_limits
            )
            self.configuration.integrate_inplace(vel2, dt)
            next_error = self.error2()
            num_iter = 0
            while curr_error - next_error > 0.001 and num_iter < self.max_iter:
                curr_error = next_error
                # Solve the IK problem with the second task
                dt = self.configuration.model.opt.timestep
                vel2 = mink.solve_ik(
                    self.configuration, self.tasks2, dt, self.solver, self.damping, self.ik_limits
                )
                self.configuration.integrate_inplace(vel2, dt)

                next_error = self.error2()
                num_iter += 1

        return self.configuration.data.qpos.copy()

    def error1(self):
        """阶段一任务的总误差 L2 范数"""
        return np.linalg.norm(
            np.concatenate(
                [task.compute_error(self.configuration) for task in self.tasks1]
            )
        )

    def error2(self):
        """阶段二任务的总误差 L2 范数"""
        return np.linalg.norm(
            np.concatenate(
                [task.compute_error(self.configuration) for task in self.tasks2]
            )
        )

    def to_numpy(self, human_data):
        # 把 'human_data' 中的位置/四元数转为 np.ndarray
        for body_name in human_data.keys():
            human_data[body_name] = [
                np.asarray(human_data[body_name][0]),
                np.asarray(human_data[body_name][1]),
            ]
        return human_data

    def scale_human_data(self, human_data, human_root_name, human_scale_table):

        human_data_local = {}
        root_pos, root_quat = human_data[human_root_name]

        # scale root
        scaled_root_pos = human_scale_table[human_root_name] * root_pos

        # scale other body parts in local frame
        for body_name in human_data.keys():
            if body_name not in human_scale_table:
                continue
            if body_name == human_root_name:
                continue
            else:
                # transform to local frame (only position)
                human_data_local[body_name] = (
                    human_data[body_name][0] - root_pos
                ) * human_scale_table[body_name]

        # transform the human data back to the global frame
        human_data_global = {human_root_name: (scaled_root_pos, root_quat)}
        for body_name in human_data_local.keys():
            human_data_global[body_name] = (
                human_data_local[body_name] + scaled_root_pos,
                human_data[body_name][1],
            )

        return human_data_global

    def offset_human_data(self, human_data, pos_offsets, rot_offsets):
        """the pos offsets are applied in the local frame"""
        offset_human_data = {}
        for body_name in human_data.keys():
            pos, quat = human_data[body_name]
            offset_human_data[body_name] = [pos, quat]
            # apply rotation offset first
            updated_quat = (
                R.from_quat(quat, scalar_first=True) * rot_offsets[body_name]
            ).as_quat(scalar_first=True)
            r = R.from_quat(quat, scalar_first=True)
            euler = r.as_euler("ZYX", degrees=True)
            # print(f"{body_name} euler: ,{euler}")
            # import ipdb;ipdb.set_trace()
            offset_human_data[body_name][1] = updated_quat

            local_offset = pos_offsets[body_name]
            # compute the global position offset using the updated rotation
            global_pos_offset = R.from_quat(updated_quat, scalar_first=True).apply(
                local_offset
            )

            offset_human_data[body_name][0] = pos + global_pos_offset

        return offset_human_data

    def offset_human_data_to_ground(self, human_data):
        """find the lowest point of the human data and offset the human data to the ground"""
        offset_human_data = {}
        ground_offset = 0.1
        lowest_pos = np.inf

        for body_name in human_data.keys():
            # only consider the foot/Foot
            if "Foot" not in body_name and "foot" not in body_name:
                continue
            pos, quat = human_data[body_name]
            if pos[2] < lowest_pos:
                lowest_pos = pos[2]
                lowest_body_name = body_name
        for body_name in human_data.keys():
            pos, quat = human_data[body_name]
            offset_human_data[body_name] = [pos, quat]
            offset_human_data[body_name][0] = (
                pos - np.array([0, 0, lowest_pos]) + np.array([0, 0, ground_offset])
            )
        return offset_human_data

    def set_ground_offset(self, ground_offset):
        self.ground_offset = ground_offset

    def apply_ground_offset(self, human_data):
        for body_name in human_data.keys():
            pos, quat = human_data[body_name]
            human_data[body_name][0] = pos - np.array([0, 0, self.ground_offset])
        return human_data
