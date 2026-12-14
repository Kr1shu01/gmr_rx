import numpy as np
from scipy.spatial.transform import Rotation as R

import general_motion_retargeting.utils.lafan_vendor.utils as utils
from general_motion_retargeting.utils.lafan_vendor.extract import read_bvh


def load_yuhanbvh_file(bvh_file, robot_name):
    """
    ??:
      frames: list[dict[str, tuple(pos, quat)]]
              ?????? dict:
              {
                "Hips": (pos3, quat4),
                "Spine2": (pos3, quat4),
                ...
              }
      human_height: float

    ???:
      - ?? BVH ??? Chest/Chest2/Chest3/Chest4?? retargeter ?? Spine/Spine1/Spine2/Spine3
      - ??????? alias?? Chest* ??? Spine*
      - ???????????????????? KeyError
    """
    data = read_bvh(bvh_file)
    global_data = utils.quat_fk(data.quats, data.pos, data.parents)

    # ???????????????
    rotation_matrix = np.array([[1, 0, 0],
                                [0, 0, -1],
                                [0, 1, 0]])
    rotation_quat = R.from_matrix(rotation_matrix).as_quat(scalar_first=True)

    frames = []

    for frame in range(data.pos.shape[0]):
        result = {}

        # ?? BVH ????????? result
        for i, bone in enumerate(data.bones):
            orientation = utils.quat_mul(rotation_quat, global_data[0][frame, i])
            position = global_data[1][frame, i] @ rotation_matrix.T / 100.0  # cm -> m
            result[bone] = (position, orientation)

        # -------------------- BVH name alias (????? retargeter ??? key) --------------------
        def _alias(dst, *srcs):
            """?? result ??? srcs ???????????? dst?"""
            for s in srcs:
                if s in result:
                    result[dst] = result[s]
                    return True
            return False

        # Root / spine chain (?? BVH: Chest / Chest2 / Chest3 / Chest4)
        _alias("Hips",  "Hips", "Pelvis")
        _alias("Spine",  "Spine",  "Chest")
        _alias("Spine1", "Spine1", "Chest2")
        _alias("Spine2", "Spine2", "Chest3", "Chest4")   # ??? KeyError ??????
        _alias("Spine3", "Spine3", "Chest4")
        _alias("Neck", "Neck")
        _alias("Head", "Head")

        # Arms (?? BVH: LeftShoulder->LeftElbow->LeftWrist, RightShoulder->RightElbow->RightWrist)
        _alias("LeftShoulder",  "LeftShoulder",  "LeftCollar")
        _alias("RightShoulder", "RightShoulder", "RightCollar")
        _alias("LeftArm",    "LeftArm",    "LeftShoulder")
        _alias("RightArm",   "RightArm",   "RightShoulder")
        _alias("LeftForeArm",  "LeftForeArm",  "LeftElbow")
        _alias("RightForeArm", "RightForeArm", "RightElbow")
        _alias("LeftHand",   "LeftHand",   "LeftWrist")
        _alias("RightHand",  "RightHand",  "RightWrist")

        # Legs (?? BVH: LeftHip->LeftKnee->LeftAnkle->LeftToe, RightHip->RightKnee->RightAnkle->RightToe)
        _alias("LeftUpLeg",  "LeftUpLeg",  "LeftHip")
        _alias("RightUpLeg", "RightUpLeg", "RightHip")
        _alias("LeftLeg",    "LeftLeg",    "LeftKnee")
        _alias("RightLeg",   "RightLeg",   "RightKnee")
        _alias("LeftFoot",   "LeftFoot",   "LeftAnkle")   # ?????? LeftFoot KeyError
        _alias("RightFoot",  "RightFoot",  "RightAnkle")

        # Toes?????? ToeBase?
        _alias("LeftToeBase",  "LeftToeBase",  "LeftToe")
        _alias("RightToeBase", "RightToeBase", "RightToe")
        _alias("LeftToe",  "LeftToe",  "LeftToeBase")
        _alias("RightToe", "RightToe", "RightToeBase")
        # -----------------------------------------------------------------------------------------

        # -------------------- Add modified foot pose??????????? --------------------
        # ??:
        #   LeftFootMod: position ? Foot?orientation ? Toe/ToeBase
        # ???? key ???????????? key fallback??? KeyError
        lf_pos = result.get("LeftFoot", result.get("LeftAnkle", result.get("LeftToe", None)))
        rf_pos = result.get("RightFoot", result.get("RightAnkle", result.get("RightToe", None)))

        if robot_name in ("miniloong_bvh", "v3_bvh"):
            lt_ori = result.get("LeftToeBase", result.get("LeftToe", None))
            rt_ori = result.get("RightToeBase", result.get("RightToe", None))
        else:
            lt_ori = result.get("LeftToe", result.get("LeftToeBase", None))
            rt_ori = result.get("RightToe", result.get("RightToeBase", None))

        # ?????????? orientation ?????????
        if lt_ori is None:
            lt_ori = result.get("LeftFoot", result.get("LeftAnkle", None))
        if rt_ori is None:
            rt_ori = result.get("RightFoot", result.get("RightAnkle", None))

        if lf_pos is None or lt_ori is None:
            # ???????????????? KeyError ?????
            raise KeyError("Cannot build LeftFootMod: missing LeftFoot/LeftAnkle and LeftToe/LeftToeBase in BVH bones.")
        if rf_pos is None or rt_ori is None:
            raise KeyError("Cannot build RightFootMod: missing RightFoot/RightAnkle and RightToe/RightToeBase in BVH bones.")

        result["LeftFootMod"] = (lf_pos[0], lt_ori[1])
        result["RightFootMod"] = (rf_pos[0], rt_ori[1])
        # -----------------------------------------------------------------------------------------

        frames.append(result)

    # -------------------- human height???????????? fallback? --------------------
    last = frames[-1]
    if "Head" in last and "LeftFootMod" in last and "RightFootMod" in last:
        human_height = last["Head"][0][2] - min(last["LeftFootMod"][0][2], last["RightFootMod"][0][2])
        # ????????????? fallback
        if not np.isfinite(human_height) or human_height < 0.5 or human_height > 2.5:
            human_height = 1.8
    else:
        human_height = 1.8
    # -----------------------------------------------------------------------------------------

    return frames, float(human_height)

