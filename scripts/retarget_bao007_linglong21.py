"""Retarget the original Bao 007 experts to a dated LingLong 2.1, 23 DoF.

Head and wrist joints are welded at zero; all three waist axes remain active.
The original archive, 2.0 experts, source clip ranges, and 40 Hz timing are kept.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import warnings
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[2]
GMR_ROOT = ROOT / "gmr"
sys.path.insert(0, str(GMR_ROOT))

import imageio.v2 as imageio
import mink
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from general_motion_retargeting import GeneralMotionRetargeting
from general_motion_retargeting.params import IK_CONFIG_DICT, ROBOT_XML_DICT
from general_motion_retargeting.utils.yuhanbvh import load_yuhanbvh_file
from scripts.retarget_bao007_linglong20 import (
    CLIPS, REFERENCE_DIR, REFERENCE_MODEL, SOURCE, centered, digest,
    prepare_render_model, write_json,
)
from util_func.loong_linglong2_pkl2json import compute_body_twist, fwd_diff

MODEL_DATE = "20261027"
ASSETS = GMR_ROOT / "assets/LingLong2.1_20261027"
ORIGINAL_XML = ASSETS / "LingLong2_1imu_31dof.xml"
TARGET_XML = ASSETS / "LingLong2_1imu_23dof.xml"
IK_PATH = GMR_ROOT / "general_motion_retargeting/ik_configs/xsens_bvh_to_linglong21_23dof.json"
LOCKED = {"head_yaw", "head_pitch"} | {
    f"{side}_wrist_{axis}" for side in ("left", "right")
    for axis in ("roll", "pitch", "yaw")
}
ENDS = ("left_ankle_roll_link", "right_ankle_roll_link",
        "left_wrist_yaw_link", "right_wrist_yaw_link")
DEFAULT_OUTPUT = ROOT / "outputs/linglong21_bao007_23dof_20261117"


def prepare_model_and_config():
    tree = ET.parse(ORIGINAL_XML)
    root = tree.getroot()
    root.set("model", f"LingLong21_{MODEL_DATE}_23dof_head_wrists_fixed")
    removed = []
    for body in root.findall(".//body"):
        for joint in list(body.findall("joint")):
            if joint.get("name") in LOCKED:
                assert float(joint.get("ref", "0")) == 0
                removed.append(joint.get("name"))
                body.remove(joint)
    assert set(removed) == LOCKED
    actuators = root.find("actuator")
    for actuator in list(actuators):
        if actuator.get("joint") in LOCKED:
            actuators.remove(actuator)
    ET.indent(tree, space="  ")
    tree.write(TARGET_XML, encoding="utf-8", xml_declaration=True)
    source_config = GMR_ROOT / "general_motion_retargeting/ik_configs/xsens_bvh_to_linglong2.json"
    config = json.loads(source_config.read_text())
    # The chest task must follow the last waist body so that waist roll is tracked.
    for table in ("ik_match_table1", "ik_match_table2"):
        config[table] = {
            ("waist_roll_link" if name == "waist_pitch_link" else name): value
            for name, value in config[table].items()
        }
    write_json(IK_PATH, config)
    ROBOT_XML_DICT["linglong21_bao007"] = TARGET_XML
    IK_CONFIG_DICT["bvh"]["linglong21_bao007"] = IK_PATH
    model = mj.MjModel.from_xml_path(str(TARGET_XML))
    full_model = mj.MjModel.from_xml_path(str(ORIGINAL_XML))
    assert model.nq == 30 and model.nv == 29 and model.nu == 23
    names = [model.joint(i).name for i in range(1, model.njnt)]
    assert len(names) == 23 and not (set(names) & LOCKED)
    # Welding removes only the eight requested coordinates, preserving all FK.
    a, b = mj.MjData(model), mj.MjData(full_model)
    rng = np.random.default_rng(17)
    for _ in range(4):
        a.qpos[7:] = rng.uniform(-0.05, 0.05, 23)
        b.qpos[:] = full_model.qpos0
        for j, name in enumerate(names):
            b.qpos[full_model.jnt_qposadr[full_model.joint(name).id]] = a.qpos[7 + j]
        mj.mj_kinematics(model, a)
        mj.mj_kinematics(full_model, b)
        for i in range(1, model.nbody):
            other = full_model.body(model.body(i).name).id
            np.testing.assert_allclose(a.xpos[i], b.xpos[other], atol=1e-9)
            np.testing.assert_allclose(a.xmat[i], b.xmat[other], atol=1e-9)
    return model, names


class ConstrainedGmr(GeneralMotionRetargeting):
    """Use explicit ConfigurationLimit on every solve, including the first step."""

    def retarget(self, human_data, offset_to_ground=False):
        self.update_targets(human_data, offset_to_ground)
        dt = self.model.opt.timestep
        for active, tasks in ((self.use_ik_match_table1, self.tasks1),
                              (self.use_ik_match_table2, self.tasks2)):
            if not active:
                continue
            for _ in range(self.max_iter + 1):
                before = np.linalg.norm(np.concatenate([
                    task.compute_error(self.configuration) for task in tasks
                ]))
                velocity = mink.solve_ik(
                    self.configuration, tasks, dt, self.solver,
                    damping=self.damping, limits=self.ik_limits,
                )
                self.configuration.integrate_inplace(velocity, dt)
                after = np.linalg.norm(np.concatenate([
                    task.compute_error(self.configuration) for task in tasks
                ]))
                if before - after <= 0.001:
                    break
        return self.configuration.data.qpos.copy()


def mirror(q, names):
    indices = []
    signs = []
    for name in names:
        counterpart = name
        if name.startswith("left_"):
            counterpart = "right_" + name[5:]
        elif name.startswith("right_"):
            counterpart = "left_" + name[6:]
        indices.append(names.index(counterpart))
        signs.append(-1 if name.endswith(("_roll", "_yaw")) else 1)
    result = q.copy()
    result[:, 1] *= -1
    result[:, [4, 6]] *= -1
    result[:, 7:] = q[:, 7:][:, indices] * np.asarray(signs)
    return result


def export_frames(model, q, dt):
    data = mj.MjData(model)
    ids = [model.body(name).id for name in ENDS]
    endpoints = []
    for row in q:
        data.qpos[:] = row
        mj.mj_kinematics(model, data)
        r = Rotation.from_quat(row[[4, 5, 6, 3]])
        endpoints.append(r.inv().apply(data.xpos[ids] - row[:3]).ravel())
    endpoints = np.asarray(endpoints)
    linear, angular = compute_body_twist(q[:, :3], q[:, [4, 5, 6, 3]], dt)
    frames = np.column_stack((q[:, :3], q[:, [4, 5, 6, 3]], q[:, 7:], endpoints,
                              linear, angular, fwd_diff(q[:, 7:], dt),
                              fwd_diff(endpoints, dt)))
    assert frames.shape == (len(q), 83) and np.isfinite(frames).all()
    return frames


def validate(model, q):
    assert q.shape[1] == 30 and np.isfinite(q).all()
    np.testing.assert_allclose(np.linalg.norm(q[:, 3:7], axis=1), 1, atol=1e-8)
    limits = model.jnt_range[1:]
    violation = np.maximum(limits[:, 0] - q[:, 7:], q[:, 7:] - limits[:, 1]).max()
    assert violation < 1e-5, violation
    foot_ids = [model.body(name).id for name in ENDS[:2]]
    geoms = [i for i in range(model.ngeom) if model.geom_bodyid[i] in foot_ids
             and model.geom_type[i] == mj.mjtGeom.mjGEOM_CYLINDER
             and (model.geom_contype[i] or model.geom_conaffinity[i])]
    data = mj.MjData(model)
    lowest = []
    for row in q:
        data.qpos[:] = row
        mj.mj_kinematics(model, data)
        bottoms = []
        for i in geoms:
            zaxis = data.geom_xmat[i].reshape(3, 3)[2]
            radius, halfheight = model.geom_size[i, :2]
            extent = radius * np.linalg.norm(zaxis[:2]) + halfheight * abs(zaxis[2])
            bottoms.append(float(data.geom_xpos[i, 2] - extent))
        lowest.append(min(bottoms))
    waist_index = int(model.jnt_qposadr[model.joint("waist_roll").id])
    return {"joint_limit_violation_rad": max(0.0, float(violation)),
            "lowest_foot_collision_z_m": min(lowest),
            "median_lowest_foot_collision_z_m": float(np.median(lowest)),
            "waist_roll_range_degrees": np.rad2deg([
                q[:, waist_index].min(), q[:, waist_index].max()]).tolist(),
            "max_joint_step_rad": float(np.abs(np.diff(q[:, 7:], axis=0)).max())}


def validate_reflection(model, q, mirrored):
    a, b = mj.MjData(model), mj.MjData(model)
    error = 0.0
    reflection = np.array([1, -1, 1])
    for i in range(0, len(q), 8):
        a.qpos[:], b.qpos[:] = q[i], mirrored[i]
        mj.mj_kinematics(model, a)
        mj.mj_kinematics(model, b)
        for name in ENDS:
            other = ("right_" + name[5:]) if name.startswith("left_") else ("left_" + name[6:])
            expected = a.xpos[model.body(other).id] * reflection
            error = max(error, float(np.linalg.norm(b.xpos[model.body(name).id] - expected)))
    # Tiny asymmetric CAD axes in the source XML prevent exact hand reflection.
    assert error < 1e-3, error
    return error


def retarget(output, model, names):
    human, height = load_yuhanbvh_file(str(SOURCE), "linglong2_xsens")
    archive = Path('/home/rx01204/桌面') / f'LingLong21_{MODEL_DATE}.zip'
    urdf = ASSETS / f'LingLong2.1_{MODEL_DATE}.urdf'
    manifest = {"robot": f"LingLong 2.1 {MODEL_DATE}", "dof": 23,
                "locked_at_zero": sorted(LOCKED), "joint_names": names,
                "source_bvh": str(SOURCE), "source_sha256": digest(SOURCE),
                "archive": str(archive) if archive.is_file() else None,
                "archive_sha256": digest(archive) if archive.is_file() else None,
                "source_urdf": str(urdf), "source_urdf_sha256": digest(urdf),
                "original_model": str(ORIGINAL_XML), "original_model_sha256": digest(ORIGINAL_XML),
                "model": str(TARGET_XML), "model_sha256": digest(TARGET_XML),
                "ik_config": str(IK_PATH), "ik_config_sha256": digest(IK_PATH),
                "human_height_m": height, "raw_frame_size": 83,
                "timing": "0.025s/frame, exactly the existing Bao 007 AMP experts; native BVH ~60 Hz",
                "method": "fresh constrained GMR solve; same clip bounds, 20 warm-up solves, first 2 frames dropped",
                "ground_correction": "none; absolute root height and foot penetration preserved",
                "clips": {}}
    for gait, (start, end, label) in CLIPS.items():
        ref_path = REFERENCE_DIR / f"NewSession-007bao_{gait}.json"
        ref = json.loads(ref_path.read_text())
        dt = float(ref["FrameDuration"])
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Gimbal lock detected.*")
            solver = ConstrainedGmr("bvh", "linglong21_bao007", height)
            for _ in range(20):
                solver.retarget(human[start])
            q = np.asarray([solver.retarget(human[i]) for i in range(start, end + 1)])[2:]
        assert len(q) == len(ref["Frames"])
        reflected = mirror(q, names)
        np.testing.assert_allclose(mirror(reflected, names), q, atol=1e-12)
        reflection_error = validate_reflection(model, q, reflected)
        for suffix, motion in (("", q), ("_mirror", reflected)):
            checks = validate(model, motion)
            frames = export_frames(model, motion, dt)
            stem = f"NewSession-007bao_{gait}{suffix}"
            reference = REFERENCE_DIR / f"{stem}.json"
            assert len(json.loads(reference.read_text())["Frames"]) == len(motion)
            doc = {"LoopMode": "Wrap", "FrameDuration": dt,
                   "EnableCycleOffsetPosition": True, "EnableCycleOffsetRotation": True,
                   "MotionWeight": float(ref.get("MotionWeight", 1)), "JointNames": names,
                   "RetargetRobot": f"LingLong21_{MODEL_DATE}_23dof", "Mirrored": bool(suffix),
                   "LockedJoints": sorted(LOCKED), "SourceBVH": str(SOURCE),
                   "SourceFrameRangeInclusive": [start + 2, end], "Frames": frames.round(9).tolist()}
            write_json(output / "motions" / f"{stem}.json", doc)
            np.savez_compressed(output / "motions" / f"{stem}.npz", qpos=motion,
                                frame_duration=dt, joint_names=np.asarray(names))
            manifest["clips"][gait + suffix] = {
                "label": label, "frames": len(motion), "duration_s": len(motion) * dt,
                "frame_duration": dt, "source_frames_inclusive": [start + 2, end],
                "reference": str(reference), "reference_sha256": digest(reference),
                "sha256": digest(output / "motions" / f"{stem}.json"),
                "max_mirror_end_effector_fk_error_m": reflection_error, **checks}
        print(f"Solved {gait}: {len(q)} frames, checks={validate(model, q)}", flush=True)
    write_json(output / "manifest.json", manifest)


def render(output, fps, only=None, include_mirrors=True):
    models = [prepare_render_model(REFERENCE_MODEL), prepare_render_model(TARGET_XML)]
    data = [mj.MjData(m) for m in models]
    renderers = [mj.Renderer(m, 560, 640) for m in models]
    cameras = [mj.MjvCamera() for _ in models]
    for cam in cameras:
        cam.distance, cam.azimuth, cam.elevation = 2.8, -35, -14
    option = mj.MjvOption()
    option.geomgroup[3:] = 0
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font, small = ImageFont.truetype(font_path, 24), ImageFont.truetype(font_path, 17)
    (output / "videos").mkdir(exist_ok=True)
    opts = dict(fps=fps, codec="libx264", quality=6, macro_block_size=1,
                ffmpeg_params=["-movflags", "+faststart"])
    try:
        for suffix in (("", "_mirror") if include_mirrors else ("",)):
            aggregate = output / ("bao007_linglong21_mirrors.mp4" if suffix else "bao007_linglong21_comparison.mp4")
            combined = None if only else imageio.get_writer(str(aggregate), **opts)
            try:
                for gait in ([only] if only else CLIPS):
                    stem = f"NewSession-007bao_{gait}{suffix}"
                    ref_doc = json.loads((REFERENCE_DIR / f"{stem}.json").read_text())
                    frames = np.asarray(ref_doc["Frames"])
                    ref = np.column_stack((frames[:, :3], frames[:, [6, 3, 4, 5]], frames[:, 7:29]))
                    with np.load(output / "motions" / f"{stem}.npz") as saved:
                        target, dt = saved["qpos"], float(saved["frame_duration"])
                    heading = Rotation.from_quat(ref[0, [4, 5, 6, 3]]).as_euler("xyz")[2]
                    trajectories = [centered(ref, heading), centered(target, heading)]
                    duration = len(target) * dt
                    video = output / "videos" / f"{gait}{suffix}_comparison.mp4"
                    with imageio.get_writer(str(video), **opts) as writer:
                        count = int(round(duration * fps))
                        for i in range(count):
                            index = min(int(i / fps / dt), len(target) - 1)
                            canvas = Image.new("RGB", (1280, 720), (15, 23, 36))
                            draw = ImageDraw.Draw(canvas)
                            title = f"Bao 007 · {CLIPS[gait][2]} / {gait}" + (" · 镜像" if suffix else "")
                            draw.text((28, 12), title, font=font, fill=(240, 245, 250))
                            draw.text((28, 54), "LingLong 2.0 · 22 DoF 原专家", font=small, fill=(110, 197, 245))
                            draw.text((668, 54), "LingLong 2.1 · 23 DoF 新重定向", font=small, fill=(255, 193, 101))
                            for col, (m, d, r, cam, trajectory) in enumerate(zip(models, data, renderers, cameras, trajectories)):
                                d.qpos[:] = trajectory[index]
                                mj.mj_kinematics(m, d)
                                mj.mj_camlight(m, d)
                                cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.85]
                                r.update_scene(d, cam, scene_option=option)
                                canvas.paste(Image.fromarray(r.render()), (640 * col, 88))
                            draw.text((28, 658), f"{i/fps:04.1f} / {duration:.1f} s · 相同 Bao 007 片段和 40 Hz 时序 · 1× 播放", font=small, fill=(199, 210, 225))
                            draw.text((28, 690), "2.1：头部、手腕锁零；保留腰部 roll。运动学预览，未验证动力学跟踪。", font=small, fill=(150, 165, 187))
                            pixels = np.asarray(canvas)
                            writer.append_data(pixels)
                            if combined:
                                combined.append_data(pixels)
                            if i == min(fps, count - 1):
                                canvas.save(output / f"{gait}{suffix}_preview.jpg", quality=93)
                    print(f"Rendered {video}", flush=True)
            finally:
                if combined:
                    combined.close()
    finally:
        for r in renderers:
            r.close()


def main():
    global MODEL_DATE, ASSETS, ORIGINAL_XML, TARGET_XML, IK_PATH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model-date", choices=("20261027", "20261126"), default="20261027")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--only", choices=list(CLIPS))
    parser.add_argument("--no-mirror-video", action="store_true")
    parser.add_argument("--video-fps", type=int, default=24)
    args = parser.parse_args()
    MODEL_DATE = args.model_date
    if MODEL_DATE != "20261027":
        ASSETS = GMR_ROOT / f"assets/LingLong2.1_{MODEL_DATE}"
        ORIGINAL_XML = ASSETS / "LingLong2_1imu_31dof.xml"
        TARGET_XML = ASSETS / "LingLong2_1imu_23dof.xml"
        IK_PATH = GMR_ROOT / f"general_motion_retargeting/ik_configs/xsens_bvh_to_linglong21_{MODEL_DATE}_23dof.json"
    if args.output_dir is None:
        args.output_dir = DEFAULT_OUTPUT if MODEL_DATE == "20261027" else ROOT / f"outputs/linglong21_bao007_23dof_{MODEL_DATE}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model, names = prepare_model_and_config()
    if not args.render_only:
        retarget(args.output_dir, model, names)
    if not args.no_render:
        render(args.output_dir, args.video_fps, args.only, not args.no_mirror_video)


if __name__ == "__main__":
    main()
