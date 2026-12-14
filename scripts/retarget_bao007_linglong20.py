"""Re-solve Bao 007 BVH for LingLong 20 DoF and render AMP reference comparisons.

Run from gmr with the existing gmr Python environment. Output is isolated from
training datasets. The 40 Hz playback matches the existing LingLong2 AMP experts;
the BVH header's native 60 Hz timing is recorded separately in the manifest.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import warnings

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[2]
GMR_ROOT = ROOT / "gmr"
sys.path.insert(0, str(GMR_ROOT))

import imageio.v2 as imageio
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from general_motion_retargeting import GeneralMotionRetargeting
from general_motion_retargeting.utils.yuhanbvh import load_yuhanbvh_file
from util_func.loong_linglong2_pkl2json import fwd_diff

SOURCE = GMR_ROOT / "dataset/yuhanbvh/NewSession-007bao.bvh"
IK_PATH = GMR_ROOT / "general_motion_retargeting/ik_configs/xsens_bvh_to_linglong.json"
IK_MODEL = GMR_ROOT / "assets/linglong/linglong.xml"
ROBOT_DIR = ROOT / "mjlab/src/mjlab/asset_zoo/robots"
TARGET_MODEL = ROBOT_DIR / "LingLong/linglong_20dof.xml"
REFERENCE_MODEL = ROBOT_DIR / "LingLong2/LingLong2_1imu4armdof.xml"
REFERENCE_DIR = ROOT / "mjlab/src/mjlab/tasks/amp/motions/linglong2"
CLIPS = {
    "slowwalk": (1556, 1923, "慢走"),
    "walk": (100, 362, "行走"),
    "quickwalk": (2365, 2711, "快走"),
    "back": (3838, 4028, "后退"),
    "slowback": (3480, 3768, "慢后退"),
    "ywalk": (4690, 4900, "侧移"),
    "rotate": (5397, 5888, "转向"),
}
JOINT_SWAP = np.array(list(range(6, 12)) + list(range(6)) + list(range(16, 20)) + list(range(12, 16)))
JOINT_SIGN = np.ones(20)
JOINT_SIGN[[1, 2, 5, 7, 8, 11, 13, 14, 17, 18]] = -1
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
ENDS = FEET + ("left_wrist_yaw_link", "right_wrist_yaw_link")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def mirror_qpos(q):
    result = q.copy()
    result[:, 1] *= -1
    # Reflection S=diag(1,-1,1): R' = S R S; root quaternion is wxyz.
    result[:, [4, 6]] *= -1
    result[:, 7:] = q[:, 7:][:, JOINT_SWAP] * JOINT_SIGN
    return result


def export_frames(model, q, dt):
    data = mj.MjData(model)
    body_ids = [model.body(n).id for n in ENDS]
    endpoints = []
    for row in q:
        data.qpos[:] = row
        mj.mj_kinematics(model, data)
        rot = Rotation.from_quat(row[[4, 5, 6, 3]])
        endpoints.append(rot.inv().apply(data.xpos[body_ids] - row[:3]).ravel())
    endpoints = np.asarray(endpoints)
    rotations = Rotation.from_quat(q[:, [4, 5, 6, 3]])
    linear = rotations.inv().apply(fwd_diff(q[:, :3], dt))
    angular = (rotations[:-1].inv() * rotations[1:]).as_rotvec() / dt
    angular = np.vstack((angular, angular[-1]))
    frames = np.column_stack((q[:, :3], q[:, [4, 5, 6, 3]], q[:, 7:], endpoints,
                              linear, angular, fwd_diff(q[:, 7:], dt), fwd_diff(endpoints, dt)))
    assert frames.shape == (len(q), 77) and np.isfinite(frames).all()
    return frames


def check_models(ik_model, train_model):
    names = [ik_model.joint(i).name for i in range(1, ik_model.njnt)]
    assert names == [train_model.joint(i).name for i in range(1, train_model.njnt)]
    for name in names:
        a, b = ik_model.joint(name).id, train_model.joint(name).id
        np.testing.assert_allclose(ik_model.jnt_axis[a], train_model.jnt_axis[b], atol=1e-7)
        ba, bb = ik_model.jnt_bodyid[a], train_model.jnt_bodyid[b]
        np.testing.assert_allclose(ik_model.body_pos[ba], train_model.body_pos[bb], atol=1e-7)
        np.testing.assert_allclose(ik_model.body_quat[ba], train_model.body_quat[bb], atol=1e-7)
    return names


def validate(ik_model, train_model, q):
    a, b = mj.MjData(ik_model), mj.MjData(train_model)
    max_foot_error = 0.0
    foot_bottoms = []
    geom_ids = [i for i in range(train_model.ngeom)
                if train_model.body(int(train_model.geom_bodyid[i])).name in FEET
                and train_model.geom_type[i] == mj.mjtGeom.mjGEOM_CYLINDER]
    for row in q:
        a.qpos[:] = b.qpos[:] = row
        mj.mj_kinematics(ik_model, a)
        mj.mj_kinematics(train_model, b)
        for foot in FEET:
            max_foot_error = max(max_foot_error, float(np.max(np.abs(
                a.xpos[ik_model.body(foot).id] - b.xpos[train_model.body(foot).id]))))
        bottoms = []
        for i in geom_ids:
            r = b.geom_xmat[i].reshape(3, 3)[2]
            radius, halfheight = train_model.geom_size[i, :2]
            extent = radius * np.linalg.norm(r[:2]) + halfheight * abs(r[2])
            bottoms.append(float(b.geom_xpos[i, 2] - extent))
        foot_bottoms.append(min(bottoms))
    limits = train_model.jnt_range[1:]
    violation = np.maximum(limits[:, 0] - q[:, 7:], q[:, 7:] - limits[:, 1]).max()
    assert max_foot_error < 1e-6, max_foot_error
    assert violation < 1e-3, violation
    assert np.isfinite(q).all()
    np.testing.assert_allclose(np.linalg.norm(q[:, 3:7], axis=1), 1, atol=1e-7)
    return {"max_training_foot_fk_error_m": max_foot_error,
            "max_joint_limit_violation_rad": max(0.0, float(violation)),
            "lowest_foot_collision_z_m": min(foot_bottoms),
            "median_lowest_foot_collision_z_m": float(np.median(foot_bottoms)),
            "max_joint_step_rad": float(np.max(np.abs(np.diff(q[:, 7:], axis=0))))}


def retarget(output):
    human, height = load_yuhanbvh_file(str(SOURCE), "linglong_xsens")
    train_model = mj.MjModel.from_xml_path(str(TARGET_MODEL))
    ik_model = mj.MjModel.from_xml_path(str(IK_MODEL))
    names = check_models(ik_model, train_model)
    manifest = {"method": "Fresh GMR BVH -> 20-DoF constrained IK, no joint-drop transfer",
                "source": str(SOURCE), "source_sha256": digest(SOURCE),
                "bvh_native_frame_duration": 0.016667,
                "timing": "40 Hz matches existing LingLong2 AMP experts; native BVH is approximately 60 Hz",
                "ik_config": str(IK_PATH), "ik_config_sha256": digest(IK_PATH),
                "ik_model": str(IK_MODEL), "ik_model_sha256": digest(IK_MODEL),
                "training_model": str(TARGET_MODEL), "training_model_sha256": digest(TARGET_MODEL),
                "human_height_m": height, "solver": "daqp", "damping": 0.5,
                "warmup": "20 repeated first-frame solves; then solve entire inclusive clip; drop first 2 frames to match AMP reference",
                "joint_names": names, "clips": {}}
    for gait, (start, end, label) in CLIPS.items():
        reference_path = REFERENCE_DIR / f"NewSession-007bao_{gait}.json"
        reference = json.loads(reference_path.read_text())
        dt = float(reference["FrameDuration"])
        solver = GeneralMotionRetargeting("bvh", "linglong_xsens", height)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Gimbal lock detected.*")
            for _ in range(20):
                solver.retarget(human[start])
            q = np.asarray([solver.retarget(human[i]) for i in range(start, end + 1)])[2:]
        assert len(q) == len(reference["Frames"]), (gait, len(q))
        checks = validate(ik_model, train_model, q)
        for suffix, motion in (("", q), ("_mirror", mirror_qpos(q))):
            frames = export_frames(ik_model, motion, dt)
            doc = {"LoopMode": "Wrap", "FrameDuration": dt,
                   "EnableCycleOffsetPosition": True, "EnableCycleOffsetRotation": True,
                   "MotionWeight": float(reference.get("MotionWeight", 1.0)),
                   "JointNames": names, "SourceBVH": str(SOURCE),
                   "SourceFrameRangeInclusive": [start + 2, end], "RetargetRobot": "linglong20",
                   "Mirrored": bool(suffix), "Frames": frames.round(9).tolist()}
            stem = f"NewSession-007bao_{gait}{suffix}"
            write_json(output / "motions" / f"{stem}.json", doc)
            np.savez_compressed(output / "motions" / f"{stem}.npz", qpos=motion, frame_duration=dt)
            # Check that reflection is an involution and respects the same limits.
            np.testing.assert_allclose(mirror_qpos(mirror_qpos(motion)), motion)
            if suffix:
                validate(ik_model, train_model, motion)
        manifest["clips"][gait] = {"label": label, "source_frames_inclusive": [start + 2, end],
                                  "frames": len(q), "frame_duration": dt,
                                  "duration_s": len(q) * dt, "reference": str(reference_path),
                                  "reference_sha256": digest(reference_path), **checks}
        print(f"{gait}: {len(q)} frames, {len(q)*dt:.2f}s, checks={checks}", flush=True)
    write_json(output / "manifest.json", manifest)


def prepare_render_model(path):
    spec = mj.MjSpec.from_file(str(path))
    for geom in list(spec.geoms):
        if geom.type == mj.mjtGeom.mjGEOM_PLANE:
            spec.delete(geom)
    spec.worldbody.add_geom(name="preview_floor", type=mj.mjtGeom.mjGEOM_PLANE,
                            size=[0, 0, 0.1], material="matplane")
    spec.worldbody.add_light(pos=[1, -2, 4], dir=[-0.2, 0.3, -1],
                             diffuse=[0.8, 0.8, 0.8], type=mj.mjtLightType.mjLIGHT_DIRECTIONAL)
    model = spec.compile()
    model.stat.extent = 3.0
    model.vis.global_.offwidth = 640
    model.vis.global_.offheight = 560
    model.vis.headlight.ambient[:] = [0.5, 0.5, 0.5]
    return model


def centered(q, heading):
    q = q.copy()
    q[:, :2] -= q[0, :2]
    r = Rotation.from_euler("z", -heading)
    q[:, :3] = r.apply(q[:, :3])
    q[:, 3:7] = (r * Rotation.from_quat(q[:, [4, 5, 6, 3]])).as_quat()[:, [3, 0, 1, 2]]
    return q


def render(output, fps, only):
    models = [prepare_render_model(REFERENCE_MODEL), prepare_render_model(TARGET_MODEL)]
    data = [mj.MjData(m) for m in models]
    renderers = [mj.Renderer(m, 560, 640) for m in models]
    cameras = [mj.MjvCamera() for _ in models]
    for cam in cameras:
        cam.distance, cam.azimuth, cam.elevation = 2.8, -35, -14
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font = ImageFont.truetype(font_path, 24)
    small = ImageFont.truetype(font_path, 17)
    output.joinpath("videos").mkdir(exist_ok=True)
    selected = [only] if only else list(CLIPS)
    writer_options = dict(fps=fps, codec="libx264", quality=8, macro_block_size=1,
                          ffmpeg_params=["-movflags", "+faststart"])
    combined = None if only else imageio.get_writer(str(output / "bao007_linglong20_comparison.mp4"), **writer_options)
    try:
        for gait in selected:
            reference_doc = json.loads((REFERENCE_DIR / f"NewSession-007bao_{gait}.json").read_text())
            ref = np.asarray(reference_doc["Frames"])
            ref = np.column_stack((ref[:, :3], ref[:, [6, 3, 4, 5]], ref[:, 7:29]))
            with np.load(output / "motions" / f"NewSession-007bao_{gait}.npz") as saved:
                target, dt = saved["qpos"], float(saved["frame_duration"])
            heading = Rotation.from_quat(ref[0, [4, 5, 6, 3]]).as_euler("xyz")[2]
            trajectories = [centered(ref, heading), centered(target, heading)]
            duration = len(target) * dt
            video = output / "videos" / f"{gait}_comparison.mp4"
            with imageio.get_writer(str(video), **writer_options) as writer:
                count = int(round(duration * fps))
                for i in range(count):
                    frame_index = min(int(i / fps / dt), len(target) - 1)
                    canvas = Image.new("RGB", (1280, 720), (15, 23, 36))
                    draw = ImageDraw.Draw(canvas)
                    draw.text((28, 12), f"Bao 007 · {CLIPS[gait][2]} / {gait}", font=font, fill=(240, 245, 250))
                    draw.text((28, 54), "LingLong2 22 DoF · 原 AMP 参考", font=small, fill=(110, 197, 245))
                    draw.text((668, 54), "LingLong 20 DoF · 重新 GMR 重定向", font=small, fill=(255, 193, 101))
                    for col, (model, d, renderer, cam, trajectory) in enumerate(zip(models, data, renderers, cameras, trajectories)):
                        d.qpos[:] = trajectory[frame_index]
                        mj.mj_forward(model, d)
                        # Follow planar root translation only. Keep world ground at z=0.
                        cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.85]
                        renderer.update_scene(d, cam)
                        canvas.paste(Image.fromarray(renderer.render()), (640 * col, 88))
                    draw.text((28, 661), f"{i/fps:04.1f} / {duration:.1f} s  ·  与原 AMP 相同 40 Hz 时序  ·  1× 播放", font=small, fill=(199, 210, 225))
                    draw.text((28, 690), "运动学动作预览；尚未进行策略训练或动力学跟踪验证", font=small, fill=(150, 165, 187))
                    pixels = np.asarray(canvas)
                    writer.append_data(pixels)
                    if combined:
                        combined.append_data(pixels)
                    if i == min(24, count - 1):
                        canvas.save(output / f"{gait}_preview.jpg", quality=94)
            print(f"Rendered {video}", flush=True)
    finally:
        if combined:
            combined.close()
        for renderer in renderers:
            renderer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reviews/linglong20_bao007_20261029")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--only", choices=list(CLIPS))
    parser.add_argument("--video-fps", type=int, default=24)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.render_only:
        retarget(args.output_dir)
    if not args.no_render:
        render(args.output_dir, args.video_fps, args.only)


if __name__ == "__main__":
    main()
