"""Convert the selected HDM05 bk viewer poses to Bao007 AMP expert JSON."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

GMR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GMR))

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R
from scripts import cmu69_foot_safety as safety
from scripts import import_local_human_walks as common
from scripts.retarget_bao007_linglong20 import centered
from scripts.retarget_bao007_linglong21 import (
    LOCKED, export_frames, mirror, validate, validate_reflection,
)

MODEL = common.MODEL23
SOURCE = common.DATA / 'hdm05'
JSON_ROOT = GMR / 'dataset/json/linglong21'
CLIPS = {
    'turn_left': ('HDM_bk_turnLeft_003_120', False),
    'turn_right': ('HDM_bk_turnRight_016_120', False),
    'backward_4steps': ('HDM_bk_walkBackwards4StepsRstart_006_120', True),
    'forward_5steps': ('HDM_bk_walk5Steps_contiguous_120', True),
    'sidestep_left': ('HDM_bk_walkLeft3Steps_004_120', True),
}
DT = .025


def check_direction(name, frames):
    euler = np.unwrap(R.from_quat(frames[:, 3:7]).as_euler('xyz')[:, 2])
    yaw_deg = float(np.degrees(euler[-1] - euler[0]))
    distance = frames[:-1, 42:44].sum(axis=0) * DT
    if name == 'turn_left':
        assert yaw_deg > 90
    elif name == 'turn_right':
        assert yaw_deg < -90
    elif name.startswith('forward'):
        assert distance[0] > .5
    elif name.startswith('backward'):
        assert distance[0] < -.5
    elif name == 'sidestep_left':
        assert distance[1] > .5
    elif name == 'sidestep_left_mirror':
        assert distance[1] < -.5
    return {'integrated_body_xy_m': distance.tolist(), 'yaw_change_deg': yaw_deg}


def clearance_report(model, poses):
    data = mj.MjData(model)
    geometry = safety.FootGeometryLimit(model)
    measurements = []
    for pose in poses:
        data.qpos[:] = pose
        mj.mj_kinematics(model, data)
        measurements.append(geometry.distances(data))
    gap, floor = np.min(measurements, axis=0)
    # The actual left/right CAD meshes are slightly asymmetric.
    assert gap > .022 and floor > .003, (gap, floor)
    return {'minimum_shoe_envelope_gap_m': float(gap), 'minimum_sole_height_m': float(floor)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=JSON_ROOT / 'hdm05')
    dest = parser.parse_args().output.resolve()
    selected = json.loads((SOURCE / 'curated_bk.json').read_text())
    items = {item['key']: item for item in selected['selection']}
    viewport = {clip.get('local_walk_key'): clip for clip in common.read_index()['index']['clips']
                if clip.get('source_dataset') == 'HDM05'}
    model = mj.MjModel.from_xml_path(str(MODEL))
    guarded = mj.MjModel.from_xml_path(str(MODEL.with_name(safety.IK_FILE_NAME)))
    joints = [model.joint(i).name for i in range(1, model.njnt)]
    assert model.nq == 30 and len(joints) == 23
    template = json.loads((JSON_ROOT / 'NewSession-007bao_walk.json').read_text())
    assert joints == template['JointNames'] and DT == template['FrameDuration']
    header = {k: template[k] for k in (
        'LoopMode', 'FrameDuration', 'EnableCycleOffsetPosition', 'EnableCycleOffsetRotation',
        'MotionWeight', 'JointNames', 'RetargetRobot', 'LockedJoints',
    )}
    assert set(header['LockedJoints']) == LOCKED

    dest.parent.mkdir(parents=True, exist_ok=True)
    report = {}
    with TemporaryDirectory(prefix='.hdm05-amp-', dir=dest.parent) as temporary:
        stage = Path(temporary) / dest.name
        stage.mkdir()
        for name, (key, add_mirror) in CLIPS.items():
            item = items[key]
            src = SOURCE / 'motions' / f'{key}.npz'
            assert item['actor'] == 'bk' and common.sha(src) == item['motion_sha256']
            with np.load(src) as saved:
                assert float(saved['fps']) == 1 / DT
                world_q = saved['active_qpos'].copy()
                html_q = saved['qpos'].copy()
                names = saved['joint_names'].tolist()
            assert len(world_q) == viewport[key]['frames']
            # Verify that the viewer's 31-DoF embedding uses precisely the same
            # 23 active coordinates, including all three waist axes.
            indices = [7 + names.index(joint) for joint in joints]
            np.testing.assert_array_equal(world_q[:, 7:], html_q[:, indices])
            np.testing.assert_array_equal(world_q[:, :7], html_q[:, :7])
            heading = R.from_quat(world_q[0, 3:7], scalar_first=True).as_euler('xyz')[2]
            original = centered(world_q, heading)
            np.testing.assert_array_equal(original[:, 7:], world_q[:, 7:])
            np.testing.assert_allclose(original[:, 2], world_q[:, 2], atol=1e-12)
            motions = [(name, original, False)]
            mirror_error = None
            if add_mirror:
                reflected = mirror(original, joints)
                np.testing.assert_allclose(mirror(reflected, joints), original, atol=1e-12)
                mirror_error = validate_reflection(model, original, reflected)
                motions.append((name + '_mirror', reflected, True))
            for stem, poses, mirrored in motions:
                joint_report = validate(model, poses)
                floor_report = clearance_report(guarded, poses)
                frames = export_frames(model, poses, DT)
                direction = check_direction(stem, frames)
                path = stage / f'{stem}.json'
                source = {
                    'Dataset': 'HDM05', 'Actor': 'bk', 'Clip': key, 'HtmlClipId': viewport[key]['id'],
                    'SourceBVH': item['source_path'], 'SourceMotionSHA256': item['motion_sha256'],
                    'License': 'CC BY-SA 3.0', 'SourceURL': 'https://resources.mpi-inf.mpg.de/HDM05/index.html',
                }
                if name == 'forward_5steps':
                    source['ContinuousSourceRecovery'] = selected['continuous_forward_recovery']
                common.write_json(path, {
                    **header, 'Mirrored': mirrored, 'TrajectorySource': source,
                    'Frames': np.round(frames, 9).tolist(),
                })
                report[path.name] = {
                    'sha256': common.sha(path), 'frames': len(frames),
                    'duration_s': (len(frames) - 1) * DT, 'mirror_fk_error_m': mirror_error,
                    **direction, **floor_report, **joint_report,
                }
        assert len(report) == 8
        if dest.exists():
            assert {p.name: common.sha(p) for p in dest.iterdir()} == {
                name: item['sha256'] for name, item in report.items()
            }, f'{dest} already contains different files'
        else:
            stage.rename(dest)
    common.write_json(SOURCE / 'amp_export_receipt.json', {'output': str(dest), 'files': report})
    for name, item in report.items():
        print(f"{name}: {item['frames']} x 83, {item['duration_s']:.2f} s, "
              f"yaw {item['yaw_change_deg']:+.1f}°, sole {item['minimum_sole_height_m']*1000:.1f} mm")
    print(dest)


if __name__ == '__main__':
    main()
