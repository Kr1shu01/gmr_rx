"""Map the 309 selected HDM05 walking clips and publish offline viewer data."""

import argparse
import base64
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import sys
import traceback

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
GMR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GMR))

import mujoco as mj
import mink
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation as R
from general_motion_retargeting.utils.lafan_vendor import utils
from general_motion_retargeting.utils.lafan_vendor.extract import read_bvh
from scripts import cmu69_foot_safety as safety
from scripts import import_local_human_walks as common
from scripts.import_cmu69_walks import A, CANONICAL, normalize, zx_frame

SOURCE = GMR / 'dataset/HDM05'
OUTPUT = common.DATA / 'hdm05'
CONFIG = GMR / 'general_motion_retargeting/ik_configs/hdm05_bvh_to_linglong21_20261126_23dof.json'
GUARDED_MODEL = common.MODEL23.with_name(safety.IK_FILE_NAME)
GROUPS = {
    'forward': ('前向直走', 94),
    'backward': ('后退', 30),
    'walk_turn': ('弧线转弯', 64),
    'turn_in_place': ('原地转身', 60),
    'side_non_cross_step': ('不交叉侧移', 32),
    'side_cross_step': ('前交叉步', 29),
}
SIDES = ('Left', 'Right')
LENGTH_UNIT_M = .0254 / .45  # As documented for HDM05's Acclaim skeletons.
FPS = 40.
CALIBRATION = {}
SIGNATURE = {}


def jobs():
    with (SOURCE / 'clips.csv').open(encoding='utf-8-sig') as stream:
        rows = [r for r in csv.DictReader(stream) if r['group'] in GROUPS]
    assert Counter(r['group'] for r in rows) == {g: n for g, (_, n) in GROUPS.items()}
    return rows


def kinematics(path):
    anim = read_bvh(path)
    quat, pos = utils.quat_fk(anim.quats, anim.pos, anim.parents)
    rotations = A @ R.from_quat(quat.reshape(-1, 4), scalar_first=True).as_matrix().reshape(
        len(pos), len(anim.bones), 3, 3
    )
    pos = pos @ A.T * LENGTH_UNIT_M
    return dict(zip(anim.bones, pos.transpose(1, 0, 2))), dict(zip(anim.bones, rotations.transpose(1, 0, 2, 3)))


def trunk_frames(pos, rot):
    pelvis = rot['Hips'] @ CANONICAL
    shoulders = pos['LeftArm'] - pos['RightArm']
    torso_up = (pos['LeftArm'] + pos['RightArm']) / 2 - pos['Hips']
    return pelvis, zx_frame(torso_up, np.cross(shoulders, torso_up))


def actor_calibration(rows):
    samples = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row['group'] != 'forward' or not row['motion_class'].startswith('walk4Steps'):
            continue
        pos, rot = kinematics(SOURCE / row['file'])
        pelvis, torso = trunk_frames(pos, rot)
        actor = samples[row['actor']]
        for key, matrix in [('pelvis', pelvis), ('torso', torso)]:
            actor[key].append(R.from_matrix(matrix).as_euler('xyz')[:, :2])
        for side in SIDES:
            ankle, toe = pos[side + 'Foot'], pos[side + 'ToeBase']
            speed = np.linalg.norm(np.gradient(ankle, axis=0), axis=1)
            speed += np.linalg.norm(np.gradient(toe, axis=0), axis=1)
            stance = speed <= np.quantile(speed, .20)
            actor[side].append(R.from_matrix(rot[side + 'Foot'] @ CANONICAL).as_euler('xyz')[stance, :2])
    return {
        actor: {key: np.median(np.concatenate(values), axis=0).tolist() for key, values in offsets.items()}
        for actor, offsets in samples.items()
    }


def calibrated(matrix, offsets, pitch=0.):
    angles = R.from_matrix(matrix).as_euler('xyz')
    angles[:, :2] -= offsets
    angles[:, 1] += pitch
    return R.from_euler('xyz', angles).as_matrix()


def source_tracks(row):
    pos, rot = kinematics(SOURCE / row['file'])
    calibration = CALIBRATION[row['actor']]
    pelvis, torso = trunk_frames(pos, rot)
    body = calibrated(pelvis, calibration['pelvis'])
    chest = calibrated(torso, calibration['torso'], np.deg2rad(2))
    forward, left = body[:, :, 0], body[:, :, 1]
    tracks = {'Hips': (pos['Hips'].copy(), body), 'Spine2': (pos['Spine1'].copy(), chest)}
    thigh_rest = zx_frame(np.array([[.049972, 0, .304]]), np.array([[1., 0, 0]]))[0]
    for side in SIDES:
        hip, knee, ankle = (pos[side + name].copy() for name in ('UpLeg', 'Leg', 'Foot'))
        shoulder, elbow, wrist = (pos[side + name].copy() for name in ('Arm', 'ForeArm', 'Hand'))
        thigh = zx_frame(hip - knee, rot[side + 'UpLeg'][:, :, 2]) @ thigh_rest.T
        shin = zx_frame(knee - ankle, rot[side + 'Leg'][:, :, 2])
        foot = calibrated(rot[side + 'Foot'] @ CANONICAL, calibration[side])
        foot_forward = foot[:, :, 0]
        foot_left = normalize(left - np.sum(left * foot_forward, axis=1)[:, None] * foot_forward)
        foot = np.stack((foot_forward, foot_left, np.cross(foot_forward, foot_left)), axis=-1)
        upper = zx_frame(shoulder - elbow, forward)
        tracks.update({
            side + 'UpLeg': (hip, thigh), side + 'Leg': (knee, shin), side + 'FootMod': (ankle, foot),
            side + 'Arm': (shoulder, upper), side + 'ForeArm': (elbow, upper), side + 'Hand': (wrist, upper),
        })
    indices = np.arange(0, len(body), 3)
    return {key: (xyz[indices], matrix[indices]) for key, (xyz, matrix) in tracks.items()}


def fit_height(data, solver):
    state = solver.scratch
    state.qpos[:] = solver.model.qpos0
    mj.mj_kinematics(solver.model, state)
    root = data['Hips'][0]
    heights = []
    for side in SIDES:
        p, r = data[side + 'FootMod']
        geom = solver.model.geom(side.lower() + '_ankle_roll_link_visual_0').id
        body = solver.model.geom_bodyid[geom]
        vertices = solver.geometry.visual_hulls[geom] @ state.geom_xmat[geom].reshape(3, 3).T
        vertices += state.geom_xpos[geom] - state.xpos[body]
        lowest = (r[:, 2, :] @ vertices.T).min(axis=1)
        heights.append(.90 * p[:, 2] + .03 * root[:, 2] + lowest)
    z_offset = (safety.QP_FLOOR_GAP - np.quantile(np.min(heights, axis=0), .15)) / .93
    assert abs(z_offset) < .25, z_offset
    for p, _ in data.values():
        p[:, 2] += z_offset
    return float(z_offset)


def adapt_targets(raw, row, solver):
    data, _ = safety.adapt_leg_targets(raw, solver.model)
    if row['group'] in ('side_cross_step', 'turn_in_place'):
        # Keep relative ankle targets intact in narrow pivot and crossing steps.
        # The constrained solve separates the actual robot shoe geometry.
        for side in SIDES:
            key = side + 'FootMod'
            data[key] = (raw[key][0].copy(), raw[key][1])
    if row['group'] == 'side_cross_step':
        separate_crossing_targets(data, solver)
    # A single rigid translation calibrates each recording's ground plane.
    return data, fit_height(data, solver)


def separate_crossing_targets(data, solver):
    """Give the larger robot shoes room along the original fore-aft crossing."""
    heading = data['Hips'][1][:, :, 1].copy()
    heading[:, 2] = 0
    lateral = normalize(heading)
    forward = np.cross(lateral, [0., 0., 1.])
    centers, extents = [], []
    for side, geom in zip(SIDES, solver.geometry.guards):
        positions, rotations = data[side + 'FootMod']
        centers.append(.90 * positions + rotations @ solver.model.geom_pos[geom])
        geom_rotation = R.from_quat(solver.model.geom_quat[geom], scalar_first=True).as_matrix()
        axes = rotations @ geom_rotation
        extents.append(np.column_stack([
            np.abs(np.einsum('ni,nij->nj', direction, axes)) @ solver.model.geom_size[geom]
            for direction in (forward, lateral)
        ]))
    delta = centers[0] - centers[1]
    gap_x = np.sum(delta * forward, axis=1)
    gap_y = np.sum(delta * lateral, axis=1)
    half = extents[0] + extents[1]
    # Preserve the fore-aft order of the source's actual crossover. Predict the
    # narrow region a few frames ahead so a planted foot need not snap away.
    close_laterally = np.clip((half[:, 1] + .07 - abs(gap_y)) / .065, 0., 1.)
    crossing = maximum_filter1d((gap_y < -.045).astype(float), size=27)
    crossing_frames = gap_y < -.045
    lead_sign = -1. if crossing_frames.any() and np.median(gap_x[crossing_frames]) < 0 else 1.
    clearance = np.maximum(0., half[:, 0] + .045 - lead_sign * gap_x)
    extra = gaussian_filter1d(np.minimum(clearance, .23) * close_laterally * crossing, 2.0)
    shift = forward * (lead_sign * extra / (.90 * 2))[:, None]
    for side, sign in zip(SIDES, (1., -1.)):
        for key, share in [('FootMod', 1.), ('Leg', .40)]:
            p, _ = data[side + key]
            p += sign * shift * share


def metrics(solver, data, q, raw):
    state = solver.scratch
    ankle_ids = [solver.model.body(side.lower() + '_ankle_roll_link').id for side in SIDES]
    torso_id = solver.model.body('waist_roll_link').id
    hands = [solver.model.body(side.lower() + '_wrist_yaw_link').id for side in SIDES]
    targets = np.stack([.90 * data[s + 'FootMod'][0] + .03 * data['Hips'][0] for s in SIDES], axis=1)
    ankles, wrists, chest = [], [], []
    for pose in q:
        state.qpos[:] = pose
        mj.mj_kinematics(solver.model, state)
        ankles.append(state.xpos[ankle_ids].copy())
        wrists.append(state.xpos[hands].copy())
        chest.append(state.xmat[torso_id].copy())
    ankles = np.asarray(ankles)
    root_error = np.linalg.norm(q[:, :2] - .93 * data['Hips'][0][:, :2], axis=1)
    errors = np.linalg.norm(ankles - targets, axis=2)
    target_yaw = np.unwrap(R.from_matrix(raw['Hips'][1]).as_euler('xyz')[:, 2])
    root_yaw = np.unwrap(R.from_quat(q[:, 3:7], scalar_first=True).as_euler('xyz')[:, 2])
    active_arms = q[:, 22:]
    lateral = raw['Hips'][1][:, :, 1]
    source_gap = np.sum((raw['LeftFootMod'][0] - raw['RightFootMod'][0]) * lateral, axis=1)
    robot_gap = np.sum((ankles[:, 0] - ankles[:, 1]) * lateral, axis=1)
    return {
        'ankle_rmse_m': float(np.sqrt(np.mean(errors**2))),
        'ankle_error_p95_m': float(np.quantile(errors, .95)),
        'root_xy_error_max_m': float(root_error.max()),
        'source_yaw_change_deg': float(np.rad2deg(target_yaw[-1] - target_yaw[0])),
        'robot_yaw_change_deg': float(np.rad2deg(root_yaw[-1] - root_yaw[0])),
        'root_pitch_median_deg': float(np.median(R.from_quat(q[:, 3:7], scalar_first=True).as_euler('xyz', degrees=True)[:, 1])),
        'chest_pitch_median_deg': float(np.median(R.from_matrix(np.asarray(chest).reshape(-1,3,3)).as_euler('xyz', degrees=True)[:, 1])),
        'source_minimum_signed_lateral_ankle_gap_m': float(source_gap.min()),
        'robot_minimum_signed_lateral_ankle_gap_m': float(robot_gap.min()),
        'maximum_arm_step_deg': float(np.rad2deg(np.abs(np.diff(active_arms, axis=0)).max())),
        'maximum_wrist_change_in_frame_displacement_m': float(np.linalg.norm(np.diff(wrists, n=2, axis=0), axis=2).max()),
        'maximum_root_step_m': float(np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1).max()),
    }


def pose_files(row):
    stem = Path(row['file']).stem
    return OUTPUT / 'motions' / (stem + '.npz'), OUTPUT / 'motions' / (stem + '.json')


class RootStepLimit:
    """Bound sudden root corrections when a stance constraint releases."""

    def __init__(self, model):
        jacobian = np.eye(3, model.nv)
        self.matrix = np.vstack((jacobian, -jacobian))
        self.center = model.qpos0[:3].copy()
        self.radius = .03

    def compute_qp_inequalities(self, configuration, dt):
        offset = self.center - configuration.data.qpos[:3]
        return mink.Constraint(G=self.matrix, h=np.maximum(0., np.r_[self.radius + offset, self.radius - offset]))


def solve_candidate(row, raw, mode='forward'):
    solver = safety.FootSafeGmr('bvh', 'hdm05', 1.75)
    data, z_offset = adapt_targets(raw, row, solver)
    retry = mode != 'forward'
    if retry and row['group'] == 'turn_in_place':
        # A small stance widening gives the larger shoes room to pivot.
        wide, _ = safety.adapt_leg_targets(raw, solver.model)
        for side in SIDES:
            name = side + 'FootMod'
            data[name][0][:, :2] += .55 * (wide[name][0][:, :2] - raw[name][0][:, :2])
    if mode in ('forward_lift', 'reverse_lift'):
        for side in SIDES:
            p, _ = data[side + 'FootMod']
            other, _ = data[('Right' if side == 'Left' else 'Left') + 'FootMod']
            left = data['Hips'][1][:, :, 1]
            near = abs(np.sum((p - other) * left, axis=1))
            vertical = raw[side + 'FootMod'][0][:, 2] - raw[('Right' if side == 'Left' else 'Left') + 'FootMod'][0][:, 2]
            lift = np.clip((.19-near)/.14, 0., 1.) * np.clip((vertical-.018)/.055, 0., 1.)
            p[:, 2] += .06 * gaussian_filter1d(lift, 2.0)
    quats = {name: R.from_matrix(matrix).as_quat(scalar_first=True) for name, (_, matrix) in data.items()}

    def frame(i):
        return {name: (p[i].copy(), quats[name][i].copy()) for name, (p, _) in data.items()}

    count = len(data['Hips'][0])
    order = range(count - 1, -1, -1) if mode.startswith('reverse') else range(count)
    start = order[0]
    solver.seed(data['Hips'][0][start] * .93, quats['Hips'][start])
    for _ in range(30):
        solver.retarget(frame(start))
    if retry:
        root_limit = RootStepLimit(solver.model)
        solver.ik_limits.append(root_limit)
    q = np.empty((count, solver.model.nq))
    for i in order:
        if retry:
            root_limit.center = solver.configuration.data.qpos[:3].copy()
        q[i] = solver.retarget(frame(i))
    # Filter the arm solution independently so step and foot geometry are
    # unaffected by single-frame shoulder/elbow solution changes.
    arm_indices = [solver.model.jnt_qposadr[j] for j in range(1, solver.model.njnt)
                   if any(part in solver.model.joint(j).name for part in ('shoulder', 'elbow'))]
    q[:, arm_indices] = gaussian_filter1d(q[:, arm_indices], 2.2 if retry else 1.6, axis=0, mode='nearest')
    return solver, data, q, z_offset


def tracking_score(tracking):
    return (tracking['ankle_error_p95_m'] + .50 * tracking['root_xy_error_max_m']
            + 1.5 * tracking['maximum_wrist_change_in_frame_displacement_m'])


def solve(row, refine=False):
    path = SOURCE / row['file']
    dest, receipt = pose_files(row)
    signature = {**SIGNATURE, 'source_sha256': row['sha256']}
    old = None
    if receipt.is_file() and dest.is_file():
        cached = json.loads(receipt.read_text())
        if cached['signature'] == signature and common.sha(dest) == cached['motion_sha256']:
            old = cached
            if not refine or old.get('reviewed'):
                return old
    assert common.sha(path) == row['sha256']
    raw = source_tracks(row)
    modes = ['forward']
    if refine:
        modes.extend(('reverse', 'forward_limited'))
        if row['group'] == 'side_cross_step':
            modes.extend(('forward_lift', 'reverse_lift'))
    best_score = tracking_score(old['tracking']) if old else np.inf
    result = None
    for mode in modes:
        if old and mode == 'forward':
            continue
        solver, data, q, z_offset = solve_candidate(row, raw, mode)
        tracking = metrics(solver, data, q, raw)
        score = tracking_score(tracking)
        if score < best_score:
            result = solver, data, q, z_offset, tracking, mode
            best_score = score
    if result is None:
        assert old
        old['reviewed'] = True
        common.write_json(receipt, old)
        return old
    solver, data, q, z_offset, tracking, mode = result
    checks = common.validate(solver.model, q)
    geo = safety.validate_geometry(solver.model, q)
    assert len(q) == (int(row['frames']) + 2) // 3
    assert checks['max_joint_step_rad'] <= safety.MAX_JOINT_STEP + 1e-6
    full = mj.MjModel.from_xml_path(str(common.MODEL31))
    q31 = common.embed(q, solver.model, full)
    names = [full.joint(i).name for i in range(1, full.njnt)]
    np.savez_compressed(dest, qpos=q31, active_qpos=q, fps=FPS, joint_names=np.array(names))
    item = {
        'signature': signature, 'source_path': str(path), 'key': path.stem, 'dataset': 'HDM05',
        'group': row['group'], 'motion_class': row['motion_class'], 'actor': row['actor'],
        'source_frames': int(row['frames']), 'source_fps': 120, 'frames': len(q), 'fps': FPS,
        'duration_s': (len(q)-1) / FPS, 'checks': checks, 'geometry_checks': geo,
        'tracking': tracking, 'ground_offset_m': z_offset, 'motion_sha256': common.sha(dest),
        'solve_direction': mode, 'reviewed': refine,
        'active_dof': 23, 'display_dof': 31,
    }
    common.write_json(receipt, item)
    return item


def prepare(rows):
    global CALIBRATION, SIGNATURE
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / 'motions').mkdir(exist_ok=True)
    safety.prepare_ik_model(common.MODEL23)
    config = json.loads((GMR / 'general_motion_retargeting/ik_configs/cmu_asf_to_linglong21_20261126_23dof.json').read_text())
    table = config['ik_match_table1']
    table['base_link'][1:3] = [22, 12]
    table['waist_roll_link'][1:3] = [0, 16]
    for side in ('left', 'right'):
        table[side + '_elbow_link'][1:3] = [6, 0]
        table[side + '_ankle_roll_link'][1:3] = [55, 9]
    common.write_json(CONFIG, config)
    CALIBRATION = actor_calibration(rows)
    path = OUTPUT / 'calibration.json'
    common.write_json(path, CALIBRATION)
    SIGNATURE = {name: common.sha(file) for name, file in {
        'robot23': common.MODEL23, 'robot31': common.MODEL31, 'guard_model': GUARDED_MODEL,
        'safety_code': Path(safety.__file__), 'ik_config': CONFIG, 'calibration': path,
    }.items()}
    SIGNATURE['profile'] = 'hdm05_v2'
    common.ROBOT_XML_DICT['hdm05'] = GUARDED_MODEL
    common.IK_CONFIG_DICT['bvh']['hdm05'] = CONFIG


def install(rows):
    """Append verified packed references and keep all existing clip IDs."""
    manifest_path = OUTPUT / 'retarget_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    results = manifest['files']
    assert [item['key'] for item in results] == [Path(row['file']).stem for row in rows]
    assert Counter(item['group'] for item in results) == {g: n for g, (_, n) in GROUPS.items()}
    data = common.read_index()
    common.check_viewer_model(data)
    clips = data['index']['clips']
    prior = {clip['local_walk_key']: clip['id'] for clip in clips
             if clip.get('source_dataset') == 'HDM05' and not clip.get('hdm05_derived')}
    old = {clip['id']: clip.copy() for clip in clips if clip['id'] not in prior.values()}
    assert all(clip['id'] == i for i, clip in enumerate(clips))
    clip_dir = common.VIEWER / 'data/clips'
    backup = GMR / 'backups' / f"viewer_before_hdm05_{datetime.now():%Y%m%d_%H%M%S}"
    backup.mkdir()
    for relative in ('data/index.js', 'index.html', 'README.txt', 'data/local_walking/catalog.json'):
        destination = backup / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(common.VIEWER / relative, destination)
    old_hashes = {i: common.sha(clip_dir / f'{i}.js') for i in old}
    common.write_json(backup / 'clip_hashes.json', old_hashes)
    all_packed = {}
    for row, item in zip(rows, results):
        key = item['key']
        id_ = prior.get(key, len(clips))
        source, _ = pose_files(row)
        assert common.sha(source) == item['motion_sha256']
        with np.load(source) as saved:
            q = saved['qpos']
            names = list(saved['joint_names'])
        assert q.shape == (item['frames'], 38) and np.isfinite(q).all()
        frozen = [7 + i for i, name in enumerate(names) if name.startswith('head_') or '_wrist_' in name]
        assert len(frozen) == 8 and np.count_nonzero(q[:, frozen]) == 0
        packed = common.encode_frames(q)
        raw = gzip.decompress(base64.b64decode(packed))
        n = len(q)
        assert len(raw) == n * 82
        np.testing.assert_array_equal(np.frombuffer(raw[:12*n], '<f4').reshape(3, n).T, q[:, :3].astype('<f4'))
        np.testing.assert_array_equal(np.frombuffer(raw[12*n:], '<f2').reshape(35, n).T, q[:, 3:].astype('<f2'))
        all_packed[id_] = f'__pvClip({id_},{n},{json.dumps(packed)},null);\n'
        group_title = GROUPS[item['group']][0]
        clip = {
            'id': id_, 'heldout': False, 'origin': item['source_path'],
            'path': f"HDM05/{group_title}/{item['motion_class']}/{key}",
            'folder': 'HDM05', 'sub': group_title, 'name': f'{key} · {group_title}',
            'frames': n, 'fps': FPS, 'passed': None, 'fell_at': None, 'fell_by': None,
            'progress': None, 'strict_at': None, 'strict_by': None, 'err_body_pos': None,
            'err_anchor_pos': None, 'err_body_rot': None, 'err_joint_pos': None,
            'contact': None, 'issues': [], 'reference_only': True, 'human_walking': True,
            'walking_category': 'locomotion', 'source_dataset': 'HDM05',
            'source_path': item['source_path'], 'local_walk_key': key, 'active_dof': 23,
            'retarget_profile': item['signature']['profile'], 'retarget_checks': item['checks'],
            'geometry_checks': item['geometry_checks'],
            'hdm05_tracking': item['tracking'],
            'hdm05_group': item['group'], 'hdm05_group_name': group_title, 'hdm05_actor': item['actor'],
        }
        if id_ == len(clips):
            clips.append(clip)
        else:
            clips[id_] = clip
    assert all(clips[i] == clip for i, clip in old.items())
    assert len(clips) == len(old) + len(results)
    for id_, content in all_packed.items():
        path = clip_dir / f'{id_}.js'
        temp = path.with_suffix('.js.pending')
        temp.write_text(content)
        temp.replace(path)
    assert all(common.sha(clip_dir / f'{i}.js') == digest for i, digest in old_hashes.items())
    revision = 'hdm05_' + common.sha(manifest_path)[:12]
    walking = data['index']['local_walking']
    walking.update(
        new_reference_clips=sum(bool(c.get('reference_only')) for c in clips),
        total_walking_clips=sum(bool(c.get('human_walking')) for c in clips),
        new_reference_seconds=sum((c['frames'] - 1) / c['fps'] for c in clips if c.get('reference_only')),
        hdm05_revision=revision,
        hdm05_groups={g: n for g, (_, n) in GROUPS.items()},
    )
    catalog_path = common.DATA / 'catalog.json'
    catalog = json.loads(catalog_path.read_text())
    catalog['mapped_references'] = [r for r in catalog['mapped_references'] if r.get('dataset') != 'HDM05'] + results
    catalog['viewer'] = walking
    catalog['hdm05_retarget_manifest'] = str(manifest_path)
    common.write_json(catalog_path, catalog)
    common.write_json(OUTPUT / 'viewer_receipt.json', {
        'revision': revision, 'backup': str(backup),
        'added_reference_count': len(results), 'viewer_total': len(clips),
        'retained_clip_count': len(old),
        'clip_ids': [c['id'] for c in clips if c.get('source_dataset') == 'HDM05' and not c.get('hdm05_derived')],
    })
    index_path = common.VIEWER / 'data/index.js'
    index_temp = index_path.with_suffix('.js.pending')
    index_temp.write_text('window.__PV_DATA = ' + json.dumps(data, ensure_ascii=False, separators=(',', ':')) + ';\n')
    index_temp.replace(index_path)
    html = common.VIEWER / 'index.html'
    html.write_text(re.sub(r'(<script src="(?:data/index|offline|local-walking)\.js)(?:\?[^"]*)?(")',
                           lambda match: f'{match[1]}?v={revision}{match[2]}', html.read_text()))
    readme = common.VIEWER / 'README.txt'
    text = readme.read_text().split('\nHDM05 全向行走\n')[0]
    text += (
        '\nHDM05 全向行走\n'
        '在上方选择 HDM05 或六个步法筛选。309 段真人 BVH 映射到 23 DoF，40 Hz 播放。\n'
        '覆盖前走、后退、弧线转弯、原地转身、向左不交叉侧移、向右前交叉步。\n'
        '原始文件 ../dataset/HDM05。映射清单 data/local_walking/hdm05/retarget_manifest.json。\n'
        'The data used in this project was obtained from HDM05. CC BY-SA 3.0.\n'
        'https://resources.mpi-inf.mpg.de/HDM05/index.html\n'
    )
    readme.write_text(text)
    print(f'Installed {len(results)} HDM05 references; {len(old)} existing clips preserved; total {len(clips)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--probe', action='store_true', help='Try one recording from each category.')
    parser.add_argument('--install', action='store_true', help='Publish finished references to the HTML viewer.')
    parser.add_argument('--refine', action='store_true', help='Retry clips with conspicuous tracking or wrist discontinuities.')
    args = parser.parse_args()
    rows = jobs()
    if args.install:
        install(rows)
        return
    prepare(rows)
    if args.probe:
        rows = [next(row for row in rows if row['group'] == g and row['actor'] == 'mm') for g in GROUPS]
    results, failures = {}, {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        def needs_refine(row):
            if not args.refine:
                return False
            _, path = pose_files(row)
            if not path.exists():
                return True
            tracking = json.loads(path.read_text())['tracking']
            return (tracking['ankle_error_p95_m'] > .075 or tracking['root_xy_error_max_m'] > .10
                    or tracking['maximum_wrist_change_in_frame_displacement_m'] > .06
                    or tracking['maximum_arm_step_deg'] > 4.5)

        pending = {pool.submit(solve, row, needs_refine(row)): row for row in rows}
        for future in as_completed(pending):
            row = pending[future]
            try:
                item = future.result()
            except Exception:
                failures[row['file']] = traceback.format_exc()
                print('Failed', row['file'], failures[row['file']], flush=True)
                continue
            results[item['key']] = item
            if args.probe or len(results) % 20 == 0 or len(results) == len(rows):
                print(f"[{len(results)}/{len(rows)}] {item['key']}", json.dumps(item['tracking']), flush=True)
    if failures:
        common.write_json(OUTPUT / 'failed.json', failures)
        raise RuntimeError(f'{len(failures)} recordings failed; see {OUTPUT / "failed.json"}')
    if not args.probe:
        common.write_json(OUTPUT / 'retarget_manifest.json', {
            'signature': SIGNATURE, 'clip_count': len(rows),
            'groups': {g: n for g, (_, n) in GROUPS.items()},
            'files': [results[Path(r['file']).stem] for r in rows],
        })


if __name__ == '__main__':
    main()
