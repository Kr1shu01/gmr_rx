"""Index local human walking captures and add references to the offline 30k viewer.

Existing policy rollouts stay intact. New clips are explicitly reference-only:
23 active coordinates, head/wrists welded at zero, embedded in the viewer's
31-joint order. Game FBX is inventoried but excluded at the user's request.
"""

import argparse
import base64
import concurrent.futures
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import warnings

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[2]
GMR = ROOT / 'gmr'
sys.path.insert(0, str(GMR))

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from general_motion_retargeting.params import IK_CONFIG_DICT, ROBOT_XML_DICT
from general_motion_retargeting.utils.yuhanbvh import load_yuhanbvh_file
from scripts.retarget_bao007_linglong21 import ConstrainedGmr, validate

VIEWER = GMR / 'linglong21_30k_viewer'
DATA = VIEWER / 'data/local_walking'
ASSETS = GMR / 'assets/LingLong2.1_20261126'
MODEL23 = ASSETS / 'LingLong2_1imu_23dof.xml'
MODEL31 = ASSETS / 'LingLong2_1imu_31dof.xml'
IK_PATH = GMR / 'general_motion_retargeting/ik_configs/xsens_bvh_to_linglong21_20261126_23dof.json'
CAPTURE = ROOT / 'gmr_ws/src/gmr/dataset/20260708'
GAITS = ('slowwalk', 'walk', 'quickwalk', 'back', 'slowback', 'ywalk', 'rotate')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def read_index():
    text = (VIEWER / 'data/index.js').read_text(encoding='utf-8-sig')
    return json.JSONDecoder().raw_decode(text[text.index('{'):])[0]


def timing(path):
    with Path(path).open() as stream:
        for line in stream:
            match = re.match(r'\s*Frame Time:\s*([\d.]+)', line)
            if match:
                dt = float(match.group(1))
                fps = 1 / dt
                nominal = round(fps)
                return (float(nominal) if abs(nominal - fps) < .1 else fps), dt
    raise ValueError(f'No frame time in {path}')


def make_plan():
    screening = json.loads((DATA / 'raw_bvh_screening.json').read_text())
    by_path = {r['path']: r for r in screening}
    sources = []
    # Long ordinary-walking recordings, with calibration at the ends trimmed.
    for name in ('NewSession-001bao.bvh', 'NewSession-004bao.bvh',
                 'NewSession-062.bvh', 'NewSession-063.bvh', 'NewSession-064.bvh'):
        sources.append((GMR / 'dataset/yuhanbvh' / name, 'Bao / Xsens', 'screened_capture'))
    # 007 and 010 are known running takes. 009 has walking contact timing;
    # 001-006 are the locally labelled walk / side / back captures.
    for number in (1, 2, 3, 4, 5, 6, 9):
        sources.append((GMR / f'dataset/xingbvh/New_Session_{number:03d}.bvh',
                        'Xing / Xsens', 'walking_capture'))
    for name in ('NewSession-086walk1.bvh', 'NewSession-087walk2.bvh',
                 'NewSession-088leftright1.bvh', 'NewSession-089leftright2.bvh',
                 'NewSession-091turn.bvh'):
        sources.append((CAPTURE / name, 'Xsens 20260708', 'labelled_walk_capture'))
    jobs = []
    for path, dataset, method in sources:
        row = by_path[str(path)]
        assert min(row['step_peaks']) >= 3
        assert row['foot_height_p99'] <= .25
        assert row['upright_fraction'] > .9
        fps, header_dt = timing(path)
        runs = row['walking_runs']
        assert runs
        if path.name in ('New_Session_005.bvh', 'New_Session_006.bvh'):
            # Slow/in-place steps are legitimate here; speed-based gates omit them.
            start, end = int(.5 * fps), row['frames'] - int(.5 * fps)
        else:
            start, end = runs[0][0], runs[-1][1]
        key = 'raw_' + dataset.split('/')[0].strip().replace(' ', '_') + '_' + path.stem
        jobs.append({'key': key, 'kind': 'bvh', 'path': str(path),
                     'source_sha256': sha(path), 'dataset': dataset,
                     'name': path.stem, 'start': start, 'end_exclusive': end,
                     'source_fps': fps, 'header_frame_duration': header_dt,
                     'fps': min(fps, 50.), 'selection': method,
                     'source_metrics': row})
    # These are already validated 1126 retargets. Convert their representation,
    # rather than pretending they are new human recordings or solving them twice.
    for gait in GAITS:
        for suffix in ('', '_mirror'):
            path = GMR / f'dataset/json/linglong21/NewSession-007bao_{gait}{suffix}.json'
            jobs.append({'key': 'bao007_' + gait + suffix, 'kind': 'amp_json',
                         'path': str(path), 'source_sha256': sha(path),
                         'dataset': 'Bao 007', 'name': gait + suffix,
                         'selection': 'existing_1126_retarget', 'fps': 40.})
    return jobs


def embed(q23, model23, model31):
    names23 = [model23.joint(i).name for i in range(1, model23.njnt)]
    q31 = np.tile(model31.qpos0, (len(q23), 1))
    q31[:, :7] = q23[:, :7]
    for column, name in enumerate(names23):
        q31[:, model31.jnt_qposadr[model31.joint(name).id]] = q23[:, 7 + column]
    a, b = mj.MjData(model23), mj.MjData(model31)
    for row in range(0, len(q23), max(1, len(q23) // 12)):
        a.qpos[:] = q23[row]
        b.qpos[:] = q31[row]
        mj.mj_kinematics(model23, a)
        mj.mj_kinematics(model31, b)
        for body_id in range(1, model23.nbody):
            other = model31.body(model23.body(body_id).name).id
            np.testing.assert_allclose(a.xpos[body_id], b.xpos[other], atol=1e-9)
    return q31


def solve_job(job):
    destination = DATA / 'motions' / (job['key'] + '.npz')
    metadata = destination.with_suffix('.json')
    model23 = mj.MjModel.from_xml_path(str(MODEL23))
    model31 = mj.MjModel.from_xml_path(str(MODEL31))
    expected = {'source_sha256': job['source_sha256'], 'model_sha256': sha(MODEL23)}
    if destination.is_file() and metadata.is_file():
        old = json.loads(metadata.read_text())
        if all(old.get(key) == value for key, value in expected.items()):
            return old
    if job['kind'] == 'amp_json':
        doc = json.loads(Path(job['path']).read_text())
        assert doc['RetargetRobot'] == 'LingLong21_20261126_23dof'
        frames = np.asarray(doc['Frames'], dtype=np.float64)
        q23 = np.column_stack((frames[:, :3], frames[:, [6, 3, 4, 5]], frames[:, 7:30]))
        fps = 1 / float(doc['FrameDuration'])
    else:
        ROBOT_XML_DICT['local_human_walk'] = MODEL23
        IK_CONFIG_DICT['bvh']['local_human_walk'] = IK_PATH
        frames, height = load_yuhanbvh_file(job['path'], 'linglong2_xsens')
        start, end = job['start'], job['end_exclusive']
        fps = job['fps']
        duration = (end - start - 1) / job['source_fps']
        query = np.arange(int(np.floor(duration * fps)) + 1) / fps
        source_times = np.arange(end - start) / job['source_fps']
        required = json.loads(IK_PATH.read_text())['human_scale_table']
        sampled = []
        tracks = {}
        for name in required:
            pos = np.asarray([f[name][0] for f in frames[start:end]])
            quat = np.asarray([f[name][1] for f in frames[start:end]])
            positions = np.column_stack([np.interp(query, source_times, pos[:, c]) for c in range(3)])
            rotations = Slerp(source_times, Rotation.from_quat(quat[:, [1, 2, 3, 0]]))(query).as_quat()[:, [3, 0, 1, 2]]
            tracks[name] = positions, rotations
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Gimbal lock detected.*')
            solver = ConstrainedGmr('bvh', 'local_human_walk', height)
            first = {name: (track[0][0], track[1][0]) for name, track in tracks.items()}
            for _ in range(20):
                solver.retarget(first)
            rows = []
            for i in range(len(query)):
                frame = {name: (track[0][i], track[1][i]) for name, track in tracks.items()}
                rows.append(solver.retarget(frame))
            q23 = np.asarray(rows)
    assert np.isfinite(q23).all()
    checks = validate(model23, q23)
    q31 = embed(q23, model23, model31)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, qpos=q31, active_qpos=q23, fps=float(fps),
                        joint_names=np.asarray([model31.joint(i).name for i in range(1, model31.njnt)]))
    result = {**expected, 'key': job['key'], 'source_path': job['path'],
              'dataset': job['dataset'], 'name': job['name'], 'fps': float(fps),
              'frames': len(q31), 'duration_s': (len(q31) - 1) / fps,
              'selection': job['selection'], 'active_dof': 23, 'display_dof': 31,
              'source_start': job.get('start'), 'source_end_exclusive': job.get('end_exclusive'),
              'checks': checks, 'motion_sha256': sha(destination)}
    write_json(metadata, result)
    return result


def encode_frames(q):
    # Identical column-major layout to the existing offline decoder.
    raw = np.ascontiguousarray(q[:, :3].T, dtype='<f4').tobytes()
    raw += np.ascontiguousarray(q[:, 3:].T, dtype='<f2').tobytes()
    return base64.b64encode(gzip.compress(raw, mtime=0)).decode('ascii')


def check_viewer_model(data):
    model = mj.MjModel.from_xml_path(str(MODEL31))
    assert data['model']['num_joints'] == 31
    for body in data['model']['bodies']:
        bid = model.body(body['name']).id
        np.testing.assert_allclose(model.body_pos[bid], body['pos'], atol=1e-8)
        np.testing.assert_allclose(model.body_quat[bid], body['quat'], atol=1e-8)
        if body['joint'] is not None:
            jid = model.joint(body['joint_name']).id
            assert int(model.jnt_qposadr[jid]) == 7 + body['joint']
            np.testing.assert_allclose(model.jnt_axis[jid], body['axis'], atol=1e-8)


def import_results(results, jobs):
    data = read_index()
    check_viewer_model(data)
    clips = data['index']['clips']
    # Re-running is idempotent; original IDs and files never change.
    prior = {c.get('local_walk_key'): c for c in clips if c.get('local_walk_key')}
    existing_lafan = []
    for clip in clips:
        if clip['path'].startswith('lafan1_locomotion/walk'):
            source = GMR / 'dataset/lafan' / (clip['name'] + '.bvh')
            assert source.is_file()
            clip.update(human_walking=True, walking_category='real',
                        source_dataset='LAFAN1', source_path=str(source),
                        source_sha256=sha(source))
            existing_lafan.append(clip['id'])
    assert len(existing_lafan) == 12
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    backup = GMR / 'backups' / ('viewer_before_local_walking_' + stamp)
    backup.mkdir(parents=True)
    for relative in ['data/index.js', 'app.js', 'offline.js', 'index.html', 'styles.css', 'README.txt']:
        source = VIEWER / relative
        dest = backup / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    for item in results:
        old = prior.get(item['key'])
        identifier = old['id'] if old else len(clips)
        with np.load(DATA / 'motions' / (item['key'] + '.npz')) as saved:
            q = saved['qpos']
        assert q.shape == (item['frames'], 38)
        encoded = encode_frames(q)
        packed = f'__pvClip({identifier},{len(q)},{json.dumps(encoded)},null);\n'
        (VIEWER / 'data/clips' / f'{identifier}.js').write_text(packed)
        clip = {'id': identifier, 'heldout': False, 'origin': item['source_path'],
                'path': '本地真人行走/' + item['dataset'] + '/' + item['name'],
                'folder': item['dataset'], 'sub': '', 'name': item['name'],
                'frames': item['frames'], 'fps': item['fps'],
                'passed': None, 'fell_at': None, 'fell_by': None, 'progress': None,
                'strict_at': None, 'strict_by': None, 'err_body_pos': None,
                'err_anchor_pos': None, 'err_body_rot': None, 'err_joint_pos': None,
                'contact': None, 'issues': [], 'reference_only': True,
                'human_walking': True, 'walking_category': 'real',
                'source_dataset': item['dataset'], 'source_path': item['source_path'],
                'local_walk_key': item['key'], 'active_dof': 23,
                'retarget_checks': item['checks']}
        if old:
            clips[identifier] = clip
        else:
            clips.append(clip)
    data['index']['local_walking'] = {
        'kind': 'human_mocap_only', 'game_fbx_included': False,
        'existing_lafan_clip_ids': existing_lafan,
        'new_reference_clips': len(results), 'total_walking_clips': len(results) + 12,
        'new_reference_seconds': sum(x['duration_s'] for x in results),
        'backup': str(backup), 'inventory': 'data/local_walking/catalog.json',
        'model': str(MODEL31), 'model_sha256': sha(MODEL31),
        'active_model': str(MODEL23), 'active_model_sha256': sha(MODEL23),
    }
    # Keep the original summary as policy-evaluation metadata, not inflated by references.
    (VIEWER / 'data/index.js').write_text('window.__PV_DATA = ' + json.dumps(data, ensure_ascii=False, separators=(',', ':')) + ';\n')
    inventory_path = Path('/tmp/unique_human_bvh_20261209.json')
    raw_groups = json.loads(inventory_path.read_text()) if inventory_path.exists() else []
    source_metrics = json.loads((DATA / 'raw_bvh_screening.json').read_text())
    used_sources = {j['path'] for j in jobs}
    for row in source_metrics:
        row['selected_for_mapping'] = row['path'] in used_sources
        if not row['selected_for_mapping']:
            row['selection_note'] = 'Excluded: running, non-walking gestures, low-confidence gait, or converted duplicate'
    catalog = {'scan_date': '2026-12-09', 'scope': 'readable local home directories; no remote datasets downloaded',
               'unique_bvh_groups': raw_groups,
               'raw_bvh_screening': source_metrics,
               'existing_lafan_clip_ids': existing_lafan,
               'motion_matching_note': 'resources/database.bin derives from LAFAN1 walk1_subject5 and walk4_subject1; those original recordings are already included',
               'fbx_note': '348 Walk FBX files found in gmr_ws/src/gmr/dataset/Animations/Walk; all excluded at explicit user request',
               'mapped_references': results, 'jobs': jobs,
               'viewer': data['index']['local_walking']}
    write_json(DATA / 'catalog.json', catalog)
    print(json.dumps(data['index']['local_walking'], ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--solve-only', action='store_true')
    parser.add_argument('--import-only', action='store_true')
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    jobs = make_plan()
    assert len(jobs) == 31
    write_json(DATA / 'plan.json', jobs)
    results = []
    if args.import_only:
        results = [json.loads((DATA / 'motions' / (j['key'] + '.json')).read_text()) for j in jobs]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(solve_job, job): job for job in jobs}
            completed = {}
            for future in concurrent.futures.as_completed(futures):
                item = future.result()
                completed[item['key']] = item
                print(f"Solved {len(completed)}/{len(jobs)}: {item['key']} ({item['frames']} frames)", flush=True)
            results = [completed[job['key']] for job in jobs]
    if not args.solve_only:
        import_results(results, jobs)


if __name__ == '__main__':
    main()
