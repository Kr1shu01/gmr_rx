"""Decode official ASF/AMC, retarget 37 selected walks, extend offline viewer.

ASF lengths use CMU's inch / 0.45 scale. ASF segment endpoints differ from
BVH joint origins; origins below explicitly use each segment's parent endpoint.
IK frames are anatomical frames derived from measured segment directions, not
the unrelated Xsens rotation offsets. Original root path and timing are kept.
"""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import re
import sys
import warnings

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
GMR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GMR))
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R
from scripts import import_local_human_walks as common
from scripts.download_cmu69_walks import NUMBERS
from scripts import cmu69_foot_safety as safety

SOURCE = GMR / 'dataset/cmu_official/69'
OUT = common.DATA / 'motions'
IK = GMR / 'general_motion_retargeting/ik_configs/cmu_asf_to_linglong21_20261126_23dof.json'
A = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])
# CMU rest pose faces +Z, has left along +X, and up along +Y.
CANONICAL = np.array([[0., 1, 0], [0, 0, 1], [1, 0, 0]])


def parse_asf(path):
    text = path.read_text()
    bones = {}
    for block in re.findall(r'\bbegin\s+(.*?)\bend\b', text.split(':bonedata')[1].split(':hierarchy')[0], re.S):
        fields = {p[0]: p[1:] for line in block.splitlines() if (p := line.split())}
        assert fields['axis'][3] == 'XYZ'
        bones[fields['name'][0]] = {
            'direction': normalize(np.array(fields['direction'], float)),
            'length': float(fields['length'][0]) * .0254 / .45,
            'C': R.from_euler('xyz', np.array(fields['axis'][:3], float), degrees=True).as_matrix(),
            'dof': fields.get('dof', []),
        }
    parents = {}
    for line in text.split(':hierarchy')[1].splitlines():
        p = line.split()
        if len(p) > 1:
            for child in p[1:]:
                parents[child] = p[0]
    order = []
    def visit(parent):
        for child, actual_parent in parents.items():
            if actual_parent == parent:
                order.append(child)
                visit(child)
    visit('root')
    assert set(order) == set(bones)
    return bones, parents, order


def load_amc(path):
    frames = []
    ids = []
    for line in path.read_text().splitlines():
        p = line.split()
        if not p or p[0][0] in '#:':
            continue
        if len(p) == 1 and p[0].isdigit():
            frames.append({})
            ids.append(int(p[0]))
        else:
            frames[-1][p[0]] = np.array(p[1:], float)
    assert ids == list(range(1, len(ids) + 1))
    return frames


def normalize(v):
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    assert np.min(norm) > 1e-7
    return v / norm


def zx_frame(z, x):
    z = normalize(z)
    x = x - (x * z).sum(-1, keepdims=True) * z
    x = normalize(x)
    y = normalize(np.cross(z, x))
    return np.stack((x, y, z), axis=-1)


def tracks(path):
    bones, parents, order = parse_asf(SOURCE / '69.asf')
    frames = load_amc(path)
    n = len(frames)
    root = np.array([f['root'] for f in frames])
    pos = {'root': root[:, :3] * .0254 / .45}
    rot = {'root': R.from_euler('xyz', root[:, 3:], degrees=True).as_matrix()}
    for name in order:
        bone = bones[name]
        angles = np.zeros((n, 3))
        if bone['dof']:
            values = np.array([f[name] for f in frames])
            assert values.shape == (n, len(bone['dof']))
            for i, channel in enumerate(bone['dof']):
                angles[:, 'xyz'.index(channel[1])] = values[:, i]
        local = bone['C'] @ R.from_euler('xyz', angles, degrees=True).as_matrix() @ bone['C'].T
        rot[name] = rot[parents[name]] @ local
        pos[name] = pos[parents[name]] + (rot[name] @ bone['direction']) * bone['length']
        np.testing.assert_allclose(np.linalg.norm(pos[name] - pos[parents[name]], axis=1), bone['length'], atol=1e-12)
    # Convert Y-up to Z-up, metres, once. Keep rotations in global axes.
    pos = {k: v @ A.T for k, v in pos.items()}
    rot = {k: A @ v for k, v in rot.items()}
    body = rot['root'] @ CANONICAL
    forward, left = body[:, :, 0], body[:, :, 1]
    result = {'Hips': (pos['root'], body),
              'Spine2': (pos['upperback'], rot['thorax'] @ CANONICAL)}
    # Thigh/knee frame: z points proximally, x follows the segment's sagittal
    # forward axis. Correct the target's slightly offset neutral thigh vector.
    robot_thigh_rest = zx_frame(np.array([[.049972, 0, .304]]), np.array([[1., 0, 0]]))[0]
    for side, prefix in [('Left', 'l'), ('Right', 'r')]:
        hip = pos[prefix + 'hipjoint']
        knee = pos[prefix + 'femur']
        ankle = pos[prefix + 'tibia']
        shoulder = pos[prefix + 'clavicle']
        elbow = pos[prefix + 'humerus']
        wrist = pos[prefix + 'radius']
        thigh = zx_frame(hip - knee, rot[prefix + 'femur'][:, :, 2]) @ robot_thigh_rest.T
        shin = zx_frame(knee - ankle, rot[prefix + 'tibia'][:, :, 2])
        # The virtual foot sole uses ankle rotation and forward toe axis,
        # excluding independent toe curl from the ankle target.
        # ASF lateral foot roll contains edge pivots that exceed this robot's
        # ankle range. Preserve measured pitch/yaw, construct the sole lateral
        # axis from body heading instead (no joint clipping or time filtering).
        foot_x = normalize(rot[prefix + 'foot'][:, :, 2])
        foot_y = normalize(left - (left * foot_x).sum(-1, keepdims=True) * foot_x)
        foot = np.stack((foot_x, foot_y, np.cross(foot_x, foot_y)), axis=-1)
        upper = zx_frame(shoulder - elbow, forward)
        # For the forearm, x is elbow->wrist, z stays in the upper arm plane.
        arm_x = normalize(wrist - elbow)
        arm_z = shoulder - elbow
        arm_z -= (arm_z * arm_x).sum(-1, keepdims=True) * arm_x
        near_straight = np.linalg.norm(arm_z, axis=1) < .015
        arm_z[near_straight] = upper[near_straight, :, 2] - (upper[near_straight, :, 2] * arm_x[near_straight]).sum(-1, keepdims=True) * arm_x[near_straight]
        forearm = zx_frame(arm_z, arm_x)
        result.update({side + 'UpLeg': (hip, thigh), side + 'Leg': (knee, shin),
                       side + 'FootMod': (ankle, foot), side + 'Arm': (shoulder, upper),
                       side + 'ForeArm': (elbow, forearm), side + 'Hand': (wrist, forearm)})
    for name, (p, r) in result.items():
        np.testing.assert_allclose(np.linalg.det(r), 1, atol=1e-10)
    source_check = {'frames': n, 'fps': 120, 'unit_to_m': .0254 / .45,
                    'height_m': float(np.median(pos['head'][:, 2] - np.minimum(pos['lfoot'][:, 2], pos['rfoot'][:, 2]))),
                    'min_toe_z_m': float(min(pos['ltoes'][:, 2].min(), pos['rtoes'][:, 2].min())),
                    'max_root_height_m': float(pos['root'][:, 2].max())}
    assert .9 < source_check['height_m'] < 2.3
    return result, source_check


def description(number):
    if number <= 5: return '前走'
    if number <= 12: return '行走转弯'
    if number <= 19: return '原地转向'
    if number == 30: return '右转90度'
    if number <= 33: return '左转90度'
    if number <= 38: return '后退转弯'
    if number <= 41: return '后退原地转向'
    if number <= 49: return '侧移转向'
    return '侧移后退'


def job(number):
    path = SOURCE / f'69_{number:02d}.amc'
    return {'key': f'cmu69_{number:02d}', 'path': str(path), 'kind': 'cmu_asf_amc',
            'dataset': 'CMU 69', 'name': f'69_{number:02d} · {description(number)}',
            'source_sha256': common.sha(path), 'selection': 'user_selected_official_human_mocap'}


def prepare_config():
    config = json.loads(common.IK_PATH.read_text())
    for entry in config['ik_match_table1'].values():
        entry[4] = [1., 0, 0, 0]
    # No head/wrist activity; arm segment geometry drives the 4 active arm DoFs.
    config['ik_match_table1']['left_shoulder_yaw_link'][2] = 5
    config['ik_match_table1']['right_shoulder_yaw_link'][2] = 5
    config['ik_match_table1']['left_wrist_yaw_link'][2] = 0
    config['ik_match_table1']['right_wrist_yaw_link'][2] = 0
    common.write_json(IK, config)


def solve(number, limit=None):
    item = job(number)
    path = OUT / (item['key'] + (f'_test{limit}' if limit else '') + '.npz')
    signature = {'source_sha256': item['source_sha256'], 'skeleton_sha256': common.sha(SOURCE / '69.asf'),
                 'model_sha256': common.sha(common.MODEL23), 'ik_sha256': common.sha(IK), 'converter_version': 5,
                 'safety_code_sha256': common.sha(Path(safety.__file__)),
                 'safety_model_sha256': common.sha(common.MODEL23.with_name(safety.IK_FILE_NAME)),
                 'foot_orientation_policy': 'measured_forward_axis_with_heading_lateral_axis',
                 'heading_initialized': True, 'foot_collision_avoidance': True}
    if path.exists() and path.with_suffix('.json').exists():
        prior = json.loads(path.with_suffix('.json').read_text())
        if all(prior.get(k) == v for k, v in signature.items()):
            return prior
    raw_data, source_check = tracks(Path(item['path']))
    data, adaptation = safety.adapt_leg_targets(raw_data, mj.MjModel.from_xml_path(str(common.MODEL23)))
    indices = np.arange(0, source_check['frames'], 3)  # exact 120 -> 40 Hz; no speed change
    if limit: indices = indices[:limit]
    common.ROBOT_XML_DICT['cmu69_walk'] = common.MODEL23.with_name(safety.IK_FILE_NAME)
    common.IK_CONFIG_DICT['bvh']['cmu69_walk'] = IK
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Gimbal lock detected.*')
        solver = safety.FootSafeGmr('bvh', 'cmu69_walk', 1.75)
        quats = {name: R.from_matrix(r).as_quat(scalar_first=True) for name, (p, r) in data.items()}
        def frame(i): return {name: (p[i].copy(), quats[name][i].copy()) for name, (p, r) in data.items()}
        solver.seed(data['Hips'][0][0]*.93, quats['Hips'][0])
        for _ in range(40): solver.retarget(frame(0))
        q23 = np.asarray([solver.retarget(frame(i)) for i in indices])
    model23 = solver.model
    checks = common.validate(model23, q23)
    geometry_checks = safety.validate_geometry(model23, q23)
    model31 = mj.MjModel.from_xml_path(str(common.MODEL31))
    q31 = common.embed(q23, model23, model31)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, qpos=q31, active_qpos=q23, fps=40.,
                        joint_names=np.array([model31.joint(i).name for i in range(1, model31.njnt)]))
    source_output = common.DATA / 'cmu69_sources' / (item['key'] + '.npz')
    source_output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(source_output, fps=120., names=np.array(list(raw_data)),
                        positions=np.stack([p for p, r in raw_data.values()], axis=1),
                        rotations=np.stack([r for p, r in raw_data.values()], axis=1))
    metadata = {**signature, 'key': item['key'], 'source_path': item['path'],
                'dataset': item['dataset'], 'name': item['name'], 'fps': 40., 'frames': len(q31),
                'duration_s': (len(q31) - 1) / 40, 'selection': item['selection'],
                'active_dof': 23, 'display_dof': 31, 'checks': checks,
                'hip_adaptation': adaptation, 'geometry_checks': geometry_checks,
                'backtracked_ik_steps': solver.backtracked_steps,
                'source_checks': source_check, 'motion_sha256': common.sha(path)}
    common.write_json(path.with_suffix('.json'), metadata)
    return metadata


def install(results):
    # Feed all references to the idempotent existing installer; old packed motion
    # bytes must remain identical, including the 31 earlier reference clips.
    old_catalog = json.loads((common.DATA / 'catalog.json').read_text())
    old_results = [r for r in old_catalog['mapped_references'] if not r['key'].startswith('cmu69_')]
    old_jobs = [j for j in old_catalog['jobs'] if not j['key'].startswith('cmu69_')]
    common.import_results(old_results + results, old_jobs + [job(i) for i in NUMBERS])
    # Version both the index and clip URLs so browser/script caches cannot keep
    # showing the previous narrow-foot clips after a normal page reload.
    viewer_data = common.read_index()
    backup_hint = Path('/tmp/cmu69_foot_fix_backup.txt')
    old_backup = (backup_hint.read_text().strip() if backup_hint.exists()
                  else viewer_data['index']['local_walking'].get('cmu69_fix_backup'))
    revision='foot_safe_v5_'+common.sha(Path(safety.__file__))[:12]
    viewer_data['index']['local_walking'].update(cmu69_revision=revision,
              cmu69_fix_backup=old_backup, cmu69_minimum_foot_gap_m=safety.MIN_FOOT_GAP)
    by_key = {r['key']:r for r in results}
    for clip in viewer_data['index']['clips']:
        if clip.get('source_dataset') == 'CMU 69':
            item = by_key[clip['local_walk_key']]
            clip.update(retarget_version=5,geometry_checks=item['geometry_checks'],
                        hip_adaptation=item['hip_adaptation'])
    (common.VIEWER/'data/index.js').write_text('window.__PV_DATA = '+json.dumps(viewer_data,ensure_ascii=False,separators=(',',':'))+';\n')
    html=common.VIEWER/'index.html'
    html.write_text(re.sub(r'(<script src="(?:data/index|offline|local-walking)\.js)(?:\?[^\"]*)?(\")',
                          lambda m:m[1]+'?v='+revision+m[2],html.read_text()))
    common.write_json(common.DATA/'cmu69_fix_report.json',{
        'revision':revision,'original_motion_backup':old_backup,
        'clips':37,'frame_rate':40,'active_dof':23,
        'minimum_envelope_clearance_m':min(r['geometry_checks']['minimum_foot_envelope_clearance_m'] for r in results),
        'minimum_mesh_and_sole_floor_clearance_m':min(r['geometry_checks']['minimum_mesh_and_sole_floor_clearance_m'] for r in results),
        'maximum_joint_step_rad':max(r['checks']['max_joint_step_rad'] for r in results),
        'maximum_absolute_hip_roll_degrees':max(r['geometry_checks']['maximum_absolute_hip_roll_degrees'] for r in results),
        'ik_only_model':str(common.MODEL23.with_name(safety.IK_FILE_NAME)),
        'robot_display_and_training_model_unchanged':True})
    catalog_path = common.DATA / 'catalog.json'
    catalog = json.loads(catalog_path.read_text())
    catalog['scope'] = 'Local human mocap inventory plus 37 user-selected official CMU downloads; all game FBX excluded'
    catalog['cmu69_download_manifest'] = str(SOURCE / 'download_manifest.json')
    common.write_json(catalog_path, catalog)
    common.write_json(common.DATA / 'cmu69_manifest.json', results)
    readme = common.VIEWER / 'README.txt'
    text = readme.read_text()
    text = re.sub(r'默认进入“真人行走”，共 .*?条本地真人动捕重定向参考。',
                  '默认进入“真人行走”，共 80 条：12 条原有 LAFAN1 回放，加 68 条真人动捕重定向参考。', text)
    marker = '\nCMU 69 真人行走补充'
    if marker in text: text = text[:text.index(marker)]
    text += '\nCMU 69 真人行走补充（2026-12-09）\n新增37条官方真人动捕重定向参考，共80条真人行走。使用“CMU 69”筛选。\n原ASF/AMC：../dataset/cmu_official/69；清单：data/local_walking/cmu69_manifest.json。\n原生120Hz按每3帧采样为40Hz，保留原始时长；头部和手腕锁定，23活动关节。\n这些是GMR参考，尚无30k策略跟踪结果。\n'
    text += '\nCMU 脚距修正版 v5：37段重新重定向，按髋宽调整腿部目标、初始化朝向；脚掌真实网格外包络间距至少2.5cm，脚掌网格及足底碰撞体离地至少5mm；每个40Hz输出帧关节变化最多0.20rad。\n对比页 cmu69-compare.html 保留修复前结果，并默认显示已安装的修复后结果。修复记录：data/local_walking/cmu69_fix_report.json。\n'
    readme.write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', type=int)
    parser.add_argument('--limit-frames', type=int)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--import-only', action='store_true')
    args = parser.parse_args()
    prepare_config()
    safety.prepare_ik_model(common.MODEL23)
    numbers = [args.only] if args.only else NUMBERS
    if args.import_only:
        results = [json.loads((OUT / f'cmu69_{i:02d}.json').read_text()) for i in numbers]
    else:
        results = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(solve, i, args.limit_frames): i for i in numbers}
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                results.append(result)
                print(f"Solved {len(results)}/{len(numbers)}: {result['name']} {result['frames']} frames; foot min {result['checks']['lowest_foot_collision_z_m']:.3f}m", flush=True)
        results.sort(key=lambda r: r['key'])
    if not args.only and not args.limit_frames: install(results)


if __name__ == '__main__': main()
