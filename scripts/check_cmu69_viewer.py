"""Check provenance, locked joints, frame packing, IDs, and previous clip hashes."""
import base64
import gzip
import hashlib
import json
from pathlib import Path
import sys

GMR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GMR))
import numpy as np
from scripts import import_local_human_walks as common
from scripts.download_cmu69_walks import NUMBERS
from scripts import cmu69_foot_safety as safety
import mujoco as mj
from scipy.spatial.transform import Rotation


def main():
    data = common.read_index()
    clips = data['index']['clips']
    cmu = [c for c in clips if c.get('source_dataset') == 'CMU 69']
    assert len(cmu) == 37
    assert [c['id'] for c in clips] == list(range(len(clips)))
    assert len({c['local_walk_key'] for c in cmu}) == 37
    assert data['index']['summary']['clips'] == 448
    assert data['index']['summary']['passed'] == 448
    manifest = json.loads((GMR / 'dataset/cmu_official/69/download_manifest.json').read_text())
    assert manifest['selected_motion_count'] == 37
    for f in manifest['files']:
        assert common.sha(f['file']) == f['sha256']
    snapshot = Path('/tmp/pre_cmu69_clip_sha256.json')
    preserved = 0
    if snapshot.exists():
        for name, digest in json.loads(snapshot.read_text()).items():
            assert common.sha(common.VIEWER / 'data/clips' / name) == digest, name
            preserved += 1
    max_error = 0.
    metadata = []
    safety_model = mj.MjModel.from_xml_path(str(common.MODEL23.with_name(safety.IK_FILE_NAME)))
    minimum_packed_gap = float('inf')
    minimum_packed_floor = float('inf')
    tracking_checks=[]
    foot_ids=[safety_model.body(side+'_ankle_roll_link').id for side in ['left','right']]
    for number, clip in zip(NUMBERS, cmu):
        assert clip['local_walk_key'] == f'cmu69_{number:02d}'
        assert clip['reference_only'] and clip['passed'] is None
        assert clip['fell_at'] is None and clip['contact'] is None
        saved_path = common.DATA / 'motions' / f'cmu69_{number:02d}.npz'
        item = json.loads(saved_path.with_suffix('.json').read_text())
        assert item['converter_version'] == 5
        assert item['heading_initialized'] and item['foot_collision_avoidance']
        assert item['safety_code_sha256'] == common.sha(Path(safety.__file__))
        assert item['safety_model_sha256'] == common.sha(common.MODEL23.with_name(safety.IK_FILE_NAME))
        assert item['source_sha256'] == common.sha(clip['source_path'])
        assert item['motion_sha256'] == common.sha(saved_path)
        with np.load(saved_path) as saved:
            q = saved['qpos']
            names = list(saved['joint_names'])
            assert q.shape == (clip['frames'], 38)
            assert np.isfinite(q).all()
            assert float(saved['fps']) == clip['fps'] == 40
            assert saved['active_qpos'].shape == (len(q), 30)
            for i, name in enumerate(names):
                if name.startswith('head_') or '_wrist_' in name:
                    assert np.max(np.abs(q[:, 7+i])) == 0, name
            np.testing.assert_allclose(np.linalg.norm(q[:, 3:7], axis=1), 1, atol=1e-8)
            packed = (common.VIEWER / 'data/clips' / f"{clip['id']}.js").read_text()
            identifier, count, encoded, reference = json.loads('[' + packed[packed.index('(')+1:packed.rindex(')')] + ']')
            assert identifier == clip['id'] and count == len(q) and reference is None
            raw = gzip.decompress(base64.b64decode(encoded))
            assert len(raw) == len(q) * (3*4 + 35*2)
            restored = np.column_stack((np.frombuffer(raw[:12*count], '<f4').reshape(3,count).T,
                                       np.frombuffer(raw[12*count:], '<f2').reshape(35,count).T))
            error = np.max(np.abs(restored - q))
            assert error < .0021
            max_error = max(max_error, float(error))
            safety.validate_geometry(safety_model,saved['active_qpos'])
            packed23 = np.column_stack([restored[:,:7],restored[:,[7+names.index(safety_model.joint(i).name) for i in range(1,safety_model.njnt)]]])
            packed23[:,3:7] /= np.linalg.norm(packed23[:,3:7],axis=1)[:,None]
            geo=safety.FootGeometryLimit(safety_model);state=mj.MjData(safety_model)
            packed_feet=[]
            for row in packed23:
                state.qpos[:]=row;mj.mj_kinematics(safety_model,state)
                gap,floor=geo.distances(state)
                minimum_packed_gap=min(minimum_packed_gap,gap)
                minimum_packed_floor=min(minimum_packed_floor,floor)
                packed_feet.append(state.xpos[foot_ids].copy())
            with np.load(common.DATA/'cmu69_sources'/f'cmu69_{number:02d}.npz') as source:
                human_names=list(source['names']);positions=source['positions'][::3];rotation=source['rotations'][::3,human_names.index('Hips')]
                root=positions[:,human_names.index('Hips')]
                left=rotation[:,:,1].copy();left[:,2]=0;left/=np.linalg.norm(left,axis=1)[:,None]
                target=.9*positions[:,[human_names.index('LeftFootMod'),human_names.index('RightFootMod')]]+.03*root[:,None]
                shift=item['hip_adaptation']['target_outward_shift_per_leg_m']
                target[:,0]+=shift*left;target[:,1]-=shift*left
            root_error=np.linalg.norm(packed23[:,:2]-.93*root[:,:2],axis=1)
            orientation_error=Rotation.from_matrix(rotation.transpose(0,2,1)@Rotation.from_quat(packed23[:,3:7],scalar_first=True).as_matrix()).magnitude()
            tracking={'key':clip['local_walk_key'],
                      'ankle_target_rmse_cm':float(np.sqrt(np.mean(np.sum((np.asarray(packed_feet)-target)**2,axis=-1)))*100),
                      'root_xy_error_p95_cm':float(np.percentile(root_error,95)*100),
                      'root_xy_error_max_cm':float(root_error.max()*100),
                      'root_orientation_error_p95_degrees':float(np.rad2deg(np.percentile(orientation_error,95))),
                      'root_orientation_error_max_degrees':float(np.rad2deg(orientation_error.max()))}
            assert tracking['ankle_target_rmse_cm']<6,tracking
            assert tracking['root_xy_error_max_cm']<10,tracking
            assert tracking['root_orientation_error_max_degrees']<25,tracking
            tracking_checks.append(tracking)
        assert clip['frames'] == (item['source_checks']['frames'] + 2)//3
        assert item['checks']['joint_limit_violation_rad'] < 1e-5
        assert item['checks']['max_joint_step_rad'] <= safety.MAX_JOINT_STEP+1e-6
        metadata.append(item)
    assert minimum_packed_gap >= .022, minimum_packed_gap
    assert minimum_packed_floor >= .002, minimum_packed_floor
    report = {'cmu_clips': len(cmu), 'total_viewer_clips': len(clips),
              'human_walking_clips': sum(bool(c.get('human_walking')) for c in clips),
              'cmu_duration_minutes': sum(c['duration_s'] for c in metadata)/60,
              'previous_clips_verified_unchanged': preserved,
              'max_packing_error': max_error,
              'max_joint_step_rad': max(c['checks']['max_joint_step_rad'] for c in metadata),
              'lowest_foot_collision_z_m': min(c['checks']['lowest_foot_collision_z_m'] for c in metadata),
              'head_and_wrists_locked': True, 'all_within_joint_limits': True,
              'minimum_packed_foot_envelope_clearance_m':minimum_packed_gap,
              'minimum_packed_mesh_and_sole_floor_clearance_m':minimum_packed_floor,
              'all_foot_meshes_contained_in_verified_envelopes':True,
              'all_hip_roll_below_60_degrees':True,
              'maximum_ankle_target_rmse_cm':max(t['ankle_target_rmse_cm'] for t in tracking_checks),
              'tracking_checks':tracking_checks}
    common.write_json(common.DATA / 'cmu69_validation.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
