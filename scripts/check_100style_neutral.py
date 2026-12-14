"""Verify original data, preserved clips, playback geometry and motion tracking."""
import base64
import gzip
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from scripts import import_100style_neutral as importer
from scripts import import_local_human_walks as common
from scripts import cmu69_foot_safety as safety


def main():
    manifest=json.loads(importer.MANIFEST.read_text())
    data=common.read_index();index=data['index'];clips=index['clips']
    new=[c for c in clips if c.get('source_dataset')==importer.DATASET]
    assert len(new)==5 and len({c['id'] for c in new})==5
    assert len(clips)==553
    assert index['summary']['clips']==448 and index['summary']['passed']==448
    assert index['local_walking']['cmu69_revision'].startswith('foot_safe_v5_')
    backup=Path(manifest['backup']);old=(backup/'data/index.js').read_text()
    old=json.JSONDecoder().raw_decode(old[old.index('{'):])[0]
    for clip in old['index']['clips']:
        if clip.get('source_dataset')!=importer.DATASET:
            assert clips[clip['id']]==clip,clip['id']
            assert common.sha(common.VIEWER/'data/clips'/f"{clip['id']}.js")==manifest['original_clip_hashes'][f"{clip['id']}.js"]
    downloads=json.loads((importer.SOURCE/'download_manifest.json').read_text())
    for item in downloads['files']:assert common.sha(item['path'])==item['sha256']
    model=mj.MjModel.from_xml_path(str(common.MODEL23.with_name(safety.IK_FILE_NAME)))
    state=mj.MjData(model);geometry=safety.FootGeometryLimit(model)
    feet=[model.body(s+'_ankle_roll_link').id for s in ['left','right']]
    rows=[]
    for clip,item in zip(new,manifest['files']):
        assert clip['local_walk_key']==item['key']
        assert clip['reference_only'] and clip['passed'] is None and clip['fell_at'] is None
        assert item['source_sha256']==common.sha(item['source_path'])
        assert item['ik_sha256']==common.sha(importer.IK)
        assert item['safety_code_sha256']==common.sha(Path(safety.__file__))
        source_path=common.DATA/'100style_sources'/(item['key']+'.npz')
        assert common.sha(source_path)==item['targets_sha256']
        with np.load(source_path) as source,np.load(common.DATA/'motions'/(item['key']+'.npz')) as saved:
            q=saved['qpos'];names=list(saved['joint_names']);active=saved['active_qpos']
            assert q.shape==(clip['frames'],38) and active.shape==(len(q),30)
            assert np.isfinite(q).all() and float(saved['fps'])==40
            for j,name in enumerate(names):
                if name.startswith('head_') or '_wrist_' in name:assert np.max(np.abs(q[:,7+j]))==0
            assert source['source_frame'][0]==item['source_checks']['source_start_frame']
            assert source['source_frame'][-1]<=item['source_checks']['source_end_exclusive']-1+1e-6
            duration=(item['source_checks']['trimmed_frames']-1)/60
            assert 0<=duration-(len(q)-1)/40<.025+1e-6
            text=(common.VIEWER/'data/clips'/f"{clip['id']}.js").read_text()
            identifier,n,encoded,ref=json.loads('['+text[text.index('(')+1:text.rindex(')')]+']')
            assert identifier==clip['id'] and n==len(q) and ref is None
            raw=gzip.decompress(base64.b64decode(encoded))
            packed=np.column_stack([np.frombuffer(raw[:12*n],'<f4').reshape(3,n).T,
                                    np.frombuffer(raw[12*n:],'<f2').reshape(35,n).T])
            assert np.max(np.abs(q-packed))<.0021
            pq=np.column_stack([packed[:,:7],packed[:,[7+names.index(model.joint(i).name) for i in range(1,model.njnt)]]])
            pq[:,3:7]/=np.linalg.norm(pq[:,3:7],axis=1)[:,None]
            gaps=[];floor=[];actual=[]
            for row in pq:
                state.qpos[:]=row;mj.mj_kinematics(model,state)
                gap,z=geometry.distances(state);gaps.append(gap);floor.append(z);actual.append(state.xpos[feet].copy())
            assert min(gaps)>=.022 and min(floor)>=.002
            limits=model.jnt_range[1:]
            assert np.all(active[:,7:]>=limits[:,0]-1e-5) and np.all(active[:,7:]<=limits[:,1]+1e-5)
            assert np.abs(np.diff(active[:,7:],axis=0)).max()<=safety.MAX_JOINT_STEP+1e-6
            human_names=list(source['names']);root=source['positions'][:,human_names.index('Hips')]
            rotation=source['rotations'][:,human_names.index('Hips')]
            target=source['ik_positions'][:,[human_names.index('LeftFootMod'),human_names.index('RightFootMod')]]
            error=np.asarray(actual)-target
            root_error=np.linalg.norm(pq[:,:2]-.93*root[:,:2],axis=1)
            angle=Rotation.from_matrix(rotation.transpose(0,2,1)@Rotation.from_quat(pq[:,3:7],scalar_first=True).as_matrix()).magnitude()
            result={'name':clip['name'],'frames':n,'duration_s':(n-1)/40,
                    'packed_minimum_foot_envelope_gap_cm':float(min(gaps)*100),
                    'packed_minimum_mesh_and_sole_floor_clearance_cm':float(min(floor)*100),
                    'ankle_target_rmse_cm':float(np.sqrt(np.mean(np.sum(error**2,axis=-1)))*100),
                    'maximum_root_xy_error_cm':float(root_error.max()*100),
                    'maximum_root_orientation_error_degrees':float(np.rad2deg(angle.max())),
                    'maximum_joint_step_rad':float(np.abs(np.diff(active[:,7:],axis=0)).max()),
                    'contains_mixed_transitions':item['source_checks']['contains_mixed_transitions']}
            assert result['ankle_target_rmse_cm']<6,result
            assert result['maximum_root_xy_error_cm']<12,result
            assert result['maximum_root_orientation_error_degrees']<25,result
            if item['key'].endswith('_ID'):
                assert result['maximum_joint_step_rad']<.03,result
                assert np.linalg.norm(np.diff(pq[:,:2],axis=0),axis=1).max()<.005,'standing root jitter'
            rows.append(result)
    report={'clips':rows,'total_seconds':sum(r['duration_s'] for r in rows),
            'previous_packed_clips_verified_unchanged':548,'head_and_wrists_locked':True,
            'all_joint_limits_and_geometry_checks_passed':True,'policy_tracking_evaluated':False}
    common.write_json(common.DATA/'100style_neutral_validation.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
