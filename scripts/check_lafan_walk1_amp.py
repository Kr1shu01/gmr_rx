"""Validate forward-only AMP clips, mirror FK, velocities and HTML alignment."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R
from scripts import retarget_lafan_walk1_subject1 as task
from scripts import cmu69_foot_safety as safety
from scripts import import_local_human_walks as common
from scripts.retarget_bao007_linglong21 import ENDS,validate


def main():
    manifest=json.loads((task.OUTPUT/'manifest.json').read_text())
    assert common.sha(task.SOURCE)==manifest['source_sha256']
    assert common.sha(common.MODEL23)==manifest['robot_sha256']
    provenance=manifest['provenance']
    assert provenance['trajectory']=='html_blue_reference'
    assert not provenance['policy_rollout_used'] and not provenance['fresh_ik_used']
    assert common.sha(provenance['packed_clip'])==provenance['packed_clip_sha256']
    assert manifest['selection']=='forward_straight_walking_only'
    assert set(manifest['clips'])=={key+suffix for key in task.SEGMENTS for suffix in ('','_mirror')}
    assert {p.stem for p in task.JSON_DIR.rglob('*.json')}==set(manifest['clips'])
    bao=json.loads((task.JSON_DIR.parent/'NewSession-007bao_walk.json').read_text())
    model=mj.MjModel.from_xml_path(str(common.MODEL23.with_name(safety.IK_FILE_NAME)))
    state=mj.MjData(model);body_ids=[model.body(n).id for n in ENDS]
    assert model.nq==30 and model.nu==23
    poses={};frames={};report={}
    for stem,item in manifest['clips'].items():
        path=Path(item['path']);doc=json.loads(path.read_text());f=np.asarray(doc['Frames'])
        assert common.sha(path)==item['sha256']
        assert path.parent.name==item['speed_group']==task.speed_group(item['forward_selection_metrics'])
        assert doc['JointNames']==bao['JointNames']
        for key in ['LoopMode','FrameDuration','EnableCycleOffsetPosition','EnableCycleOffsetRotation']:
            assert doc[key]==bao[key]
        assert doc['RetargetRobot']==bao['RetargetRobot']
        assert f.shape==(item['frames'],83) and np.isfinite(f).all()
        assert len(doc['JointNames'])==23 and doc['FrameDuration']==.025
        q=np.column_stack([f[:,:3],f[:,[6,3,4,5]],f[:,7:30]])
        np.testing.assert_allclose(np.linalg.norm(q[:,3:7],axis=1),1,atol=2e-9)
        q[:,3:7]/=np.linalg.norm(q[:,3:7],axis=1)[:,None]
        poses[stem]=q;frames[stem]=f
        checks=validate(model,q);geometry=task.geometry_report(model,q)
        # Preserve the original HTML reference, rather than imposing the
        # unrelated fresh-IK profile's 25 mm / 5 mm clearance constraints.
        assert geometry['minimum_foot_envelope_clearance_m']>0
        assert geometry['minimum_mesh_and_sole_floor_clearance_m']>-.006
        np.testing.assert_allclose(q[0,:2],0,atol=1e-9)
        np.testing.assert_allclose(R.from_quat(q[0,3:7],scalar_first=True).as_euler('xyz')[2],0,atol=2e-9)
        end_world=[]
        for pose in q:
            state.qpos[:]=pose;mj.mj_kinematics(model,state);end_world.append(state.xpos[body_ids].copy())
        end_world=np.asarray(end_world)
        rotation=R.from_quat(q[:,3:7],scalar_first=True)
        expected_end=np.einsum('nij,nkj->nki',rotation.as_matrix().transpose(0,2,1),end_world-q[:,None,:3]).reshape(len(q),12)
        np.testing.assert_allclose(f[:,30:42],expected_end,atol=3e-8)
        def derivative(values):
            v=np.diff(values,axis=0)/.025
            return np.vstack([v,v[-1]])
        np.testing.assert_allclose(f[:,42:45],rotation.inv().apply(derivative(q[:,:3])),atol=1e-7)
        angular=(rotation[:-1].inv()*rotation[1:]).as_rotvec()/.025
        np.testing.assert_allclose(f[:,45:48],np.vstack([angular,angular[-1]]),atol=1e-7)
        np.testing.assert_allclose(f[:,48:71],derivative(f[:,7:30]),atol=1e-7)
        np.testing.assert_allclose(f[:,71:83],derivative(f[:,30:42]),atol=1e-7)
        base=stem.replace('_mirror','');start,end=task.SEGMENTS[base][:2]
        assert len(f)==round((end-start)/.025)
        assert doc['SourceTimeRangeSeconds']==[start,end]
        median_velocity=float(np.median(f[:,42]))
        assert doc['MotionCategory']=='forward_straight_walk'
        assert np.min(f[:,42])>.5,'Non-forward/slow frame included'
        # Check exported velocities and accumulated direction independently of
        # the interval selector. Pelvis sway is normal; no sustained yaw turn.
        euler=rotation.as_euler('xyz');heading=np.unwrap(euler[:,2])
        assert abs(np.rad2deg(heading[-1]-heading[0]))<6
        assert np.rad2deg(np.ptp(heading))<15
        displacement=np.linalg.norm(q[-1,:2]-q[0,:2])
        path_length=np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1).sum()
        assert displacement/path_length>.995
        assert np.percentile(abs(f[:,43]),95)<.25*median_velocity
        report[stem]={'frames':len(f),'duration_s':len(f)*.025,
                      'minimum_foot_envelope_gap_cm':geometry['minimum_foot_envelope_clearance_m']*100,
                      'minimum_mesh_and_sole_floor_clearance_cm':geometry['minimum_mesh_and_sole_floor_clearance_m']*100,
                      'maximum_joint_step_rad':checks['max_joint_step_rad'],
                      'median_forward_body_velocity_m_s':median_velocity,
                      'minimum_forward_body_velocity_m_s':float(np.min(f[:,42])),
                      'path_straightness':float(displacement/path_length),
                      'net_heading_change_degrees':float(np.rad2deg(heading[-1]-heading[0]))}
    # Independently decode the BLUE packed buffer and reconstruct the expected
    # poses. Check all body transforms against the full HTML model with only
    # the eight explicitly locked coordinates zeroed, not just waist angles.
    import base64,gzip
    packed=Path(provenance['packed_clip']).read_text()
    clip_args=json.loads('['+packed[packed.index('(')+1:packed.rindex(')')]+']')
    n=clip_args[1];raw=gzip.decompress(base64.b64decode(clip_args[3]))
    html=np.empty((n,38))
    html[:,:3]=np.frombuffer(raw[:n*12],'<f4').reshape(3,n).T
    html[:,3:]=np.frombuffer(raw[n*12:],'<f2').reshape(35,n).T
    html[:,3:7]/=np.linalg.norm(html[:,3:7],axis=1)[:,None]
    full=mj.MjModel.from_xml_path(str(common.MODEL31));full_state=mj.MjData(full)
    names=[full.joint(i).name for i in range(1,full.njnt)]
    from scipy.spatial.transform import Slerp
    times=np.arange(n)/provenance['html_fps'];max_joint_error=0.;max_position_error=0.;max_rotation_error=0.
    tilt=[]
    for key,(start,end,label) in task.SEGMENTS.items():
        query=start+np.arange(len(poses[key]))*.025
        expected=np.empty((len(query),38))
        for column in [0,1,2,*range(7,38)]:expected[:,column]=np.interp(query,times,html[:,column])
        expected[:,3:7]=Slerp(times,R.from_quat(html[:,3:7],scalar_first=True))(query).as_quat(scalar_first=True)
        yaw=R.from_quat(expected[0,3:7],scalar_first=True).as_euler('xyz')[2]
        rotate=R.from_euler('z',-yaw)
        expected[:,:2]-=expected[0,:2].copy()
        expected[:,:3]=rotate.apply(expected[:,:3])
        expected[:,3:7]=(rotate*R.from_quat(expected[:,3:7],scalar_first=True)).as_quat(scalar_first=True)
        for locked in task.LOCKED:expected[:,7+names.index(locked)]=0
        for j,name in enumerate(bao['JointNames']):
            error=np.abs(poses[key][:,7+j]-expected[:,7+names.index(name)]).max()
            max_joint_error=max(max_joint_error,float(error))
        np.testing.assert_allclose(poses[key][:,:3],expected[:,:3],atol=1e-9)
        for a,b in zip(poses[key],expected):
            state.qpos[:]=a;full_state.qpos[:]=b
            mj.mj_kinematics(model,state);mj.mj_kinematics(full,full_state)
            for bid in range(1,model.nbody):
                fid=full.body(model.body(bid).name).id
                max_position_error=max(max_position_error,float(np.linalg.norm(state.xpos[bid]-full_state.xpos[fid])))
                max_rotation_error=max(max_rotation_error,float(np.abs(state.xmat[bid]-full_state.xmat[fid]).max()))
            z=state.xmat[model.body('waist_roll_link').id].reshape(3,3)[:,2]
            forward=R.from_quat(a[3:7],scalar_first=True).as_matrix()[:,0];forward[2]=0;forward/=np.linalg.norm(forward)
            tilt.append(np.rad2deg(np.arctan2(z@forward,z[2])))
    assert max_joint_error<1e-9,max_joint_error
    assert max_position_error<5e-9,max_position_error
    assert max_rotation_error<5e-9,max_rotation_error
    reflection=np.diag([1.,-1,1])
    for key in task.SEGMENTS:
        a,b=poses[key],poses[key+'_mirror']
        np.testing.assert_allclose(b[:,:3],a[:,:3]@reflection,atol=1e-9)
        ra=R.from_quat(a[:,3:7],scalar_first=True).as_matrix()
        rb=R.from_quat(b[:,3:7],scalar_first=True).as_matrix()
        np.testing.assert_allclose(rb,reflection@ra@reflection,atol=3e-9)
        np.testing.assert_allclose(frames[key+'_mirror'][:,42:45],frames[key][:,42:45]*[1,-1,1],atol=2e-8)
        np.testing.assert_allclose(frames[key+'_mirror'][:,45:48],frames[key][:,45:48]*[-1,1,-1],atol=2e-8)
    for name,sha in manifest['preserved_bao007_sha256'].items():assert common.sha(task.JSON_DIR.parent/name)==sha
    common.write_json(task.OUTPUT/'validation.json',{'clips':report,'joint_names_and_layout_match_bao007':True,
                      'all_velocity_and_endpoint_fields_recomputed_and_verified':True,
                      'selection':'forward_straight_walking_only','turns_sideways_and_backward_excluded':True,
                      'bao007_files_verified_unchanged':14,'mirrors_verified':True,
                      'html_blue_reference_alignment':{
                          'maximum_active_joint_error_rad':max_joint_error,
                          'maximum_body_position_error_m':max_position_error,
                          'maximum_body_rotation_matrix_error':max_rotation_error,
                          'world_torso_forward_tilt_percentiles_degrees':np.percentile(tilt,[0,50,100]).tolist(),
                          'comparison':'All bodies at every non-mirrored frame; same HTML reference resampled to 40 Hz with requested head/wrist locks.'}})
    print('HTML blue reference verified at every output frame: max body position error',max_position_error,'m')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
