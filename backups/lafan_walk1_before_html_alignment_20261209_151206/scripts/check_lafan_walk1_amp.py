"""Validate the four exported AMP JSONs, mirror FK, velocities and source cuts."""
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
    assert common.sha(task.IK)==manifest['ik_sha256']
    assert set(manifest['clips'])=={'walk_turn','backward','walk_turn_mirror','backward_mirror'}
    assert len(list(task.JSON_DIR.glob('*.json')))==4
    bao=json.loads((task.JSON_DIR.parent/'NewSession-007bao_walk.json').read_text())
    model=mj.MjModel.from_xml_path(str(common.MODEL23.with_name(safety.IK_FILE_NAME)))
    state=mj.MjData(model);body_ids=[model.body(n).id for n in ENDS]
    assert model.nq==30 and model.nu==23
    poses={};frames={};report={}
    for stem,item in manifest['clips'].items():
        path=Path(item['path']);doc=json.loads(path.read_text());f=np.asarray(doc['Frames'])
        assert common.sha(path)==item['sha256']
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
        checks=validate(model,q);geometry=safety.validate_geometry(model,q)
        assert checks['max_joint_step_rad']<=safety.MAX_JOINT_STEP+1e-6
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
        if base=='backward':assert median_velocity<-.2,median_velocity
        else:assert median_velocity>.2,median_velocity
        report[stem]={'frames':len(f),'duration_s':len(f)*.025,
                      'minimum_foot_envelope_gap_cm':geometry['minimum_foot_envelope_clearance_m']*100,
                      'minimum_mesh_and_sole_floor_clearance_cm':geometry['minimum_mesh_and_sole_floor_clearance_m']*100,
                      'maximum_joint_step_rad':checks['max_joint_step_rad'],
                      'median_forward_body_velocity_m_s':median_velocity}
    reflection=np.diag([1.,-1,1])
    for key in task.SEGMENTS:
        a,b=poses[key],poses[key+'_mirror']
        np.testing.assert_allclose(b[:,:3],a[:,:3]@reflection,atol=1e-9)
        ra=R.from_quat(a[:,3:7],scalar_first=True).as_matrix()
        rb=R.from_quat(b[:,3:7],scalar_first=True).as_matrix()
        np.testing.assert_allclose(rb,reflection@ra@reflection,atol=3e-9)
        np.testing.assert_allclose(frames[key+'_mirror'][:,42:45],frames[key][:,42:45]*[1,-1,1],atol=2e-8)
        np.testing.assert_allclose(frames[key+'_mirror'][:,45:48],frames[key][:,45:48]*[-1,1,-1],atol=2e-8)
    yaw=np.unwrap(R.from_quat(poses['walk_turn'][:,3:7],scalar_first=True).as_euler('xyz')[:,2])
    assert np.ptp(yaw)>np.deg2rad(160),'turns missing'
    for name,sha in manifest['preserved_bao007_sha256'].items():assert common.sha(task.JSON_DIR.parent/name)==sha
    common.write_json(task.OUTPUT/'validation.json',{'clips':report,'joint_names_and_layout_match_bao007':True,
                      'all_velocity_and_endpoint_fields_recomputed_and_verified':True,
                      'walk_turn_yaw_span_degrees':float(np.rad2deg(np.ptp(yaw))),
                      'bao007_files_verified_unchanged':14,'mirrors_verified':True})
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
