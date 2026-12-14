"""Export walk/turn + backward and their mirrors as Bao007-compatible AMP JSON.

LAFAN's local root axes are forward=Y,left=Z,up=X, unlike Xsens. Bone frames
are rebuilt geometrically, then solved with the existing 23-DoF foot-safe IK.
Native 30Hz timing is preserved by resampling to Bao007's 40Hz/83-column layout.
"""
import json
import os
from pathlib import Path
import sys
import warnings
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
GMR=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(GMR))
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R,Slerp
from general_motion_retargeting.utils.lafan_vendor.extract import read_bvh
from general_motion_retargeting.utils.lafan_vendor import utils
from scripts import import_local_human_walks as common
from scripts import cmu69_foot_safety as safety
from scripts.import_cmu69_walks import A,normalize,zx_frame
from scripts.retarget_bao007_linglong21 import mirror,export_frames,validate,validate_reflection,LOCKED
from scripts.retarget_bao007_linglong20 import centered

SOURCE=GMR/'dataset/lafan/walk1_subject1.bvh'
JSON_DIR=GMR/'dataset/json/linglong21/lafan1_walk1_subject1'
OUTPUT=GMR/'outputs/linglong21_lafan_walk1_subject1'
IK=GMR/'general_motion_retargeting/ik_configs/lafan1_walk1_subject1_to_linglong21_20261126_23dof.json'
CANONICAL=R.from_quat([.5,.5,.5,.5],scalar_first=True).as_matrix()
SEGMENTS={'walk_turn':(3.5,39.5,'行走和转弯'),'backward':(39.5,46.0,'后退')}
DT=.025


def load_tracks():
    anim=read_bvh(SOURCE)
    quat,pos=utils.quat_fk(anim.quats[:1382],anim.pos[:1382],anim.parents)
    positions=pos@A.T/100
    matrices=A@R.from_quat(quat.reshape(-1,4),scalar_first=True).as_matrix().reshape(*quat.shape[:2],3,3)
    p={name:positions[:,i] for i,name in enumerate(anim.bones)}
    r={name:matrices[:,i] for i,name in enumerate(anim.bones)}
    body=r['Hips']@CANONICAL
    forward,left=body[:,:,0],body[:,:,1]
    tracks={'Hips':(p['Hips'],body),'Spine2':(p['Spine2'],r['Spine2']@CANONICAL)}
    rest=zx_frame(np.array([[.049972,0,.304]]),np.array([[1.,0,0]]))[0]
    for side in ['Left','Right']:
        hip,knee,ankle=[p[side+name] for name in ['UpLeg','Leg','Foot']]
        shoulder,elbow,wrist=[p[side+name] for name in ['Arm','ForeArm','Hand']]
        thigh=zx_frame(hip-knee,r[side+'UpLeg'][:,:,1])@rest.T
        shin=zx_frame(knee-ankle,r[side+'Leg'][:,:,1])
        foot_x=normalize(r[side+'Toe'][:,:,0])
        foot_y=normalize(left-np.sum(left*foot_x,axis=1)[:,None]*foot_x)
        foot=np.stack((foot_x,foot_y,np.cross(foot_x,foot_y)),axis=-1)
        upper=zx_frame(shoulder-elbow,forward)
        arm_x=normalize(wrist-elbow)
        arm_z=shoulder-elbow
        arm_z-=np.sum(arm_z*arm_x,axis=1)[:,None]*arm_x
        fallback=upper[:,:,0]-np.sum(upper[:,:,0]*arm_x,axis=1)[:,None]*arm_x
        straight=np.linalg.norm(arm_z,axis=1)<.02
        arm_z[straight]=fallback[straight]
        forearm=zx_frame(arm_z,arm_x)
        tracks.update({side+'UpLeg':(hip,thigh),side+'Leg':(knee,shin),side+'FootMod':(ankle,foot),
                       side+'Arm':(shoulder,upper),side+'ForeArm':(elbow,forearm),side+'Hand':(wrist,forearm)})
    for xyz,mat in tracks.values():
        assert np.isfinite(xyz).all()
        np.testing.assert_allclose(np.linalg.det(mat),1,atol=1e-8)
    return tracks


def prepare(raw):
    safety.prepare_ik_model(common.MODEL23)
    model=mj.MjModel.from_xml_path(str(common.MODEL23.with_name(safety.IK_FILE_NAME)))
    state=mj.MjData(model);mj.mj_kinematics(model,state)
    geometry=safety.FootGeometryLimit(model)
    corrections=[]
    for side in ['Left','Right']:
        bid=model.body(side.lower()+'_ankle_roll_link').id
        local_min=min(point[2]-state.xpos[bid,2] for gid,point in geometry.sole_points(state) if model.geom_bodyid[gid]==bid)
        needed=-local_min+safety.QP_FLOOR_GAP
        height=raw[side+'FootMod'][0][:60,2]*.9+raw['Hips'][0][:60,2]*.03
        corrections.append(float(np.median(height))-needed)
    correction=float(np.mean(corrections));assert -.03<correction<.06
    config=json.loads((GMR/'general_motion_retargeting/ik_configs/cmu_asf_to_linglong21_20261126_23dof.json').read_text())
    for side in ['left','right']:
        config['ik_match_table1'][side+'_ankle_roll_link'][3]=[0,0,-correction]
        config['ik_match_table1'][side+'_elbow_link'][1:3]=[5,0]
    common.write_json(IK,config)
    return model,correction


def main():
    JSON_DIR.mkdir(parents=True,exist_ok=True);OUTPUT.mkdir(parents=True,exist_ok=True)
    old_bao={p.name:common.sha(p) for p in JSON_DIR.parent.glob('NewSession-007bao*.json')}
    assert len(old_bao)==14
    raw=load_tracks();model,correction=prepare(raw)
    query=np.arange(int(46/DT))*DT
    native=np.arange(len(raw['Hips'][0]))/30
    sampled={}
    for name,(p,r) in raw.items():
        xyz=np.column_stack([np.interp(query,native,p[:,i]) for i in range(3)])
        sampled[name]=(xyz,Slerp(native,R.from_matrix(r))(query).as_matrix())
    data,adaptation=safety.adapt_leg_targets(sampled,model)
    common.ROBOT_XML_DICT['lafan_walk1_amp']=common.MODEL23.with_name(safety.IK_FILE_NAME)
    common.IK_CONFIG_DICT['bvh']['lafan_walk1_amp']=IK
    quats={name:R.from_matrix(r).as_quat(scalar_first=True) for name,(p,r) in data.items()}
    def frame(i):return {name:(p[i].copy(),quats[name][i].copy()) for name,(p,r) in data.items()}
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Gimbal lock detected.*')
        solver=safety.FootSafeGmr('bvh','lafan_walk1_amp',1.75)
        solver.seed(data['Hips'][0][0]*.93,quats['Hips'][0])
        for _ in range(40):solver.retarget(frame(0))
        rows=[]
        for i in range(len(query)):
            rows.append(solver.retarget(frame(i)))
            if (i+1)%400==0:print(f'Solved {i+1}/{len(query)} frames',flush=True)
    q=np.asarray(rows)
    # Left/right shoe CADs are not perfectly symmetric. A shared 0.1 mm
    # clearance allowance keeps the mirrored mesh above the same 5 mm floor
    # bound; apply it before reflection so reflection remains exact.
    q[:,2]+=.0001
    names=[model.joint(i).name for i in range(1,model.njnt)]
    targets=[];config=json.loads(IK.read_text());root=data['Hips'][0]
    for name,(p,r) in data.items():
        entry=next(v for v in config['ik_match_table1'].values() if v[0]==name)
        targets.append(root*.93+(p-root)*config['human_scale_table'][name]+np.einsum('nij,j->ni',r,np.asarray(entry[3])))
    np.savez_compressed(OUTPUT/'source_trace.npz',names=np.array(list(data)),
                        positions=np.stack([p for p,r in sampled.values()],axis=1),
                        rotations=np.stack([r for p,r in sampled.values()],axis=1),
                        ik_positions=np.stack(targets,axis=1),active_qpos=q,source_time=query,fps=40.)
    manifest={'source_bvh':str(SOURCE),'source_sha256':common.sha(SOURCE),
              'robot':'LingLong21_20261126_23dof','robot_xml':str(common.MODEL23),
              'robot_sha256':common.sha(common.MODEL23),'ik_config':str(IK),'ik_sha256':common.sha(IK),
              'solver_code_sha256':common.sha(Path(safety.__file__)),
              'source_fps':30,'output_fps':40,'frame_duration':DT,'raw_frame_size':83,
              'locked_joints':sorted(LOCKED),'hip_adaptation':adaptation,
              'ankle_height_correction_m':correction,'calibration_source_seconds':[0,2],
              'mirror_cad_height_margin_m':.0001,
              'leading_idle_seconds_excluded':3.5,'source_window_end_seconds':46,
              'root_normalization':'Each original segment starts at XY=0 with yaw=0; mirrors reflect world Y and exchange left/right joints.',
              'clips':{},'preserved_bao007_sha256':old_bao}
    for key,(start,end,label) in SEGMENTS.items():
        original=q[int(round(start/DT)):int(round(end/DT))]
        yaw=R.from_quat(original[0,3:7],scalar_first=True).as_euler('xyz')[2]
        original=centered(original,yaw)
        mirrored=mirror(original,names)
        np.testing.assert_allclose(mirror(mirrored,names),original,atol=1e-12)
        mirror_error=validate_reflection(model,original,mirrored)
        for suffix,motion in [('',original),('_mirror',mirrored)]:
            stem=key+suffix
            checks=validate(model,motion);geometry=safety.validate_geometry(model,motion)
            assert checks['max_joint_step_rad']<=safety.MAX_JOINT_STEP+1e-6
            frames=export_frames(model,motion,DT)
            doc={'LoopMode':'Wrap','FrameDuration':DT,'EnableCycleOffsetPosition':True,
                 'EnableCycleOffsetRotation':True,'MotionWeight':1.0,'JointNames':names,
                 'RetargetRobot':'LingLong21_20261126_23dof','Mirrored':bool(suffix),
                 'LockedJoints':sorted(LOCKED),'SourceBVH':str(SOURCE),
                 'SourceTimeRangeSeconds':[start,end],'SourceTimeEndExclusive':True,
                 'SourceFrameRangeInclusive':[int(np.floor(start*30)),int(np.ceil((end-DT)*30))],
                 'Frames':np.round(frames,9).tolist()}
            path=JSON_DIR/(stem+'.json');common.write_json(path,doc)
            np.savez_compressed(OUTPUT/(stem+'.npz'),qpos=motion,frame_duration=DT,joint_names=np.array(names))
            manifest['clips'][stem]={'path':str(path),'label':label+('镜像' if suffix else ''),
                                     'frames':len(motion),'duration_s':len(motion)*DT,
                                     'source_time_range_seconds':[start,end],
                                     'sha256':common.sha(path),'checks':checks,'geometry_checks':geometry,
                                     'mirror_end_effector_error_m':mirror_error}
            print(f'Exported {path.name}: {len(motion)} x 83, {len(motion)*DT:.3f}s',flush=True)
    assert len(list(JSON_DIR.glob('*.json')))==4
    for name,digest in old_bao.items():assert common.sha(JSON_DIR.parent/name)==digest
    common.write_json(OUTPUT/'manifest.json',manifest)


if __name__=='__main__':main()
