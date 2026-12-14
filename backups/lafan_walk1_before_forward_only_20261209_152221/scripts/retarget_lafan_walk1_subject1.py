"""Export the HTML's existing BLUE LAFAN reference as four 23-DoF AMP JSONs.

The HTML also contains a policy rollout. We deliberately select its separate
reference buffer, retain its root height and all 23 active coordinates, and
resample 50 -> 40 Hz. This is a format conversion of the accepted retarget,
not a fresh IK solve. Head and wrist coordinates remain welded at zero.
"""
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
GMR=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(GMR))
import base64
import gzip
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R,Slerp
from scripts import import_local_human_walks as common
from scripts import cmu69_foot_safety as safety
from scripts.retarget_bao007_linglong21 import mirror,export_frames,validate,validate_reflection,LOCKED
from scripts.retarget_bao007_linglong20 import centered

SOURCE=GMR/'dataset/lafan/walk1_subject1.bvh'
JSON_DIR=GMR/'dataset/json/linglong21/lafan1_walk1_subject1'
OUTPUT=GMR/'outputs/linglong21_lafan_walk1_subject1'
SEGMENTS={'walk_turn':(3.5,39.5,'行走和转弯'),'backward':(39.5,46.0,'后退')}
DT=.025


def load_html_reference():
    index=common.read_index()
    common.check_viewer_model(index)
    clip=next(c for c in index['index']['clips'] if c['path']=='lafan1_locomotion/walk1_subject1')
    path=common.VIEWER/f"data/clips/{clip['id']}.js"
    text=path.read_text()
    args=json.loads('['+text[text.index('(')+1:text.rindex(')')]+']')
    clip_id,n,policy,reference=args
    assert clip_id==clip['id'] and n==clip['frames'] and reference
    # The fourth argument is the blue reference, not the policy's third arg.
    raw=gzip.decompress(base64.b64decode(reference))
    assert len(raw)==n*82
    q=np.column_stack((np.frombuffer(raw[:12*n],'<f4').reshape(3,n).T,
                       np.frombuffer(raw[12*n:],'<f2').reshape(35,n).T)).astype(float)
    q[:,3:7]/=np.linalg.norm(q[:,3:7],axis=1)[:,None]
    bodies=sorted((b for b in index['model']['bodies'] if b['joint'] is not None),key=lambda b:b['joint'])
    names=[b['joint_name'] for b in bodies]
    assert len(names)==31 and np.isfinite(q).all()
    return q,names,float(clip['fps']),path,clip


def sample_reference(q,times,fps):
    native=np.arange(len(q))/fps
    sampled=np.empty((len(times),q.shape[1]))
    for c in [0,1,2,*range(7,q.shape[1])]:
        sampled[:,c]=np.interp(times,native,q[:,c])
    sampled[:,3:7]=Slerp(native,R.from_quat(q[:,3:7],scalar_first=True))(times).as_quat(scalar_first=True)
    return sampled


def geometry_report(model,q):
    """Measure, without altering the accepted reference to satisfy new IK rules."""
    state=mj.MjData(model);geometry=safety.FootGeometryLimit(model);distances=[]
    for row in q:
        state.qpos[:]=row;mj.mj_kinematics(model,state)
        distances.append(geometry.distances(state))
    distances=np.asarray(distances)
    return {'minimum_foot_envelope_clearance_m':float(distances[:,0].min()),
            'median_foot_envelope_clearance_m':float(np.median(distances[:,0])),
            'minimum_mesh_and_sole_floor_clearance_m':float(distances[:,1].min()),
            'root_height_adjustment_m':0.,
            'note':'Original HTML reference height retained, including its millimetre-scale floor penetration; no new foot-safe IK applied.'}


def main():
    JSON_DIR.mkdir(parents=True,exist_ok=True);OUTPUT.mkdir(parents=True,exist_ok=True)
    old_bao={p.name:common.sha(p) for p in JSON_DIR.parent.glob('NewSession-007bao*.json')}
    assert len(old_bao)==14
    reference,names31,fps,packed_path,clip=load_html_reference()
    model=mj.MjModel.from_xml_path(str(common.MODEL23))
    guard_model=mj.MjModel.from_xml_path(str(common.MODEL23.with_name(safety.IK_FILE_NAME)))
    names=[model.joint(i).name for i in range(1,model.njnt)]
    columns=[7+names31.index(name) for name in names]
    query=np.arange(round(46/DT))*DT
    sampled=sample_reference(reference,query,fps)
    q=np.column_stack((sampled[:,:7],sampled[:,columns]))
    np.savez_compressed(OUTPUT/'source_trace.npz',reference_qpos=sampled,active_qpos=q,
                        source_time=query,joint_names=np.array(names31),fps=40.,html_fps=fps)
    provenance={'trajectory':'html_blue_reference','html_clip_id':clip['id'],
                'html_clip_path':clip['path'],'packed_clip':str(packed_path),
                'packed_clip_sha256':common.sha(packed_path),'html_fps':fps,
                'resampling':'Linear root position/joints; quaternion SLERP; 50 Hz to 40 Hz.',
                'original_data_precision':'HTML packed root position float32; quaternion/joints float16.',
                'policy_rollout_used':False,'fresh_ik_used':False,
                'head_and_wrists':'Eight joints welded at zero as previously requested; their HTML coordinates are discarded.'}
    manifest={'source_bvh':str(SOURCE),'source_sha256':common.sha(SOURCE),
              'robot':'LingLong21_20261126_23dof','robot_xml':str(common.MODEL23),
              'robot_sha256':common.sha(common.MODEL23),'provenance':provenance,
              'source_fps':30,'output_fps':40,'frame_duration':DT,'raw_frame_size':83,
              'locked_joints':sorted(LOCKED),'leading_idle_seconds_excluded':3.5,
              'source_window_end_seconds':46,
              'root_normalization':'Each segment starts at XY=0 with yaw=0; absolute Z retained. Mirrors reflect Y and exchange left/right.',
              'clips':{},'preserved_bao007_sha256':old_bao}
    for key,(start,end,label) in SEGMENTS.items():
        original=q[round(start/DT):round(end/DT)]
        yaw=R.from_quat(original[0,3:7],scalar_first=True).as_euler('xyz')[2]
        original=centered(original,yaw)
        mirrored=mirror(original,names)
        np.testing.assert_allclose(mirror(mirrored,names),original,atol=1e-12)
        mirror_error=validate_reflection(model,original,mirrored)
        for suffix,motion in [('',original),('_mirror',mirrored)]:
            stem=key+suffix
            checks=validate(model,motion);geometry=geometry_report(guard_model,motion)
            frames=export_frames(model,motion,DT)
            doc={'LoopMode':'Wrap','FrameDuration':DT,'EnableCycleOffsetPosition':True,
                 'EnableCycleOffsetRotation':True,'MotionWeight':1.,'JointNames':names,
                 'RetargetRobot':'LingLong21_20261126_23dof','Mirrored':bool(suffix),
                 'LockedJoints':sorted(LOCKED),'SourceBVH':str(SOURCE),
                 'SourceTimeRangeSeconds':[start,end],'SourceTimeEndExclusive':True,
                 'SourceFrameRangeInclusive':[int(np.floor(start*30)),int(np.ceil((end-DT)*30))],
                 'TrajectorySource':provenance,'Frames':np.round(frames,9).tolist()}
            path=JSON_DIR/(stem+'.json');common.write_json(path,doc)
            np.savez_compressed(OUTPUT/(stem+'.npz'),qpos=motion,frame_duration=DT,joint_names=np.array(names))
            manifest['clips'][stem]={'path':str(path),'label':label+('镜像' if suffix else ''),
                'frames':len(motion),'duration_s':len(motion)*DT,'source_time_range_seconds':[start,end],
                'sha256':common.sha(path),'checks':checks,'geometry_checks':geometry,
                'mirror_end_effector_error_m':mirror_error}
            print(f'Exported {path.name}: {len(motion)} x 83 from HTML BLUE reference',flush=True)
    assert len(list(JSON_DIR.glob('*.json')))==4
    for name,digest in old_bao.items():assert common.sha(JSON_DIR.parent/name)==digest
    common.write_json(OUTPUT/'manifest.json',manifest)
    (OUTPUT/'README.txt').write_text(
        '这四份 AMP JSON 直接转换自 HTML 的蓝色参考轨迹，未使用实色策略结果，也未重新求解 IK。\n'
        '保留原切段：walk_turn [3.5,39.5) 秒；backward [39.5,46) 秒，另含两份镜像。\n'
        '50 Hz HTML 数据插值到 40 Hz；23 个活动关节和原 root 高度保留，头和手腕 8 个关节仍锁零。\n'
        '各段起始 XY 和 yaw 归零；所有末端坐标和速度按 23 DoF 模型重新计算。\n'
        '原 HTML 参考有毫米级脚底穿地，本次保留原高度以对齐效果，详见 manifest geometry_checks。\n'
        '播放：bash /home/rx01204/codeme/gmr/scripts/view_lafan1_walk1_subject1.sh\n')


if __name__=='__main__':main()
