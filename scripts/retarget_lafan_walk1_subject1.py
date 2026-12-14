"""Export only straight forward walks from the HTML's BLUE LAFAN reference.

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
# Continuous stable walking intervals within the originally requested first
# ~40 seconds. Stops, turn entries/exits and backward motion are excluded.
# Keep intervals separate: joining them would introduce artificial pose jumps.
# The former walk_02 interval (16.1–20.4 s) is excluded because its original
# reference has abrupt changes in left-arm motion around 18.6 and 20.0 s.
SEGMENTS={'walk_01':(4.4,8.4,'前向直行 1'),
          'walk_03':(23.15,26.55,'前向直行 3'),
          'walk_04':(29.65,33.2,'前向直行 4'),
          'walk_05':(36.65,38.25,'前向直行 5')}
DT=.025


def speed_group(metrics):
    speed=metrics['median_forward_velocity_m_s']
    return 'slow' if speed<.70 else ('medium' if speed<.77 else 'fast')


def forward_metrics(q):
    """Distinguish directional turns/side steps from ordinary gait sway."""
    rotation=R.from_quat(q[:,3:7],scalar_first=True)
    velocity=rotation.inv().apply(np.gradient(q[:,:3],DT,axis=0))
    delta=q[-1,:2]-q[0,:2]
    distance=float(np.linalg.norm(delta))
    path=float(np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1).sum())
    axis=delta/distance
    lateral=(q[:,:2]-q[0,:2])@np.array([-axis[1],axis[0]])
    yaw=np.unwrap(rotation.as_euler('xyz')[:,2])
    return {'minimum_forward_velocity_m_s':float(velocity[:,0].min()),
            'median_forward_velocity_m_s':float(np.median(velocity[:,0])),
            'lateral_velocity_abs_p95_m_s':float(np.percentile(abs(velocity[:,1]),95)),
            'net_heading_change_degrees':float(np.rad2deg(yaw[-1]-yaw[0])),
            'heading_sway_span_degrees':float(np.rad2deg(np.ptp(yaw))),
            'horizontal_displacement_m':distance,'path_straightness':distance/path,
            'cross_path_span_m':float(np.ptp(lateral))}


def require_forward_only(metrics):
    assert metrics['minimum_forward_velocity_m_s']>.5,metrics
    assert metrics['path_straightness']>.995,metrics
    assert abs(metrics['net_heading_change_degrees'])<6,metrics
    assert metrics['cross_path_span_m']<.06,metrics
    assert metrics['lateral_velocity_abs_p95_m_s']<.25*metrics['median_forward_velocity_m_s'],metrics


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
    query=np.arange(round(max(s[1] for s in SEGMENTS.values())/DT))*DT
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
              'locked_joints':sorted(LOCKED),'selection':'forward_straight_walking_only',
              'selection_reference':str(JSON_DIR.parent/'NewSession-007bao_walk.json'),
              'speed_groups':{'slow':'median speed < 0.70 m/s','medium':'0.70 <= median speed < 0.77 m/s','fast':'median speed >= 0.77 m/s'},
              'selection_note':'Continuous forward intervals only, separate files; natural gait sway retained, no trajectory straightening or artificial joins.',
              'source_window_end_seconds':max(s[1] for s in SEGMENTS.values()),
              'root_normalization':'Each segment starts at XY=0 with yaw=0; absolute Z retained. Mirrors reflect Y and exchange left/right.',
              'clips':{},'preserved_bao007_sha256':old_bao}
    pending={};npz_outputs={}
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
            walking=forward_metrics(motion);require_forward_only(walking)
            frames=export_frames(model,motion,DT)
            doc={'LoopMode':'Wrap','FrameDuration':DT,'EnableCycleOffsetPosition':True,
                 'EnableCycleOffsetRotation':True,'MotionWeight':1.,'JointNames':names,
                 'RetargetRobot':'LingLong21_20261126_23dof','Mirrored':bool(suffix),
                 'LockedJoints':sorted(LOCKED),'SourceBVH':str(SOURCE),
                 'SourceTimeRangeSeconds':[start,end],'SourceTimeEndExclusive':True,
                 'SourceFrameRangeInclusive':[int(np.floor(start*30)),int(np.ceil((end-DT)*30))],
                 'MotionCategory':'forward_straight_walk','ForwardSelectionMetrics':walking,
                 'TrajectorySource':provenance,'Frames':np.round(frames,9).tolist()}
            group=speed_group(walking)
            path=JSON_DIR/group/(stem+'.json');pending[path]=doc;npz_outputs[stem]=motion
            manifest['clips'][stem]={'path':str(path),'label':label+('镜像' if suffix else ''),
                'frames':len(motion),'duration_s':len(motion)*DT,'source_time_range_seconds':[start,end],
                'speed_group':group,'checks':checks,'geometry_checks':geometry,'forward_selection_metrics':walking,
                'mirror_end_effector_error_m':mirror_error}
            print(f'Exported {path.name}: {len(motion)} x 83 from HTML BLUE reference',flush=True)
    # All new clips have passed selection/export checks before retiring old
    # mixed clips. Preserve retired files outside the active motion directory.
    from datetime import datetime
    import shutil
    stale=[p for p in JSON_DIR.rglob('*.json') if p not in pending]
    if stale:
        retired=GMR/'backups'/('lafan_walk1_retired_mixed_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
        retired.mkdir(parents=True,exist_ok=True)
        for path in stale:shutil.move(str(path),str(retired/path.name))
        for path in OUTPUT.glob('*.npz'):
            if path.stem not in npz_outputs and path.name!='source_trace.npz':shutil.move(str(path),str(retired/path.name))
        manifest['retired_mixed_motion_backup']=str(retired)
    for path,doc in pending.items():
        common.write_json(path,doc);manifest['clips'][path.stem]['sha256']=common.sha(path)
    for stem,motion in npz_outputs.items():
        np.savez_compressed(OUTPUT/(stem+'.npz'),qpos=motion,frame_duration=DT,joint_names=np.array(names))
    assert len(list(JSON_DIR.rglob('*.json')))==2*len(SEGMENTS)
    for name,digest in old_bao.items():assert common.sha(JSON_DIR.parent/name)==digest
    common.write_json(OUTPUT/'manifest.json',manifest)
    (OUTPUT/'README.txt').write_text(
        '保留 4 个前向直行片段及对应镜像，共 8 份 AMP JSON。\n'
        'walk_02（16.1–20.4 秒）及其镜像因原轨迹左臂卡顿已移出。\n'
        '按每段中位速度分组。slow 约 0.64 m/s，medium 约 0.75 m/s，fast 约 0.79–0.80 m/s。\n'
        '慢中快是这些直行片段内部的相对分类；每段保留自然速度波动，未调速。\n'
        '直接裁剪 HTML 蓝色参考轨迹；保留姿态，不重新求解 IK，不强行拉直，不拼接不连续动作。\n'
        +''.join(f'{key}: [{start},{end}) 秒，{end-start:.3f} 秒\n' for key,(start,end,label) in SEGMENTS.items())+
        '50 Hz HTML 数据插值到 40 Hz；23 个活动关节和原 root 高度保留，头和手腕 8 个关节仍锁零。\n'
        '各段起始 XY 和 yaw 归零；所有末端坐标和速度按 23 DoF 模型重新计算。\n'
        '原 HTML 参考有毫米级脚底穿地，本次保留原高度以对齐效果，详见 manifest geometry_checks。\n'
        '播放全部：bash /home/rx01204/codeme/gmr/scripts/view_lafan1_walk1_subject1.sh\n'
        '按组播放：在命令后加 slow、medium 或 fast。\n')
    (JSON_DIR/'README.txt').write_text((OUTPUT/'README.txt').read_text())


if __name__=='__main__':main()
