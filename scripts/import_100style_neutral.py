"""Retarget the five requested original 100STYLE Neutral recordings, append-only.

Uses the official Frame_Cuts.csv to remove calibration frames, geometric body
frames calibrated to this robot, hip-span adaptation, a neutral ankle/sole
height calibration, and the validated foot-mesh safety solver. The previous
548 packed clips and CMU revision metadata remain untouched.
"""
import argparse
import concurrent.futures
import csv
from datetime import datetime,timezone,timedelta
import json
import os
from pathlib import Path
import re
import shutil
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
from scripts.import_cmu69_walks import normalize,zx_frame,A,CANONICAL

SOURCE=GMR/'dataset/100STYLE/Neutral'
KINDS=['FW','BW','SW','ID','TR1']
TITLES={'FW':'前走','BW':'后退','SW':'侧移','ID':'站立','TR1':'混合过渡'}
DATASET='100STYLE Neutral'
IK=GMR/'general_motion_retargeting/ik_configs/100style_neutral_to_linglong21_20261126_23dof.json'
MANIFEST=common.DATA/'100style_neutral_manifest.json'
CALIBRATION=SOURCE/'retarget_calibration.json'


def cuts():
    with (SOURCE/'Frame_Cuts.csv').open() as f:
        return next(row for row in csv.DictReader(f) if row['STYLE_NAME']=='Neutral')


def load_global(kind):
    path=SOURCE/f'Neutral_{kind}.bvh'
    anim=read_bvh(path)
    quats,positions=utils.quat_fk(anim.quats,anim.pos,anim.parents)
    row=cuts();start,end=int(row[kind+'_START']),int(row[kind+'_STOP'])
    assert 0<=start<end<=len(positions)
    positions=positions[start:end]@A.T/100
    rotations=A@R.from_quat(quats[start:end].reshape(-1,4),scalar_first=True).as_matrix().reshape(len(positions),len(anim.bones),3,3)
    pos={name:positions[:,i] for i,name in enumerate(anim.bones)}
    rot={name:rotations[:,i] for i,name in enumerate(anim.bones)}
    fps,dt=common.timing(path)
    assert fps==60
    return pos,rot,{'source_start_frame':start,'source_end_exclusive':end,
                    'source_total_frames':len(anim.pos),'trimmed_frames':len(positions),
                    'source_fps':60,'header_frame_duration':dt}


def prepare():
    safety.prepare_ik_model(common.MODEL23)
    pos,rot,info=load_global('ID')
    model=mj.MjModel.from_xml_path(str(common.MODEL23.with_name(safety.IK_FILE_NAME)))
    state=mj.MjData(model);mj.mj_kinematics(model,state)
    geo=safety.FootGeometryLimit(model)
    ankle_ids=[model.body(side+'_ankle_roll_link').id for side in ['left','right']]
    per_side=[]
    for side,bid in zip(['Left','Right'],ankle_ids):
        local_bottom=min(point[2]-state.xpos[bid,2] for gid,point in geo.sole_points(state) if model.geom_bodyid[gid]==bid)
        needed_ankle_z=-local_bottom+safety.QP_FLOOR_GAP
        # GMR scales root by .93 and root-relative limbs by .9, so ankle
        # world height is .9*ankle + .03*root, not simply .9*ankle.
        source_ankle_z=float(np.median(pos[side+'Ankle'][:,2]*.9+pos['Hips'][:,2]*.03))
        per_side.append(source_ankle_z-needed_ankle_z)
    correction=float(np.mean(per_side))
    assert 0<correction<.06
    # Anatomical frames below already use the robot's frame convention, so
    # these offsets must not inherit Xsens's raw quaternion frame corrections.
    config=json.loads((GMR/'general_motion_retargeting/ik_configs/cmu_asf_to_linglong21_20261126_23dof.json').read_text())
    for side in ['left','right']:
        config['ik_match_table1'][side+'_ankle_roll_link'][3]=[0.,0.,-correction]
        # Near-straight elbows have an undefined bending-plane orientation.
        # Joint-centre positions remain stable and determine the arm pose.
        config['ik_match_table1'][side+'_elbow_link'][1]=5
        config['ik_match_table1'][side+'_elbow_link'][2]=0
    common.write_json(IK,config)
    common.write_json(CALIBRATION,{'neutral_ankle_height_correction_m':correction,
                      'reference':'Neutral_ID official trimmed standing section',
                      'source_sha256':common.sha(SOURCE/'Neutral_ID.bvh'),
                      'method':'.9*human ankle + .03*human root, minus robot mesh/sole support offset and 7mm target clearance',
                      'foot_offset_frame':'local anatomical sole frame'})


def tracks(kind):
    pos,rot,info=load_global(kind)
    body=rot['Hips']@CANONICAL
    forward,left=body[:,:,0],body[:,:,1]
    data={'Hips':(pos['Hips'],body),'Spine2':(pos['Chest3'],rot['Chest3']@CANONICAL)}
    robot_thigh_rest=zx_frame(np.array([[.049972,0,.304]]),np.array([[1.,0,0]]))[0]
    for side in ['Left','Right']:
        hip,knee,ankle=[pos[side+n] for n in ['Hip','Knee','Ankle']]
        shoulder,elbow,wrist=[pos[side+n] for n in ['Shoulder','Elbow','Wrist']]
        thigh=zx_frame(hip-knee,rot[side+'Hip'][:,:,2])@robot_thigh_rest.T
        shin=zx_frame(knee-ankle,rot[side+'Knee'][:,:,2])
        foot_x=normalize(rot[side+'Toe'][:,:,2])
        foot_y=normalize(left-np.sum(left*foot_x,axis=1)[:,None]*foot_x)
        foot=np.stack((foot_x,foot_y,np.cross(foot_x,foot_y)),axis=-1)
        upper=zx_frame(shoulder-elbow,forward)
        arm_x=normalize(wrist-elbow)
        arm_z=shoulder-elbow
        arm_z=arm_z-np.sum(arm_z*arm_x,axis=1)[:,None]*arm_x
        fallback=upper[:,:,0]-np.sum(upper[:,:,0]*arm_x,axis=1)[:,None]*arm_x
        near_straight=np.linalg.norm(arm_z,axis=1)<.02
        arm_z[near_straight]=fallback[near_straight]
        forearm=zx_frame(arm_z,arm_x)
        data.update({side+'UpLeg':(hip,thigh),side+'Leg':(knee,shin),side+'FootMod':(ankle,foot),
                     side+'Arm':(shoulder,upper),side+'ForeArm':(elbow,forearm),side+'Hand':(wrist,forearm)})
    for p,r in data.values():
        assert np.isfinite(p).all() and np.isfinite(r).all()
        np.testing.assert_allclose(np.linalg.det(r),1,atol=1e-8)
    velocity=np.gradient(pos['Hips'],1/60,axis=0)
    speed=np.linalg.norm(velocity[:,:2],axis=1)
    lateral=left.copy();lateral[:,2]=0;lateral=normalize(lateral)
    fwd=np.cross(lateral,np.array([0,0,1]))
    info.update(speed_p50_m_s=float(np.median(speed)),speed_p95_m_s=float(np.percentile(speed,95)),
                speed_max_m_s=float(speed.max()),
                mean_forward_velocity_m_s=float(np.mean(np.sum(velocity*fwd,axis=1))),
                mean_side_velocity_m_s=float(np.mean(np.sum(velocity*lateral,axis=1))),
                motion_type=TITLES[kind],contains_mixed_transitions=kind=='TR1')
    return data,info


def solve(kind,limit=None):
    source_path=SOURCE/f'Neutral_{kind}.bvh'
    key='100style_neutral_'+kind
    dest=common.DATA/'motions'/(key+(f'_test{limit}' if limit else '')+'.npz')
    signature={'source_sha256':common.sha(source_path),'cuts_sha256':common.sha(SOURCE/'Frame_Cuts.csv'),
               'model_sha256':common.sha(common.MODEL23),'ik_sha256':common.sha(IK),
               'safety_code_sha256':common.sha(Path(safety.__file__)),
               'converter_sha256':common.sha(Path(__file__)),'retarget_version':1}
    if dest.exists() and dest.with_suffix('.json').exists():
        old=json.loads(dest.with_suffix('.json').read_text())
        if all(old.get(k)==v for k,v in signature.items()):return old
    raw,info=tracks(kind)
    duration=(info['trimmed_frames']-1)/60
    query=np.arange(int(np.floor(duration*40))+1)/40
    if limit:query=query[:limit]
    native_time=np.arange(info['trimmed_frames'])/60
    sampled={}
    for name,(p,r) in raw.items():
        xyz=np.column_stack([np.interp(query,native_time,p[:,i]) for i in range(3)])
        matrices=Slerp(native_time,R.from_matrix(r))(query).as_matrix()
        sampled[name]=(xyz,matrices)
    model=mj.MjModel.from_xml_path(str(common.MODEL23.with_name(safety.IK_FILE_NAME)))
    data,adaptation=safety.adapt_leg_targets(sampled,model)
    common.ROBOT_XML_DICT['100style_neutral']=common.MODEL23.with_name(safety.IK_FILE_NAME)
    common.IK_CONFIG_DICT['bvh']['100style_neutral']=IK
    quats={name:R.from_matrix(r).as_quat(scalar_first=True) for name,(p,r) in data.items()}
    def frame(i):return {name:(p[i].copy(),quats[name][i].copy()) for name,(p,r) in data.items()}
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Gimbal lock detected.*')
        solver=safety.FootSafeGmr('bvh','100style_neutral',1.75)
        solver.seed(data['Hips'][0][0]*.93,quats['Hips'][0])
        for _ in range(40):solver.retarget(frame(0))
        q=np.asarray([solver.retarget(frame(i)) for i in range(len(query))])
    checks=common.validate(solver.model,q)
    geometry=safety.validate_geometry(solver.model,q)
    assert checks['max_joint_step_rad']<=safety.MAX_JOINT_STEP+1e-6
    full=mj.MjModel.from_xml_path(str(common.MODEL31))
    q31=common.embed(q,solver.model,full)
    np.savez_compressed(dest,qpos=q31,active_qpos=q,fps=40.,
                        joint_names=np.array([full.joint(i).name for i in range(1,full.njnt)]))
    # Save the exact world-space IK targets including scale, hip adaptation,
    # and the anatomy-derived ankle/sole correction for independent checking.
    config=json.loads(IK.read_text());root=data['Hips'][0]
    targets=[]
    for name,(p,r) in data.items():
        scaled=root*.93+(p-root)*config['human_scale_table'][name]
        table=next(entry for entry in config['ik_match_table1'].values() if entry[0]==name)
        targets.append(scaled+np.einsum('nij,j->ni',r,np.array(table[3])))
    source_output=common.DATA/'100style_sources'/(key+'.npz');source_output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(source_output,names=np.array(list(data)),positions=np.stack([p for p,r in sampled.values()],axis=1),
                        rotations=np.stack([r for p,r in sampled.values()],axis=1),
                        ik_positions=np.stack(targets,axis=1),source_frame=info['source_start_frame']+query*60,fps=40.)
    result={**signature,'key':key,'dataset':DATASET,'name':f'Neutral_{kind} · {TITLES[kind]}',
            'source_path':str(source_path),'fps':40.,'frames':len(q),'duration_s':(len(q)-1)/40,
            'active_dof':23,'display_dof':31,'checks':checks,'geometry_checks':geometry,
            'hip_adaptation':adaptation,'calibration':json.loads(CALIBRATION.read_text()),
            'source_checks':info,'selection':'official_Neutral_frame_cuts',
            'motion_sha256':common.sha(dest),'targets_sha256':common.sha(source_output),
            'backtracked_ik_steps':solver.backtracked_steps,'pure_walking_training_clip':kind in ['FW','BW','SW']}
    common.write_json(dest.with_suffix('.json'),result)
    print(f"Solved Neutral_{kind}: {len(q)} frames, foot gap {100*geometry['minimum_foot_envelope_clearance_m']:.2f}cm",flush=True)
    return result


def install(results):
    data=common.read_index();common.check_viewer_model(data)
    clips=data['index']['clips'];prior={c.get('local_walk_key'):c for c in clips}
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    backup=GMR/'backups'/('viewer_before_100style_'+stamp);backup.mkdir(parents=True)
    for rel in ['data/index.js','offline.js','local-walking.js','index.html','README.txt','data/local_walking/catalog.json']:
        p=common.VIEWER/rel;t=backup/rel;t.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,t)
    hashes={p.name:common.sha(p) for p in (common.VIEWER/'data/clips').glob('*.js')}
    common.write_json(backup/'clip_hashes.json',hashes)
    for item in results:
        old=prior.get(item['key']);identifier=old['id'] if old else len(clips)
        with np.load(common.DATA/'motions'/(item['key']+'.npz')) as saved:q=saved['qpos']
        (common.VIEWER/'data/clips'/f'{identifier}.js').write_text(f'__pvClip({identifier},{len(q)},{json.dumps(common.encode_frames(q))},null);\n')
        clip={'id':identifier,'heldout':False,'origin':item['source_path'],
              'path':'100STYLE/Neutral/'+item['name'],'folder':DATASET,'sub':'','name':item['name'],
              'frames':item['frames'],'fps':40.,'passed':None,'fell_at':None,'fell_by':None,'progress':None,
              'strict_at':None,'strict_by':None,'err_body_pos':None,'err_anchor_pos':None,'err_body_rot':None,
              'err_joint_pos':None,'contact':None,'issues':[],'reference_only':True,'human_walking':True,
              'walking_category':'mixed_transition' if item['source_checks']['contains_mixed_transitions'] else 'locomotion',
              'source_dataset':DATASET,'source_path':item['source_path'],'local_walk_key':item['key'],
              'active_dof':23,'retarget_version':1,'retarget_profile':'100style_neutral_foot_safe_v1',
              'retarget_checks':item['checks'],'geometry_checks':item['geometry_checks'],
              'hip_adaptation':item['hip_adaptation'],'source_checks':item['source_checks'],
              'pure_walking_training_clip':item['pure_walking_training_clip']}
        if old:clips[identifier]=clip
        else:clips.append(clip)
    revision='100style_neutral_v1_'+common.sha(Path(__file__))[:12]
    walking=data['index']['local_walking']
    walking.update(new_reference_clips=sum(bool(c.get('reference_only')) for c in clips),
                   total_walking_clips=sum(bool(c.get('human_walking')) for c in clips),
                   new_reference_seconds=sum((c['frames']-1)/c['fps'] for c in clips if c.get('reference_only')),
                   style100_revision=revision,style100_backup=str(backup))
    (common.VIEWER/'data/index.js').write_text('window.__PV_DATA = '+json.dumps(data,ensure_ascii=False,separators=(',',':'))+';\n')
    catalog_path=common.DATA/'catalog.json';catalog=json.loads(catalog_path.read_text())
    catalog['mapped_references']=[r for r in catalog['mapped_references'] if r.get('dataset')!=DATASET]+results
    catalog['100style_download_manifest']=str(SOURCE/'download_manifest.json')
    catalog['viewer']=walking;common.write_json(catalog_path,catalog)
    common.write_json(MANIFEST,{'revision':revision,'backup':str(backup),'files':results,
                               'credit':'The 100STYLE Dataset - Ian Mason','license':'CC BY 4.0',
                               'source':'https://www.ianxmason.com/100style/','original_clip_hashes':hashes})
    html=common.VIEWER/'index.html'
    html.write_text(re.sub(r'(<script src="(?:data/index|offline|local-walking)\.js)(?:\?[^\"]*)?(\")',
                          lambda m:m[1]+'?v='+revision+m[2],html.read_text()))
    readme=common.VIEWER/'README.txt';text=readme.read_text()
    marker='\n100STYLE Neutral 真人动捕'
    if marker in text:text=text[:text.index(marker)]
    text+='\n100STYLE Neutral 真人动捕（2026-12-09）\n新增 FW/BW/SW/ID/TR1 五个原始真人动捕的重定向参考，使用“100STYLE Neutral”筛选。\n按官方 Frame_Cuts.csv 裁掉标定段，60Hz插值为40Hz，保持原动作时长。TR1为完整混合过渡预览，尚未筛成纯步行训练片段。\n原始数据：../dataset/100STYLE/Neutral；映射清单：data/local_walking/100style_neutral_manifest.json。\nCredit: The 100STYLE Dataset - Ian Mason. License: CC BY 4.0. https://www.ianxmason.com/100style/\n'
    readme.write_text(text)
    print('Installed 100STYLE Neutral: 5 clips; previous clips preserved; total',len(clips),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only',choices=KINDS);parser.add_argument('--limit-frames',type=int)
    parser.add_argument('--workers',type=int,default=3);parser.add_argument('--import-only',action='store_true')
    args=parser.parse_args();prepare();kinds=[args.only] if args.only else KINDS
    if args.import_only:results=[json.loads((common.DATA/'motions'/('100style_neutral_'+k+'.json')).read_text()) for k in kinds]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(solve,k,args.limit_frames) for k in kinds]
            results=[future.result() for future in futures]
    if not args.only and not args.limit_frames:install(results)


if __name__=='__main__':main()
