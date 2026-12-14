"""Compare raw CMU joint centres, actual IK targets, and robot FK at 40 Hz.

Lateral ankle separation is projected on the horizontal human pelvis lateral
axis each frame; it is not a contact-to-contact gait step width. Never compare
world Y across turns. The offline diagnostic page uses these same coordinates.
"""
import base64
import gzip
import json
from pathlib import Path
import sys

GMR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GMR))
import mujoco as mj
import numpy as np
from scripts import import_local_human_walks as common
from scripts.download_cmu69_walks import NUMBERS

HUMAN = ['LeftUpLeg','LeftLeg','LeftFootMod','RightUpLeg','RightLeg','RightFootMod',
         'Hips','Spine2','LeftArm','LeftForeArm','LeftHand','RightArm','RightForeArm','RightHand']
ROBOT = ['left_hip_yaw_link','left_knee_link','left_ankle_roll_link',
         'right_hip_yaw_link','right_knee_link','right_ankle_roll_link',
         'base_link','waist_roll_link','left_shoulder_yaw_link','left_elbow_link','left_wrist_yaw_link',
         'right_shoulder_yaw_link','right_elbow_link','right_wrist_yaw_link']
DEST = common.VIEWER / 'data/cmu69_audit'


def summary(x):
    return {'p05':float(np.percentile(x,5)), 'median':float(np.median(x)),
            'p95':float(np.percentile(x,95)), 'mean':float(np.mean(x))}


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    model = mj.MjModel.from_xml_path(str(common.MODEL23))
    state = mj.MjData(model)
    body_ids = [model.body(n).id for n in ROBOT]
    clips=[]
    for number in NUMBERS:
        key=f'cmu69_{number:02d}'
        source=np.load(common.DATA / 'cmu69_sources' / (key+'.npz'))
        names=list(source['names'])
        raw=source['positions'][::3][:,[names.index(n) for n in HUMAN]]
        root_rot=source['rotations'][::3,names.index('Hips')]
        left=root_rot[:,:,1].copy();left[:,2]=0;left/=np.linalg.norm(left,axis=1)[:,None]
        forward=np.cross(left,np.array([0,0,1]))
        basis=np.stack((forward,left,np.broadcast_to([0,0,1],left.shape)),axis=-1)
        scales=np.array([.93 if n=='Hips' else .9 for n in HUMAN])
        target=raw[:,6,None,:]*.93+(raw-raw[:,6,None,:])*scales[None,:,None]
        q=np.load(common.DATA / 'motions' / (key+'.npz'))['active_qpos']
        robot=[]
        for frame in q:
            state.qpos[:]=frame;mj.mj_kinematics(model,state)
            robot.append(state.xpos[body_ids].copy())
        robot=np.asarray(robot)
        assert len(raw)==len(robot)
        def lateral(p):return np.einsum('ni,ni->n',p[:,2]-p[:,5],left)*100
        widths=[lateral(p) for p in [raw,target,robot]]
        widths=np.stack(widths,axis=1)
        error=np.linalg.norm(robot[:,[2,5]]-target[:,[2,5]],axis=-1)
        raw_hip=np.linalg.norm(raw[:,0]-raw[:,3],axis=1)*100
        robot_hip=np.linalg.norm(robot[:,0]-robot[:,3],axis=1)*100
        # Each body is centred at its own horizontal root, with the same source
        # heading and metric scale. Heights remain relative to the world floor.
        panels=[]
        for p in [raw,target,robot]:
            centered=p.copy();centered[:,:,:2]-=p[:,6,None,:2]
            panels.append(np.einsum('nki,nij->nkj',centered,basis))
        hip_roll=np.column_stack([q[:,model.jnt_qposadr[model.joint(s+'_hip_roll').id]] for s in ['left','right']])
        packed=np.column_stack([p.reshape(len(p),-1) for p in panels]+[widths,np.rad2deg(hip_roll)])
        clip={'key':key,'number':number,'frames':len(q),'fps':40,'duration_s':(len(q)-1)/40,
              'source_lateral_cm':summary(widths[:,0]), 'scaled_target_lateral_cm':summary(widths[:,1]),
              'robot_lateral_cm':summary(widths[:,2]),
              'width_bias_vs_scaled_cm':float(np.mean(widths[:,2]-widths[:,1])),
              'width_mae_vs_scaled_cm':float(np.mean(np.abs(widths[:,2]-widths[:,1]))),
              'ankle_target_rmse_cm':float(np.sqrt(np.mean(error**2))*100),
              'source_hip_span_cm':summary(raw_hip),'robot_hip_span_cm':summary(robot_hip),
              'hip_roll_degrees':{'left':summary(np.rad2deg(hip_roll[:,0])), 'right':summary(np.rad2deg(hip_roll[:,1]))},
              'source_cross_fraction':float(np.mean(widths[:,0]<0)),
              'robot_cross_fraction':float(np.mean(widths[:,2]<0)),
              'robot_less_than_5cm_fraction':float(np.mean(np.abs(widths[:,2])<5)),
              'near_hip_roll_limit':bool(np.max(np.abs(hip_roll))>np.deg2rad(60)),
              'original_motion_sha256':common.sha(common.DATA/'motions'/(key+'.npz'))}
        candidate_path=DEST/'candidates'/(key+'.npz')
        if candidate_path.exists():
            trial_q=np.load(candidate_path)['active_qpos']
            assert trial_q.shape==q.shape
            trial=[]
            for frame in trial_q:
                state.qpos[:]=frame;mj.mj_kinematics(model,state);trial.append(state.xpos[body_ids].copy())
            trial=np.asarray(trial)
            trial_centered=trial.copy();trial_centered[:,:,:2]-=trial[:,6,None,:2]
            trial_centered=np.einsum('nki,nij->nkj',trial_centered,basis)
            trial_width=lateral(trial)
            trial_roll=np.rad2deg(np.column_stack([trial_q[:,model.jnt_qposadr[model.joint(s+'_hip_roll').id]] for s in ['left','right']]))
            packed=np.column_stack([packed,trial_centered.reshape(len(q),-1),trial_width,trial_roll])
            clip['candidate']={**json.loads(candidate_path.with_suffix('.json').read_text()),
                               'robot_lateral_cm':summary(trial_width),
                               'hip_roll_degrees':{'left':summary(trial_roll[:,0]),'right':summary(trial_roll[:,1])}}
        clip['stride']=packed.shape[1]
        encoded=base64.b64encode(gzip.compress(np.asarray(packed,dtype='<f4').tobytes(),mtime=0)).decode()
        (DEST/(key+'.js')).write_text(f'window.__cmuAuditClip({json.dumps(key)},{len(q)},{json.dumps(encoded)});\n')
        clips.append(clip)
    report={'definitions':{'lateral_separation':'Signed left-minus-right ankle centre distance projected onto horizontal source pelvis left axis each frame; cm. Not contact step width.',
                           'scaled_target':'The actual GMR position scaling: root 0.93, all leg offsets from root 0.9; no hip-span adaptation.',
                           'rmse':'World-space 3D ankle target error, both ankles and all frames; cm.',
                           'visualization':'Source, scaled targets, robot FK each centred on its own horizontal root, same source heading; floor height and metric scale retained.'},
            'clips':clips,'source':'CMU Graphics Lab official Subject 69 ASF/AMC',
            'fps':40,'reference_only':True,'original_motion_data_modified':False}
    common.write_json(DEST/'report.json',report)
    (DEST/'index.js').write_text('window.__CMU_AUDIT='+json.dumps(report,ensure_ascii=False,separators=(',',':'))+';\n')
    print(json.dumps({'clips':len(clips),'median_raw_cm':np.median([c['source_lateral_cm']['median'] for c in clips]),
                      'median_robot_cm':np.median([c['robot_lateral_cm']['median'] for c in clips]),
                      'hip_limit_outliers':[c['key'] for c in clips if c['near_hip_roll_limit']]},indent=2))


if __name__=='__main__':main()
