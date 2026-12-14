"""Non-destructive diagnostic trials: hip-span adaptation and heading seeding.

Writes candidates only in data/cmu69_audit/candidates; never installs motions.
"""
import sys
import warnings
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import import_cmu69_walks as c
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R


def run(number, adapt):
    data, source_checks=c.tracks(c.SOURCE/f'69_{number:02d}.amc')
    model=mj.MjModel.from_xml_path(str(c.common.MODEL23));state=mj.MjData(model);mj.mj_kinematics(model,state)
    robot_span=np.linalg.norm(state.xpos[model.body('left_hip_yaw_link').id]-state.xpos[model.body('right_hip_yaw_link').id])
    human_span=np.linalg.norm(data['LeftUpLeg'][0][0]-data['RightUpLeg'][0][0])
    delta=(robot_span-human_span*.9)/2 if adapt else 0.
    if adapt:
        lateral=data['Hips'][1][:,:,1].copy();lateral[:,2]=0;lateral/=np.linalg.norm(lateral,axis=1)[:,None]
        for side,sign in [('Left',1),('Right',-1)]:
            for part in ['UpLeg','Leg','FootMod']:
                p,r=data[side+part]
                data[side+part]=(p+sign*delta/.9*lateral,r)
    quats={name:R.from_matrix(r).as_quat(scalar_first=True) for name,(p,r) in data.items()}
    def frame(i):return {name:(p[i].copy(),quats[name][i].copy()) for name,(p,r) in data.items()}
    c.common.ROBOT_XML_DICT['cmu_trial']=c.common.MODEL23;c.common.IK_CONFIG_DICT['bvh']['cmu_trial']=c.IK
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Gimbal lock detected.*')
        solver=c.common.ConstrainedGmr('bvh','cmu_trial',1.75)
        seed=solver.model.qpos0.copy();seed[:3]=data['Hips'][0][0]*.93;seed[3:7]=quats['Hips'][0];solver.configuration.update(seed)
        for _ in range(25):solver.retarget(frame(0))
        q=np.asarray([solver.retarget(frame(i)) for i in range(0,source_checks['frames'],3)])
    checks=c.common.validate(solver.model,q)
    out=c.common.VIEWER/'data/cmu69_audit/candidates';out.mkdir(parents=True,exist_ok=True)
    key=f'cmu69_{number:02d}'
    np.savez_compressed(out/(key+'.npz'),active_qpos=q,fps=40.)
    c.common.write_json(out/(key+'.json'),{'key':key,'kind':'hip_span_adaptation_and_heading_seed' if adapt else 'heading_seed_only',
                         'experimental':True,'installed_in_main_viewer':False,
                         'robot_rest_hip_span_cm':robot_span*100,'human_hip_span_cm':human_span*100,
                         'lateral_target_shift_per_leg_cm':delta*100,'checks':checks})
    print(key,'shift per leg cm',delta*100,checks,flush=True)


if __name__=='__main__':
    for number in [1,35,42]:run(number,True)
    for number in [39,41]:run(number,False)
