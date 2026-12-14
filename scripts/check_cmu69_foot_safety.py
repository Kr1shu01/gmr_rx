"""Regression checks for moving SAT axes and Mink displacement limit units."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mink
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R
from scripts import cmu69_foot_safety as safety
from scripts import import_local_human_walks as common


def main():
    model=mj.MjModel.from_xml_path(str(common.MODEL23.with_name(safety.IK_FILE_NAME)))
    geometry=safety.FootGeometryLimit(model)
    configuration=mink.Configuration(model)
    scratch=mj.MjData(model)
    for key,frame in [('01',0),('08',600),('10',1100),('35',300),('42',500)]:
        q=np.load(common.DATA/'motions'/f'cmu69_{key}.npz')['active_qpos'][frame]
        configuration.update(q)
        analytic=-geometry.compute_qp_inequalities(configuration,.005).G[0]
        numeric=[]
        for i in range(model.nv):
            direction=np.zeros(model.nv);direction[i]=1;gap=[]
            for epsilon in [-1e-6,1e-6]:
                scratch.qpos[:]=configuration.integrate(direction,epsilon)
                mj.mj_kinematics(model,scratch);gap.append(geometry.separation(scratch))
            numeric.append((gap[1]-gap[0])/2e-6)
        np.testing.assert_allclose(analytic,numeric,atol=2e-5)
        # Inter-foot clearance must be invariant under a rigid root transform.
        np.testing.assert_allclose(analytic[:6],0,atol=1e-9)
        original=geometry.separation(configuration.data)
        transformed=q.copy();transformed[:3]+=[2.3,-1.4,.7]
        transformed[3:7]=(R.from_euler('xyz',[.2,-.1,.9])*R.from_quat(q[3:7],scalar_first=True)).as_quat(scalar_first=True)
        scratch.qpos[:]=transformed;mj.mj_kinematics(model,scratch)
        np.testing.assert_allclose(geometry.separation(scratch),original,atol=1e-9)
        # Limit bounds use delta_q, not velocity; changing solver dt must not
        # accidentally change the allowed displacement per output frame.
        step=safety.FrameJointStepLimit(model);step.anchor=q[7:].copy()
        a=step.compute_qp_inequalities(configuration,.001)
        b=step.compute_qp_inequalities(configuration,.1)
        np.testing.assert_array_equal(a.h,b.h)
        delta=np.zeros(model.nv);delta[6]=safety.MAX_JOINT_STEP+.05
        assert np.max(a.G@delta-a.h)>.04
    print('SAT gradients, rigid-turn invariance, and per-frame displacement limit units: passed.')


if __name__=='__main__':main()
