"""Geometry-aware CMU retargeting; no changes to the training robot model.

The IK-only XML adds invisible boxes that enclose the *actual foot meshes*.
An OBB separating-axis gap is a conservative lower bound on mesh clearance.
Unlike an ankle-distance heuristic it accounts for foot yaw, pitch and roll.
Linearized constraints and a nonlinear backtracking check keep every IK step
outside both foot envelopes and above the existing sole collision cylinders.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import mink
import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull
from scripts.retarget_bao007_linglong21 import ConstrainedGmr

MIN_FOOT_GAP = .025
MIN_FLOOR_GAP = .005
# Keep a small buffer above the hard validation boundary so a curved IK step
# does not graze the boundary and repeatedly shrink to almost zero.
QP_FOOT_GAP = .030
QP_FLOOR_GAP = .007
IK_FILE_NAME = 'LingLong2_1imu_23dof_cmu_foot_safe_ik.xml'
MAX_JOINT_STEP = .20  # 8 rad/s at the output's 40 Hz, bounded per output frame.


def prepare_ik_model(original):
    original = Path(original)
    target = original.with_name(IK_FILE_NAME)
    model = mj.MjModel.from_xml_path(str(original))
    tree = ET.parse(original)
    root = tree.getroot()
    root.set('model', 'LingLong21_CMU_23dof_foot_safe_ik_only')
    for side in ['left', 'right']:
        gid = model.geom(side + '_ankle_roll_link_visual_0').id
        body = root.find(f'.//body[@name="{side}_ankle_roll_link"]')
        ET.SubElement(body, 'geom', name=side+'_foot_guard', type='box',
                      pos=' '.join(map(str, model.geom_pos[gid])),
                      quat=' '.join(map(str, model.geom_quat[gid])),
                      size=' '.join(map(str, model.geom_size[gid]+.001)),
                      contype='8', conaffinity='8', group='5', rgba='0 0 0 0', mass='0')
    ET.indent(tree, space='  ')
    tree.write(target, encoding='utf-8', xml_declaration=True)
    # Validate that each conservative box really contains its mesh vertices in
    # the compiled local geometry frame; this also checks mesh recentering.
    guarded = mj.MjModel.from_xml_path(str(target))
    for side in ['left', 'right']:
        visual = guarded.geom(side+'_ankle_roll_link_visual_0').id
        guard = guarded.geom(side+'_foot_guard').id
        np.testing.assert_allclose(guarded.geom_pos[visual], guarded.geom_pos[guard], atol=1e-12)
        np.testing.assert_allclose(guarded.geom_quat[visual], guarded.geom_quat[guard], atol=1e-12)
        mesh = guarded.geom_dataid[visual]
        vertices = guarded.mesh_vert[guarded.mesh_vertadr[mesh]:guarded.mesh_vertadr[mesh]+guarded.mesh_vertnum[mesh]]
        assert np.all(np.abs(vertices).max(axis=0) <= guarded.geom_size[guard]+1e-7)
    return target


class FootGeometryLimit:
    def __init__(self, model):
        self.model = model
        self.guards = [model.geom(side+'_foot_guard').id for side in ['left','right']]
        bodies = [model.body(side+'_ankle_roll_link').id for side in ['left','right']]
        self.soles = [i for i in range(model.ngeom) if model.geom_bodyid[i] in bodies
                      and model.geom_type[i] == mj.mjtGeom.mjGEOM_CYLINDER
                      and (model.geom_contype[i] or model.geom_conaffinity[i])]
        assert len(self.soles) == 10
        self.visual_hulls = {}
        for side in ['left','right']:
            gid = model.geom(side+'_ankle_roll_link_visual_0').id
            mesh = model.geom_dataid[gid]
            vertices = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh]+model.mesh_vertnum[mesh]].astype(float)
            self.visual_hulls[gid] = vertices[ConvexHull(vertices).vertices]
        self.jac1 = np.zeros((3,model.nv));self.jac2 = np.zeros((3,model.nv))
        self.angular1 = np.zeros((3,model.nv));self.angular2 = np.zeros((3,model.nv))

    def separation(self, data, with_points=False):
        a,b = self.guards
        ra,rb = data.geom_xmat[a].reshape(3,3),data.geom_xmat[b].reshape(3,3)
        ca,cb = data.geom_xpos[a],data.geom_xpos[b]
        ha,hb = self.model.geom_size[a],self.model.geom_size[b]
        axes = [*ra.T,*rb.T]
        origins = [('a',i) for i in range(3)]+[('b',i) for i in range(3)]
        for i,x in enumerate(ra.T):
            for j,y in enumerate(rb.T):
                cross = np.cross(x,y);norm = np.linalg.norm(cross)
                if norm > 1e-7:
                    axes.append(cross/norm);origins.append(('cross',i,j,norm))
        axes = np.asarray(axes)
        signs = np.where(axes@(cb-ca) >= 0,1.,-1.)
        axes *= signs[:,None]
        gaps = axes@(cb-ca) - np.abs(axes@ra)@ha - np.abs(axes@rb)@hb
        k = int(np.argmax(gaps));normal = axes[k]
        if not with_points:return float(gaps[k])
        pa = ca + ra@(ha*np.sign(ra.T@normal))
        pb = cb - rb@(hb*np.sign(rb.T@normal))
        return float(gaps[k]),normal,pa,pb,origins[k],signs[k]

    def sole_points(self, data):
        result=[]
        for i in self.soles:
            rot = data.geom_xmat[i].reshape(3,3)
            up = rot[2]
            radius,half = self.model.geom_size[i,:2]
            xy = -radius*up[:2]/max(np.linalg.norm(up[:2]),1e-12)
            local = np.array([*xy,-half*np.sign(up[2])])
            point = data.geom_xpos[i] + rot@local
            result.append((i,point))
        # Also constrain the actual visible shoe mesh, not just its thinner
        # sole collision cylinders. Hull support points give exact minimum Z.
        for gid,vertices in self.visual_hulls.items():
            rot = data.geom_xmat[gid].reshape(3,3)
            local = vertices[np.argmin(vertices@rot[2])]
            result.append((gid,data.geom_xpos[gid]+rot@local))
        return result

    def distances(self, data):
        return self.separation(data), min(point[2] for _,point in self.sole_points(data))

    def compute_qp_inequalities(self, configuration, dt):
        data = configuration.data
        gap,normal,pa,pb,origin,sign = self.separation(data,True)
        a,b = self.guards
        mj.mj_jac(self.model,data,self.jac1,self.angular1,pa,self.model.geom_bodyid[a])
        mj.mj_jac(self.model,data,self.jac2,self.angular2,pb,self.model.geom_bodyid[b])
        def skew(v):
            return np.array([[0.,-v[2],v[1]],[v[2],0.,-v[0]],[-v[1],v[0],0.]])
        # SAT axes rotate with their boxes. Their derivative is essential:
        # without it, a rigid global yaw falsely appears to change foot gap,
        # and a turn can stall against a collision constraint.
        if origin[0] == 'a':
            dn = -skew(normal)@self.angular1
        elif origin[0] == 'b':
            dn = -skew(normal)@self.angular2
        else:
            ra,rb = data.geom_xmat[a].reshape(3,3),data.geom_xmat[b].reshape(3,3)
            x,y = ra[:,origin[1]],rb[:,origin[2]]
            dc = skew(y)@skew(x)@self.angular1-skew(x)@skew(y)@self.angular2
            dn = sign*(np.eye(3)-np.outer(normal,normal))@dc/origin[3]
        gap_jacobian = normal@(self.jac2-self.jac1)+(pb-pa)@dn
        rows = [-gap_jacobian]
        # Mink solves for delta_q; solve_ik divides by dt only on return.
        # Constraint bounds here must be distances/displacements, not rates.
        bounds = [.75*(gap-QP_FOOT_GAP)]
        for gid,point in self.sole_points(data):
            mj.mj_jac(self.model,data,self.jac1,None,point,self.model.geom_bodyid[gid])
            rows.append(-self.jac1[2].copy())
            bounds.append(.75*(point[2]-QP_FLOOR_GAP))
        return mink.Constraint(G=np.asarray(rows),h=np.asarray(bounds))


class FrameJointStepLimit:
    def __init__(self,model):
        self.anchor = model.qpos0[7:].copy()
        identity = np.zeros((23,model.nv));identity[:,6:] = np.eye(23)
        self.G = np.vstack((identity,-identity))

    def compute_qp_inequalities(self,configuration,dt):
        joints = configuration.data.qpos[7:]
        return mink.Constraint(G=self.G,h=np.maximum(0.,np.r_[self.anchor+MAX_JOINT_STEP-joints,
                                               joints-self.anchor+MAX_JOINT_STEP]))


class FootSafeGmr(ConstrainedGmr):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.geometry = FootGeometryLimit(self.model)
        self.ik_limits.append(self.geometry)
        self.frame_step = FrameJointStepLimit(self.model)
        self.ik_limits.append(self.frame_step)
        self.scratch = mj.MjData(self.model)
        self.backtracked_steps = 0

    def seed(self, position, quaternion):
        q = self.model.qpos0.copy()
        q[:3] = position;q[3:7] = quaternion
        self.scratch.qpos[:] = q;mj.mj_kinematics(self.model,self.scratch)
        _,floor = self.geometry.distances(self.scratch)
        q[2] += max(0.,QP_FLOOR_GAP+.003-floor)
        self.configuration.update(q)
        gap,floor = self.geometry.distances(self.configuration.data)
        assert gap >= MIN_FOOT_GAP and floor >= MIN_FLOOR_GAP

    def retarget(self,human_data,offset_to_ground=False):
        self.frame_step.anchor = self.configuration.data.qpos[7:].copy()
        self.update_targets(human_data,offset_to_ground)
        dt = self.model.opt.timestep
        tasks = self.tasks1
        for _ in range(self.max_iter+1):
            before = np.linalg.norm(np.concatenate([task.compute_error(self.configuration) for task in tasks]))
            velocity = mink.solve_ik(self.configuration,tasks,dt,self.solver,
                                     damping=self.damping,limits=self.ik_limits)
            # Bound each linearization step before checking nonlinear geometry.
            step = velocity*dt
            alpha = min(1.,.08/max(np.abs(step[3:]).max(),1e-12),.03/max(np.linalg.norm(step[:3]),1e-12))
            accepted = False
            for _ in range(16):
                q = self.configuration.integrate(velocity*alpha,dt)
                self.scratch.qpos[:] = q;mj.mj_kinematics(self.model,self.scratch)
                gap,floor = self.geometry.distances(self.scratch)
                if gap >= MIN_FOOT_GAP-1e-7 and floor >= MIN_FLOOR_GAP-1e-7:
                    self.configuration.update(q);accepted=True;break
                alpha *= .5;self.backtracked_steps += 1
            if not accepted:break
            after = np.linalg.norm(np.concatenate([task.compute_error(self.configuration) for task in tasks]))
            if before-after <= .001:break
        return self.configuration.data.qpos.copy()


def adapt_leg_targets(data, model):
    state = mj.MjData(model);mj.mj_kinematics(model,state)
    robot_span = np.linalg.norm(state.xpos[model.body('left_hip_yaw_link').id]-state.xpos[model.body('right_hip_yaw_link').id])
    human_span = np.linalg.norm(data['LeftUpLeg'][0][0]-data['RightUpLeg'][0][0])
    delta = (robot_span-.9*human_span)/2
    lateral = data['Hips'][1][:,:,1].copy();lateral[:,2]=0;lateral/=np.linalg.norm(lateral,axis=1)[:,None]
    adapted = {name:(p.copy(),r.copy()) for name,(p,r) in data.items()}
    for side,sign in [('Left',1),('Right',-1)]:
        for part in ['UpLeg','Leg','FootMod']:
            p,r = adapted[side+part];adapted[side+part]=(p+sign*delta/.9*lateral,r)
    return adapted,{'robot_rest_hip_span_m':float(robot_span),'human_hip_span_m':float(human_span),
                    'target_outward_shift_per_leg_m':float(delta)}


def validate_geometry(model,q):
    geometry = FootGeometryLimit(model);data = mj.MjData(model)
    gaps=[];floors=[]
    for row in q:
        data.qpos[:] = row;mj.mj_kinematics(model,data)
        gap,floor = geometry.distances(data);gaps.append(gap);floors.append(floor)
    assert min(gaps) >= MIN_FOOT_GAP-1e-6, min(gaps)
    assert min(floors) >= MIN_FLOOR_GAP-1e-6, min(floors)
    rolls = np.column_stack([q[:,model.jnt_qposadr[model.joint(s+'_hip_roll').id]] for s in ['left','right']])
    assert np.max(np.abs(rolls)) < np.deg2rad(60),np.rad2deg(rolls).max()
    return {'minimum_foot_envelope_clearance_m':float(min(gaps)),
            'median_foot_envelope_clearance_m':float(np.median(gaps)),
            'minimum_mesh_and_sole_floor_clearance_m':float(min(floors)),
            'maximum_absolute_hip_roll_degrees':float(np.rad2deg(np.abs(rolls)).max())}
