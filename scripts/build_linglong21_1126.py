"""Build the 1126 LingLong XML from the supplied URDF and compare with 1027.

Mechanical data, meshes, limits and collision geometry come from the new URDF.
Only the simulation scene, IMU, and unspecified damping/armature use 1027 defaults.
"""

import copy
import json
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gmr"))
from scripts.retarget_bao007_linglong20 import digest, write_json

SOURCE = Path('/home/rx01204/桌面/LingLong2.1_20261126')
ASSETS = ROOT / 'gmr/assets/LingLong2.1_20261126'
OLD = ROOT / 'gmr/assets/LingLong2.1_20261027'
OUTPUT = ROOT / 'outputs/linglong21_bao007_23dof_20261126'


def norm(name):
    return name.replace('left_ankle_ankle_roll', 'left_ankle_roll')


def joint_name(name):
    return norm(name).removesuffix('_joint')


def values(text):
    return np.asarray([float(x) for x in text.split()])


def numbers(array):
    return ' '.join(f'{float(x):.16g}' for x in array)


def origin(element):
    item = element.find('origin')
    if item is None:
        return np.zeros(3), R.identity()
    return values(item.get('xyz', '0 0 0')), R.from_euler('xyz', values(item.get('rpy', '0 0 0')))


def pose_attributes(element):
    position, rotation = origin(element)
    return {'pos': numbers(position), 'quat': numbers(rotation.as_quat()[[3, 0, 1, 2]])}


def inertia(link):
    item = link.find('inertial')
    position, rotation = origin(item)
    tensor = item.find('inertia').attrib
    a = {k: float(v) for k, v in tensor.items()}
    matrix = np.array([[a['ixx'], a['ixy'], a['ixz']],
                       [a['ixy'], a['iyy'], a['iyz']],
                       [a['ixz'], a['iyz'], a['izz']]])
    matrix = rotation.as_matrix() @ matrix @ rotation.as_matrix().T
    return float(item.find('mass').get('value')), position, matrix


def element_record(element):
    return {'attributes': element.attrib,
            'children': [dict(tag=child.tag, **child.attrib) for child in element]}


def compare(old, new):
    a = {joint_name(j.get('name')): j for j in old.findall('joint')}
    b = {joint_name(j.get('name')): j for j in new.findall('joint')}
    changes = {}
    for name, joint in b.items():
        fields = {}
        for tag in ('origin', 'axis', 'limit'):
            x, y = a[name].find(tag), joint.find(tag)
            old_value = x.attrib if x is not None else {}
            new_value = y.attrib if y is not None else {}
            if old_value != new_value:
                fields[tag] = {'old': old_value, 'new': new_value}
        if fields:
            changes[name] = fields
    old_links = {norm(x.get('name')): x for x in old.findall('link')}
    link_changes = {}
    for link in new.findall('link'):
        name = norm(link.get('name'))
        before, after = inertia(old_links[name]), inertia(link)
        link_changes[name] = {'old_mass_kg': before[0], 'new_mass_kg': after[0],
                              'old_com': before[1].tolist(), 'new_com': after[1].tolist(),
                              'old_inertia': before[2].tolist(), 'new_inertia': after[2].tolist()}
    old_meshes = {norm(p.name): p for p in (OLD / 'meshes').iterdir() if p.is_file()}
    mesh_changes = [p.name for p in (SOURCE / 'meshes').iterdir()
                    if p.is_file() and digest(p) != digest(old_meshes[norm(p.name)])]
    return {'old_urdf': str(OLD / 'LingLong2.1_20261027.urdf'),
            'new_urdf': str(SOURCE / 'LingLong2.1_20261126.urdf'),
            'old_mass_kg': sum(inertia(x)[0] for x in old.findall('link')),
            'new_mass_kg': sum(inertia(x)[0] for x in new.findall('link')),
            'joint_changes': changes, 'link_inertials': link_changes,
            'changed_meshes': sorted(mesh_changes),
            'old_urdf_collision_count': len(old.findall('.//collision')),
            'new_urdf_collision_count': len(new.findall('.//collision'))}


def add_geom(body, element, kind, material):
    geometry = element.find('geometry')
    primitive = list(geometry)[0]
    attributes = pose_attributes(element)
    attributes['class'] = 'll2_visual' if kind == 'visual' else 'll2_contact'
    attributes['name'] = f"{body.get('name')}_{kind}_{len(body.findall('geom'))}"
    if kind == 'visual':
        attributes['material'] = material
    attributes['type'] = primitive.tag
    if primitive.tag == 'mesh':
        attributes['mesh'] = norm(Path(primitive.get('filename')).stem)
    elif primitive.tag == 'cylinder':
        attributes['size'] = numbers([float(primitive.get('radius')), float(primitive.get('length')) / 2])
    elif primitive.tag == 'box':
        attributes['size'] = numbers(values(primitive.get('size')) / 2)
    elif primitive.tag == 'sphere':
        attributes['size'] = primitive.get('radius')
    else:
        raise ValueError(primitive.tag)
    ET.SubElement(body, 'geom', attributes)


def verify(model, urdf):
    links = {norm(x.get('name')): x for x in urdf.findall('link')}
    max_inertia_error = 0.0
    for name, link in links.items():
        bid = model.body(name).id
        mass, position, matrix = inertia(link)
        np.testing.assert_allclose(model.body_mass[bid], mass, atol=1e-12)
        np.testing.assert_allclose(model.body_ipos[bid], position, atol=1e-12)
        rot = R.from_quat(model.body_iquat[bid, [1, 2, 3, 0]]).as_matrix()
        actual = rot @ np.diag(model.body_inertia[bid]) @ rot.T
        max_inertia_error = max(max_inertia_error, float(np.abs(actual - matrix).max()))
        # MuJoCo's principal-axis decomposition has ~1e-9 absolute roundoff here.
        np.testing.assert_allclose(actual, matrix, atol=1e-8)
    rng = np.random.default_rng(1126)
    joints = urdf.findall('joint')
    data = mj.MjData(model)
    max_fk = 0.0
    for _ in range(5):
        coordinates = {}
        for joint in joints:
            name = joint_name(joint.get('name'))
            jid = model.joint(name).id
            limit = joint.find('limit')
            low, high = float(limit.get('lower')), float(limit.get('upper'))
            angle = rng.uniform(low * 0.1, high * 0.1)
            coordinates[name] = angle
            data.qpos[model.jnt_qposadr[jid]] = angle
            np.testing.assert_allclose(model.jnt_range[jid], [low, high], atol=1e-12)
            axis = values(joint.find('axis').get('xyz'))
            np.testing.assert_allclose(model.jnt_axis[jid], axis / np.linalg.norm(axis), atol=1e-12)
            actuator = model.actuator(name).id
            effort = float(limit.get('effort'))
            np.testing.assert_allclose(model.actuator_ctrlrange[actuator], [-effort, effort])
        mj.mj_kinematics(model, data)
        poses = {'base_link': (data.qpos[:3], R.from_quat(data.qpos[[4, 5, 6, 3]]))}
        pending = list(joints)
        while pending:
            for joint in list(pending):
                parent = norm(joint.find('parent').get('link'))
                if parent not in poses:
                    continue
                child = norm(joint.find('child').get('link'))
                p, r = poses[parent]
                offset, rotation = origin(joint)
                axis = values(joint.find('axis').get('xyz'))
                turn = R.from_rotvec(axis / np.linalg.norm(axis) * coordinates[joint_name(joint.get('name'))])
                poses[child] = (p + r.apply(offset), r * rotation * turn)
                pending.remove(joint)
        for name, (position, rotation) in poses.items():
            bid = model.body(name).id
            max_fk = max(max_fk, float(np.abs(position - data.xpos[bid]).max()))
            np.testing.assert_allclose(data.xpos[bid], position, atol=1e-10)
            np.testing.assert_allclose(data.xmat[bid].reshape(3, 3), rotation.as_matrix(), atol=1e-10)
    return {'body_mass_inertia_matches_urdf': True,
            'axes_limits_efforts_match_urdf': True, 'max_urdf_fk_error_m': max_fk,
            'max_compiled_inertia_error_kg_m2': max_inertia_error,
            'compiled_mass_kg': float(model.body_mass.sum()),
            'joint_velocity_limit_metadata': 'jnt_user[:,0], copied verbatim; not an automatic velocity clamp'}


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    for source in SOURCE.rglob('*'):
        if not source.is_file():
            continue
        dest = ASSETS / source.relative_to(SOURCE)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            assert digest(dest) == digest(source), str(dest)
        else:
            shutil.copy2(source, dest)
    urdf_path = ASSETS / 'LingLong2.1_20261126.urdf'
    urdf = ET.parse(urdf_path).getroot()
    old = ET.parse(OLD / 'LingLong2.1_20261027.urdf').getroot()
    tree = ET.parse(OLD / 'LingLong2_1imu_31dof.xml')
    root = tree.getroot()
    root.set('model', 'LingLong21_20261126_31dof')
    root.find('compiler').set('balanceinertia', 'true')
    root.find('size').set('nuser_jnt', '1')
    joints = {norm(x.find('child').get('link')): x for x in urdf.findall('joint')}
    links = {norm(x.get('name')): x for x in urdf.findall('link')}
    for body in root.findall('.//body'):
        name = body.get('name')
        link = links[name]
        if name != 'base_link':
            body.attrib.update(pose_attributes(joints[name]))
            joint = body.find('joint')
            source = joints[name]
            joint.set('axis', source.find('axis').get('xyz'))
            limit = source.find('limit')
            joint.set('range', f"{limit.get('lower')} {limit.get('upper')}")
            joint.set('user', limit.get('velocity'))
        mass, position, matrix = inertia(link)
        item = body.find('inertial')
        item.attrib.clear()
        item.attrib.update(mass=str(mass), pos=numbers(position),
                           fullinertia=numbers([matrix[0, 0], matrix[1, 1], matrix[2, 2],
                                                matrix[0, 1], matrix[0, 2], matrix[1, 2]]))
        material = next((g.get('material') for g in body.findall('geom')
                         if g.get('class') == 'll2_visual'), 'silver')
        for geom in list(body.findall('geom')):
            body.remove(geom)
        for kind in ('visual', 'collision'):
            for element in link.findall(kind):
                add_geom(body, element, kind, material)
    for mesh in root.findall('asset/mesh'):
        link = links[mesh.get('name')]
        source = link.find('visual/geometry/mesh')
        mesh.set('file', Path(source.get('filename')).name)
        mesh.set('scale', source.get('scale', '1 1 1'))
    joints_by_name = {joint_name(j.get('name')): j for j in urdf.findall('joint')}
    for actuator in root.findall('actuator/motor'):
        effort = joints_by_name[actuator.get('joint')].find('limit').get('effort')
        actuator.set('ctrlrange', f'-{effort} {effort}')
    xml_path = ASSETS / 'LingLong2_1imu_31dof.xml'
    ET.indent(tree, space='  ')
    tree.write(xml_path, encoding='utf-8', xml_declaration=True)
    model = mj.MjModel.from_xml_path(str(xml_path))
    assert (model.nq, model.nv, model.nu) == (38, 37, 31)
    report = compare(old, urdf)
    report['xml_validation'] = verify(model, urdf)
    report['new_urdf_sha256'] = digest(urdf_path)
    report['new_xml_sha256'] = digest(xml_path)
    report['unspecified_dynamics'] = '1027 XML damping, frictionloss and armature defaults retained; not provided in new URDF'
    write_json(OUTPUT / 'model_diff.json', report)
    print(json.dumps({'xml': str(xml_path), 'old_mass_kg': report['old_mass_kg'],
                      'new_mass_kg': report['new_mass_kg'],
                      'changed_meshes': len(report['changed_meshes']),
                      'validation': report['xml_validation']}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
