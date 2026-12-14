"""Play AMP JSON references in one MuJoCo window; no simulation or video export."""
import argparse
import json
import os
from pathlib import Path
import time
os.environ.setdefault('MUJOCO_GL','glfw')
import mujoco as mj
import numpy as np

GMR=Path(__file__).resolve().parents[1]
DEFAULT_XML=GMR/'assets/LingLong2.1_20261126/LingLong2_1imu_23dof.xml'


def load_motion(path,model):
    path=Path(path)
    doc=json.loads(path.read_text())
    frames=np.asarray(doc['Frames'],dtype=np.float64)
    names=doc.get('JointNames')
    if not names:
        names=[model.joint(i).name for i in range(1,model.njnt)]
    assert frames.ndim==2 and frames.shape[1]==37+2*len(names),path
    assert np.isfinite(frames).all() and len(frames)>1,path
    dt=float(doc['FrameDuration']);assert dt>0
    q=np.tile(model.qpos0,(len(frames),1))
    q[:,:3]=frames[:,:3]
    q[:,3:7]=frames[:,[6,3,4,5]]
    q[:,3:7]/=np.linalg.norm(q[:,3:7],axis=1)[:,None]
    for column,name in enumerate(names):
        jid=model.joint(name).id;assert model.jnt_type[jid]==mj.mjtJoint.mjJNT_HINGE
        q[:,model.jnt_qposadr[jid]]=frames[:,7+column]
    return {'path':path,'qpos':q,'dt':dt,'duration':len(q)*dt,'mirrored':doc.get('Mirrored',False)}


def play(model,motions,speed=1.):
    import mujoco.viewer
    data=mj.MjData(model)
    state={'index':0,'elapsed':0.,'paused':False,'quit':False,'follow':True,'speed':speed}
    def choose(index):
        state['index']=index%len(motions);state['elapsed']=0.
        current=motions[state['index']]
        print(f"[{state['index']+1}/{len(motions)}] {current['path'].name} · {current['duration']:.3f}s",flush=True)
    def key(code):
        if code in (256,ord('Q')):state['quit']=True
        elif code==32:state['paused']=not state['paused']
        elif code==ord('N'):choose(state['index']+1)
        elif code==ord('P'):choose(state['index']-1)
        elif code==ord('R'):state['elapsed']=0.
        elif code==ord('F'):state['follow']=not state['follow']
        elif code==ord('K'):state['speed']=max(.1,state['speed']/1.5)
        elif code==ord('L'):state['speed']=min(4.,state['speed']*1.5)
        elif code in (262,263):
            state['paused']=True
            state['elapsed']=np.clip(state['elapsed']+(1 if code==262 else -1)*motions[state['index']]['dt'],
                                     0,motions[state['index']]['duration']-1e-9)
        elif ord('1')<=code<=ord('9') and code-ord('1')<len(motions):choose(code-ord('1'))
    print('自动连续播放全部文件并循环。N/P 下一份/上一份；1–9 切换前9份；空格暂停；←/→逐帧；R重播；F跟随；K/L调速；Q/Esc退出。')
    choose(0)
    data.qpos[:]=motions[0]['qpos'][0];mj.mj_forward(model,data)
    with mujoco.viewer.launch_passive(model,data,key_callback=key,show_left_ui=False,show_right_ui=False) as viewer:
        viewer.cam.distance=2.8;viewer.cam.azimuth=160;viewer.cam.elevation=-16
        viewer.cam.lookat[:]=[data.qpos[0],data.qpos[1],.9]
        viewer.opt.geomgroup[3]=0
        previous=time.monotonic()
        while viewer.is_running() and not state['quit']:
            now=time.monotonic()
            if not state['paused']:state['elapsed']+=(now-previous)*state['speed']
            previous=now
            motion=motions[state['index']]
            if state['elapsed']>=motion['duration']:
                choose(state['index']+1);motion=motions[state['index']]
            index=min(int(state['elapsed']/motion['dt']),len(motion['qpos'])-1)
            with viewer.lock():
                data.qpos[:]=motion['qpos'][index]
                mj.mj_forward(model,data)
                if state['follow']:viewer.cam.lookat[:2]=data.qpos[:2]
            viewer.sync()
            time.sleep(1/120)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--xml',type=Path,default=DEFAULT_XML)
    parser.add_argument('--motion-files',nargs='+',type=Path,required=True)
    parser.add_argument('--speed',type=float,default=1.)
    parser.add_argument('--check',action='store_true',help='Validate loading and FK without opening a window')
    args=parser.parse_args();assert args.speed>0
    model=mj.MjModel.from_xml_path(str(args.xml))
    motions=[load_motion(path,model) for path in args.motion_files]
    for motion in motions:
        print(f"Loaded {motion['path'].name}: {len(motion['qpos'])} frames, {1/motion['dt']:.1f} Hz, mirror={motion['mirrored']}")
    if args.check:
        data=mj.MjData(model)
        for motion in motions:
            for q in motion['qpos'][[0,-1]]:
                data.qpos[:]=q;mj.mj_forward(model,data);assert np.isfinite(data.xpos).all()
        print('All playlist JSONs loaded and FK checked; no GUI opened.')
    else:play(model,motions,args.speed)


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:pass
