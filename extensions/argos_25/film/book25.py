"""Build all 2.5 trajectories. Previous Webots chapters remain editable in Recovery.blend."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from builder import *
from builder import run,prepare
def verify():
    results=[]
    for s in bpy.data.scenes:
        if 'source' not in s: continue
        file=W/s['source'];z=measure(file)
        assert hashlib.sha256(file.read_bytes()).hexdigest()==s['hash']
        bpy.context.window.scene=s
        assert s.frame_end==len(z['pos'])
        tracks=[(json.loads(s['rig']),z['pos'],z['rot'])]
        if 'shoe' in s:
            a,b=np.array(json.loads(s['shoe'])).T
            tracks.extend([(a,z['foot'],z['padrot']),(b,z['pad'],z['padrot'])])
        if 'gimbal' in s:tracks.append((json.loads(s['gimbal']),z['tail_pos'],z['tail_rot']))
        if json.loads(s['dynamic']):
            body=z['body'];rot=np.array([[np.array(Quaternion(q[3:]).to_matrix()) for q in t] for t in body])
            tracks.append((json.loads(s['dynamic']),body[:,:,:3],rot))
        objs=[s.objects[x] for names,_,_ in tracks for x in names]
        p=np.concatenate([a for _,a,_ in tracks],axis=1);r=np.concatenate([a for _,_,a in tracks],axis=1)
        err=np.zeros(2)
        for k in range(s.frame_end):
            s.frame_set(k+1);g=bpy.context.evaluated_depsgraph_get()
            vals=np.array([np.asarray(x.evaluated_get(g).matrix_world) for x in objs])
            err=np.maximum(err,[abs(vals[:,:3,3]-p[k]).max(),abs(vals[:,:3,:3]-r[k]).max()])
        report=dict(name=s.name,source=s['source'],sha256=s['hash'],frames=s.frame_end,stamp_first=float(z['t'][0]),tracks=len(objs),meters=err[0],matrix=err[1])
        print(report,flush=True);results.append(report)
        assert err.max()<3e-6
    assert len(results)>18
    (D/'blender_audit.json').write_text(json.dumps(results,indent=2))
if 'check' in cli:verify()
else:
    prepare()
    files=[p for p in sorted((R/'evidence').glob('*.npz')) if 'rot' in np.load(p).files]
    files.extend([*sorted((D/'physical').glob('arm*.npz')),R/'health/demo.npz',R/'tail/runs/T08_gimbal_active.npz'])
    for i,p in enumerate(files):
        s=run(p,f'{i+1:02d}  /  {p.stem}')
        print(s.name,s.frame_end,flush=True)
        if p.stem=='mission':
            for k,n in [(351,'FL 83%'),(466,'Disturbance'),(526,'Probe')]:s.timeline_markers.new(n,frame=k)
        if p.stem.startswith('arm'):s.timeline_markers.new('Decision',frame=162)
    bpy.context.window.scene=base
    bpy.ops.wm.save_as_mainfile(filepath=str(D/'Argos25.blend'),compress=True)
