"""Blender 4.5. DATA is the only source of every rigid transform and spring displacement."""
import bpy,bmesh,sys,math,json,hashlib
from pathlib import Path
from mathutils import Vector, Matrix, Quaternion
import numpy as np
D=Path(__file__).resolve().parent;R=D.parent;P=R.parents[1];W=P.parent
G=D/'plates';G.mkdir(exist_ok=True)
cli=sys.argv[sys.argv.index('--')+1:]
base=bpy.context.scene
bpy.context.preferences.filepaths.save_version=0
def mat(name,c,m=.25,r=.29,e=0):
    o=bpy.data.materials.new(name);o.use_nodes=True
    i=o.node_tree.nodes.get('Principled BSDF').inputs
    i['Base Color'].default_value=(*c,1);i['Metallic'].default_value=m;i['Roughness'].default_value=r
    i['Emission Color'].default_value=(*c,1);i['Emission Strength'].default_value=e
    return o
def add(s,n,m=None):
    ob=bpy.data.objects.new(n,m);s.collection.objects.link(ob)
    if m==None:ob.empty_display_size=.01
    return ob
def curve(ob,fields):
    ob.animation_data_clear();ob.animation_data_create()
    a=bpy.data.actions.new(ob.name);ob.animation_data.action=a
    for field,data in fields.items():
        data=np.asarray(data);times=np.arange(1,len(data)+1,dtype='f')
        for j in range(data.shape[1]):
            fc=a.fcurves.new(data_path=field,index=j)
            fc.keyframe_points.add(len(times))
            fc.keyframe_points.foreach_set('co',np.column_stack((times,data[:,j])).astype('f').ravel())
            fc.keyframe_points.foreach_set('interpolation',np.zeros(len(times),dtype='i'))
            fc.update()
    ob.animation_data.action_slot=a.slots[0]
def bind(s,n,p,r=None):
    ob=add(s,n);fields=dict(location=p)
    if r is not None:
        q=np.array([list(Matrix(x).to_quaternion()) for x in r]) if r.ndim==3 else r.copy()
        q[1:]*=np.cumprod(np.where((q[1:]*q[:-1]).sum(1)<0,-1,1))[:,None]
        ob.rotation_mode='QUATERNION';fields['rotation_quaternion']=q
    curve(ob,fields);return ob
def scene(name):
    s=bpy.data.scenes.new(name);bpy.context.window.scene=s;s.world=base.world
    s.render.engine='CYCLES';s.cycles.device='CPU';s.render.threads_mode='FIXED';s.render.threads=1
    s.cycles.samples=4;s.cycles.use_denoising=True;s.cycles.denoising_use_gpu=False;s.cycles.max_bounces=3
    s.cycles.glossy_bounces=1;s.cycles.diffuse_bounces=1;s.cycles.sample_clamp_indirect=2
    s.render.use_persistent_data=True;s.render.resolution_x=1056;s.render.resolution_y=760;s.render.resolution_percentage=100
    s.render.fps=100;s.view_settings.view_transform='AgX';s.view_settings.look='AgX - Medium High Contrast'
    s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB'
    s.camera=add(s,'Lens',bpy.data.cameras.new('Lens'));s.camera.data.lens=57;s.camera.data.clip_start=.002
    return s
def aim(s,center,arm):
    s.camera.rotation_euler=(-Vector(arm)).to_track_quat('-Z','Y').to_euler()
    curve(s.camera,dict(location=np.asarray(center)+arm))
def soft(s,trajectory,arm,color,power,a,b):
    d=bpy.data.lights.new('Strip','AREA');d.energy=power;d.color=color;d.shape='RECTANGLE';d.size=a;d.size_y=b
    l=add(s,'Strip',d);l.rotation_euler=(-Vector(arm)).to_track_quat('-Z','Y').to_euler()
    curve(l,dict(location=trajectory+arm))
def light(s,c,mag=1):
    for arm,col,power in [((-.96,-.61,1.4),(.92,.85,1),81),((.5,.72,.47),(.4,.8,1),68),((1,-.4,.36),(1,.56,.24),35),((-.3,.18,.65),(.54,.28,1),15)]:
        soft(s,c,np.array(arm)*mag,col,power*mag**2,1.26*mag,.43*mag)
def clone(ob,s):
    x=ob.copy();s.collection.objects.link(x);return x
def measure(path):
    with np.load(path) as f:
        z={k:f[k] for k in ('t','pos','rot','foot','pad','padrot','defl','body','tail_pos','tail_rot') if k in f}
        z['meta']=json.loads(str(f['metadata'])) if 'metadata' in f else {}
    return z
def rig(s,z):
    poses=[]
    for i,root in enumerate(roots):
        n=bind(s,root.name.split('|')[-1].strip(),z['pos'][:,i],z['rot'][:,i]);poses.append(n.name)
        for kid in root.children:
            if 'pad' in z and z['meta']['kind']!='A' and i in [3,6,9,12]:
                if 'calf1' not in kid.name:continue
                clone(kid,s).parent=n
                for x in n.children:x.data=calf
            else:clone(kid,s).parent=n
    s['rig']=json.dumps(poses)
def shape(s,parent,style,p,d,m,name,axis=(0,0,0)):
    mesh=bpy.data.meshes.new(name);bm=bmesh.new()
    if style=='cube':bmesh.ops.create_cube(bm,size=2)
    elif style=='ball':bmesh.ops.create_uvsphere(bm,u_segments=36,v_segments=24,radius=1.)
    else:bmesh.ops.create_cone(bm,cap_ends=True,cap_tris=False,segments=48,radius1=1,radius2=1,depth=2)
    bm.to_mesh(mesh);bm.free();mesh.materials.append(m)
    o=add(s,name,mesh);o.parent=parent;o.scale=d;o.location=p;o.rotation_euler=axis
    return o
def shoe(s,z,l):
    t=z['t'];r=z['padrot'][:,l]
    fixed=bind(s,'Socket',z['foot'][:,l],r);slide=bind(s,'Contact',z['pad'][:,l],r)
    delta=z['defl'][:,l]
    assert np.max(abs(z['pad'][:,l]-z['foot'][:,l]-np.einsum('ijk,ik->ij',r,delta)))<1e-6
    for i,m in enumerate(meshes):
        ob=add(s,m.name,m);ob.parent=slide if i in (5,6,7) else fixed
        if i==4:
            ob.data=m.copy();ob.shape_key_add(name='Neutral',from_mix=False)
            fields={}
            for j,axis in enumerate('xyz'):
                key=ob.shape_key_add(name=axis,from_mix=False)
                key.slider_min=-1;key.slider_max=1
                for v in key.data:v.co[j]+=.01*max(0,min(1,(.0035-v.co.z)/.0105))
                fields[f'key_blocks["{axis}"].value']=delta[:,j:j+1]*100
            curve(ob.data.shape_keys,fields)
    return fixed.name,slide.name
def ground(s,z):
    out=[];i=0
    for o in z['meta'].get('objects',[]):
        if o['dynamic']:
            a=z['body'][:,i];ob=bind(s,o['name'],a[:,:3],a[:,3:]);out.append(ob.name);i+=1
        else:
            ob=add(s,o['name']);ob.location=o['pos']
        d=o['size'];item=o['name']
        isball=len(d)==1
        material=wet if item=='wet' else crate if item=='block' else plate
        shape(s,ob,'ball' if isball else 'cube',(0,0,0),d*3 if isball else d,material,item)
        if not isball and not item.startswith('wall'):
            for side in (1,-1):
                shape(s,ob,'cube',(side*.87*d[0],0,d[2]),(.004,d[1]*.98,.0001),gold,'Mark')
    s['dynamic']=json.dumps(out)
def gimbal(s,z):
    root,swivel,rod=[bind(s,k,z['tail_pos'][:,i],z['tail_rot'][:,i]) for i,k in enumerate(['Base','Yaw','Pitch'])]
    s['gimbal']=json.dumps([root.name,swivel.name,rod.name])
    shape(s,root,'cyl',(0,0,0),(.047,.047,.022),plate,'Yaw motor')
    shape(s,root,'cube',(.0375,0,0),(.0375,.025,.0175),metal,'Brace')
    shape(s,swivel,'cube',(-.0525,0,0),(.0525,.018,.012),metal,'Bridge')
    shape(s,swivel,'cyl',(-.105,0,0),(.047,.047,.022),plate,'Pitch motor',(math.pi/2,0,0))
    shape(s,rod,'cyl',(-.17,0,0),(.012,.012,.17),metal,'Boom',(0,math.pi/2,0))
    shape(s,rod,'ball',(-.34,0,0),(.043,)*3,gold,'Mass')
def prepare():
    global colors,meshes,calf,roots,wet,metal,plate,gold,crate
    roots=[base.objects[n] for n in json.loads(base['binding'])]
    source=next(x for x in roots[3].children if 'calf1' in x.name)
    calf=source.data.copy();bm=bmesh.new();bm.from_mesh(calf)
    assert np.isclose(min(v.co.z for v in bm.verts),-.2632,atol=.005)
    cut=bmesh.ops.bisect_plane(bm,geom=[*bm.verts,*bm.edges,*bm.faces],plane_co=(0,0,-.215),plane_no=(0,0,1),clear_inner=True)
    edges=[e for e in cut['geom_cut'] if isinstance(e,bmesh.types.BMEdge)]
    bmesh.ops.holes_fill(bm,edges=edges,sides=0);bm.to_mesh(calf);bm.free()
    gold=mat('Brake',(.99,.44,.025),.54);wet=mat('Wet',(.23,.06,.64),.5,.15)
    metal=mat('Titanium',(.49,.56,.69),.77);plate=mat('Guide',(.062,.11,.21),.55)
    crate=mat('Obstacle',(.95,.31,.03),.19)
    colors=[mat('Shell',(.082,.088,.138),.7),metal,mat('PCB',(.019,.22,.149)),mat('IC',(.016,.014,.02)),mat('Silicone',(.22,.049,.59),.17,.29,.16),gold,metal,mat('Grip',(.013,.015,.027),.08,.56),gold,metal]
    meshes=[]
    for i,m in enumerate(colors):
        raw=np.fromfile(R/'cad'/f'part{i}.stl',dtype=[('n','3f'),('v','(3,3)f'),('a','u2')],offset=84)
        pts,ix=np.unique(raw['v'].reshape(-1,3),axis=0,return_inverse=True)
        mesh=bpy.data.meshes.new(f'{i:02d} '+m.name);mesh.from_pydata((pts*.001).tolist(),[],ix.reshape(-1,3).tolist());mesh.materials.append(m)
        if i==7:
            for q in mesh.polygons:q.use_smooth=abs(q.normal.z)<.995
        meshes.append(mesh)
def run(path,name,micro=False):
    s=scene(name);z=measure(path)
    s.frame_end=len(z['pos']);s['source']=str(path.relative_to(W));s['hash']=hashlib.sha256(path.read_bytes()).hexdigest()
    rig(s,z)
    if 'pad' in z and z['meta']['kind']!='A':s['shoe']=json.dumps([shoe(s,z,l) for l in range(4)])
    if 'tail_pos' in z:gimbal(s,z)
    ground(s,z)
    if micro:
        for ob in base.objects:
            if ob.name.startswith('Test floor'):s.collection.objects.link(ob)
        c=z['foot'][:,0].copy();c[:,2]-=.001
        aim(s,c,(.064,.157,.026));light(s,c,.117)
        s.cycles.samples=3;s.render.resolution_x=716;s.render.resolution_y=472
        s.frame_set(136)
    else:
        for ob in base.objects:
            if ob.type not in ('MESH','FONT','LIGHT') or ob.parent or ob.animation_data:continue
            if path.stem=='long' and not ob.name.startswith('Test floor'):continue
            s.collection.objects.link(ob)
        c=z['pos'][:,0].copy();c[:,2]=.23
        if 'tail_pos' in z:c[:,0]-=.28;arm=(.29,-2.75,1.05)
        else:arm=(.79,-1.91,.79)
        aim(s,c,arm);light(s,c);s.frame_set(min(s.frame_end,160))
    return s
def static():
    s=scene('01 | Section');s.frame_end=1;s.cycles.samples=8;s.render.resolution_x=820;s.render.resolution_y=988
    for i,m in enumerate(meshes):
        ob=add(s,m.name,m);ob.location.z=.001*[37,24,15,11,1,-6,-14,-27,8,30][i]
    c=np.array([[0.,0.,.017]]);aim(s,c,(.166,-.203,.123));light(s,c,.15)
    s.render.film_transparent=True;s.render.image_settings.color_mode='RGBA'
    return s
def picture(s,n,filename):
    bpy.context.window.scene=s;s.frame_set(n)
    s.render.filepath=str(G/filename);bpy.ops.render.render(write_still=True,scene=s.name)
if __name__=='__main__':
    prepare()
    if 'static' in cli:
        s=static()
        bpy.ops.wm.save_as_mainfile(filepath=str(R/'cad'/'Exploded.blend'),compress=True)
        picture(s,1,'layers.png')
    if 'micro' in cli:
        s=run(R/'evidence/t0.npz','02 | Right under the skin',True)
        bpy.ops.wm.save_as_mainfile(filepath=str(D/'Macro.blend'),compress=True)
        for i in range(*map(int,cli[:3])):
            if not (G/f'pad{i:03d}.png').exists():picture(s,i,f'pad{i:03d}.png')


