"""Blender 4.5: editable rigid parts, animated directly from sampled world transforms."""
import bpy,math,numpy as np
from mathutils import Matrix
from pathlib import Path
T=Path(__file__).resolve().parent
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene;scene.render.fps=100
def mat(n,c,m=.45,r=.28):
    a=bpy.data.materials.new(n);a.diffuse_color=(*c,1);a.metallic=m;a.roughness=r;return a
alloy=mat('Machined Ti',(.33,.36,.4),.82);violet=mat('Anodised iris',(.27,.1,.67),.62);dark=mat('Carbon composite',(.035,.039,.052),.26)
light=mat('Insulator',(.75,.78,.85),.2)
def ref(n):
    o=bpy.data.objects.new(n,None);scene.collection.objects.link(o);o.empty_display_size=.03;return o
def finish(o,name,p,a):
    o.name=name;o.parent=p;o.data.materials.append(a)
    for f in o.data.polygons:f.use_smooth=len(f.vertices)<5
    return o
def cyl(n,p,a,center,r,h,rot=(0,0,0)):
    bpy.ops.mesh.primitive_cylinder_add(vertices=64,radius=r,depth=h,location=center,rotation=rot)
    o=finish(bpy.context.object,n,p,a);mod=o.modifiers.new('Edge break','BEVEL');mod.width=.00065;mod.segments=3
def box(n,p,a,center,dimensions):
    bpy.ops.mesh.primitive_cube_add(size=1,location=center);o=finish(bpy.context.object,n,p,a);o.dimensions=dimensions;bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    mod=o.modifiers.new('Corner radius','BEVEL');mod.width=.002;mod.segments=4
A,B,C=map(ref,['01 | Base bracket','02 | Yaw yoke','03 | Pitch arm'])
box('Trunk cleat',A,alloy,(.0375,0,0),(.075,.05,.035))
cyl('Yaw motor 530 g',A,dark,(0,0,0),.047,.044)
box('Yaw bracket',B,alloy,(-.0525,0,0),(.105,.024,.022))
X=(0,math.pi/2,0);Y=(math.pi/2,0,0)
cyl('Pitch motor 530 g',B,dark,(-.105,0,0),.047,.044,Y)
for sign in (-1,1):
    cyl('Yaw motor end bell',A,violet,(0,0,sign*.022),.044,.002)
    cyl('Pitch flange',B,violet,(-.105,sign*.022,0),.044,.002,Y)
    cyl('Pitch shaft',C,alloy,(0,sign*.024,0),.017,.004,Y)
    for i in range(8):
        ang=i*math.pi/4
        x,z=.037*math.cos(ang),.037*math.sin(ang)
        cyl('Flange socket head',B,light,(x-.105,sign*.0235,z),.0023,.002,Y)
        cyl('Yaw socket head',A,light,(x,z,sign*.0235),.0023,.002)
cyl('Beam',C,dark,(-.17,0,0),.012,.34,X)
for x in (-.062,-.277):cyl('Locking collar',C,alloy,(x,0,0),.013,.012,X)
bpy.ops.mesh.primitive_uv_sphere_add(segments=64,ring_count=32,radius=.043,location=(-.34,0,0));finish(bpy.context.object,'Tip ballast 350 g',C,violet)
z=np.load(T/'runs/T08_gimbal_active.npz')
for j,o in enumerate([A,B,C]):
    o.rotation_mode='QUATERNION';prev=None
    for i in range(len(z['t'])):
        p=z['tail_pos'][i,j];q=Matrix(z['tail_rot'][i,j].tolist()).to_quaternion()
        if prev is not None and prev.dot(q)<0:q.negate()
        o.location=p;o.rotation_quaternion=q;prev=q.copy()
        for key in ['location','rotation_quaternion']:o.keyframe_insert(data_path=key,frame=i+1)
    o['source']='runs/T08_gimbal_active.npz';o['sample_Hz']=100
    for f in o.animation_data.action.fcurves:
        for k in f.keyframe_points:k.interpolation='LINEAR'
scene.frame_start=1;scene.frame_end=len(z['t']);scene.frame_set(170)
for j,o in enumerate([A,B,C]):assert np.max(np.abs(np.array(o.matrix_world)[:3,3]-z['tail_pos'][169,j]))<1e-5
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type=='VIEW_3D':area.spaces.active.region_3d.view_distance=.84;area.spaces.active.region_3d.view_location=tuple(B.location)
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(T/'Tail_Gimbal.blend'))
