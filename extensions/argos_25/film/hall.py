"""Create a full-scale industrial test cell. Images are from the imported 100 Hz episode."""
from pathlib import Path
import bpy,sys,numpy as np,math
from mathutils import Vector
D=Path(__file__).resolve().parent;G=D/'plates';G.mkdir(exist_ok=True)
cli=sys.argv[sys.argv.index('--')+1:]
scene=bpy.data.scenes['19 Long  |  18 s'];bpy.context.window.scene=scene
for s in list(bpy.data.scenes):
    if s!=scene:bpy.data.scenes.remove(s)
for o in list(scene.objects):
    if not o.parent and o.type=='MESH':bpy.data.objects.remove(o,do_unlink=True)
    elif o.type=='LIGHT':o.data.energy*=.49
scene.name='ARGOS 2.5  |  00  Original Aliengo';scene.render.engine='CYCLES'
scene.render.threads_mode='FIXED';scene.render.threads=2;scene.cycles.device='CPU';scene.cycles.samples=3
scene.cycles.max_bounces=3;scene.cycles.diffuse_bounces=1;scene.cycles.glossy_bounces=1
scene.cycles.use_denoising=True;scene.cycles.denoising_use_gpu=False
scene.cycles.sample_clamp_indirect=2;scene.render.use_persistent_data=True
scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGB'
scene.render.resolution_x=832;scene.render.resolution_y=468;scene.render.resolution_percentage=100
scene.view_settings.view_transform='AgX';scene.view_settings.look='AgX - Medium High Contrast'
scene.world.node_tree.nodes.get('Background').inputs[0].default_value=(.34,.41,.63,1)
def mat(name,c,m=0,r=.36,e=0):
    o=bpy.data.materials.new(name);o.use_nodes=True
    node=o.node_tree.nodes.get('Principled BSDF');i=node.inputs
    i['Base Color'].default_value=(*c,1);i['Metallic'].default_value=m;i['Roughness'].default_value=r
    i['Emission Color'].default_value=(*c,1);i['Emission Strength'].default_value=e
    return o
floor=mat('Epoxy',(.20,.213,.263),.12,.28)
wall=mat('Enamel',(.24,.27,.345),.5,.37)
concrete=mat('Loading dock',(.101,.14,.16),.13,.74)
zinc=mat('Brushed steel',(.35,.44,.52),.87,.25)
beam=mat('Column',(.04,.081,.18),.71,.28)
yellow=mat('Caution',(.99,.405,.012),.28,.26)
black=mat('Graphite',(.023,.026,.035),.36,.36)
purple=mat('Inlay',(.16,.046,.47),.33,.3)
light=mat('Emitter',(.56,.81,1),.05,.37,6)
blue=mat('Indicator',(.05,.78,.87),.08,.3,3)
warm=mat('Inspection lamp',(1,.54,.14),.1,.36,3)
foam=mat('Label',(.96,.95,.87),.08,.56)
wood=mat('Shipping pallet',(.39,.21,.113),.02,.68)
foil=mat('Packing',(.145,.183,.23),.18,.44)
grass=mat('Park',(.047,.107,.079),.04,.69)
sky=mat('Daylight',(.6,.69,.94),0,.8,2.4)
meshes={}
def box(p,dim,m,name='Fixture',r=0):
    if m not in meshes:
        import bmesh
        mesh=bpy.data.meshes.new(m.name);bm=bmesh.new();bmesh.ops.create_cube(bm,size=1);bm.to_mesh(mesh);bm.free()
        mesh.materials.append(m);meshes[m]=mesh
    o=bpy.data.objects.new(name,meshes[m]);scene.collection.objects.link(o)
    o.location=p;o.scale=dim;o.rotation_euler[2]=r
    return o
def label(p,t,size,m):
    f=bpy.data.curves.new('Warehouse label','FONT');f.body=t;f.size=size;f.align_x='CENTER';f.align_y='CENTER';f.materials.append(m)
    ob=bpy.data.objects.new('ID '+t,f);scene.collection.objects.link(ob);ob.location=p;ob.rotation_euler.x=math.pi/2
box((4,0,-.08),(18,10,.16),floor,'Test floor')
box((17,0,-.11),(10,21,.22),concrete)
box((21,2,2.7),(.1,18,8),sky)
for sy in (-1,1):
    box((4,sy*4.9,2.5),(18,.15,5),wall)
    for i in range(-19,52):
        box((.25*i,sy*4.79,2.5),(.053,.07,5),zinc)
    for y in [1.27,1.33]:
        box((4,sy*y,.0002),(18,.02,.0003),yellow if y==1.27 else foam,'Safety stripe')
    for i in range(-12,28):
        box((.5*i,sy*1.18,.0002),(.026,.11,.0003),foam)
    for i in range(-2,7):
        box((i*2,sy*4.42,2.5),(.22,.34,5),beam)
        box((i*2,sy*4.42,.45),(.25,.37,.90),yellow)
        box((i*2,sy*2.2,4.63),(1.37,.17,.07),light,'Overhead')
box((4,0,5.09),(18,10,.18),wall)
for i in range(-2,7):
    box((2*i,0,4.87),(.19,9.36,.27),beam)
    box((2*i,0,.0002),(.006,9,.0002),black,'Seam')
for j in range(-3,4):
    box((4,1.5*j,.00015),(18,.004,.0002),black,'Seam')
for i in (-3,-1,1,3,5,7,9):
    for j in (-1,1):
        box((i+j*.95,3.41,1.98),(.065,1.12,3.96),beam,'Rack')
        box((i+j*.95,2.827,1.98),(.081,.076,3.96),zinc,'Rack')
        box((i+j*.95,2.807,.25),(.115,.119,.51),yellow,'Rack guard')
    for j in range(3):
        z=.21+j*1.21
        box((i,3.45,z),(1.9,1.13,.08),zinc,'Shelf')
        box((i,2.846,z),(1.92,.077,.105),yellow,'Shelf beam')
        box((i-.64,2.798,z),(.38,.02,.091),black)
        label((i-.64,2.782,z),f'A{i+4:02d}-{j+1:02d}',.079,foam)
        for k in (-1,1):
            x=i+k*.441
            for dx in (-.275,0,.275):box((x+dx,3.42,z+.097),(.103,.98,.09),wood,'Pallet')
            box((x,3.42,z+.159),(.811,.985,.049),wood,'Pallet')
            h=.48+((i+j+k)%5)*.066
            box((x,3.42,z+.184+h*.5),(.755,.86,h),foil if (i+j)%3 else concrete,'Inspection crate')
            for dx in (-.25,.25):box((x+dx,3.42,z+.19+h*.5),(.028,.873,h+.01),black,'Strap')
            box((x,2.982,z+.15+h*.7),(.22,.01,.107),foam)
            for a in range(12):box((x+.016*a-.086,2.975,z+.15+h*.7),(.003+.002*(a%3),.003,.072),black)
    box((i,3.35,4),(2,.05,.06),light)
for i in range(8):
    box((11.7,0,4.82-.112*i),(.15,9.6,.108),zinc,'Shutter')
    for sg in (-1,1):box((11.7,sg*3.51,2),(.23,2.31,4),wall)
for x in (11.2,11.85):
    for y in (-2,2):
        for i in range(6):box((x,y,.1+i*.2),(.135,.135,.198),black if i%2 else yellow,'Barrier')
for i in range(6):
    box((16,3+i*.57,.77),(2.3,.4,1.5),grass)
box((-4.9,0,2.6),(.11,9.8,5.2),beam)
for x in (0,4,8):
    box((x,2.16,.057),(1.8,.18,.115),black)
    box((x,2.16,.129),(1.8,.184,.025),purple)
    for y in [-.84,.84]:
        box((x+y,2.16,.6),(.062,.062,1.2),zinc)
        box((x+y,2.16,1.235),(.15,.11,.09),black)
        box((x+y,2.097,1.24),(.068,.02,.055),blue)
    box((x,2.16,1.01),(1.7,.066,.075),yellow)
def area(p,power,color,w,h,goal):
    data=bpy.data.lights.new('Softbox','AREA');data.energy=power;data.color=color
    data.shape='RECTANGLE';data.size=w;data.size_y=h
    ob=bpy.data.objects.new('Softbox',data);scene.collection.objects.link(ob)
    ob.location=p;ob.rotation_euler=(Vector(goal)-ob.location).to_track_quat('-Z','Y').to_euler()
for x in (0,4,8):
    area((x,-.5,4.3),265,(.78,.82,1),3,1.8,(x,0,0))
    area((x,2.39,3.8),131,(1,.62,.32),2.5,1.3,(x,3,1))
area((12,0,2.3),721,(.77,.89,1),4,3.5,(8,0,0))
cam=scene.camera;cam.animation_data_clear();cam.data.lens=49;cam.data.clip_start=.015
trunk=scene.objects['19 | trunk']
with np.load(D.parents[2]/'data/film_long.npz') as f:pos=f['pos'][:,0]
for i,s in enumerate(pos):
    u=max(0,min(1,(i-59)/120))
    c=s.copy();c[2]=.245
    arm=Vector((1.94-1.36*u,-1.42-.39*u,.235+.29*u))
    cam.location=Vector(c)+arm;cam.rotation_euler=(-arm).to_track_quat('-Z','Y').to_euler()
    cam.keyframe_insert('location',frame=i+1);cam.keyframe_insert('rotation_euler',frame=i+1)
scene.frame_set(111)
bpy.context.preferences.filepaths.save_version=0
if 'save' in cli:bpy.ops.wm.save_as_mainfile(filepath=str(D/'Hall.blend'),compress=True)
for k in range(*map(int,cli[:3])):
    f=G/f'hall{k:03d}.png'
    if f.exists():continue
    scene.frame_set(k);scene.render.filepath=str(f);bpy.ops.render.render(write_still=True)
