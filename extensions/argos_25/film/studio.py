from pathlib import Path
import numpy as np,sys,ctypes as C,hashlib,json,math
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont,ImageFilter
from scipy.spatial.transform import Rotation
D=Path(__file__).resolve().parent;R=D.parent;P=R.parents[1];W=P.parent
sys.path[:0]=[str(P/'film'),str(R/'cad')]
import stage as st
import properties as pr
from stage import ry,rx,rz
def paths():
    d={p.stem:p for p in sorted((R/'evidence').glob('*.npz'))}
    d.update(tail=R/'tail/runs/T08_gimbal_active.npz',health=R/'health/demo.npz')
    for p in sorted((D/'physical').glob('*.npz')):d[p.stem]=p
    return d
@lru_cache(maxsize=48)
def load(name):
    p=paths()[name]
    with np.load(p,allow_pickle=False) as z:
        d={k:z[k] for k in z.files if k not in ['metadata','qvel','qpos','housing','power','current','estimate','future','work','energy','alpha','ctrl_ms','leg','probe','capacity']}
        d['meta']=json.loads(str(z['metadata'])) if 'metadata' in z else {}
    if 'foot' not in d:d['foot']=d['pos'][:,3::3]-.25*d['rot'][:,3::3,:,2]
    d['name']=name
    if 'fallen' not in d:d['fallen']=d['fall']
    if 'body' in d and d['body'].size:
        b=d['body'];d['mat']=Rotation.from_quat(b[:,:,[4,5,6,3]].reshape(-1,4)).as_matrix().reshape(len(b),b.shape[1],3,3)
    return d
src=(P/'film/raster.c').read_text()
src=src.replace('if(mat==0){','''if(mat>=5){
        const byte palette[][3]={{94,51,201},{16,147,135},{216,142,28},{181,184,196},{19,24,43},{163,178,201},{235,231,218},{78,98,125},{255,130,37},{219,59,106}};
        const byte* c=palette[mat-5];cr=c[0];cg=c[1];cb=c[2];
      }
      if(mat==0){''')
if __name__=='__main__' and sys.argv[-1]=='compile':
    (D/'cad25.c').write_text(src,encoding='ascii')
    import subprocess
    subprocess.run(['gcc','-O3','-ffast-math','-static-libgcc','-shared','-o','cad25.dll','cad25.c'],cwd=D,check=True)
    raise SystemExit
draw=C.CDLL(str(D/'cad25.dll')).draw;draw.restype=None;draw.argtypes=st.draw.argtypes
def tri(v):
    n=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]);n/=np.maximum(1e-12,np.linalg.norm(n,axis=1)[:,None])
    p=np.zeros((len(v),3,8),dtype='f');p[:,:,:3]=v;p[:,:,3:6]=n[:,None,:]
    return p.reshape(-1,8)
parts=[tri(v*.001) for v in pr.arr]
material=[3,8,6,9,5,7,8,9,7,8]
spring=parts[4];weights=np.clip((.0035-spring[:,2])/.0105,0,1)
def cut(v):
    # Strict plane clipping of the original distal end replaces its boot.
    limit=-.215;w=v.reshape(-1,3,8);mask=w[:,:,2]>=limit;A=[x for x in w[mask.all(1)]]
    for f in w[mask.any(1)&~mask.all(1)]:
        p=[]
        for i in range(3):
            a=f[i-1];b=f[i]
            if (a[2]>=limit)!=(b[2]>=limit):p.append(a+(b-a)*((limit-a[2])/(b[2]-a[2])))
            if b[2]>=limit:p.append(b)
        for k in range(1,len(p)-1):A.append(np.stack([p[0],p[k],p[k+1]]))
    return np.ascontiguousarray(np.stack(A).reshape(-1,8),'f')
calf=cut(st.read_asset('calf')[1][0])
body=[]
for i,v,m,extra,offset in st.assets:
    if i in (3,6,9,12):
        if m==2:body.append((i,calf,m,extra,offset))
    else:body.append((i,v,m,extra,offset))
@lru_cache(None)
def cube(d):return st.primitive(('box',.03,.03,.05),np.array(d))
@lru_cache(None)
def cyl(r,h):return st.primitive(('rod',36,.04),[r,r,h])
@lru_cache(None)
def ball(r):return st.primitive(('sphere',),r)
eye=np.eye(3)
@lru_cache(maxsize=28)
def render(name,i,size=(770,444),az=.43,el=.4,width=1.28,ss=1.25):
    z=load(name);p,r=z['pos'][i],z['rot'][i]
    w,h=[int(ss*x) for x in size]
    right=np.array([math.cos(az),math.sin(az),0.])
    view=np.array([math.sin(az)*math.cos(el),-math.cos(az)*math.cos(el),math.sin(el)])
    A=np.array([right,np.cross(right,view),view]);origin=p[0].copy();origin[2]=.23
    if name=='tail':origin[0]-=.29
    scale=min(h/.71,w/width)
    def project(q):
        screen=A@(q-origin);screen[:2]=screen[:2]*scale+[w/2,h*.5];return screen
    def xy(x,y,z=0):return tuple(project([x,y,z])[:2])
    out=st.sky(w,h).copy();pen=ImageDraw.Draw(out)
    for k in range(-15,16):
        x=round(origin[0]*4+k)/4;y=round(origin[1]*4+k)/4;c='#dad8ef'
        pen.line((xy(x,origin[1]-5),xy(x,origin[1]+5)),c,1)
        pen.line((xy(origin[0]-5,y),xy(origin[0]+5,y)),c,1)
    # The simulator floor is a plane. Fixture markings are visual only.
    for y in [-.68,.68]:
        for k in range(-4,16):pen.line((xy(k,y),xy(k+.65,y)),'#c5b6f3',max(1,int(scale*.011)))
    feet=z.get('pad',z['foot'])[i]
    for j,q in enumerate([p[0],*feet]):
        x,y=project([*q[:2],0])[:2];dx=scale*(.27 if j==0 else .057);dy=dx*math.sin(el)
        radius=scale*(.065 if j==0 else .012)
        a,b=int(dx+radius*3),int(dy+radius*3)
        layer=Image.new('L',(2*a+1,2*b+1));ImageDraw.Draw(layer).ellipse((a-dx,b-dy,a+dx,b+dy),int(58 if j==0 else 119*math.exp(-max(q[2]-.025,0)*29)+20))
        out.paste((33,26,68),(int(x-a),int(y-b),int(x-a)+2*a+1,int(y-b)+2*b+1),layer.filter(ImageFilter.GaussianBlur(radius)))
    dst=np.array(out);depth=np.full((h,w),-100,dtype='f')
    def draw_tri(q,R,v,m):
        tr=np.r_[(A@R).ravel(),project(q),scale].astype('f')
        draw(w,h,dst.ctypes.data,depth.ctypes.data,tr.ctypes.data,v.ctypes.data,len(v),m,st.tw,st.th,st.texture.ctypes.data)
    dynamic=0
    for o in z['meta'].get('objects',[]):
        d=o['size'];n=o['name']
        if o['dynamic']:
            pt=z['body'][i,dynamic,:3];U=z['mat'][i,dynamic];dynamic+=1
        else:pt=np.array(o['pos']);U=eye
        if n.startswith('wall') and ((pt-origin)@view>.4 or np.linalg.norm((pt-origin)[:2])>1.9):continue
        if len(d)==1:draw_tri(pt,U,ball(d[0]),12)
        else:
            m=5 if n=='wet' else 13 if n=='block' else 12
            draw_tri(pt,U,cube(tuple(d)),m)
            for sign in (-1,1):
                draw_tri(pt+U@[sign*d[0]*.87,0,d[2]],U,cube((.004,d[1]*.98,.0001)),7)
            if not n.startswith('wall') and n not in ['wet','block']:
                for f in (-.6,-.3,0,.3,.6):draw_tri(pt+U@[f*d[0],0,d[2]],U,cube((.0015,d[1]*.99,.0001)),10)
    padded='pad' in z and z['meta']['kind']!='A'
    for k,v,m,B,off in (body if padded else st.assets):draw_tri(p[k]+r[k]@off,r[k]@B,v,m)
    if padded:
        for j in range(4):
            R=z['padrot'][i,j];q=z['foot'][i,j]
            for k,(v,m) in enumerate(zip(parts,material)):
                if k==4:
                    v=spring.copy();v[:,:3]+=z['defl'][i,j]*weights[:,None]
                draw_tri(feet[j] if k in (5,6,7) else q,R,v,m)
    if 'tail_rot' in z:
        (x,y,z0),(b,c,d)=z['tail_pos'][i],z['tail_rot'][i]
        for q,Q,M,mat in ((x,b,cyl(.047,.044),12),(x+b@[.0375,0,0],b,cube((.0375,.025,.0175)),8),(y+c@[-.0525,0,0],c,cube((.0525,.018,.012)),8),(y+c@[-.105,0,0],c@rx(np.pi/2),cyl(.047,.044),12),(z0+d@[-.17,0,0],d@ry(np.pi/2),cyl(.012,.34),8),(z0+d@[-.34,0,0],d,ball(.043),7)):
            draw_tri(q,Q,M,mat)
    return Image.fromarray(dst).resize(size,Image.Resampling.LANCZOS),np.array([project(q)[:2]/ss for q in feet])
if __name__=='__main__':
    import time
    t=time.perf_counter()
    for n,i in [('t0',135),('probe',130),('t7',221),('tail',170),('health',1030)]:
        render(n,i,az=.25,width=1.93 if n=='tail' else 1.25)[0].save(D/f'{n}.jpg',quality=94)
    print((time.perf_counter()-t)/5)
