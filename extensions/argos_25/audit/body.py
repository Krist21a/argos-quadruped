"""Small read-only adapter for original 12-joint XML and actor, no reset mutations."""
import os,sys,csv,hashlib,json,time
from pathlib import Path
from datetime import datetime,timezone
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
E=Path(__file__).resolve().parents[1];R=E.parents[1];D=R/'data'
sys.path.insert(0,str(R/'core'))
from plant import base,KP,LIM,Q,PH,LEGS,fmt,ET,np,mj
def hashf(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,records):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def dump(p,d):
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False,default=lambda a:a.tolist()),encoding='utf8')
def lock(root,plan):
    f=root/'plan.json'
    d=dict(plan=plan,inputs={p.relative_to(R).as_posix():hashf(p) for p in [D/'actor.npz',D/'aliengo.xml',R/'core/plant.py',Path(__file__),*root.glob('run.py')]})
    if f.exists():
        old=read(f);old.pop('timestamp');assert old==d
    else:dump(f,dict(timestamp=datetime.now(timezone.utc).isoformat(),**d))
def xml(load=0.,health=False):
    x=ET.parse(D/'aliengo.xml').getroot()
    b=x.find('.//body');a=ET.SubElement(x,'actuator')
    for g in x.findall('.//body/geom'):g.set('conaffinity','0')
    for j,k,l in zip(x.iter('joint'),KP,LIM):
        ET.SubElement(a,'general',joint=j.get('name'),gainprm=str(k),biastype='affine',biasprm=f'0 {-k} -2',forcerange=fmt([-l,l]))
    if load:
        z=ET.SubElement(b,'body',pos='-.04 0 .115',name='cargo')
        ET.SubElement(z,'inertial',mass=str(load),pos='0 0 0',diaginertia=fmt([load*.005]*3))
    return x
def compile_xml(x):return mj.MjModel.from_xml_string(ET.tostring(x,encoding='unicode'))
def scale(m,g):
    m.actuator_gainprm[:12,0]=KP*g;m.actuator_biasprm[:12,1]=-KP*g;m.actuator_biasprm[:12,2]=-2*g
    m.actuator_forcerange[:12]=np.column_stack([-LIM,LIM])*g[:,None]
class Body:
    def __init__(self,m,v,vy=0.):
        self.m=m;self.v=v;self.d=d=mj.MjData(m);d.qpos[2]=.39;d.qpos[7:19]=Q;d.qvel[1]=vy
        self.link=[1]+[m.body(l+'_'+b).id for l in LEGS for b in ('hip','thigh','calf')]
        self.foot={m.geom(l+'_foot').id:i for i,l in enumerate(LEGS)}
        self.u=np.zeros(12);self.x=np.zeros(53);self.r=np.zeros(9);self.k=-150
        mj.mj_forward(m,d);self.obs(0.)
    def obs(self,v):
        d=self.d;x=self.x
        mj.mju_quat2Mat(self.r,d.qpos[3:7]);r=self.r.reshape(3,3)
        x[:3]=2*(d.qvel[:3]@r);x[3:6]=.25*d.qvel[3:6];x[6:9]=-r[2];x[9]=v*2*min(1,max(0,.01*self.k))
        x[12:24]=d.qpos[7:19]-Q;x[24:36]=d.qvel[6:18]*.05;x[36:48]=self.u;x[48:]=PH[(self.k+150)%41]
        self.tilt=np.degrees(np.arccos(np.clip(self.r[8],-1,1)))
        self.fall=bool(d.qpos[2]<.17 or abs(self.r[6])>.866025403784 or self.r[8]<abs(self.r[7])*.57735026919)
    def step(self,u,v,nstep=10):
        self.u=np.clip(u,-100,100);self.d.ctrl[:12]=Q+.25*self.u
        mj.mj_step(self.m,self.d,nstep=nstep);self.k+=1;self.obs(v)
    def pose(self):
        mj.mj_kinematics(self.m,self.d)
        return dict(t=self.k/100,pos=self.d.xpos[self.link].copy(),rot=self.d.xmat[self.link].copy().reshape(13,3,3),tilt=self.tilt)
    def load(self):
        f=np.zeros(6);out=np.zeros(4)
        for i,c in enumerate(self.d.contact):
            a,b=c.geom;j=self.foot.get(a,self.foot.get(b))
            if j is not None and not self.m.geom_bodyid[a]*self.m.geom_bodyid[b]:
                mj.mj_contactForce(self.m,self.d,i,f);out[j]+=f[0]
        return out
def save_trace(p,rows):
    np.savez_compressed(p,**{k:np.array([d[k] for d in rows]) for k in rows[0]})
def measures(a,v,end):
    n=len(a);full=n==end*100;final=a[-1];tail=a[-100:]
    dx=final['pos'][0,0]-a[0]['pos'][0,0]
    dy=final['pos'][0,1]-a[0]['pos'][0,1]
    last=final['pos'][0,0]-a[-101]['pos'][0,0] if n>=101 else 0.
    peak=max(r['tilt'] for r in tail)
    fall=int(final['fall'])
    assert full or fall
    return dict(end_s=n/100,fall=fall,dx=dx,dy=dy,peak=max(r['tilt'] for r in a),last_m=last,tail_peak=peak,
        ok=int(full and not fall and peak<=20 and last>=.35*v and dx>=.45*v*(end-.5)))
