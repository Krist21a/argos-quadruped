"""100 Hz policy around native 1 kHz saturated joint PD. No fault data in sensors."""
from model import *
import copy,time
from functools import lru_cache
Q=np.array([.1,.7854,-1.5708,-.1,.7854,-1.5708]*2)
KP=np.tile([40.,55.,55.],4); LIM=np.tile([20.,35.278,44.4],4)
def layers(path,prefix='actor'):
    with np.load(path) as f:return [(f[k],f[k[:-6]+'bias']) for k in f if k.startswith(prefix+'.') and k.endswith('.weight')]
def forward(x,net):
    y=x.astype('f')
    for i,(w,b) in enumerate(net):
        y=w@y+b
        if i<len(net)-1:y=np.where(y>0,y,np.expm1(np.minimum(y,0)))
    return y
actor=layers(D/'actor.npz')
def base(x):return forward(x[:53],actor)
def make(load=0,terrain=0):
    x=ET.parse(D/'aliengo.xml').getroot();a=ET.SubElement(x,'actuator')
    for g in x.findall('.//body/geom'):g.set('conaffinity','0')
    for j,k,l in zip(x.iter('joint'),KP,LIM):
        ET.SubElement(a,'general',joint=j.get('name'),gainprm=str(k),biastype='affine',biasprm=f'0 {-k} -2',forcerange=fmt([-l,l]))
    if load:
        b=ET.SubElement(x.find('.//body'),'body',pos='-.07 0 .10')
        ET.SubElement(b,'inertial',mass=str(load),pos='0 0 0',diaginertia=fmt([load*.005]*3))
    if terrain:
        for i in range(5):
            h=terrain*(1+i%2)
            ET.SubElement(x.find('worldbody'),'geom',type='box',pos=fmt([.96+i*.46,0,h/2]),size=fmt([.12,.9,h/2]),priority='2',friction='.6 .002 .0001')
    return mj.MjModel.from_xml_string(ET.tostring(x,encoding='unicode'))
def phase_table():
    p=np.float32(0);t=[]
    for i in range(41):
        p+=np.float32(.01)
        if p>np.float32(.4):p=np.float32(0)
        t.append([p<.2,p>.2,p>.2,p<.2,p])
    return np.array(t)
PH=phase_table()
class Sim:
    def __init__(self,c):
        self.c=c;self.m=m=make(c.get('load',0),c.get('terrain',0));self.d=d=mj.MjData(m)
        self.ids=np.array([m.body(l+'_foot').id for l in LEGS])
        self.links=[1]+[m.body(l+'_'+b).id for l in LEGS for b in ('hip','thigh','calf')]
        self.lookup={m.geom(l+'_foot').id:i for i,l in enumerate(LEGS)}
        self.k=-150;self.u=np.zeros(12);self.cmd=np.zeros(3);self.scale=np.ones(12)
        self.buf=[]; self.force=np.zeros(4); self.slip=np.zeros(4);self.hist=[]
        d.qpos[2]=.39;d.qpos[7:]=Q;d.qvel[1]=c.get('vy0',0)
        mj.mj_forward(m,d);self.foot=d.xpos[self.ids].copy()
        self.noise=np.random.default_rng(c['seed']).normal(size=(3200,53))
        self.rot=np.zeros(9); self.tau=np.zeros(12);self.energy=0.;self.sat=0
        self.x=self.obs()
    def fork(self):
        s=copy.copy(self)
        s.m=copy.copy(self.m);s.d=copy.copy(self.d)
        for a in ('u','cmd','scale','buf','hist','force','slip','foot','rot','tau','x'):setattr(s,a,getattr(self,a).copy())
        return s
    def obs(self):
        d=self.d;mj.mju_quat2Mat(self.rot,d.qpos[3:7]);r=self.rot.reshape(3,3)
        x=np.empty(53);x[:3]=2*(d.qvel[:3]@r);x[3:6]=.25*d.qvel[3:6];x[6:9]=-r[2]
        x[9:12]=self.cmd*[2,2,.25];x[12:24]=d.qpos[7:]-Q;x[24:36]=d.qvel[6:]*.05;x[36:48]=self.u;x[48:]=PH[(self.k+150)%len(PH)]
        if self.k>=0 and self.c.get('noise'):
            z=self.noise[self.k];x[:9]+=z[:9]*.009;x[12:36]+=z[12:36]*.004
            if self.k%37<2 and self.hist:x[3:6]=self.hist[-1][3:6]
        self.hist.append(x)
        return x
    def step(self,u,cmd=None,detail=True):
        k=self.k;c=self.c;m=self.m;d=self.d
        self.u=np.clip(u,-100,100);v=c['v']
        self.cmd[:]=[v,0,0] if cmd is None else cmd
        self.cmd*=min(1,max(0,(k+1)*.01))
        if k==c['on'] or k in c.get('repeat',[]):
            self.scale=np.ones(12);leg=(c['leg']+sum(t<=k for t in c.get('repeat',[])))%4
            self.scale[leg*3:leg*3+3]=c['gain']
            m.actuator_gainprm[:,0]=KP*self.scale
            m.actuator_biasprm[:,1]=-KP*self.scale;m.actuator_biasprm[:,2]=-2*self.scale
            m.actuator_forcerange[:]=np.column_stack([-LIM,LIM])*self.scale[:,None]
        if k==c['wet']:m.geom_friction[0,0]=c['mu']
        if k==c.get('dry',3800):m.geom_friction[0,0]=.85
        d.xfrc_applied[1,1]=c.get('push',0) if 0<=k-c['on']-19<10 else 0
        self.buf.append(self.u)
        delay=c.get('delay',0) if k>=c['on'] else 0
        d.ctrl[:]=Q+.25*self.buf[-1-delay]
        mj.mj_step(m,d,nstep=10)
        self.k+=1;self.x=self.obs()
        self.fall=bool(d.qpos[2]<.17 or abs(self.rot[6])>0.866025403784 or self.rot[8]<abs(self.rot[7])*.57735026919)
        self.tilt=float(np.degrees(np.arccos(np.clip(self.rot[8],-1,1))))
        if detail:
            self.tau=d.actuator_force.copy()
            self.energy+=.01*float(np.abs(self.tau*d.qvel[6:]).sum())
            self.sat+=int((np.abs(self.tau)>=LIM*self.scale-1e-6).sum())
            f=np.zeros(6);self.force=np.zeros(4)
            for i in range(d.ncon):
                a,b=d.contact[i].geom
                leg=self.lookup.get(a,self.lookup.get(b))
                if leg is not None and m.geom_bodyid[a]*m.geom_bodyid[b]==0:
                    mj.mj_contactForce(m,d,i,f);self.force[leg]+=f[0]
            foot=d.xpos[self.ids]
            self.slip=np.linalg.norm((foot-self.foot)[:,:2],axis=1)*100*(self.force>1)
            self.foot=foot
        return self.fall
    def run(self,end):
        while self.k<end:
            if self.step(base(self.x),detail=self.k>=0):break
        return self
if __name__=='__main__':
    for gain,mu in [(1,.85),(.5,.08),(.35,.05),(.7,.15)]:
        t=time.time();s=Sim(dict(v=.5,on=130,wet=140,mu=mu,leg=0,gain=gain,seed=1))
        for e in [0,120,200,400,650]:
            s.run(e);print(gain,s.k,s.d.qpos[:3],round(s.tilt,2),s.force,round(time.time()-t,3))
            if s.fall:break

