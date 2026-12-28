"""ARGOS 2.5. Controller inputs are Sensor only. Truth channels are for scoring and labels."""
import sys,os,copy,json,hashlib,time,csv,math
from pathlib import Path
R=Path(__file__).resolve().parents[1];OLD=R.parents[1]
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
sys.path.insert(0,str(OLD/'core'))
from plant import np,mj,ET,fmt,LEGS,Q,KP,LIM,base,PH,forward,layers
from dataclasses import dataclass
D=R/'data';VID=R/'evidence'
for p in (D,VID):p.mkdir(exist_ok=True)
def table(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,default=lambda v:v.tolist()),encoding='utf-8')
def read(p):return json.loads(p.read_text(encoding='utf-8'))
PADS=np.array([[.011,.01],[.011,-.01],[-.011,.01],[-.011,-.01]])
def case(terrain=0,fault=(),seed=0,**kw):
    return dict(dict(terrain=terrain,fault=list(fault),seed=seed,leg=0,on=101,gain=.58,mu=.075,v=.55,delay=1,start=.56,dt=.001,mass=2.,perturb=0.,noise=.002,shift=0,load=0.,solver=20),**kw)
sub=ET.SubElement
def construct(c,kind):
    root=ET.parse(OLD/'data/aliengo.xml').getroot()
    root.find('option').attrib.update(timestep=str(c['dt']),iterations=str(c['solver']))
    world=root.find('worldbody');trunk=world.find('body')
    acts=sub(root,'actuator')
    for g in trunk.iter('geom'):g.attrib.update(conaffinity='0',group='1')
    for j,k,l in zip(trunk.iter('joint'),KP,LIM):
        sub(acts,'general',joint=j.get('name'),gainprm=str(k),biastype='affine',biasprm=f'0 {-k} -2',forcerange=fmt([-l,l]))
    if c['load']:
        b=sub(trunk,'body',pos='-.08 0 .09');sub(b,'inertial',mass=str(c['load']),pos='0 0 0',diaginertia=fmt([.005*c['load']]*3))
    if kind!='A':
        for l in LEGS:
            foot=trunk.find('.//body[@name="'+l+'_foot"]');foot.remove(foot.find('geom'))
            mount=sub(foot,'body',name=l+'_mount',euler='0 .7853981633974483 0')
            sub(mount,'inertial',mass='.012',pos='0 0 .004',diaginertia='2e-6 2e-6 3e-6')
            sole=sub(mount,'body',name=l+'_sole')
            sub(sole,'inertial',mass='.05',pos='0 0 -.011',diaginertia='9e-6 1e-5 1.45e-5')
            if kind!='B':
                for j in range(3):
                    sub(sole,'joint',name=l+'xyz'[j],type='slide',axis=fmt(np.eye(3)[j]),stiffness=str([19000,19000,62000][j]),damping=str([35,35,64][j]),range='-.001 .005' if j==2 else '-.003 .003',solreflimit='.002 1')
            for i,(x,y) in enumerate(PADS):
                sub(sole,'geom',name=l+str(i),type='sphere',size='.014',pos=fmt([x,y,-.015]),conaffinity='0',group='1')
    T=c['terrain'];start=c['start'];info=[]
    def tile(n,x,half=.28,y=0.,w=.38,h=.021,mu=.76,mass=None,j=None,shape='box',basez=0.):
        attr=dict(type=shape,name=n,size=fmt([half,w,h/2]) if shape=='box' else str(h/2),priority='3',friction=fmt([mu,.002,.0001]),solref='.006 1',group='2')
        pos=[x,y,h/2+basez];attr['pos']=fmt(pos)
        if mass is not None:
            b=sub(world,'body',name=n,pos=fmt(pos));attr.update(pos='0 0 0',mass=str(mass))
            if j=='free':sub(b,'freejoint')
            else:
                axis,k,d,lo,hi,*hinge=j
                sub(b,'joint',name=n+'_j',type='hinge' if hinge else 'slide',pos=fmt(hinge[0]) if hinge else '0 0 0',axis=fmt(axis),range=fmt([lo,hi]),stiffness=str(k),damping=str(d))
                # Rail and hinge reactions close to world via the joint, do not add parasitic floor friction.
                attr.update(contype='2',conaffinity='1')
            sub(b,'geom',**attr)
        else:sub(world,'geom',**attr)
        info.append(dict(name=n,pos=pos,size=[half,w,h/2] if shape=='box' else [h/2],dynamic=mass is not None))
    if T in (1,9,10,11) or (1 in c['fault'] and T==0):
        tile('wet',start+.34,.34,h=.005,mu=c['mu'])
    if T in (2,9,10,11):
        xx=start+(.27 if T==2 else 1.1)
        tile('slider',xx,.26,mass=c['mass'],basez=.001,j=([0,1,0],23,4,-.21,.21))
    if T in (3,10):
        tile('hinge',start+(.24 if T==3 else 1.90),.24,h=.024,mass=c['mass'],basez=.004,j=([0,1,0],95,4,-.22,.18,[-.24,0,0]))
    if T==4:tile('rubber',start+.31,.31,h=.034,mass=2.,basez=.002,j=([0,0,1],23000,175,-.026,.003))
    if T==5:
        for x in range(3):
            for y in range(2):tile('cell'+str(2*x+y),start+.11+x*.22,.109,y=.19*(-1)**y,w=.189,h=.035,mass=.55,basez=.003,j=([0,0,1],7900,76,-.030,.002))
    if T==6:
        for i in range(8):tile('stone'+str(i),start+.05+.14*(i//2),y=(-1)**i*(.175+.024*np.sin(i)),h=.058,shape='sphere',mass=.072,j='free',basez=.0001)
    if T==7:tile('shuttle',start+.38,.38,h=.023,mass=4.,basez=.002,j=([0,1,0],45,16,-.23,.23))
    if T==8:
        tile('yield',start+.3,.3,h=.052,mass=1.4,basez=.002,j=([0,0,1],3800,60,-.048,.002))
    if T==12:
        tile('block',start+.046,.044,y=c.get('side',.162),w=.067,h=.095,mu=.39,mass=c['mass'],j='free',basez=.0002)
    if c.get('room'):
        for i,(x,y,dx,dy) in enumerate([(3,-1.66,4,.05),(3,1.66,4,.05),(-1,0,.05,1.66),(7,0,.05,1.66),(1.6,-1.36,.22,.25),(2.9,.93,.22,.44),(4.45,-.8,.23,.54),(5.48,1.25,.15,.3)]):
            tile('wall'+str(i),x,dx,y,dy,h=1.)
    # World/rail filtering via explicit excludes unavailable for world. Put floor in separate collision category.
    world.find('geom').attrib.update(contype='4',conaffinity='1')
    for g in world.findall('body/geom'):
        if g.get('contype')=='2':g.set('conaffinity','1')
    world.find('geom').set('conaffinity','1')
    model=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    return model,info
@dataclass
class Sensor:
    x:np.ndarray
    normal:np.ndarray
    shear:np.ndarray
    disp:np.ndarray
    vision:np.ndarray
    def touch(self):
        return np.concatenate([self.normal.ravel()/120,self.shear.ravel()/55,self.disp.ravel()*250])
class Sim:
    def __init__(self,c,kind='C'):
        self.c=c;self.kind=kind;self.m,self.info=construct(c,kind)
        m=self.m;self.d=d=mj.MjData(m)
        self.links=np.array([1]+[m.body(l+'_'+b).id for l in LEGS for b in ('hip','thigh','calf')])
        self.feet=np.array([m.body(l+'_foot').id for l in LEGS])
        self.pads=self.feet if kind=='A' else np.array([m.body(l+'_sole').id for l in LEGS])
        self.ids=np.array([m.body(i['name']).id for i in self.info if i['dynamic']],dtype=int)
        self.mapping={m.geom(l+('_foot' if kind=='A' else str(j))).id:(i,j) for i,l in enumerate(LEGS) for j in range(1 if kind=='A' else 4)}
        self.jids=m.actuator_trnid[:,0].copy();self.q=m.jnt_qposadr[self.jids];self.v=m.jnt_dofadr[self.jids]
        if kind=='C':
            self.pj=np.array([m.joint(l+j).id for l in LEGS for j in 'xyz']);self.qpad=m.jnt_qposadr[self.pj]
        d.qpos[2]=.39;d.qpos[self.q]=Q;d.qvel[1]=c['perturb']
        self.k=-150;self.cmd=np.zeros(3);self.u=np.zeros(12);self.buf=[];self.rot=np.empty(9)
        self.nstep=round(.01/c['dt']);self.noise=np.random.default_rng(c['seed']).standard_normal((3000,100))
        self.press=np.zeros((4,4));self.sh=np.zeros((4,2));self.vision=np.zeros(9);self.fall=False;self.energy=0.
        self.delayed=0;self.weak=np.ones(12);self.health=0.;self.obj0=d.qpos.copy()
        self.sidx=m.body('shuttle').id if c['terrain']==7 else None
        mj.mj_forward(m,d);self.previous=d.xpos[self.pads].copy();self.sense()
    def fork(self):
        z=copy.copy(self);z.m=copy.copy(self.m);z.d=copy.copy(self.d)
        for k,v in vars(self).items():
            if isinstance(v,np.ndarray) and k!='noise':setattr(z,k,v.copy())
        z.buf=self.buf.copy();return z
    def fault(self):
        c=self.c;m=self.m;i=c['leg'];fs=c['fault']
        if 2 in fs:
            self.weak[i*3:i*3+3]=c['gain']
            m.actuator_gainprm[:,0]=KP*self.weak
            m.actuator_biasprm[:,1]=-KP*self.weak;m.actuator_biasprm[:,2]=-2*self.weak
            m.actuator_forcerange[:]=np.column_stack([-LIM,LIM])*self.weak[:,None]
        if 3 in fs:
            for g,(l,j) in self.mapping.items():
                if l==i:m.geom_priority[g]=4;m.geom_friction[g,0]=c.get('coat',.043)
        if self.kind=='C':
            if 4 in fs:
                ix=self.pj[i*3:i*3+2];m.jnt_stiffness[ix]*=.18;m.dof_damping[m.jnt_dofadr[ix]]*=.4
            if 5 in fs:m.jnt_stiffness[self.pj[3*i+2]]*=.36
        if 7 in fs:self.delayed=c['delay']
    def sense(self):
        d=self.d;c=self.c;k=self.k
        mj.mju_quat2Mat(self.rot,d.qpos[3:7]);r=self.rot.reshape(3,3)
        x=np.empty(53);x[:3]=2*d.qvel[:3]@r;x[3:6]=d.qvel[3:6]*.25;x[6:9]=-r[2]
        x[9:12]=self.cmd*[2,2,.25];x[12:24]=d.qpos[self.q]-Q;x[24:36]=d.qvel[self.v]*.05;x[36:48]=self.u;x[48:]=PH[(k+150+c['shift'])%41]
        self.delta=d.qpos[self.qpad].reshape(4,3) if self.kind=='C' else np.zeros((4,3))
        self.tilt=math.degrees(math.acos(max(-1,min(1,self.rot[8]))))
        if k<0:self.obs=Sensor(x,self.press,self.sh,self.delta,self.vision);return
        z=self.noise[k];x[:9]+=c['noise']*z[:9];x[12:36]+=c['noise']*.45*z[12:36]
        normal=self.press+z[36:52].reshape(4,4)*.55;shear=self.sh+z[52:60].reshape(4,2)*.48
        if k>=c['on'] and 6 in c['fault']:
            normal[c['leg']]+=min(11,(k-c['on'])*.18);shear[c['leg'],0]+=6
        disp=self.delta+z[60:72].reshape(4,3)*.000035
        self.obs=Sensor(x,normal.clip(0,220),shear.clip(-110,110),disp,self.vision.copy())
    def depth(self):
        d=self.d;group=np.array([1,0,1,0,0,0],np.uint8);out=np.zeros(1,np.int32)
        yaw=math.atan2(self.rot[3],self.rot[0]);co,si=math.cos(yaw),math.sin(yaw)
        dirs=np.array([[a*co-b*si,a*si+b*co,-.42] for a in [.14,.36,.61] for b in [-.18,0,.18]])
        dirs/=np.linalg.norm(dirs,axis=1,keepdims=True)
        self.vision=np.array([mj.mj_ray(self.m,d,d.qpos[:3],v,group,1,-1,out) for v in dirs])+self.noise[self.k,75:84]*.002
        self.obs.vision=self.vision.copy()
    def contacts(self,vel):
        d=self.d;m=self.m
        loads=np.zeros((4,4));slip=np.zeros(4);moving=np.zeros(4);vf=np.zeros(4);force=np.zeros((4,3));dyn=np.zeros(4)
        J=np.empty((3,m.nv));f=np.empty(6);self.unlawful=0;self.impulse=np.zeros(4);self.hit=np.zeros(4)
        for i in range(d.ncon):
            cp=d.contact[i];a,b=cp.geom
            if a not in self.mapping and b not in self.mapping:
                if m.geom_group[a]==1 or m.geom_group[b]==1:self.unlawful+=1
                continue
            g,h,sgn=(a,b,-1) if a in self.mapping else (b,a,1)
            l,j=self.mapping[g];mj.mj_contactForce(m,d,i,f)
            if f[0]<1e-5:continue
            basis=cp.frame.reshape(3,3)
            mj.mj_jac(m,d,J,None,cp.pos,int(m.geom_bodyid[g]));u=J@vel
            body=int(m.geom_bodyid[h]);v=np.zeros(3)
            if body:
                mj.mj_jac(m,d,J,None,cp.pos,body);v=J@vel;dyn[l]+=f[0]
            loads[l,j]+=f[0];force[l]+=sgn*(f[:3]@basis)
            slip[l]+=f[0]*np.linalg.norm(basis[1:]@(u-v))
            moving[l]+=f[0]*np.linalg.norm(basis[1:]@v)
            vf[l]+=f[0]*np.linalg.norm(basis[1:]@u)
            if m.geom_group[h]==2:self.hit[l]+=f[0]
        self.loads=loads;self.normal=loads.sum(1);den=np.maximum(1,self.normal)
        self.slip=slip/den;self.moving=moving/den;self.vfoot=vf/den;self.dynamic=dyn
        self.force=force
        self.center=np.linalg.norm((d.xpos[self.pads]-self.previous)[:,:2],axis=1)*100*(self.normal>1);self.previous=d.xpos[self.pads].copy()
        self.press=.31*self.press+.69*loads
        # shear channel models a strain bridge under the moving tread
        ft=np.einsum('ij,ijk->ik',force,d.xmat[self.pads].reshape(-1,3,3))[:,:2]
        self.sh=.31*self.sh+.69*ft
    def step(self,u,cmd=None,full=True):
        m=self.m;d=self.d;k=self.k;c=self.c
        if k==c['on']:self.fault()
        self.u=np.clip(u,-100,100);self.buf.append(self.u)
        self.cmd=np.array([c['v'],0.,0.] if cmd is None else cmd)*min(1,max(0,(k+1)*.01))
        d.ctrl[:]=Q+.25*self.buf[-1-self.delayed]
        if self.sidx:d.xfrc_applied[self.sidx,1]=27*np.sin(k*.074)
        if c.get('push'):d.xfrc_applied[1,1]=c['push'] if 0<=k-c.get('push_at',182)<9 else 0.
        if full:
            mj.mj_step(m,d,nstep=self.nstep-1);vel=d.qvel.copy();mj.mj_step(m,d)
            self.contacts(vel)
            self.energy+=.01*float(abs(d.actuator_force*vel[self.v]).sum())
        else:mj.mj_step(m,d,nstep=self.nstep)
        self.k+=1;self.sense()
        self.fall=bool(d.qpos[2]<.17 or abs(self.rot[6])>.866025403784 or self.rot[8]<abs(self.rot[7])*.57735026919 or (full and self.unlawful))
        return self.fall
    def warm(self):
        while self.k<0:
            if self.step(base(self.obs.x),full=False):raise RuntimeError(('warmup',self.k))
        self.previous=self.d.xpos[self.pads].copy()
        return self
    def frame(self):
        d=copy.copy(self.d);mj.mj_forward(self.m,d)
        return dict(t=self.k/100,pos=d.xpos[self.links],rot=d.xmat[self.links].reshape(-1,3,3),foot=d.xpos[self.feet],pad=d.xpos[self.pads],padrot=d.xmat[self.pads].reshape(-1,3,3),defl=self.delta,pressure=self.obs.normal,shear=self.obs.shear,slip=self.slip,body=np.column_stack([d.xpos[self.ids],d.xquat[self.ids]]),moving=self.moving,qpos=d.qpos.copy(),qvel=d.qvel.copy(),force=self.force,tilt=self.tilt,fallen=self.fall)
def save(s,frames,name,**kwargs):
    np.savez_compressed(VID/(name+'.npz'),metadata=json.dumps(dict(**s.c,objects=s.info,kind=s.kind)),**{k:np.array([a[k] for a in frames]) for k in frames[0]},**kwargs)
if __name__=='__main__':
    for kind in 'ABC':
        t=time.time();s=Sim(case(),kind).warm()
        for _ in range(450):
            if s.step(base(s.obs.x)):break
        print(kind,s.k,s.d.qpos[:3],s.tilt,s.delta.max(),s.normal,s.m.body_mass.sum(),time.time()-t)

