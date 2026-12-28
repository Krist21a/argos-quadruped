"""Unknown hallway. Range rendering is separate from state estimation, scan matching & planning."""
from branches25 import *
from scipy.spatial import cKDTree
import heapq
from control import jac
NAV=D/'nav';NAV.mkdir(exist_ok=True)
angles=np.arange(120)*2*np.pi/120
beams=np.column_stack((np.cos(angles),np.sin(angles)))
def rot(a):
    c=math.cos(a);s=math.sin(a);return np.array([[c,-s],[s,c]])
def lidar(s):
    # World pose enters only here in the simulated range instrument.
    yaw=np.arctan2(s.rot[3],s.rot[0])
    dirs=beams@rot(yaw).T;group=np.array([0,0,1,0,0,0],np.uint8);ix=np.zeros(1,np.int32)
    raw=np.array([mj.mj_ray(s.m,s.d,s.d.qpos[:3],np.array([a,b,0.]),group,1,-1,ix) for a,b in dirs])
    return raw+np.random.default_rng(s.c['seed']+s.k).normal(0,.009,len(raw))
def planpath(pose,cells,risk,mode):
    xs,ys=np.mgrid[-6:62,-15:16];blocked=np.zeros(xs.shape,dtype=bool);extra=np.ones(xs.shape)
    if mode!='direct':
        tree=cKDTree(cells);dist=tree.query(np.column_stack([xs.ravel(),ys.ravel()])*.10)[0].reshape(xs.shape)
        blocked|=dist<.37
        if mode=='prior':extra[(xs>=7)&(xs<=20)&(abs(ys)<8)]=10
        if mode in ('contact','health','probe'):
            for (x,y),q in risk.items():
                if q['risk']>.26:
                    extra[(abs(xs-x*2)<=5)&(abs(ys-y*2)<=4)]+=q['risk']*(8 if mode!='health' else 12)
    src=tuple(np.round(pose[:2]*10).astype(int));dst=(52,0)
    h=lambda t:math.hypot(dst[0]-t[0],t[1])
    q=[(h(src),0.,src)];cost={src:0.};pred={}
    while q:
        _,g,u=heapq.heappop(q)
        if g>cost[u]:continue
        if u==dst:break
        for dx,dy in [(1,0),(1,-1),(1,1),(0,1),(0,-1),(-1,1),(-1,-1),(-1,0)]:
            a,b=t=u[0]+dx,u[1]+dy
            if not(-6<=a<=61 and abs(b)<=15) or blocked[a+6,b+15]:continue
            val=g+math.hypot(dx,dy)*extra[a+6,b+15]
            if val<cost.get(t,1e5):cost[t]=val;pred[t]=u;heapq.heappush(q,(val+h(t),val,t))
    if dst not in pred:return np.array([pose[:2]])
    path=[dst]
    while path[-1]!=src:path.append(pred[path[-1]])
    return np.array(path[::-1])*.1
class Navigator:
    def __init__(self,mode):
        self.mode=mode;self.pose=np.zeros(3);self.points={};self.risk={};self.path=np.array([[0.,0.]])
        self.heat=np.zeros(4);self.visits=[];self.state=[];self.scans=[];self.scan_times=[];self.last=-1000
        self.trigger=0;self.alarm=0.;self.cause=np.zeros(4);self.probe=-1;self.ms=[]
    def scan(self,distance,k):
        tic=time.perf_counter_ns()
        good=(distance>.12)&(distance<8);local=beams[good]*distance[good,None]
        self.scans.append(distance);self.scan_times.append(k)
        if self.points:
            pts=np.array(list(self.points.values()));tree=cKDTree(pts)
            for _ in range(3):
                cloud=local@rot(self.pose[2]).T
                d,idx=tree.query(cloud+self.pose[:2]);ok=d<.13
                if ok.sum()<12:break
                # Point-to-line ICP with locally estimated tangent
                a=cloud[ok];b=pts[idx[ok]];near=pts[tree.query(b,k=6)[1]]
                dif=near-near.mean(1,keepdims=True);n=np.linalg.eigh(dif.transpose(0,2,1)@dif)[1][:,:,0]
                J=np.column_stack([n,n[:,1]*a[:,0]-n[:,0]*a[:,1]])
                rhs=((b-self.pose[:2]-a)*n).sum(1)
                corr=np.linalg.solve(J.T@J+np.diag([7,7,50]),J.T@rhs)
                self.pose+=np.clip(corr,[-.025,-.025,-.009],[.025,.025,.009])
        for z in local@rot(self.pose[2]).T+self.pose[:2]:
            key=tuple(np.round(z/.05).astype(int));self.points[key]=.8*self.points.get(key,z)+.2*z
        if k%30==0:self.path=planpath(self.pose,np.array(list(self.points.values())),self.risk,self.mode)
        self.ms.append((time.perf_counter_ns()-tic)*1e-6)
    def update(self,o,k):
        x=o.x;self.pose[2]+=.04*x[5];self.pose[:2]+=.005*rot(self.pose[2])@x[:2]
        u=x[36:48]*.25-x[12:24]-40*x[24:36]/KP
        self.heat=.998*self.heat+.002*np.sum((KP*u).reshape(4,3)**2,1)/300
        r,J=jac(Q+x[12:24]);v=x[:3]*.5+np.cross(x[3:6]*4,r)+np.einsum('ijk,ik->ij',J,x[24:36].reshape(4,3)*20)
        f=o.normal.sum(1);pos=r[:,:2]@rot(self.pose[2]).T+self.pose[:2]
        for i in np.flatnonzero(f>35):
            key=tuple(np.round(pos[i]/.2).astype(int));speed=float(np.linalg.norm(v[i,:2]));ratio=float(np.linalg.norm(o.shear[i])/f[i])
            q=self.risk.setdefault(key,dict(n=0,risk=0.,height=0.,mobility=0.,traction=0.,variance=0.,stiffness=0.,last=0,legs=0))
            q['n']+=1;q['legs']|=1<<int(i);q['last']=k
            height=.38+r[i,2]-.029+o.disp[i,2]
            q['variance']+=((height-q['height'])**2-q['variance'])/q['n'];q['height']+=(height-q['height'])/q['n']
            q['stiffness']+=(f[i]/max(o.disp[i,2],.0004)-q['stiffness'])/q['n']
            q['mobility']=max(q['mobility'],speed);q['traction']=max(q['traction'],ratio)
            risk=max(0,min(1,(speed-.24)*1.15))*min(1,f[i]/75)
            q['risk']=max(q['risk'],risk);self.cause[i]=.9*self.cause[i]+.1*risk
            if risk>.6 and self.probe<0 and k>95:self.probe=k
        self.alarm=max(self.alarm*.96,float(np.linalg.norm(x[6:8])))
        if self.alarm>.14 and self.trigger==0:self.trigger=k
        self.state.append(np.r_[self.pose,self.alarm,self.heat,self.cause])
    def control(self,o,k):
        x=o.x;u=base(x);a=self.pose[2];P=self.path;point=P[min(len(P)-1,np.argmin(np.linalg.norm(P-self.pose[:2],axis=1))+5)]
        direction=rot(-a)@(point-self.pose[:2]);speed=.51
        if self.mode=='health':speed*=np.clip(1.11-.27*max(self.heat),.65,1)
        if self.mode in ['probe','health','contact'] and self.alarm>.13:speed*=.71
        cmd=direction*min(speed/(np.linalg.norm(direction)+1e-6),1.8)
        if self.mode=='probe' and self.probe>=0 and 0<=k-self.probe<16:u[1]+=.24*np.sin(np.pi*(k-self.probe)/8)
        return u,[cmd[0],np.clip(cmd[1],-.36,.36),np.clip(-1.5*a,-.5,.5)]
def perform(mode,seed,film=False):
    c=case(11,[1,8,2],seed=560+seed,v=.51,room=True,start=.82+.06*seed,mu=[.13,.095,.16][seed],leg=seed%4,on=350,gain=.83,mass=2.4,noise=.003,push=125,push_at=465)
    s=Sim(c).warm();nav=Navigator(mode);h=[];frames=[];r=[];maps=[];plans=[]
    for k in range(1650):
        nav.update(s.obs,k)
        if k%10==0:
            nav.scan(lidar(s),k);maps.append(len(nav.points));plans.append(nav.path)
        s.step(*nav.control(s.obs,k));h.append(np.r_[s.d.qpos[:3],s.tilt,s.fall,s.slip.sum(),s.moving.sum(),s.energy,s.dynamic.sum()])
        if film:frames.append(s.frame())
        if s.fall or np.linalg.norm(nav.pose[:2]-[5.2,0])<.17:break
    h=np.array(h);est=np.array(nav.state);err=np.linalg.norm(h[:,:2]-est[:,:2],axis=1);goal=int(not s.fall and np.linalg.norm(h[-1,:2]-[5.2,0])<.25)
    risk=np.array([[i*.2,j*.2,*q.values()] for (i,j),q in nav.risk.items()])
    out=dict(estimated=est,truth=h,scans=nav.scans,scan_t=nav.scan_times,map_xy=np.array(list(nav.points.values())),risk=risk,plan=np.concatenate(plans),length=list(map(len,plans)),ms=nav.ms)
    np.savez_compressed(NAV/f'{mode}_{seed}.npz',**out)
    if film:save(s,frames,'mission',**out)
    return dict(mode=mode,seed=seed,t=s.k/100,success=goal,stop=int(s.fall),timeout=int(s.k==1650),x=h[-1,0],y=h[-1,1],peak=h[:,3].max(),lastpeak=h[-100:,3].max(),lastdx=h[-1,0]-h[-100,0],slip=h[:,5].sum()*.01,moving=h[:,6].sum()*.01,dynN=h[:,8].max(),alarm=nav.trigger,probe=nav.probe,rmse=np.sqrt((err**2).mean()),maxerr=err.max(),work=s.energy,p99=np.percentile(nav.ms,99),cells=len(nav.points))
if __name__=='__main__':
    rows=[]
    for seed in range(3):
        for mode in ['probe','direct','geometry','prior','contact','health']:
            rows.append(perform(mode,seed,mode=='probe' and seed==0));print(rows[-1],flush=True);table(D/'navigation.csv',rows)
