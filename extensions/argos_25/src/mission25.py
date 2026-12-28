"""Supplementary mission. Online control receives only Sensor, local time and 120 ranges.
The simulation loop alone handles hidden faults. No feeding ground-truth pose to navigation."""
from nav25 import *
from world25 import KRR,encode,WIDTH
from wbc25 import WB
where=D/'missions';where.mkdir(exist_ok=True)
class Pilot:
    def __init__(self,policy):
        self.nav=Navigator('geometry' if policy=='passive' else 'contact');self.w=WB()
        self.history=[];self.safety=-1;self.started=-999;self.l=0;self.a=0;self.logs=[]
        self.policy=policy;self.diag=[];self.cooldown=0
        with np.load(D/'weights25.npz') as z:
            self.net=KRR.__new__(KRR);vars(self.net).update({k:z['F_1_'+k] for k in ('x','mu','sd','w')})
    def tick(self,o,k,laser):
        n=self.nav;n.update(o,k);self.history.append(np.r_[o.x,o.touch(),o.vision])
        if laser is not None:
            for item in n.risk.values():item['risk']*=.74
            n.scan(laser,k)
        u,cmd=n.control(o,k);x=o.x
        if k>145 and k-self.started>205 and max(n.cause)>.089 and n.alarm<.12:
            self.started=k;self.l=target(self.history)
        age=k-self.started
        if self.policy!='passive' and 0<=age<16:
            u=probe(x,age,1,self.l)
        if age==16 or (k>163 and k%70==0):
            inp=encode(np.array(self.history[-161:]),'F',self.l)
            v=self.net(inp[None])[0];r=v[:-9].reshape(4,4,WIDTH)[:,-1,0];f=v[-9:-1].clip(0,1)
            if age==16:self.a=int(r.argmax())
            self.diag.append(np.r_[k,age,self.l,self.a,r,f,v[-1]])
        if self.policy=='active' and 16<=age<114:
            u,c=action(x,age-16,self.a,self.l,.51);cmd[0]*=c[0]/.51
        if n.alarm>.14:self.safety=k+30
        if k<self.safety and self.policy=='active':
            if k%2==0:self.w.dx=self.w.solve(o,u,cmd[0])
            u+=self.w.dx
        self.logs.append([k,age,self.l,self.a,self.safety,*cmd]);return u,cmd
def run(seed,policy,film=False):
    c=case(11,[1,8,2],seed=861+seed,v=.51,room=True,start=.81+.03*(seed%3),mu=[.12,.14,.10][seed%3],leg=seed%4,on=350,gain=.81,mass=2.4,noise=.003,push=[170,220,265,300][seed//3]*(-1)**seed,push_at=465)
    s=Sim(c).warm();s.ref=s.d.xpos[s.ids].copy();pilot=Pilot(policy);n=pilot.nav;h=[];frames=[];tim=[]
    for k in range(1770):
        if k%5==0:s.depth()
        scan=lidar(s) if k%10==0 else None;tic=time.perf_counter_ns()
        u,cmd=pilot.tick(s.obs,k,scan);tim.append((time.perf_counter_ns()-tic)*1e-6)
        s.step(u,cmd);h.append(rec(s))
        if film:frames.append(s.frame())
        if s.fall or np.linalg.norm(n.pose[:2]-[5.2,0])<.17:break
    h=np.array(h);est=np.array(n.state);goal=int(not s.fall and np.linalg.norm(h[-1,:2]-[5.2,0])<.25 and h[-100:,3].max()<25 and h[-1,0]-h[-100,0]>.10)
    out=dict(estimated=est,truth=h,scans=n.scans,scan_t=n.scan_times,map_xy=np.array(list(n.points.values())),policy_log=pilot.logs,diagnostic=pilot.diag,ms=tim,x=pilot.history)
    if film:save(s,frames,'response',**out)
    else:np.savez_compressed(where/f'{seed}_{policy}.npz',**out)
    return dict(seed=seed,mode=policy,ok=goal,t=s.k/100,x=h[-1,0],y=h[-1,1],push=c['push'],alarm=n.trigger,probes=sum(a[1]==0 for a in pilot.logs) if policy!='passive' else 0,peak=h[:,3].max(),endpeak=h[-100:,3].max(),stop=int(s.fall),timeout=int(s.k==1770),active_ticks=sum(a[0]<a[4] for a in pilot.logs) if policy=='active' else 0,dyn=h[:,63:67].max(),ms99=np.percentile(tim,99))
if __name__=='__main__':
    r=[]
    for i in range(12):
        for m in ('active','probe','passive'):
            v=run(i,m);r.append(v);print(i,m,v['ok'],v['peak'],v['probes'],flush=True);table(D/'missions.csv',r)
    a=[j for j in r if j['mode']=='active']
    win=max(a,key=lambda m:(m['ok'],int(m['probes']>0),m['peak']))
    print(run(win['seed'],'active',True))
