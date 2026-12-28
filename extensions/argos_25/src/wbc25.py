"""Nominal rigid shoe floating-base inverse dynamics. Stance is inferred from measured pressure."""
from branches25 import *
from control import qp
DIR=D/'control';DIR.mkdir(exist_ok=True)
class WB:
    def __init__(self):
        m,_=construct(case(),'B');self.m=m;self.d=mj.MjData(m);self.ids=[m.body(l+'_sole').id for l in LEGS]
        self.dx=np.zeros(12);self.slack=0.;self.mode=0;self.ms=[]
    def solve(self,o,u,v):
        m=self.m;d=self.d;x=o.x;h=o.normal.sum(1);stance=np.where(h>19)[0]
        if len(stance)==0:return np.zeros(12)
        # Estimate orientation up to yaw and kinematic twist. No simulated joint-force feedback.
        g=-x[6:9]/np.linalg.norm(x[6:9]);q=np.r_[1+g[2],g[1],-g[0],0.]
        d.qpos[2]=.38;d.qpos[3:7]=q/np.linalg.norm(q);d.qpos[7:]=Q+x[12:24]
        d.qvel[:3]=x[:3]*.5;d.qvel[3:6]=x[3:6]*4;d.qvel[6:]=x[24:36]*20
        mj.mj_forward(m,d);M=np.empty((18,18));mj.mj_fullM(m,M,d.qM)
        J=np.zeros((len(stance)*3,18));jd=J.copy()
        for n,i in enumerate(stance):
            body=self.ids[i];pt=d.xpos[body]-[0,0,.029];sl=slice(3*n,3*n+3)
            mj.mj_jac(m,d,J[sl],None,pt,body);mj.mj_jacDot(m,d,jd[sl],None,pt,body)
        # Condense the exact floating base equations: qdd = A [tau,f] + b.
        A=np.linalg.solve(M,np.column_stack([np.eye(18)[:,6:],J.T]));b=-np.linalg.solve(M,d.qfrc_bias)
        target=np.r_[5*(v-x[0]/2),-4*x[1],-4*x[2],-60*g[1]-8*d.qvel[3],60*g[0]-8*d.qvel[4],-5*d.qvel[5]]
        tau=np.clip(KP*(u*.25-x[12:24])-2*d.qvel[6:],-LIM,LIM)
        ref=np.r_[tau,np.column_stack([np.zeros((len(stance),2)),np.minimum(h[stance],210)]).ravel()]
        B=np.vstack([A[:6],J@A*.23]);rhs=np.r_[target-b[:6],-.23*(J@b+jd@d.qvel)]
        reg=np.r_[np.full(12,.13),np.full(len(J),.002)]
        H=B.T@B+np.diag(reg);r=B.T@rhs+reg*ref
        # ADMM splits joint torque bounds and a conservative polyhedral friction cone.
        C=np.eye(len(ref));lo=np.r_[-LIM,np.tile([-90,-90,0],len(stance))];hi=np.r_[LIM,np.tile([90,90,230],len(stance))]
        cone=[]
        for j in range(len(stance)):
            for k in range(2):
                for sign in (-1,1):cone.append(C[12+j*3+k]*sign-.28*C[14+j*3])
        C=np.vstack([C,cone]);lo=np.r_[lo,np.full(len(cone),-np.inf)];hi=np.r_[hi,np.zeros(len(cone))]
        rho=.055;inv=np.linalg.inv(H+rho*C.T@C);z=C@ref;dual=np.zeros(len(z))
        for _ in range(18):
            y=inv@(r+rho*C.T@(z-dual));val=C@y;z=np.clip(val+dual,lo,hi);dual+=val-z
        self.slack=float(np.max(abs(val-z)))
        return np.clip((np.clip(y[:12],-LIM,LIM)-tau)*4/KP,-.24,.24)
    def control(self,s,mode):
        tic=time.perf_counter_ns();o=s.obs;x=o.x;v=s.c['v'];u=base(x);cmd=[v,0,0]
        if mode=='MPC':
            if s.k%4==0:self.dx=qp(x,o.normal.sum(1),np.linalg.norm(o.shear,axis=1)/50,v,True)
        else:
            danger=np.linalg.norm(x[6:8])+.07*np.linalg.norm(x[3:5])
            if mode=='Hybrid':
                if danger>.095:self.mode=35
                if self.mode:
                    cmd=[v*.64,float(np.clip(-.9*x[7],-.18,.18)),0.];self.mode-=1
                    u[2::3]-=.13
            if s.k%2==0:self.dx=self.solve(o,u,cmd[0])
        self.ms.append([(time.perf_counter_ns()-tic)*1e-6,self.slack,self.mode])
        return u+self.dx,cmd
def run(c,film=False):
    s,h,_=start(c);out={};rows=[]
    for name in ['WB','MPC','Hybrid','Now']:
        b=WB();t=s.fork()
        if name=='Now':
            # Estimate the target from the same prefix as M2.
            with np.load(BR/(c['key']+'.npz')) as z:leg=int(z['leg'])
            fn=lambda t:action(t.obs.x,t.k-145,2,leg,c['v'])
        else:fn=lambda t:b.control(t,name)
        out[name]=finish(t,h.copy(),0,0,fn=fn);out[name+'_ms']=np.array(b.ms)
        rows.append(dict(key=c['key'],method=name,**stats(out[name],c['v'])))
    np.savez_compressed(DIR/(c['key']+'.npz'),**out);return rows
def demo():
    scores=[]
    for c in plan('dev'):
        with np.load(BR/(c['key']+'.npz')) as z:before=stats(z['r00'],c['v'])
        rows=run(c);scores+= [dict(**r,baseline=before['ok'],oldstop=before['stop'],oldtime=before['time']) for r in rows if r['method'] in ['Hybrid','WB']]
    table(D/'wbc_dev.csv',scores)
    best=max(scores,key=lambda r:(r['ok']-r['baseline'],r['time']-r['oldtime']))
    print(best);c=next(c for c in plan('dev') if c['key']==best['key'])
    for name in ['keep',best['method']]:
        s=Sim(c).warm();frames=[];b=WB()
        while s.k<650 and not s.fall:
            s.step(*(b.control(s,name) if s.k>=145 and name!='keep' else (base(s.obs.x),None)));frames.append(s.frame())
        save(s,frames,'wbc_before' if name=='keep' else 'wbc_after')
if __name__=='__main__':
    if sys.argv[1]=='demo':demo()
    else:
        for c in plan('M2')[int(sys.argv[1])::2]:
            if not (DIR/(c['key']+'.npz')).exists():run(c)
            print(c['key'],flush=True)

