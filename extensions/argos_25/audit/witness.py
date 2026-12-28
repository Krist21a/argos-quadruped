"""Validate seek79 with fresh, unforked simulations. No search, branch or scoring helpers imported."""
from pathlib import Path
import os,sys,json,csv,hashlib
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
A=Path(__file__).resolve().parent; D=A.parent/'data';sys.path.insert(0,str(D.parent/'src'))
from sim import Sim,mj
P=D/'extra/seek79.npz'
z=np.load(P);c=json.loads(str(z['config']));leg=int(z['l']);b=int(z['b']);v=c['v']
assert leg==b==1
rng=np.random.default_rng(92231+79)
for key,a in zip(['v','shift','start','mu','load','push'],[rng.uniform(.39,.73),rng.integers(41),rng.uniform(.58,.70),rng.uniform(.035,.12),rng.uniform(0,1),rng.choice([-80,0,80])]):
    assert a==c[key]
with np.load(D.parents[2]/'data/actor.npz') as net:params=[(net[f'actor.{j}.weight'],net[f'actor.{j}.bias']) for j in (0,2,4,6)]
def actor(obs):
    a=obs.astype(np.float32)
    for j,(w,d) in enumerate(params):
        a=w@a+d
        if j<3:a=np.where(a>0,a,np.expm1(np.minimum(a,0)))
    return a
def row(s):
    return np.hstack([s.d.qpos[:3],[s.tilt,int(s.fall),s.unlawful,s.energy],s.slip,s.moving,s.center,s.vfoot,s.normal,s.obs.normal.flatten(),s.obs.shear.flatten(),s.delta.flatten(),s.dynamic,[0,0,s.hit.max(),abs(s.d.actuator_force).max()],s.obs.x[6:9],s.weak[::3]]).astype('f')
def ok(q):
    dx=float(q[-1,0]-q[0,0]);last=float(q[-1,0]-q[-100,0]);tt=float(max(q[-100:,3]))
    clean=bool(len(q)==650 and not q[-1,4])
    task=clean and dx>=3*v and abs(q[-1,1])<=1
    return dict(end=len(q)/100,dx=dx,last=last,tail=tt,y=float(q[-1,1]),collision=int(q[-1,5]),clean=int(clean),task=int(task),ok=int(task and last>=.2*v and tt<=25))
def replay(p,a,k):
    s=Sim(dict(c),'C');m=s.m;d=s.d
    while s.k<0:s.step(actor(s.obs.x),full=False)
    s.previous=d.xpos[s.pads].copy()
    r=[];h=[];me=[];detail=[]
    while s.k<650 and not s.fall:
        n=s.k-k
        if p and not n:
            m.geom('wet').friction[0]=.76
            for j in range(4):
                pad=m.geom('FR'+str(j));floor=m.geom('wet')
                for field in ('friction','solref','solimp','solmix','condim'):
                    arr=getattr(m,'geom_'+field);arr[pad.id]=arr[floor.id]
                m.geom_priority[pad.id]=4;pad.friction[0]=c['mu']
        x=s.obs.x;u=actor(x);speed=v
        if 1<=n<=16:u[4]+=.34*np.sin((n-.5)*np.pi/8)
        if n>=17:
            t=n-17
            if a in (1,3):speed*=1-.36*max(0,min(1,(t+1)/10,(98-t)/10))
            if a>=2:u[3:6]+=.46*min(1,(t+1)/12)*(u[3:6]-4*x[15:18]-160*x[27:30]/np.array([40.,55.,55.]))
        if 0<=n<22 and a==0:
            step=mj.mj_step
            def record(m,d,nstep=1):
                for _ in range(nstep):
                    step(m,d)
                    me.append(np.hstack([d.qpos,d.qvel,d.qacc,d.ctrl,d.actuator_force,d.qfrc_constraint]))
            mj.mj_step=record
        try:s.step(u,[speed,0,0])
        finally:
            if 0<=n<22 and a==0:mj.mj_step=step
        if 0<=n<=16:
            s.depth();o=s.obs;h.append(np.r_[o.x,o.normal.ravel()/120,o.shear.ravel()/55,o.disp.ravel()*250,o.vision])
            detail.append(np.r_[s.loads.ravel(),s.force.ravel(),s.press.ravel(),s.sh.ravel(),s.hit,s.slip,s.delta.ravel()])
        r.append(row(s))
    q=np.array(r);key=f'r{p}{a}'
    assert np.array_equal(np.array(h),z[f'x{p}']),key
    assert np.array_equal(q,z[key]),key
    return dict(key=key,**ok(q)),np.array(me),np.array(detail)
def main():
    s=Sim(dict(c))
    while s.k<0:s.step(actor(s.obs.x),full=False)
    while s.k<230:
        s.step(actor(s.obs.x))
        if s.hit.sum()>1:break
    k=s.k-1;assert k==178 and s.hit.argmax()==leg
    assert z['x0'].tobytes()==z['x1'].tobytes()
    counts=[];sets=[];results=[];mem={}
    for i in range(84):
        with np.load(D/f'extra/seek{i}.npz') as zz:
            if np.array_equal(zz['x0'],zz['x1']):
                counts.append(i)
                v0=json.loads(str(zz['config']))['v']
                def good(q):
                    return len(q)==650 and not q[-1,4] and abs(q[-1,1])<=1 and q[-1,0]-q[0,0]>=3*v0 and q[-1,0]-q[-100,0]>=.2*v0 and q[-100:,3].max()<=25
                h1,h2=[{a for a in range(4) if good(zz[f'r{p}{a}'])} for p in (0,1)]
                if h1 and h2 and h1.isdisjoint(h2):sets.append(i)
    assert sets==[79]
    for p in (0,1):
        for a in range(4):
            r,m,contact=replay(p,a,k);results.append(r)
            if a==0:mem[f'mechanical{p}']=m;mem[f'contact{p}']=contact
    np.savez_compressed(A/'witness_mechanics.npz',**mem)
    d=abs(mem['mechanical0']-mem['mechanical1']);first=int(np.flatnonzero(np.any(d>0,axis=1))[0])
    assert first>=170 and np.array_equal(mem['contact0'],mem['contact1'])
    assert [r['ok'] for r in results]==[1,0,0,0,0,0,0,1]
    out=dict(file_sha256=hashlib.sha256(P.read_bytes()).hexdigest(),config=c,leg=leg,start_ms=k*10,decision_ms=(k+17)*10,dimensions=list(z['x0'].shape),history_byte_identical=True,shared_mechanical_1ms=first,first_different_ms=k*10+first+1,max_mechanical_difference=float(d[:170].max()),mechanical_shape=list(d.shape),contact_shape=list(mem['contact0'].shape),max_contact_difference=0,archive_exact_rows=sum(len(z[r['key']]) for r in results),search_n=84,equal_n=len(counts),disjoint_ids=sets,branches=results)
    (A/'witness.json').write_text(json.dumps(out,indent=2),encoding='utf8');print({k:v for k,v in out.items() if k not in ('branches','config')})
if __name__=='__main__':main()
