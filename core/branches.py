from plant import *
OUT=D/'branches';OUT.mkdir(exist_ok=True)
def read(split):return json.loads((D/(split+'.json')).read_text())
def feature(s):
    h=np.array(s.hist[-50:]);e=(h[:,36:48]*.25-h[:,12:24]-40*h[:,24:36]/KP).reshape(-1,4,3)
    # response, not delivered torque
    z=np.column_stack([h[:,:9],np.linalg.norm(e,axis=2),np.linalg.norm(h[:,24:36].reshape(-1,4,3),axis=2),h[:,12:24]])
    return np.concatenate([h[-1,:12],h[-1,48:],z.mean(0),z.std(0),z[-10:].mean(0),np.log1p(s.force)/6,s.slip])
def target(s):
    h=np.array(s.hist[-38:])
    err=h[:,36:48]*.25-h[:,12:24]-40*h[:,24:36]/KP
    return int(np.argmax((err.reshape(-1,4,3)**2).mean((0,2))))
def policy(x,v,a,leg,n):
    u=base(x);cmd=[v,0,0]
    if a&1:cmd[0]*=1-.27*max(0,min(1,(n+1)/12,(77-n)/12))
    if a&2:
        j=3*leg;sl=slice(j,j+3)
        u[sl]+=.55*min(1.,(n+1)/10)*(u[sl]-4*x[12+j:15+j]-160*x[24+j:27+j]/KP[sl])
    return u,cmd
def record(s):
    return np.concatenate([s.d.qpos[:3],[s.tilt],s.force,s.slip,[s.energy,s.sat,float(s.fall)],s.x[:9],s.x[12:36],s.u,s.x[48:]])
def prefix(c,stop=160):
    s=Sim(c).run(0);rows=[]
    while s.k<stop and not s.fall:
        s.step(base(s.x));rows.append(record(s))
    return s,rows
def probe(s,rows,leg,typ=1):
    for i in range(10):
        if s.fall:break
        u=base(s.x)
        if typ:
            pulse=.22*np.sin(2*np.pi*(i+.5)/10)
            if typ==1:u[3*leg+1]+=pulse
            if typ==2:u[2::3]+=pulse*np.array([1,-1,-1,1])
            if typ==3:u*=1+pulse*.22
        s.step(u);rows.append(record(s))
def finish(s,rows,a,leg,end=800,fn=None):
    start=s.k
    while s.k<end and not s.fall:
        u,cmd=policy(s.x,s.c['v'],a,leg,s.k-start) if fn is None else fn(s)
        s.step(u,cmd);rows.append(record(s))
    return np.array(rows)
def stats(r,v,end=800):
    r=r[:end];x=r[:,0];n=len(r);fall=int(r[-1,14]);tail=r[-100:]
    assert n==end or fall
    stable=(r[:,3]<=25)&(r[:,2]>=.17)&(r[:,14]==0)
    duration=n-1-np.max(np.where(~stable)[0],initial=-1)
    task=int(x[-1]-x[0]>=.5*(end/100-.5)*v and not fall)
    ok=int(task and duration>=100 and tail[-1,0]-tail[0,0]>=.2*v)
    return dict(ok=ok,task=task,fall=fall,t=n/100,stable=duration/100,dx=x[-1]-x[0],last=tail[-1,0]-tail[0,0],peak=r[:,3].max(),slip=r[:,8:12].sum()*.01,force=r[:,4:8].max(),energy=r[-1,12],sat=r[-1,13],lat=np.abs(r[:,1]).max())
def generate(c):
    path=OUT/(c['key']+'.npz')
    if path.exists():return
    s,rows=prefix(c);leg=target(s);out=dict(pre=feature(s),leg=leg)
    for p in [0,1]:
        a=s.fork();h=rows.copy();probe(a,h,leg,p);out[f'post{p}']=feature(a)
        for i in range(4):out[f'r{p}{i}']=finish(a.fork(),h.copy(),i,leg)
        assert all(np.array_equal(out[f'r{p}0'][:170],out[f'r{p}{i}'][:170]) for i in range(1,4))
    np.savez(path,**out)
    print(c['key'],leg,c['leg'],[len(out[f'r1{i}']) for i in range(4)],flush=True)
if __name__=='__main__':
    for split in sys.argv[1].split(','):
        for c in read(split)[int(sys.argv[2])::int(sys.argv[3])]:generate(c)
