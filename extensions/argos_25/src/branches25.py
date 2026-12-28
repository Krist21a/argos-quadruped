from sim import *
BR=D/'branches';BR.mkdir(exist_ok=True)
def plan(split):return read(D/(split+'.json'))
def state(s):
    a=s.obs
    return np.concatenate((a.x,a.touch(),a.vision))
def target(z):
    x=np.array(z[-40:])[:,:53]
    err=x[:,36:48]*.25-x[:,12:24]-40*x[:,24:36]/KP
    return int(np.argmax((err.reshape(-1,4,3)**2).mean((0,2))))
def probe(x,k,p,l):
    u=base(x);wave=np.sin((k+.5)*np.pi/8)
    if p==1:u[l*3+1]+=.34*wave
    if p==2:u[2::3]+=.27*wave*np.array([1,-1,-1,1])
    return u
def action(x,n,a,l,v):
    u=base(x);cmd=[v,0,0]
    if a&1:cmd[0]*=1-.36*max(0,min(1,(n+1)/10,(98-n)/10))
    if a&2:
        i=3*l;u[i:i+3]+=.46*min(1,(n+1)/12)*(u[i:i+3]-4*x[12+i:15+i]-160*x[24+i:27+i]/KP[i:i+3])
    return u,cmd
def rec(s):
    # x y z tilt fall collision work slip moving center vtoe groundForce pressure shear deflection contactsupport supportmotion ...
    d=s.d
    obj=d.xpos[s.ids]-s.ref if len(s.ids) else np.zeros((1,3))
    return np.concatenate((d.qpos[:3],[s.tilt,float(s.fall),s.unlawful,s.energy],s.slip,s.moving,s.center,s.vfoot,s.normal,s.obs.normal.ravel(),s.obs.shear.ravel(),s.delta.ravel(),s.dynamic,[np.max(np.linalg.norm(obj,axis=1)),np.max(abs(obj[:,2])),np.max(s.hit),abs(d.actuator_force).max()],s.obs.x[6:9],s.weak[::3]))
def stats(a,v,end=650):
    r=a[:end];q=r[-1];n=len(r);dx=q[0]-r[0,0]
    stable=(r[:,3]<=25)&(r[:,4]==0)
    duration=n-1-np.max(np.where(~stable)[0],initial=-1)
    last=q[0]-r[-100:,0][0];task=bool(n==end and not q[4] and dx>=.5*(end/100-.5)*v and abs(q[1])<=1.)
    return dict(ok=int(task and duration>=100 and last>=.2*v),task=int(task),stop=int(q[4]),collision=int(q[5]>0),fall=int(q[4] and not q[5]),time=n/100,stable=duration/100,dx=dx,last=last,peak=r[:,3].max(),lat=abs(q[1]),work=q[6],slip=r[:,7:11].sum()*.01,moving=r[:,11:15].sum()*.01,center=r[:,15:19].sum()*.01,world=r[:,19:23].sum()*.01,peakN=r[:,23:27].max(),compression=r[:,53:63:3].max(),dynN=r[:,63:67].max(),displacement=r[:,67].max(),sink=r[:,68].max(),touch=int(r[:,69].max()>1),stop36=int(r[:360,4].max()),stop5=int(r[:500,4].max()))
def start(c,kind='C',until=145):
    s=Sim(c,kind).warm();s.ref=s.d.xpos[s.ids].copy();r=[];x=[]
    while s.k<until and not s.fall:
        s.step(base(s.obs.x));r.append(rec(s))
        if s.k%5==0 or s.k==until:s.depth()
        x.append(state(s))
    return s,r,x
def prefix(s,r,x,p,l):
    for k in range(16):
        if s.fall:break
        s.step(probe(s.obs.x,k,p,l));r.append(rec(s))
        if k%5==0:s.depth()
        x.append(state(s))
def finish(s,r,l,a,end=650,fn=None):
    while s.k<end and not s.fall:
        u,cmd=action(s.obs.x,s.k-161,a,l,s.c['v']) if fn is None else fn(s)
        s.step(u,cmd);r.append(rec(s))
    return np.array(r,dtype='f')
def generate(c):
    path=BR/(c['key']+'.npz')
    if path.exists():return
    s,r,x=start(c);l=target(x);data=dict(leg=l)
    for p in range(3):
        t=s.fork();h=r.copy();obs=x.copy();prefix(t,h,obs,p,l)
        data['x'+str(p)]=np.array(obs,dtype='f')
        for a in range(4):data[f'r{p}{a}']=finish(t.fork(),h.copy(),l,a)
    if c['key'].startswith(('M2','M3')):
        for kind in 'AB':
            t,h,obs=start(c,kind);leg=target(obs);prefix(t,h,obs,0,leg)
            data[kind+'x']=np.array(obs,dtype='f');data[kind+'leg']=leg
            for a in range(4):data[kind+str(a)]=finish(t.fork(),h.copy(),leg,a)
    np.savez(path,**data);print(c['key'],l,len(data['r00']),flush=True)
if __name__=='__main__':
    for split in sys.argv[1].split(','):
        for c in plan(split)[int(sys.argv[2])::int(sys.argv[3])]:generate(c)
