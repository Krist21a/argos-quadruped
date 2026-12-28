"""Short-horizon centroidal force correction with an approximate stance Jacobian."""
from eval_rl import *
N=5
def jac(q):
    a,b,c=q.reshape(4,3).T;ca,sa=np.cos(a),np.sin(a)
    y=np.array([1,-1,1,-1])*.0868;x=-.25*(np.sin(b)+np.sin(b+c));z=-.25*(np.cos(b)+np.cos(b+c))
    Y=y*ca-z*sa;Z=y*sa+z*ca
    r=np.array([x+[.2407,.2407,-.2407,-.2407],Y+np.sign(y)*.051,Z]).T
    J=np.zeros((4,3,3))
    J[:,1,0]=-Z;J[:,2,0]=Y
    for i,dx,dz in [(1,z,-x),(2,-.25*np.cos(b+c),.25*np.sin(b+c))]:
        J[:,0,i]=dx;J[:,1,i]=-sa*dz;J[:,2,i]=ca*dz
    return r,J
def qp(x,f,slip,v,risk):
    # Absolute 3-D contact forces around a vertical load reference, 5 x 40 ms.
    r,J=jac(Q+x[12:24]);stance=f>5
    if not stance.any():return np.zeros(12)
    schedule=np.array([stance if i<2 else PH[int(round((x[52]+.04*i)*100)-1)%41,:4]>0 for i in range(N)])
    normal=244.63*schedule/np.maximum(1,schedule.sum(1,keepdims=True))
    ref=np.zeros((N,4,3));ref[:,:,2]=normal;u=ref.copy()
    # Linearized planar velocity and roll/pitch velocity error. Nominal gait forces cancel.
    G=np.zeros((4,4,3));G[0,:,0]=1/25;G[1,:,1]=1/25
    G[2,:,1]=-r[:,2]/.55;G[2,:,2]=r[:,1]/.55
    G[3,:,0]=r[:,2]/1.3;G[3,:,2]=-r[:,0]/1.3
    G=G.reshape(4,12)*.04
    e=np.array([x[0]/2-v,x[1]/2,4*x[3]-5*x[7],4*x[4]+5*x[6]])
    friction=.55 if not risk else max(.05,.45/(1+5*max(slip)))
    # robust version minimizes the worst 1 of 4 equally likely response scenarios (CVaR .75)
    scales=np.array([.55,.8,1.,1.18]) if risk else np.ones(1)
    weights=np.array([30,35,.65,.65])
    for _ in range(10):
        du=(u-ref).reshape(N,12)
        response=np.cumsum(du@G.T,axis=0)
        z=e+scales[:,None,None]*response
        k=np.argmax((z*z*weights).sum((1,2)))
        grad=np.cumsum((z[k]*weights)[::-1],axis=0)[::-1]@G*scales[k]+.003*du
        u-=3.*grad.reshape(N,4,3)
        u[:,:,2]=np.clip(u[:,:,2],0,220*schedule)
        cap=(friction/np.sqrt(2))*u[:,:,2,None]
        u[:,:,:2]=np.clip(u[:,:,:2],-cap,cap)
    tau=-np.einsum('ijk,ij->ik',J,u[0]-ref[0]).ravel()
    return np.clip(4*tau/KP,-.15,.15)
def run(c):
    path=E/(c['key']+'_control.npz')
    if path.exists():return
    s,h=prefix(c);v=c['v'];leg=target(s);out={}
    net=agent(D/'ppo/adaptive_uniform_17/policy.npz')
    for name in ['MPC','CVaR','Hybrid','Immediate','Cancel','Truth','FixedFL','Load','Amplitude']:
        t=s.fork();r=h.copy();times=[];cmd=[v,0,0];offset=np.zeros(12)
        if name in ['MPC','CVaR','Hybrid']:
            def fn(sim):
                nonlocal offset
                tick=time.perf_counter_ns()
                u=base(sim.x)
                if name=='Hybrid':u+=net(inputs(sim))
                if sim.k%4==0:offset=qp(sim.x,sim.force,sim.slip,v,name!='MPC')
                times.append((time.perf_counter_ns()-tick)/1e6)
                return u+offset,None
            out[name]=finish(t,r,0,leg,fn=fn)
        elif name=='Immediate':
            out[name]=finish(t,r,2,leg)
        elif name=='FixedFL':
            probe(t,r,leg,0);out[name]=finish(t,r,2,0)
        elif name=='Truth':
            probe(t,r,leg,0);out[name]=finish(t,r,2 if c['gain']<1 else 0,c['leg'])
        elif name=='Cancel':
            probe(t,r,leg,0);out[name]=finish(t,r,0,leg,fn=lambda sim:policy(sim.x,v,int(sim.k<210),leg,sim.k-170))
        else:
            probe(t,r,leg,2 if name=='Load' else 3);out[name]=finish(t,r,2,leg)
        if times:out['ms_'+name]=times
    np.savez_compressed(path,**{k:np.asarray(v,dtype='f') for k,v in out.items()})
    print(c['key'],flush=True)
if __name__=='__main__':
    for c in read('test')[int(sys.argv[1])::int(sys.argv[2])]:run(c)
