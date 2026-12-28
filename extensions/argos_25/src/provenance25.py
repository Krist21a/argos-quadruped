"""Exploratory falsification. Never trains or replaces the registered estimator."""
from branches25 import *
OUT=D/'extra';OUT.mkdir(exist_ok=True)
def twin(i):
    # Find first wet contact, then reset to the identical state immediately BEFORE that interval.
    c=case(1,[1],8750+i,v=.41+.047*(i%9),shift=i*13%41,start=.59+.045*(i//9),mu=[.042,.081,.121][i//6],load=.25*(i%3))
    s=Sim(c).warm();h=[];x=[]
    while s.k<250 and not s.fall:
        t=s.fork();s.step(base(s.obs.x))
        if s.hit.sum()>1:break
        h.append(rec(s));x.append(state(s))
    if s.fall or s.hit.sum()<=1:return [dict(id=i,v=c['v'],mu=c['mu'],leg=-1,first=-1,split=-1,ms=0,pre=0,p=-1,a=-1,G=0,P=0,dx_G=0,dx_P=0,drift=0)]
    l=int(s.hit.argmax());start=t.k;g=t.fork();p=t.fork()
    wet=p.m.geom('wet').id;p.m.geom_friction[wet,0]=.76
    for gid,(leg,j) in p.mapping.items():
        if leg==l:
            for field in ('friction','solref','solimp','solmix','condim'):
                arr=getattr(p.m,'geom_'+field);arr[gid]=arr[wet]
            p.m.geom_priority[gid]=4;p.m.geom_friction[gid,0]=c['mu']
    history=[[],[]];k=0
    while k<100:
        for z,b in zip([g,p],history):
            z.step(base(z.obs.x));z.depth();b.append(np.r_[state(z),z.hit,z.normal])
        if not np.array_equal(history[0][-1][:98],history[1][-1][:98]) or g.fall or p.fall:break
        k+=1
    trace=np.array(history);rows=[];log=dict(hist=trace,leg=l,first=start,common=k)
    pre=np.max(abs(trace[0,:k,:98]-trace[1,:k,:98]),initial=0)
    # Re-run both causes, act only after first shared sample. Same physical budget, four continuations.
    # Recover setup without copying forward-evolved state from the counterfactual.
    p0=t.fork();p0.m=copy.copy(p.m)
    for b in range(3):
        vals=[]
        for index,z in enumerate([t.fork(),p0.fork()]):
            r=h.copy()
            for n in range(17):
                if z.fall:break
                z.step(base(z.obs.x) if n==0 else probe(z.obs.x,n-1,b,l));r.append(rec(z))
            for a in range(4):
                y=z.fork();start2=y.k
                rr=finish(y,r.copy(),l,a,fn=lambda q:action(q.obs.x,q.k-start2,a,l,c['v']))
                log[f'r{index}{b}{a}']=rr;vals.append(stats(rr,c['v']))
        for a in range(4):
            u,w=vals[a],vals[a+4]
            rows.append(dict(id=i,v=c['v'],mu=c['mu'],leg=l,first=start+1,split=start+k+1,ms=k*10,pre=pre,p=b,a=a,G=u['ok'],P=w['ok'],dx_G=u['dx'],dx_P=w['dx'],drift=np.linalg.norm(trace[0,-1,:98]-trace[1,-1,:98])))
    np.savez_compressed(OUT/f'pair{i}.npz',**log)
    return rows
def perturb():
    data=[];allruns={}
    for i,c in enumerate([plan('M2')[j] for j in [6,14,19,23,34,39,45,54,55,59,62,63]]):
        for cond in ['base','cad','dt','iterations','phase','start','duration','switch','delay','jitter-','jitter+','sample']:
            v=c.copy()
            if cond=='dt':v['dt']=.0005
            if cond=='iterations':v['solver']=50
            if cond=='phase':v['shift']+=1
            if cond=='start':v['on']+=1
            if cond=='delay':v['delay']=1;v['fault']=list(set(v['fault']+[7]))
            if 'jitter' in cond:v['perturb']+=(.002 if '+' in cond else -.002)
            s=Sim(v)
            if cond=='cad':
                for l in LEGS:
                    m=s.m;b=m.body(l+'_sole').id;m.body_mass[b]=.05057;m.body_ipos[b,2]=-.01489;m.body_inertia[b]=np.array([9.33,10.43,16.22])*1e-6
                    m.body_mass[m.body(l+'_mount').id]=.00912
                mj.mj_setConst(m,mj.MjData(m))
            s.warm();s.ref=s.d.xpos[s.ids].copy();r=[];x=[];l=0;when=145+int(cond=='switch');dur=16+int(cond=='duration')
            while s.k<650 and not s.fall:
                if cond!='sample' or s.k%2==0:o=s.obs.x
                if s.k==when:l=target(x)
                n=s.k-when
                if n<0:u,cmd=base(o),None
                elif n<dur:u,cmd=probe(o,n*16/dur,1,l),None
                else:u,cmd=action(o,n-dur,3,l,v['v'])
                s.step(u,cmd);r.append(rec(s));x.append(state(s))
            rr=np.array(r,dtype='f');allruns[f'{i}_{cond}']=rr
            data.append(dict(key=c['key'],cond=cond,leg=l,**stats(rr,c['v'])))
        table(D/'sensitivity.csv',data)
    np.savez_compressed(OUT/'sensitivity.npz',**allruns)
if __name__=='__main__':
    if sys.argv[1]=='matched':
        data=[]
        for i in range(18):
            a=twin(i);data+=a;print(i,a[0]['ms'],sum(q['G']!=q['P'] for q in a),flush=True);table(D/'matched.csv',data)
    else:perturb()
