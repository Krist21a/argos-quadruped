"""A follow-up paired identification experiment, triggered externally at the material swap.
Search bank 0..83 for training; fresh generated pairs 84..107 for evaluation.
Fixed probe phase as in search, at 0/50/100 ms extra waiting. No edits to M2/M3.
"""
from world25 import *
F=D/'transfer';F.mkdir(exist_ok=True)
def replay(i):
    if i<84:
        with np.load(D/f'extra/seek{i}.npz') as q:c=json.loads(str(q['config']))
    else:
        rng=np.random.default_rng(92231+i)
        c=case(1,[1],91000+i,v=rng.uniform(.39,.73),shift=int(rng.integers(41)),start=rng.uniform(.58,.70),mu=rng.uniform(.035,.12),load=rng.uniform(0,1),push=float(rng.choice([-80,0,80])),push_at=200)
    z=Sim(c).warm();z.ref=z.d.xpos[z.ids].copy();h=[]
    while z.k<230:
        t=z.fork();z.step(base(z.obs.x))
        if z.hit.sum()>1:break
        h.append(rec(z))
    assert not z.fall and z.hit.sum()>1
    k=t.k;l=int(z.hit.argmax());p=t.fork();wet=p.m.geom('wet').id;p.m.geom_friction[wet,0]=.76
    for gid,(leg,j) in p.mapping.items():
        if leg==l:
            for field in ('friction','solref','solimp','solmix','condim'):
                arr=getattr(p.m,'geom_'+field);arr[gid]=arr[wet]
            p.m.geom_priority[gid]=4;p.m.geom_friction[gid,0]=c['mu']
    out=dict(c=json.dumps(c),l=l,k=k)
    for ix,z in enumerate([t,p]):
        r=h.copy();y=[]
        for n in range(27):
            z.step(base(z.obs.x) if n==0 or n>16 else probe(z.obs.x,n-1,i%3,l));z.depth();r.append(rec(z));y.append(state(z))
            if i>=84 and n in (16,21,26):
                for a in range(4):
                    rr=finish(z.fork(),r.copy(),l,a,fn=lambda q:action(q.obs.x,q.k-k-n-1,a,l,c['v']))
                    out[f'r{ix}_{n-16}_{a}']=rr
        out['x'+str(ix)]=np.array(y)
    if i<84:
        with np.load(D/f'extra/seek{i}.npz') as q:
            for j in ('x0','x1'):assert np.array_equal(out[j][:17],q[j])
    np.savez_compressed(F/f'{i}.npz',**out)
def encoding(x,leg,n,mode):
    x=x[:17+n];foot=np.eye(4)[leg];h=x[:,:53] if mode=='prop' else x[:,53:89] if mode=='touch' else x
    # Intervention history summary plus latest 5 frames. No material labels in inputs.
    return np.r_[foot,h[:17].mean(0),h[-5:].mean(0),h[-5:].std(0),h[-1]]
def evaluate():
    x=[];L=[];ids=[];Y=[];same=[]
    for i in range(108):
        with np.load(F/f'{i}.npz') as z:
            same.append(int(np.array_equal(z['x0'][:17],z['x1'][:17])))
            c=json.loads(str(z['c']))
            for j in (0,1):
                x.append(z['x'+str(j)]);L.append(int(z['l']));ids.append(j)
                if i>=84:Y.append([[stats(z[f'r{j}_{n}_{a}'],c['v'])['ok'] for a in range(4)] for n in (0,5,10)])
    y=np.array(Y);ids=np.array(ids);results=[];a=[];subset=np.repeat(np.array(same[84:],bool),2);print('same',subset.sum())
    for j,n in enumerate((0,5,10)):
        for m in ('prop','touch','full'):
            A=np.array([encoding(h,l,n,m) for h,l in zip(x,L)])
            u=KRR(A[:168],ids[:168])(A[168:]);choice=(u>=.5).astype(int)
            for k,p in enumerate(u):
                a.append(dict(id=84+k//2,owner=k%2,lag=n,mode=m,same=subset[k],score=p,truth=''.join(map(str,y[k,j]))))
            for flag,q in [('all',np.ones(48,bool)),('same',subset)]:
                T=y[q,j];guess=choice[q];label=ids[168:][q];plan79=T[np.arange(len(T)),3*guess];B=((u[q].clip(0,1)-label)**2).mean()
                results.append(dict(mode=m,lag=n,pairs=flag,n=len(T),correct=(guess==label).sum(),brier=B,rule=plan79.sum(),keep=T[:,0].sum(),combo=T[:,3].sum(),comp=T[:,2].sum(),slow=T[:,1].sum(),oracle=T.max(1).sum(),truthrule=T[np.arange(len(T)),3*label].sum()))
    table(D/'transfer.csv',results);table(D/'transfer_raw.csv',a)
    print([r for r in results if r['mode']=='full'])
if __name__=='__main__':
    if sys.argv[1]=='eval':evaluate()
    else:
        for i in range(int(sys.argv[1]),108,2):replay(i)
