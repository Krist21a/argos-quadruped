"""Post-hoc boundary search, distinct from the 18-pair grid and both held-out sets."""
from provenance25 import *
def search(i):
    rng=np.random.default_rng(92231+i);b=i%3
    c=case(1,[1],91000+i,v=rng.uniform(.39,.73),shift=int(rng.integers(41)),start=rng.uniform(.58,.70),mu=rng.uniform(.035,.12),load=rng.uniform(0,1),push=float(rng.choice([-80,0,80])),push_at=200)
    z=Sim(c).warm();z.ref=z.d.xpos[z.ids].copy();h=[]
    while z.k<230:
        t=z.fork();z.step(base(z.obs.x))
        if z.hit.sum()>1:break
        h.append(rec(z))
    assert not z.fall and z.hit.sum()>1
    k=t.k;l=int(z.hit.argmax());p=t.fork();wet=p.m.geom('wet').id;p.m.geom_friction[wet,0]=.76
    for gid,(leg,j) in p.mapping.items():
        if leg!=l:continue
        for field in ('friction','solref','solimp','solmix','condim'):
            arr=getattr(p.m,'geom_'+field);arr[gid]=arr[wet]
        p.m.geom_priority[gid]=4;p.m.geom_friction[gid,0]=c['mu']
    bank=dict(config=json.dumps(c),l=l,b=b);pool=[]
    for ix,z in enumerate([t,p]):
        r=h.copy();y=[]
        for n in range(17):
            z.step(base(z.obs.x) if n==0 else probe(z.obs.x,n-1,b,l));z.depth();r.append(rec(z));y.append(state(z))
        bank[f'x{ix}']=np.array(y);pool.append((z,r))
    eq=np.array_equal(bank['x0'],bank['x1']);sets=[[],[]]
    if eq:
        for ix,(z,r) in enumerate(pool):
            for a in range(4):
                rr=finish(z.fork(),r.copy(),l,a,fn=lambda q:action(q.obs.x,q.k-k-17,a,l,c['v']))
                bank[f'r{ix}{a}']=rr;sets[ix].append(stats(rr,c['v'])['ok'])
    np.savez_compressed(OUT/f'seek{i}.npz',**bank)
    x,y=sets
    return dict(id=i,probe=b,v=c['v'],mu=c['mu'],on=k,leg=l,equal=int(eq),ground=''.join(map(str,x)),pad=''.join(map(str,y)),disjoint=int(any(x) and any(y) and not any(a*d for a,d in zip(x,y))))
if __name__=='__main__':
    result=[];j=int(sys.argv[1])
    for i in range(j,84,2):
        a=search(i);result.append(a);table(D/f'seek{j}.csv',result)
        if a['disjoint']:print(a,flush=True)
