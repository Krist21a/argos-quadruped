"""Paired interventions with identical observations before transfer. Extra search, not confirmation."""
from provenance25 import *
def search(i):
    c=case(1,[1],8750+i,v=.41+.047*(i%9),shift=i*13%41,start=.59+.045*(i//9),mu=[.042,.081,.121][i//6],load=.25*(i%3))
    with np.load(OUT/f'pair{i}.npz') as z:k=int(z['first']);l=int(z['leg'])
    t,h,x=start(c,until=k);p=t.fork()
    wet=p.m.geom('wet').id;p.m.geom_friction[wet,0]=.76
    for gid,(leg,j) in p.mapping.items():
        if leg==l:
            for field in ('friction','solref','solimp','solmix','condim'):
                arr=getattr(p.m,'geom_'+field);arr[gid]=arr[wet]
            p.m.geom_priority[gid]=4;p.m.geom_friction[gid,0]=c['mu']
    log={};rows=[]
    for b in range(3):
        pool=[]
        for ix,z in enumerate([t.fork(),p.fork()]):
            r=h.copy();y=[]
            for n in range(17):
                if z.fall:break
                z.step(base(z.obs.x) if n==0 else probe(z.obs.x,n-1,b,l));z.depth();r.append(rec(z));y.append(state(z))
            log[f'obs{ix}{b}']=np.array(y)
            pool.append((z,r))
        a1=log[f'obs0{b}'];a2=log[f'obs1{b}'];eq=np.array_equal(a1,a2) and len(a1)==17
        for a in range(4):
            successes=[];st=[]
            with np.load(OUT/f'pair{i}.npz') as bank:
                for ix in (0,1):
                    rr=bank[f'r{ix}{b}{a}'];st.append(stats(rr,c['v'])['ok'])
                    assert np.array_equal(rr[k:k+17],np.array(pool[ix][1][k:k+17],'f'))
            rows.append(dict(id=i,probe=b,act=a,equal=int(eq),ground=st[0],pad=st[1]))
    np.savez_compressed(OUT/f'obs{i}.npz',**log)
    return rows
if __name__=='__main__':
    data=[];summary=[]
    for i in range(18):
        z=search(i);data+=z
        for k in range(3):
            a=z[k*4:k*4+4];x=[q['ground'] for q in a];y=[q['pad'] for q in a]
            summary.append(dict(id=i,probe=k,equal=a[0]['equal'],ground=''.join(map(str,x)),pad=''.join(map(str,y)),mismatch=sum(v!=w for v,w in zip(x,y)),disjoint=int(any(x) and any(y) and not any(v*w for v,w in zip(x,y)))))
    table(D/'equal_raw.csv',data);table(D/'equal.csv',summary)
    print('equal prefixes',sum(q['equal'] for q in summary),'mismatched outcomes',sum(q['equal']*q['mismatch'] for q in summary),'disjoint',[q for q in summary if q['equal']*q['disjoint']])
