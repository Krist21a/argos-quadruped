"""Continuation of the post-hoc 79 witness. Neither M2 nor M3."""
from provenance25 import *
with np.load(OUT/'seek79.npz') as z:c=json.loads(str(z['config']));l=int(z['l'])
def replay(seed,dt=.001):
    # Same realized state on both sides at 1.78; intervention changes only the material owner.
    v=dict(c,dt=dt)
    t,h,x=start(v,until=178)
    if seed:
        # Shared measurement perturbation after the fork, independent across draws
        noise=t.noise.copy();noise[179:]=np.random.default_rng(91300+seed).normal(size=noise[179:].shape);t.noise=noise
    p=t.fork();wet=p.m.geom('wet').id;p.m.geom_friction[wet,0]=.76
    for gid,(leg,j) in p.mapping.items():
        if leg!=l:continue
        for field in ('friction','solref','solimp','solmix','condim'):
            arr=getattr(p.m,'geom_'+field);arr[gid]=arr[wet]
        p.m.geom_priority[gid]=4;p.m.geom_friction[gid,0]=c['mu']
    rows=[];log={};obs=[];lags=[0,1,2,3,4,5,10,20,40] if not seed and dt==.001 else [0,5]
    for ix,z in enumerate([t,p]):
        r=h.copy();y=[]
        for n in range(17+max(lags)):
            z.step(base(z.obs.x) if n==0 or n>16 else probe(z.obs.x,n-1,1,l));z.depth();r.append(rec(z));y.append(state(z))
            delay=n-16
            if delay not in lags:continue
            for a in range(4):
                rr=finish(z.fork(),r.copy(),l,a,end=1000,fn=lambda q:action(q.obs.x,q.k-195-delay,a,l,c['v']))
                log[f'r{ix}_{delay}_{a}']=rr
                if not seed and dt==.001 and not delay:
                    with np.load(OUT/'seek79.npz') as bank:assert np.array_equal(rr[:650],bank[f'r{ix}{a}'])
                # Copied 6.50 s rule and proportionally extended progress tests, diagnostic only
                vals=[stats(rr,c['v'],end) for end in (650,800,1000)]
                rows.append(dict(seed=seed,dt=dt,owner=ix,lag=delay,action=a,ok65=vals[0]['ok'],ok80=vals[1]['ok'],ok100=vals[2]['ok'],end=vals[-1]['time'],stop=vals[-1]['stop'],lat=vals[-1]['lat']))
        obs.append(np.array(y))
    diff=np.abs(obs[0]-obs[1]);log['diff']=diff
    for row in rows:row.update(premax=diff[:17].max(),atchoice=diff[row['lag']+16].max())
    np.savez_compressed(OUT/f"response79_{seed}_{dt}.npz",**log)
    return rows
if __name__=='__main__':
    j=int(sys.argv[1]);data=[]
    for seed in range(j,13,2):
        data.extend(replay(seed));table(D/f'delay{j}.csv',data)
    data.extend(replay(0,[.0005,.002][j]));table(D/f'delay{j}.csv',data)
