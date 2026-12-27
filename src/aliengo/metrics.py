"""Frozen paired statistics. The observational unit is one complete command-speed block."""
from itertools import product
from collections import defaultdict
import numpy as np
from supervisory import cost
def summarize(cases):
    n=len(cases);rg=np.asarray([c['regret'] for c in cases])
    return dict(n=n,hits=sum(r['hit'] for r in cases),within_005=int((rg<=.05).sum()),
                falls=sum(r['fall'] for r in cases),avoidable_falls=sum(r['avoidable'] for r in cases),
                mean_cost=float(np.mean([c['cost'] for c in cases])),mean_regret=float(rg.mean()),
                median_regret=float(np.median(rg)),worst=float(rg.max()),
                upper_quarter=float(np.sort(rg)[-int(np.ceil(n/4)):].mean()))
def compare(cases,ref):
    a={r['key']:r for r in cases};b={r['key']:r for r in ref}
    assert len(a)==len(b)==len(cases)==len(ref) and a.keys()==b.keys()
    delta=defaultdict(list);obs=[]
    for key in a:
        d=a[key]['regret']-b[key]['regret']
        delta[a[key]['block']].append(d);obs.append(d)
    assert len(set(len(v) for v in delta.values()))==1
    z=np.array([np.mean(delta[k]) for k in sorted(delta)])
    obs=np.array(obs)
    n=len(z);mean=z.mean()
    rng=np.random.default_rng(130723)
    lo,hi=np.percentile(z[rng.integers(n,size=(20000,n))].mean(1),[2.5,97.5])
    signs=np.array(list(product([-1.,1.],repeat=n)))
    p=float(np.mean(abs((signs*z).mean(1))>=abs(mean)-1e-12))
    return dict(n=len(cases),blocks=n,delta=float(mean),low=float(lo),high=float(hi),p=p,
                wins=int((obs< -1e-9).sum()),losses=int((obs>1e-9).sum()),ties=int((abs(obs)<=1e-9).sum()))
def risk(rows):
    f=np.array([r['fall'] for r in rows],float);p=np.array([r['pfall'] for r in rows],float).clip(0,1)
    keys=[r['key'] for r in rows]
    by=defaultdict(list)
    for i,k in enumerate(keys):by[k].append(i)
    top=np.zeros_like(f,dtype=bool)
    for idxs in by.values():
        assert len(idxs)==4
        top[idxs[np.argmax(p[idxs])]]=True
    threshold=p>=.2
    def ratio(x,d):return float(x/d) if d else None
    def check(t,s):
        hit=int(f[t].sum())
        return {s+name:val for name,val in dict(alerts=int(t.sum()),found=hit,missed=int(f.sum())-hit,precision=ratio(hit,t.sum()),recall=ratio(hit,f.sum())).items()}
    ordered=np.argsort(-p,kind='stable')
    s=f[ordered]
    # Group equal scores before integrating the precision-recall staircase.
    ends=np.flatnonzero(np.r_[np.diff(p[ordered])!=0.,True])
    tp=np.cumsum(s)[ends]
    ap=ratio((np.diff(np.r_[0,tp])*(tp/(ends+1))).sum(),f.sum())
    return dict(n=len(rows),events=int(f.sum()),brier=float(np.mean((p-f)**2)),average_precision=ap,
                **check(top,'top_'),**check(threshold,'thresh_'))
def choice(key,block,split,method,action,y):
    last=y[:,-1]
    c=cost(last)
    best=int(np.argmin(c));f=int(last[action,0])
    return dict(key=key,block=block,group=split,method=method,choice=action,best=best,hit=int(action==best),
               cost=float(c[action]),best_cost=float(c[best]),regret=float(c[action]-c[best]),
               fall=f,avoidable=int(f and not last[:,0].all()),peak_deg=float(last[action,1]))
