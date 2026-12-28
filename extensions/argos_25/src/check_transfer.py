"""Reader-side check. Rebuild 576 endpoints and fit using Cholesky and numpy only."""
import numpy as np, json, csv, hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[1];D=R/'data'
def csvread(name):return list(csv.DictReader((D/name).open(encoding='utf-8-sig')))
def ok(r,v):
    dx=r[-1,0]-r[0,0]
    return int(len(r)==650 and not r[:,4].any() and r[-100:,3].max()<=25 and dx>=3*v and abs(r[-1,1])<=1 and r[-1,0]-r[-100,0]>=.2*v)
def paired(x):
    z=x.reshape(-1,2).mean(1);rng=np.random.default_rng(42)
    active=z[z!=0];freq={0.:1}
    for v in active:
        t={}
        for k,n in freq.items():
            for d in (v,-v):t[k+d]=t.get(k+d,0)+n
        freq=t
    return dict(d=float(x.mean()),ci=np.percentile(rng.choice(z,(10000,len(z))).mean(1),[2.5,97.5]).tolist(),p=sum(v for k,v in freq.items() if abs(k)>=abs(z.sum()))/sum(freq.values()))
raw=csvread('transfer_raw.csv');Y=[];X=[];legs=[];identical=[]
for i in range(108):
    with np.load(D/'transfer'/f'{i}.npz') as z:
        c=json.loads(str(z['c']));assert c['seed']==91000+i
        for j in (0,1):
            X.append(z[f'x{j}']);legs.append(int(z['l']))
            if i>=84:
                out=[]
                for lag in (0,5,10):
                    a=[z[f'r{j}_{lag}_{k}'] for k in range(4)]
                    assert all(np.array_equal(r[:int(z['k'])+17+lag],a[0][:int(z['k'])+17+lag]) for r in a)
                    out.append([ok(r,c['v']) for r in a])
                Y.append(out);identical.append(np.array_equal(z['x0'][:17],z['x1'][:17]))
Y=np.array(Y);X=np.array(X);owner=np.arange(len(X))%2;target=owner[168:];errors=[];choices={}
for t,lag in enumerate((0,5,10)):
    for mode,idx in [('prop',slice(0,53)),('touch',slice(53,89)),('full',slice(None))]:
        q=X[:,:17+lag,idx];h=np.hstack((np.eye(4)[legs],q[:,:17].mean(1),q[:,-5:].mean(1),q[:,-5:].std(1),q[:,-1]))
        u=h/np.maximum(h[:168].std(0),.01);u-=u.mean(0)
        K=np.exp(-.4*(np.sum(u*u,1)[:,None]+np.sum(u[:168]*u[:168],1)-2*u@u[:168].T)/u.shape[1])
        L=np.linalg.cholesky(K[:168]+.2*np.eye(168));score=.5+K[168:]@np.linalg.solve(L.T,np.linalg.solve(L,owner[:168]-.5))
        a=[b for b in raw if b['mode']==mode and int(b['lag'])==lag];errors.extend(abs(score-np.array([float(b['score']) for b in a])))
        assert all(''.join(map(str,y))==b['truth'] for y,b in zip(Y[:,t],a))
        choices[mode,t]=(score>=.5).astype(int)
assert max(errors)<1e-8
diagnosis=[(choices['touch',i]==target).astype(int) for i in range(3)]
rule=Y[np.arange(48),2,3*choices['touch',2]];assert rule.sum()==39
r=dict(maxerr=max(errors),identical=sum(identical)//2,n=Y.size,diagnosis100_vs_0=paired(diagnosis[2]-diagnosis[0]),rule_vs_fixed100=paired(rule-Y[:,2,2]),touch_vs_prop50=paired(diagnosis[1]-(choices['prop',1]==target).astype(int)))
print(r);(R/'audit/transfer_check.json').write_text(json.dumps(r,indent=2))
