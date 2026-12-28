"""Independent M2/M3 scoring and primary KRR; imports no 2.5 plant, training or evaluation code."""
from pathlib import Path
import os,sys,hashlib,json,csv,itertools
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np
A=Path(__file__).resolve().parent;E=A.parent;U=E/'data'
def js(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rec(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(p,data):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def check(z,c):
    assert z.shape[1]==78 and len(z)<=650 and np.isfinite(z).all()
    stop=bool(z[-1,4]);assert stop or len(z)==650
    assert not z[:-1,4].any() and not z[:-1,5].any()
    assert not np.any((z[:,2]<.17)&(z[:,4]==0))
    assert not np.any((z[:,5]>0)&(z[:,4]==0))
    assert np.min(z[:,7:27])>=0 and np.min(z[:,63:67])>=0
    assert np.max(z[:,63:67]-z[:,23:27])<1e-3
    assert np.min(np.diff(z[:,6]),initial=0.)>=-1e-4
    # Triangle inequality for norm of force-weighted tangential vectors.
    assert np.max(np.abs(z[:,11:15]-z[:,19:23])-z[:,7:11])<1e-4
    assert np.max(z[:,7:11]-z[:,11:15]-z[:,19:23])<1e-4
    r=z.astype(float);v=c['v'];dx=r[-1,0]-r[0,0];last=r[-1,0]-r[-100:,0][0]
    task=len(r)==650 and not stop and dx>=3*v and abs(r[-1,1])<=1
    ok=task and max(r[-100:,3])<=25 and last>=.2*v
    return dict(ok=int(ok),stop=int(stop),collision=int(z[-1,5]>0),fall=int(stop and not z[-1,5]),task=int(task),time=len(z)/100,dx=dx,last=last,lat=abs(r[-1,1]),
        slip=r[:,7:11].sum()/100,moving=r[:,11:15].sum()/100,center=r[:,15:19].sum()/100,world=r[:,19:23].sum()/100,
        peakN=r[:,23:27].max(),compression=r[:,[53,56,59,62]].max(),dynN=r[:,63:67].max(),work=r[-1,6],disp=r[:,67].max(),
        dynamic_frames=int(np.any(r[:,63:67]>0,axis=1).sum()),stop36=int(r[:360,4].max()),stop5=int(r[:500,4].max()),tailpeak=max(r[-100:,3]),
        # Sensitivity to a literal 1.00 s displacement rather than 100 logged samples.
        literal_ok=int(task and max(r[-100:,3])<=25 and r[-1,0]-r[-101,0]>=.2*v))
def encode(x,l,mask):
    u=x.astype(float)
    if mask and len(u)>145:u[145:,53:89]=x[129:129+len(u)-145,53:89]
    return np.concatenate([y for h in [10,38,86] for y in (u[-h:].mean(0),np.std(u[-h:],axis=0))]+[np.eye(4)[l]])
def features(cases,groups):
    out=[];fx=[];mx=[];labels=[];flag=[]
    for c in cases:
        path=U/'branches'/(c['key']+'.npz')
        with np.load(path) as z:
            x=z['x1'];l=int(z['leg'])
            assert np.array_equal(x[:145],z['x0'][:145]) and np.array_equal(x[:145],z['x2'][:145])
            xx=x[:145][-40:].astype(float);kp=np.tile([40,55,55],4)
            e=.25*xx[:,36:48]-xx[:,12:24]-40*xx[:,24:36]/kp
            assert l==int(np.argmax(np.sum(e.reshape(-1,4,3)**2,axis=(0,2))))
            fx.append(encode(x,l,False));mx.append(encode(x,l,True));flag.append(int(len(x)==161 and not z['r10'][:161,4].any()))
            ys=[]
            for p,g in enumerate(groups):
                ref=z[g+'0'][:161]
                for a in range(4):
                    ar=z[g+str(a)];assert np.array_equal(ar[:161],ref)
                    if g.startswith('r'):assert np.array_equal(ar[:145],z['r00'][:145])
                    q=check(ar,c)
                    if g=='r1':ys.append(q['ok'])
                    out.append(dict(key=c['key'],probe=int(g[-1]) if g.startswith('r') else p,action=a,terrain=c['terrain'],**q))
            labels.append(ys)
    return out,[np.array(fx),np.array(mx)],np.array(labels),np.array(flag)
def fit_predict(train,y,test):
    mean=train.mean(0);sd=np.maximum(.01,train.std(0))
    tr=(train-mean)/sd;te=(test-mean)/sd
    def kernel(a):return np.stack([np.exp(-.4*np.mean((tr-q)**2,axis=1)) for q in a])
    # Cholesky solver independently fitted on four success columns only.
    L=np.linalg.cholesky(kernel(tr)+np.eye(len(tr))*.2)
    w=np.linalg.solve(L.T,np.linalg.solve(L,y-y.mean(0)))
    return y.mean(0)+kernel(te)@w
def pair(diff):
    b=diff.reshape(-1,8).mean(1);n=len(b)
    q=np.random.default_rng(25).choice(b,(5000,n)).mean(1)
    lo,hi=np.percentile(q,[2.5,97.5])
    p=np.mean([abs(np.dot(v,b))>=abs(sum(b))-1e-9 for v in itertools.product([1,-1],repeat=n)])
    return dict(delta=float(b.mean()),lo=float(lo),hi=float(hi),p=float(p),blocks=n,block_delta=b.tolist())
def main():
    for key,h in js(E/'lock.json')['sha256'].items():assert hashlib.sha256((E/key).read_bytes()).hexdigest()==h,key
    split={k:js(U/(k+'.json')) for k in ['train','dev','M2','M3']}
    assert len({j['seed'] for a in split.values() for j in a})==sum(map(len,split.values()))
    assert len({j['v'] for a in split.values() for j in a})==sum(len({j['v'] for j in a}) for a in split.values())
    _,tx,ty,_=features(split['train'],['r1'])
    result={}
    for k in ['M2','M3']:
        if not all((U/'branches'/(r['key']+'.npz')).exists() for r in split[k]):continue
        a,x,y,f=features(split[k],['r0','r1','r2','A','B'])
        write(A/(k+'_branches.csv'),a)
        pred=[fit_predict(tx[i],ty,x[i]) for i in (0,1)]
        p,r=[q.argmax(1) for q in pred];n=len(p);i=np.arange(n);a1=y[i,p];a0=y[i,r]
        assert np.all(a1<=f) and np.all(a0<=f)
        decisions=[dict(key=c['key'],eligible=f[j],F=p[j],mask=r[j],F_ok=a1[j],mask_ok=a0[j],**{f'full_{v}':pred[0][j,v] for v in range(4)},**{f'mask_{v}':pred[1][j,v] for v in range(4)}) for j,c in enumerate(split[k])]
        write(A/(k+'_decision.csv'),decisions)
        metrics=dict(n=n,eligible=int(f.sum()),full=int(a1.sum()),mask=int(a0.sum()),changed=int(((p!=r)&(f>0)).sum()),
            win=int((a1>a0).sum()),loss=int((a1<a0).sum()),raw_branches=len(a),dynamic=int(sum(v['dynamic_frames']>0 for v in a)),
            literal_delta=int(sum(v['ok']!=v['literal_ok'] for v in a)),**pair(a1-a0))
        if (U/(k+'_episodes.csv')).exists():
            main={(q['key'],q['method']):q for q in rec(U/(k+'_episodes.csv'))}
            for v in decisions:
                for mode in ['F','mask']:
                    q=main[v['key'],mode]
                    assert int(q['action'])==v[mode] and int(q['ok'])==v[mode+'_ok']
            ref={(v['key'],int(v['probe']),int(v['action'])):v for v in rec(U/(k+'_cases.csv'))}
            maxerr=0.
            for v in a:
                t=ref[v['key'],v['probe'],v['action']]
                for m in ['ok','fall','collision','task','stop36','stop5']:assert v[m]==int(t[m])
                for m in ['slip','moving','center','world','dynN','peakN','work','compression','last','dx']:
                    err=abs(float(t[m])-v[m]);maxerr=max(maxerr,err);assert err<.0002,(v['key'],m,err)
            pred_ref=np.load(U/(k+'_pred.npz'))
            metrics['max_forecast_error']=float(max(np.max(abs(pred_ref[t][:,:,-1,0]-q)) for t,q in zip(['F1','mask1'],pred)))
            assert metrics['max_forecast_error']<1e-7
            metrics['max_derived_error']=float(maxerr);metrics['decision_rows_verified']=2*len(decisions)
            metrics['all_branches_verified']=len(a)
        result[k]=metrics;print(k,metrics,flush=True)
    if result:(A/'primary25.json').write_text(json.dumps(result,indent=2),encoding='utf8')
if __name__=='__main__':main()
