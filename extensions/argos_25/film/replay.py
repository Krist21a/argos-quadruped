"""Diagnostic development replay. No test or frozen files are generated here."""
from pathlib import Path
import json,sys,copy
D0=Path(__file__).resolve().parent
sys.path.insert(0,str(D0.parent/'src'))
from branches25 import Sim,plan,BR,rec,base,action,target,probe,state,np,stats
c=next(c for c in plan('dev') if c['key']=='dev_1_6')
path=D0/'physical';path.mkdir(exist_ok=True)
s=Sim(c).warm();s.ref=s.d.xpos[s.ids].copy()
h=[];x=[];frames=[]
for k in range(161):
    if k==145:leg=target(x)
    u=base(s.obs.x) if k<145 else probe(s.obs.x,k-145,1,leg)
    s.step(u);h.append(rec(s));frames.append(s.frame())
    if (s.k%5==0 if k<145 else (k-145)%5==0):s.depth()
    x.append(state(s))
assert not s.fall
ref=np.load(BR/(c['key']+'.npz'))
np.testing.assert_array_equal(np.array(x,'f'),ref['x1'])
def encode(a):
    # Causal 0.6 s history, 3 coarse bins. No fault labels or future states.
    hist=a[-60:].reshape(3,20,-1)
    return np.r_[hist.mean(1).ravel(),hist.std(1).ravel()]
def targets(z):
    return [[1-stats(z[f'r1{i}'],v)['ok'],z[f'r1{i}'][-1,0],np.max(z[f'r1{i}'][:,3])] for i in range(4)]
train=[];labels=[];keys=[]
for conf in plan('train'):
    v=conf['v'];file=BR/(conf['key']+'.npz')
    if not file.exists():raise FileNotFoundError(file)
    with np.load(file) as z:
        if len(z['x1'])<161:continue
        train.append(encode(z['x1']));labels.append(targets(z));keys.append(conf['key'])
xarr=np.asarray(train);d=np.square((xarr-encode(ref['x1']))/np.maximum(.02,xarr.std(0))).mean(1)
w=np.exp(-.5*(d-d.min())/.42**2);w/=w.sum()
report=dict(case=c,key=keys,weights=w.tolist(),predicted=np.einsum('i,ijk->jk',w,np.array(labels)).tolist(),actual=[],leg=int(leg))
for i in range(4):
    f=s.fork();r=h.copy();out=frames.copy()
    while f.k<650 and not f.fall:
        f.step(*action(f.obs.x,f.k-161,i,leg,c['v']));r.append(rec(f));out.append(f.frame())
    T=np.array(r,dtype='f')
    np.testing.assert_array_equal(T,ref[f'r1{i}'])
    report['actual'].append(stats(T,c['v']))
    np.savez_compressed(path/f'arm{i}.npz',metadata=json.dumps(dict(**c,objects=s.info,kind=s.kind)),**{k:np.array([a[k] for a in out]) for k in out[0]})
print(report['predicted'],report['actual'],flush=True)
(path/'dev.json').write_text(json.dumps(report,default=float,indent=2))

