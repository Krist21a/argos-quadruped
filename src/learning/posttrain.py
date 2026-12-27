"""Equal-update offline recovery policy learning after one fixed physical probe.

A teacher is available only for training: the complete four-branch score table for
that parent. No branch is interpreted as a rollout sampled by a new policy.
"""
import numpy as np
from .common import ROOT,SEEDS,csv_out,physical_y
from .model import features

MODES=('frozen','uniform_all','uniform_failure','boundary','diagnostic')
STEPS=96
BATCH=16

def softmax(x):
    a=np.exp(x-x.max(axis=1,keepdims=True))
    return a/a.sum(1,keepdims=True)

def forward(w,x):
    hidden=np.tanh(x@w[0]+w[1])
    return hidden,softmax(hidden@w[2]+w[3])

def init(d,seed):
    rng=np.random.default_rng(seed)
    return [rng.normal(0.,1/np.sqrt(d),(d,48)),np.zeros(48),
            rng.normal(0.,1/np.sqrt(48),(48,4)),np.zeros(4)]

def optimize(initial,x,target,samples,lr):
    w=[a.copy() for a in initial]
    m=[np.zeros_like(a) for a in w];v=[np.zeros_like(a) for a in w]
    losses=[]
    for t,b in enumerate(samples,1):
        h,p=forward(w,x[b])
        losses.append(-np.sum(target[b]*np.log(p+1.e-12))/len(b))
        e=(p-target[b])/len(b)
        de=(e@w[2].T)*(1.-h**2)
        grads=[x[b].T@de,de.sum(0),h.T@e,e.sum(0)]
        for j,g in enumerate(grads):
            m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g*g
            w[j]-=lr*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1.e-8)
    return w,np.array(losses)

def train_post(data):
    group=data['family'];ids=data['parent_id']
    families=np.unique(group)
    reserve=np.random.default_rng(5462).permutation(families)[:max(1,len(families)//3)]
    base=np.isin(group,reserve);pool=~base
    raw=features(data['probe_history'][:,2])
    mu=raw[base].mean(0);scale=np.maximum(raw[base].std(0),1.e-5)
    x=np.clip((raw-mu)/scale,-4.,4.)
    reward=physical_y(data)[:,2]
    ok=data['success'][:,2].astype(bool)
    teacher=softmax(6.*ok+2.*np.tanh(data['utility'][:,2]))
    value_of_information=np.zeros(len(x));personal_gain=np.zeros(len(x))
    for family in np.unique(group[pool]):
        select=group==family
        r=reward[select]
        best_blind=int(r.mean(0).argmax())
        personal_gain[select]=r.max(1)-r[:,best_blind]
        value_of_information[select]=personal_gain[select].mean()
    archive=dict(mean=mu,scale=scale,parent_id=ids,base=base,teacher=teacher)
    rows=[];mine=[]
    for seed in SEEDS:
        draws=np.random.default_rng(seed+31017).choice(np.flatnonzero(base),size=(128,BATCH))
        baseline,initial_loss=optimize(init(x.shape[1],seed),x,teacher,draws,.0018)
        baseline_choice=forward(baseline,x)[1].argmax(1)
        failure=pool&~ok[np.arange(len(x)),baseline_choice]
        boundary=np.abs(ok.mean(1)-.5)
        weight={
            'uniform_all':pool.astype(float),
            'uniform_failure':failure.astype(float),
            'boundary':failure*np.exp(-7.*boundary),
            'diagnostic':failure*(.025+4*value_of_information+personal_gain)}
        archive[f'{seed}_base_draws']=draws
        archive[f'{seed}_base_loss']=initial_loss
        for mode in MODES:
            key=f'{seed}_{mode}'
            if mode=='frozen':
                w=baseline;loss=initial_loss;reverted=False
            else:
                p=weight[mode].astype(float).copy()
                reverted=not np.any(p>0)
                if reverted:p=pool.astype(float)
                p/=p.sum()
                # Common uniform variates within a seed, transformed by each sampler's CDF.
                samples=np.random.default_rng(seed+8111).choice(len(x),size=(STEPS,BATCH),p=p)
                assert not base[samples].any()
                w,loss=optimize(baseline,x,teacher,samples,.00085)
                archive[key+'_draws']=samples;archive[key+'_loss']=loss
                freq=np.bincount(samples.ravel(),minlength=len(x))
                for i in np.flatnonzero(pool):
                    mine.append(dict(seed=seed,sampler=mode,parent_id=ids[i],frozen_action=baseline_choice[i],
                                     failed=int(failure[i]),n_success=int(ok[i].sum()),family_diagnostic_gap=value_of_information[i],
                                     item_diagnostic_gap=personal_gain[i],probability=p[i],draws=int(freq[i])))
            for j,a in enumerate(w):archive[f'{key}_w{j}']=a
            drift=np.sqrt(sum(float(np.square(a-b).sum()) for a,b in zip(w,baseline)))
            rows.append(dict(seed=seed,method=mode,base_n=int(base.sum()),mining_pool=int(pool.sum()),
                             frozen_failures=int(failure.sum()),updates=0 if mode=='frozen' else STEPS,
                             batch=BATCH,weight_delta_l2=drift,ce_first_8=float(loss[:8].mean()),
                             ce_last_8=float(loss[-8:].mean()),fallback_to_all=reverted))
    csv_out('post_updates.csv',rows);csv_out('training_sampler.csv',mine)
    np.savez_compressed(ROOT/'post.npz',**archive)
    return rows

def infer_post(h):
    raw=features(h)
    with np.load(ROOT/'post.npz',allow_pickle=False) as f:
        x=np.clip((raw-f['mean'])/f['scale'],-4.,4.)
        return {(seed,mode):forward([f[f'{seed}_{mode}_w{j}'] for j in range(4)],x)[1]
            for seed in SEEDS for mode in MODES}
