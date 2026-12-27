"""A two-stage controller. Every online function accepts observations only."""
import numpy as np
from .common import ROOT, CHANNELS, class_target, physical_y

def features(h):
    """Causal, leg-relative sensor features. No fault ID or simulator state is an input."""
    h=np.asarray(h,dtype=float)
    if h.ndim!=3 or h.shape[1:]!=(32,32) or not np.isfinite(h).all():raise ValueError('need [N,32,32] valid history')
    n=len(h)
    leg=np.rint(h[:,-1,31]).astype(int)
    if not ((leg>=0)&(leg<4)).all():raise ValueError('invalid public alarm leg')
    order=leg[:,None]^np.arange(4)
    q=h[:,:,8:16].reshape(n,32,4,2)
    v=h[:,:,16:24].reshape(n,32,4,2)
    q=np.take_along_axis(q,order[:,None,:,None],axis=2)
    v=np.take_along_axis(v,order[:,None,:,None],axis=2)
    force=np.take_along_axis(h[:,:,24:28],order[:,None,:],axis=2)
    foot_speed=h[:,:,6,None]+v[:,:,:,0]+h[:,:,3,None]*(q[:,:,:,1]-.272)
    weighted_slip=np.abs(foot_speed)*np.clip(force/25.,0,1)
    alarm=np.concatenate([q[:,:,0],v[:,:,0],force[:,:,:1],foot_speed[:,:,:1],weighted_slip[:,:,:1]],axis=2)
    orient=(1-2*(leg%2))[:,None]
    body=h[:,:,:7].copy()
    body[:,:,0]*=orient;body[:,:,2]*=orient
    # The reported phase belongs to front-left. Align it to the nominated leg.
    phase=h[:,-1,29:31]*np.where((leg==1)|(leg==2),-1.,1.)[:,None]
    support=np.concatenate([q[:, :,1:].reshape(n,32,6),v[:,:,1:].reshape(n,32,6),force[:,:,1:],weighted_slip[:,:,1:]],axis=2)
    def summaries(a):
        return np.concatenate([a[:,-1],a[:,-5:].mean(1),a[:,-10:-5].mean(1),
            a[:,-5:].std(1),a[:,-16:].mean(1)-a[:,:16].mean(1)],axis=1)
    return np.concatenate([summaries(alarm),summaries(body),summaries(support),
        alarm[:,-10:].reshape(n,-1),body[:,-5:].reshape(n,-1),weighted_slip[:,-5:].sum(1),
        np.column_stack((h[:,-1,28],phase,h[:,-1,7]-h[:,-6,7],leg>=2))],axis=1)

def kernel(z,b):
    d=z.shape[1]
    c=(z@b.T)/d
    dist=np.maximum(0.,np.mean(z*z,axis=1)[:,None]+np.mean(b*b,axis=1)[None,:]-2*c)
    return .48*np.exp(-.65*dist)+.27*np.exp(-2.5*dist)+.25*c

def fit_kernel(x,y,alpha=.075):
    mean=x.mean(0);std=np.maximum(x.std(0),1e-5)
    z=np.clip((x-mean)/std,-5.,5.)
    g=kernel(z,z)
    bias=y.mean(0)
    w=np.linalg.solve(g+alpha*np.eye(len(x)),y-bias)
    return dict(mean=mean,std=std,z=z,bias=bias,w=w)

def apply_kernel(k,x):
    z=np.clip((x-k['mean'])/k['std'],-5.,5.)
    return kernel(z,k['z'])@k['w']+k['bias']

def history(data,stage):
    return data['pre_history'] if stage==0 else data['probe_history'][:,stage]

def fit_head(data,stage):
    n=len(data['pre_history'])
    a=12 if stage==0 else 4
    target=class_target(data)
    def plan(y):
        return (y if stage==0 else y[:,stage]).reshape(n,a,-1)
    expected=plan(physical_y(data)).reshape(n,a)
    success=plan(data['success']).reshape(n,a)
    future=plan(np.take(data['future'],CHANNELS,axis=-1)).copy().reshape(n,a,4,len(CHANNELS))
    # x_est is a displacement relative to the original decision in all three heads.
    future[:,:,:,5]-=data['pre_history'][:,-1,7,None,None]
    valid=plan(data['future_valid']).reshape(n,a,4)
    # In the event of early termination do not treat terminal padding as a later sensor label.
    mean=np.where(valid[:,:,:,None],future,0.).sum(0)/np.maximum(1.,valid.sum(0))[:,:,None]
    future=np.where(valid[:,:,:,None],future,mean)
    y=np.column_stack([target,success,expected,future.reshape(n,-1)])
    params=fit_kernel(features(history(data,stage)),y)
    prior=(target.T@expected)/np.maximum(1.,target.sum(0)[:,None])
    params.update(stage=np.array(stage),actions=np.array(a),prior=prior)
    return params

def emit(params,h):
    y=apply_kernel(params,features(h))
    n=len(y);a=int(params['actions'])
    belief=np.maximum(.001,y[:,:4]);belief/=belief.sum(1,keepdims=True)
    risk=np.clip(y[:,4:4+a],0.,1.)
    value=y[:,4+a:4+2*a]
    future=y[:,4+2*a:].reshape(n,a,4,len(CHANNELS))
    rx=future[:,:,-1,5]/np.maximum(.1,h[:,-1,28,None])
    tilt=np.sqrt(np.square(future[:,:,:,:2]).sum(3)).max(2)
    # Limited, inspectable trajectory contribution to planning. Predicted displacement is
    # normalized by desired speed; orientation instability decreases the decision score.
    motion=.045*np.tanh((rx-.90)/.10)-.025*np.tanh(tilt/.15)
    fused=.8*value+.2*(belief@params['prior'])
    return dict(belief=belief,success=risk,value=value,future=future,
                ranked=fused+motion,no_rollout=fused,no_body=value+motion)

def fit_heads(data):
    return [fit_head(data,p) for p in range(3)]

def gate_training(data,folds=4):
    group=np.unique(data['family'])
    assignment=np.random.default_rng(1941).permutation(group)
    n=len(data['family'])
    scores=physical_y(data);labels=np.empty((n,2));a=np.empty((n,2),int);which=np.full(n,-1)
    for j in range(folds):
        val=np.isin(data['family'],assignment[j::folds])
        tr={k:v[~val] for k,v in data.items()}
        which[val]=j
        for b,p in enumerate((0,2)):
            head=fit_head(tr,p)
            q=emit(head,history(data,p)[val])['ranked'][:,:4]
            a[val,b]=np.argmax(q,axis=1)
            labels[val,b]=scores[val,p,a[val,b]]
    assert (which>=0).all()
    # Initial gate never sees a post-probe reading. Training labels are realized rewards
    # of a policy estimated without any condition from the evaluated physical family.
    return fit_kernel(features(data['pre_history']),labels,alpha=.27),labels,a,which

class Policy:
    def __init__(self,heads,gate,margin):
        self.heads=heads;self.gate=gate;self.margin=float(margin)
    def before(self,h):
        """Online phase 1. Decide whether to probe and precommit the masked control."""
        initial=emit(self.heads[0],h)
        gate=apply_kernel(self.gate,features(h))
        initial['values']=gate
        initial['probe']=gate[:,1]-gate[:,0]>self.margin
        initial['precommit']=initial['ranked'].reshape(len(h),3,4).argmax(2)
        return initial
    def after(self,h,stage):
        """Online phase 2. Call only after physically completing wait or probe."""
        if stage not in (1,2):raise ValueError('need wait=1 or probe=2')
        return emit(self.heads[stage],h)
    def save(self,path):
        arrays={'margin':np.asarray(self.margin)}
        for i,p in enumerate([*self.heads,self.gate]):
            arrays.update({f'{i}_{k}':v for k,v in p.items()})
        with open(path,'wb') as w:np.savez_compressed(w,**arrays)

def load(path=None):
    with np.load(path or ROOT/'policy.npz',allow_pickle=False) as f:
        params=[{k[2:]:f[k] for k in f.files if k.startswith(f'{i}_')} for i in range(4)]
        return Policy(params[:3],params[3],f['margin'])

def run_offline(policy,data):
    """Batch replay equivalent of choosing before acquisition, then consulting the chosen row."""
    pre=policy.before(data['pre_history'])
    wait=policy.after(data['probe_history'][:,1],1)
    probe=policy.after(data['probe_history'][:,2],2)
    return pre,wait,probe

def decision_table(pred):
    """No physical outcomes or condition labels are accepted here."""
    pre,wait,probe=pred
    n=len(pre['probe']);use=pre['probe'];z=np.zeros(n,int)
    p=np.where(use,2,0);ii=np.arange(n)
    now,blind_wait,blind_probe=pre['precommit'].T
    wt=wait['ranked'].argmax(1);pr=probe['ranked'].argmax(1)
    out={'nominal':(z,z),'immediate':(z,now),
         'wait':(z+1,wt),'wait_masked':(z+1,blind_wait),
         'probe':(z+2,pr),'probe_masked':(z+2,blind_probe),
         'active':(p,np.where(use,pr,now)),'active_masked':(p,pre['precommit'][ii,p])}
    for key in ('no_body','no_rollout'):
        out[key]=(p,np.where(use,probe[key].argmax(1),pre[key][:,:4].argmax(1)))
    # Plan before any acquisition. An action-agnostic mean ties all 12 options; nominal
    # resolves those ties. These are alternative finite-action planners.
    full=pre['ranked'].argmax(1)
    out['open_plan']=(full//4,full%4)
    return out
