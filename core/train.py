"""On-policy diagonal Gaussian PPO. Physics worker runs in a separate MuJoCo ABI."""
from pathlib import Path
import sys,os,json,subprocess,time
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import torch,numpy as np
from torch import nn
from torch.distributions import Normal
torch.set_num_threads(1)
R=Path(__file__).resolve().parents[1];D=R/'data'
MJ=os.getenv('MJ_PY',str(R.parent/'02_MuJoCo_BIT/.venv/Scripts/python.exe'))
def mlp(dims):
    seq=[]
    for i,j in zip(dims,dims[1:]):seq.extend([nn.Linear(i,j),nn.ELU()])
    return nn.Sequential(*seq[:-1])
def sample(mode):
    cases=json.loads((D/'train.json').read_text())
    if mode=='uniform':return np.ones(len(cases))/len(cases)
    w=[]
    for c in cases:
        with np.load(D/'branches'/(c['key']+'.npz')) as z:
            h=z['r00'];fails=np.array([z[f'r0{j}'][-1,14] for j in range(4)])
            if mode=='failure':score=h[-1,14]
            elif mode=='risk':score=fails.mean()
            elif mode=='diagnosis':score=float(z['leg']==c['leg'] and c['gain']<1)
            else:score=float(fails.min()<fails.max())
            w.append(.25+score)
    return np.array(w)/sum(w)
def fit(kind,mode,seed,worker,iterations):
    path=D/'ppo'/f'{kind}_{mode}_{seed}';path.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    pi=mlp([53,512,256,128,12] if kind=='full' else [85 if kind=='adaptive' else 53,64,32,12])
    if kind=='full':
        with np.load(D/'actor.npz') as z:pi.load_state_dict({k[6:]:torch.from_numpy(z[k]) for k in z.files})
    else:nn.init.zeros_(pi[-1].weight);nn.init.zeros_(pi[-1].bias)
    value=mlp([85,64,32,1])
    opt=torch.optim.Adam([dict(params=pi.parameters(),lr=1e-6 if kind=='full' else 1.8e-4),dict(params=value.parameters(),lr=.001)])
    def export():
        np.savez(path/'policy.npz',**{'actor.'+k:v.numpy() for k,v in pi.state_dict().items()})
    history=[];probs=sample(mode)
    if (path/'last.pt').exists():
        z=torch.load(path/'last.pt',map_location='cpu',weights_only=False)
        pi.load_state_dict(z['actor']);value.load_state_dict(z['critic']);opt.load_state_dict(z['opt']);history=z['history'];torch.set_rng_state(z['rng']);rng.bit_generator.state=z['np_rng']
    export()
    for step in range(len(history),iterations):
        indices=rng.choice(len(probs),6,p=probs).tolist()
        job=dict(cases=indices,path=str(path),kind=kind,seed=seed*1000+step)
        worker.stdin.write(json.dumps(job)+'\n');worker.stdin.flush()
        assert worker.stdout.readline().strip()=='DONE'
        with np.load(path/'rollout.npz') as z:x,n,a,b,old,r,end,fail,scores=[torch.tensor(z[k],dtype=torch.float32) for k in 'x n a b mu r end fail scores'.split()]
        with torch.no_grad():
            logp=Normal(old,.075).log_prob(a).sum(-1)
            v=value(x).flatten();delta=r+.99*(1-fail)*value(n).flatten()-v
            adv=torch.zeros_like(r);g=0.
            for t in reversed(range(len(r))):
                g=delta[t]+.99*.95*(1-end[t])*g;adv[t]=g
            ret=v+adv;adv=(adv-adv.mean())/(adv.std()+1e-7)
        info=[]
        for epoch in range(3):
            for ix in torch.randperm(len(r)).split(256):
                mean=pi(x[ix,:pi[0].in_features])+(0 if kind=='full' else b[ix])
                ratio=(Normal(mean,.075).log_prob(a[ix]).sum(-1)-logp[ix]).exp()
                obj=torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean()
                vf=(value(x[ix]).flatten()-ret[ix]).square().mean()
                loss=-obj+.5*vf+.5*(mean-b[ix]).square().mean()
                opt.zero_grad();loss.backward()
                nn.utils.clip_grad_norm_(list(pi.parameters())+list(value.parameters()),.6);opt.step()
                info.append([obj.item(),vf.item(),(ratio-1-ratio.log()).mean().item(),((ratio-1).abs()>.2).float().mean().item()])
        history.append(dict(step=step+1,cases=indices,steps=len(r),reward=scores.mean().item(),falls=int(fail.sum()),**dict(zip(['objective','value_loss','kl','clip_fraction'],np.mean(info,0).tolist()))))
        export()
        torch.save(dict(actor=pi.state_dict(),critic=value.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),np_rng=rng.bit_generator.state,history=history),path/'tmp.pt')
        (path/'tmp.pt').replace(path/'last.pt')
        (path/'curve.json').write_text(json.dumps(history,indent=2))
        print(path.name,history[-1],flush=True)
if __name__=='__main__':
    with subprocess.Popen([MJ,'-B',str(R/'core/roll.py')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as worker:
        for seed in (17,43):
            for kind,mode in [('residual','uniform'),('full','uniform'),('adaptive','uniform')]+[('adaptive',s) for s in ('failure','risk','diagnosis','counterfactual')]:
                fit(kind,mode,seed,worker,8)
        worker.stdin.close()
