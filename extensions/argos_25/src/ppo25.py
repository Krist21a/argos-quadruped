"""Equal-budget on-policy training with an external CPU MuJoCo worker."""
import sys,os,time,json,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[1];OLD=R.parents[1];D=R/'data'
sys.path.insert(0,str(OLD/'core'))
from train import torch,np,Normal,mlp,nn
def fit(kind,seed,worker):
    p=D/'ppo'/f'{kind}_{seed}';p.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed)
    pi=mlp([53,512,256,128,12] if kind=='full' else [53 if kind=='residual' else 89,64,32,12])
    if kind=='full':
        with np.load(OLD/'data/actor.npz') as z:pi.load_state_dict({k[6:]:torch.from_numpy(z[k]) for k in z.files})
    else:nn.init.zeros_(pi[-1].weight);nn.init.zeros_(pi[-1].bias)
    vf=mlp([pi[0].in_features,64,32,1]);dim=pi[0].in_features
    opt=torch.optim.Adam([dict(params=pi.parameters(),lr=1e-6 if kind=='full' else .00018),dict(params=vf.parameters(),lr=.001)])
    hist=[]
    if (p/'last.pt').exists():
        s=torch.load(p/'last.pt',map_location='cpu',weights_only=True)
        pi.load_state_dict(s['pi']);vf.load_state_dict(s['vf']);opt.load_state_dict(s['opt']);torch.set_rng_state(s['rng']);hist=s['history']
    def save():np.savez(p/'policy.npz',**{'actor.'+k:v.numpy() for k,v in pi.state_dict().items()})
    save()
    for n in range(len(hist),8):
        tic=time.perf_counter()
        worker.stdin.write(json.dumps(dict(path=str(p),kind=kind,seed=seed*1000+n))+'\n');worker.stdin.flush()
        assert worker.stdout.readline().strip()=='DONE'
        with np.load(p/'batch.npz') as z:
            x,nx,u,old,b,r,fall,end,sc=[torch.tensor(z[k],dtype=torch.float32) for k in 'x next u old b reward fall end i'.split()]
        x=x[:,:dim];nx=nx[:,:dim]
        with torch.no_grad():
            v=vf(x).ravel();delta=r+.99*(1-fall)*vf(nx).ravel()-v
            g=0.;adv=torch.zeros_like(r)
            for t in range(len(r)-1,-1,-1):
                g=delta[t]+.99*.95*(1-end[t])*g;adv[t]=g
            returns=v+adv;adv=(adv-adv.mean())/(adv.std()+1e-8)
            logp=Normal(old,.075).log_prob(u).sum(-1)
            err=(pi(x)+(0 if kind=='full' else b)-old).abs().max().item()
            assert err<.0004,err
        kl=[];clips=[];losses=[]
        for _ in range(3):
            for ix in torch.randperm(len(x)).split(256):
                mu=pi(x[ix])+(0 if kind=='full' else b[ix])
                ratio=(Normal(mu,.075).log_prob(u[ix]).sum(-1)-logp[ix]).exp()
                obj=torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean()
                critic=(vf(x[ix]).ravel()-returns[ix]).square().mean()
                loss=-obj+.5*critic+.5*(mu-b[ix]).square().mean()
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(list(pi.parameters())+list(vf.parameters()),.6);opt.step()
                kl.append((ratio-1-ratio.log()).mean().item());clips.append(((ratio-1).abs()>.2).float().mean().item());losses.append(critic.item())
        hist.append(dict(iter=n+1,steps=len(x),reward=r.sum().item(),falls=int(fall.sum()),clip=float(np.mean(clips)),kl=float(np.mean(kl)),vf=float(np.mean(losses)),seconds=time.perf_counter()-tic,actor_error=err,cases=sc[torch.where(end)[0]].int().tolist()))
        save();torch.save(dict(pi=pi.state_dict(),vf=vf.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),history=hist),p/'tmp.pt');(p/'tmp.pt').replace(p/'last.pt')
        (p/'curve.json').write_text(json.dumps(hist,indent=2));print(p.name,hist[-1],flush=True)
if __name__=='__main__':
    mj=os.getenv('MJ_PY',str(OLD.parent/'02_MuJoCo_BIT/.venv/Scripts/python.exe'))
    with subprocess.Popen([mj,'-B',str(R/'src/roll25.py'),'worker'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as w:
        for seed in (17,43):
            for kind in ('touch','full','residual','risk'):fit(kind,seed,w)
        w.stdin.close()
