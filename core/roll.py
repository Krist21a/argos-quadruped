from branches import *
def inputs(s):
    h=np.array(s.hist[-20:])
    err=h[:,36:48]*.25-h[:,12:24]-40*h[:,24:36]/KP
    return np.concatenate([s.x,err.mean(0),err.std(0),np.log1p(s.force)/6,np.minimum(2,s.slip)]).astype('f')
def agent(path):
    net=layers(path);return lambda x:forward(x[:net[0][0].shape[1]],net)
def collect(cases,net,kind,rng,cache):
    X=[];A=[];B=[];N=[];Y=[];mu=[];end=[];fail=[];scores=[]
    for i in cases:
        c=read('train')[i]
        if i not in cache:cache[i]=Sim(c).run(100)
        s=cache[i].fork();score=0.
        for j in range(240):
            x=inputs(s);b=base(x);a=net(x)
            if kind!='full':a=a+b
            u=a+rng.normal(0,.075,12)
            prev=s.d.qpos[0];s.step(u);dx=s.d.qpos[0]-prev
            reward=.01*(1.0+1.5*np.exp(-((s.x[0]*.5-c['v'])**2+s.x[1]**2*.25)/.09)+np.clip(dx*100,-.7,1)-2*np.sum(s.x[6:8]**2)-.12*((s.d.qpos[2]-.38)/.08)**2-.03*np.mean((u-b)**2)) - 4*int(s.fall)
            X.append(x);N.append(inputs(s));A.append(u);B.append(b);mu.append(a);Y.append(reward);end.append(s.fall or j==239);fail.append(s.fall);score+=reward
            if s.fall:break
        scores.append(score)
    return dict(x=X,n=N,a=A,b=B,mu=mu,r=Y,end=end,fail=fail,scores=scores)
if __name__=='__main__':
    cache={}
    for line in sys.stdin:
        config=json.loads(line);path=Path(config['path'])
        batch=collect(config['cases'],agent(path/'policy.npz'),config['kind'],np.random.default_rng(config['seed']),cache)
        np.savez(path/'rollout.npz',**batch)
        print('DONE',flush=True)
