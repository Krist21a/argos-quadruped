from branches25 import *
PPO=D/'ppo';PPO.mkdir(exist_ok=True)
def input25(o):
    return np.concatenate([o.x,o.touch()]).astype('f')
def policy(net,x,kind):
    a=forward(x[:net[0][0].shape[1]],net)
    return a if kind=='full' else base(x)+a
def collect(j,cache):
    path=Path(j['path']);net=layers(path/'policy.npz')
    rng=np.random.default_rng(j['seed']);kind=j['kind'];cases=plan('train');batch=[]
    while len(batch)<1024:
        i=int(rng.integers(len(cases)))
        c=cases[i]
        if i not in cache:cache[i]=start(c,until=80)[0]
        s=cache[i].fork()
        for n in range(240):
            x=input25(s.obs);mean=policy(net,x,kind);u=mean+rng.normal(0,.075,12)
            old=s.d.qpos[0];s.step(u);dx=100*(s.d.qpos[0]-old)
            a=s.obs.x;upright=a[6]**2+a[7]**2
            reward=.01*(1+1.5*np.exp(-((a[0]*.5-c['v'])**2+a[1]**2*.25)/.09)+np.clip(dx,-1,1)-2*upright-.12*((s.d.qpos[2]-.38)/.08)**2-.03*np.mean((u-base(x))**2)) - 4*int(s.fall)
            if kind=='risk':reward-=.01*(.18*s.slip.sum()+4*max(0,upright-.03))+2*int(s.fall)
            end=s.fall or n==239 or len(batch)==1023
            batch.append((x,input25(s.obs),u,mean,base(x),reward,float(s.fall),float(end),i))
            if end:break
    np.savez(path/'batch.npz',**dict(zip('x next u old b reward fall end i'.split(),zip(*batch))))
def evaluate(c):
    path=PPO/(c['key']+'.npz')
    if path.exists():return
    s,r,_=start(c,until=80);data={}
    paths=sorted(PPO.glob('*/policy.npz'));assert len(paths)==8
    for p in paths:
        name=p.parent.name;kind=name.split('_')[0];net=layers(p);ms=[]
        def fn(t):
            tic=time.perf_counter_ns();a=policy(net,input25(t.obs),kind);ms.append((time.perf_counter_ns()-tic)*1e-6);return a,None
        data[name]=finish(s.fork(),r.copy(),0,0,fn=fn);data['ms'+name]=ms
    np.savez_compressed(path,**data);print(c['key'],flush=True)
def movie():
    net=layers(PPO/'touch_17/policy.npz')
    results=[]
    for c in plan('dev'):
        s,r,_=start(c,until=80)
        def run(s,kind):
            return stats(finish(s,r.copy(),0,0,fn=lambda t:(policy(net,input25(t.obs),'touch') if kind else base(t.obs.x),None)),c['v'])
        before=run(s.fork(),0);after=run(s,1)
        results.append(dict(key=c['key'],before=before,after=after))
    dump(D/'rl_demo_selection.json',results)
    j=max(range(len(results)),key=lambda i:(results[i]['after']['ok']-results[i]['before']['ok'],results[i]['after']['time']-results[i]['before']['time']))
    print(results[j])
    for kind in range(2):
        s=Sim(plan('dev')[j]).warm();h=[]
        while not s.fall and s.k<650:
            s.step(policy(net,input25(s.obs),'touch') if kind and s.k>=80 else base(s.obs.x));h.append(s.frame())
        save(s,h,['before','after'][kind])
if __name__=='__main__':
    if sys.argv[1]=='worker':
        cache={}
        for line in sys.stdin:
            collect(json.loads(line),cache);print('DONE',flush=True)
    elif sys.argv[1]=='demo':movie()
    else:
        for c in plan('M2')[int(sys.argv[1])::int(sys.argv[2])]:evaluate(c)
