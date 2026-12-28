from roll import *
E=D/'closed';E.mkdir(exist_ok=True)
def evaluate(c):
    path=E/(c['key']+'_ppo.npz')
    if path.exists():return
    s,h=prefix(c,100);out={}
    for p in sorted((D/'ppo').glob('*/policy.npz')):
        name=p.parent.name;net=agent(p);times=[]
        def fn(t):
            tic=time.perf_counter_ns();x=inputs(t);a=net(x)
            if not name.startswith('full'):a+=base(t.x)
            times.append((time.perf_counter_ns()-tic)*1e-6)
            return a,None
        out[name]=finish(s.fork(),h.copy(),0,0,fn=fn);out['ms_'+name]=times
    np.savez_compressed(path,**{k:np.asarray(v,dtype='f') for k,v in out.items()})
    print(c['key'],len(out),flush=True)
if __name__=='__main__':
    for c in read('test')[int(sys.argv[1])::int(sys.argv[2])]:evaluate(c)
