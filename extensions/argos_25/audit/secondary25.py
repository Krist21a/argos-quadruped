"""Secondary audits re-derived from raw data. Imports only independent checks."""
from primary25 import *
def other():
    for s in ['M2','M3']:
        raw={(v['key'],v['probe'],v['action']):v for v in rec(A/(s+'_branches.csv'))}
        grouped={}
        for q in rec(U/(s+'_episodes.csv')):
            v=raw[q['key'],q['probe'],q['action']]
            for m in ['ok','fall','collision','task','stop36','stop5','stop']:assert int(v[m])==int(q[m])
            for m in ['slip','moving','center','world','dynN','peakN','work','compression','last','dx','lat','time']:
                assert abs(float(q[m])-float(v[m]))<.0002
            grouped.setdefault(q['method'],[]).append(v)
        totals=[]
        for q in rec(U/(s+'_summary.csv')):
            rows=grouped[q['method']];assert len(rows)==len(set(v['key'] for v in rows))==len(js(U/(s+'.json')))
            z=dict(method=q['method'],n=len(rows))
            for m in ['ok','fall','collision','task','stop36','stop5','stop']:
                z[m]=sum(int(r[m]) for r in rows);assert z[m]==int(q[m])
            totals.append(z)
        assert len(grouped)==len(totals)
        print(s,len(totals),'methods,',sum(t['n'] for t in totals),'selected rows verified')
        write(A/(s+'_methods.csv'),totals)
def forward(p,x):
    d=np.load(p);a=x.astype(float)
    for i in range(len(d.files)//2):
        a=a@d[f'actor.{2*i}.weight'].T+d[f'actor.{2*i}.bias']
        if (i+1)*2<len(d.files):a=np.maximum(0,a)+np.expm1(np.minimum(a,0))
    return a
def batches():
    out=[];original=E.parents[1]/'data/actor.npz'
    for p in sorted((U/'ppo').glob('*/curve.json')):
        h=js(p);s=p.parent;net=s/'policy.npz';b=np.load(s/'batch.npz')
        assert s.joinpath('last.pt').stat().st_size>0
        assert len(h)==8 and all(x['iter']==j+1 and x['steps']==1024 and x['actor_error']<.0004 for j,x in enumerate(h))
        assert len(b['x'])==1024 and abs(b['reward'].sum()-h[-1]['reward'])<.00005 and b['fall'].sum()==h[-1]['falls']
        assert b['i'][b['end']==1].tolist()==h[-1]['cases']
        assert np.all(b['end']>=b['fall']) and b['end'][-1]==1
        keep=b['end'][:-1]==0
        assert np.array_equal(b['next'][:-1][keep],b['x'][1:][keep])
        x=b['x'];dim=np.load(net)['actor.0.weight'].shape[1];base=forward(original,x[:,:53])
        err=np.max(abs(base-b['b']));assert err<.0001,err
        new=forward(net,x[:,:dim])
        if not s.name.startswith('full'):new+=base
        rms=float(np.mean((new-base)**2)**.5);up=float(np.mean((new-b['old'])**2)**.5)
        assert rms>1e-7 and up>1e-7
        eps=b['u']-b['old'];assert .072<np.std(eps)<.078
        out.append(dict(method=s.name,steps=sum(i['steps'] for i in h),last_reward=b['reward'].sum(),last_falls=int(b['fall'].sum()),sigma=np.std(eps),base_error=err,rms_vs_base=rms,rms_vs_preupdate=up,checkpoint_bytes=(s/'last.pt').stat().st_size))
    write(A/'batches.csv',out);assert len(out)==8
def ctrl():
    raw=[];times={}
    for c in js(U/'M2.json'):
        k=c['key']
        with np.load(U/'branches'/(k+'.npz')) as z:
            ref=z['r00'];raw.append(dict(key=k,method='FrozenC',**check(ref,c)))
        for d,n in [('control',145),('ppo',80)]:
            with np.load(U/d/(k+'.npz')) as z:
                for m in z.files:
                    if 'ms' in m:continue
                    y=z[m];assert np.array_equal(y[:n],ref[:n]),(k,m)
                    raw.append(dict(key=k,method=m,**check(y,c)))
                    if m=='Now':continue
                    ms=z[m+'_ms' if n==145 else 'ms'+m]
                    assert len(ms)==max(0,len(y)-n) and np.all(ms>=0) and np.isfinite(ms).all()
                    if len(ms):times.setdefault(m,[]).extend(ms[:,0] if n==145 else ms)
    write(A/'controls.csv',raw);out=[]
    target=np.array([r['ok'] for r in raw if r['method']=='FrozenC'])
    for m in dict.fromkeys(r['method'] for r in raw):
        sub=[r for r in raw if r['method']==m];assert len(sub)==64
        o=np.array([r['ok'] for r in sub]);dif=o-target
        t=np.array(times.get(m,[]))
        row=dict(method=m,n=len(sub),ok=int(sum(o)),**{k:sum(r[k] for r in sub) for k in ['fall','collision','stop']},gain=int(sum(dif==1)),loss=int(sum(dif==-1)),**pair(dif),ticks=len(t),ms_p99=np.percentile(t,99) if len(t) else None,over10ms=int(sum(t>10)) if len(t) else None)
        print(m,row['ok'],row['gain'],row['loss'],row['ms_p99']);out.append(row)
    assert len(out)==13;write(A/'controls_summary.csv',out)
if __name__=='__main__':other();batches();ctrl()
