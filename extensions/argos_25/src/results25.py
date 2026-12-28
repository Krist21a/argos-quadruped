"""Post-run tables. No fitting, no test-dependent controller updates."""
from world25 import *
def rows(name):
    with (D/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def policy():
    data=[];summary=[];learning=[];before=[];cost={};res={}
    for c in plan('M2'):
        with np.load(BR/(c['key']+'.npz')) as z:before.append(stats(z['r00'],c['v'])['ok'])
        for folder in ['ppo','control']:
            with np.load(D/folder/(c['key']+'.npz')) as z:
                for k in z.files:
                    if k.endswith('_ms') or k.startswith('ms'):continue
                    r=z[k];t=z[k+'_ms' if folder=='control' else 'ms'+k]
                    cost.setdefault(k,[]).extend(t[:,0] if t.ndim==2 else t)
                    if t.ndim==2:res.setdefault(k,[]).extend(t[:,1])
                    data.append(dict(method=k,key=c['key'],slot=c['slot'],domain=c['terrain'],**stats(r,c['v'])))
    for k,ms in cost.items():
        a=[v for v in data if v['method']==k]
        def col(q):return np.array([w[q] for w in a])
        d,lo,hi,p=pair(col('ok')-before)
        loss=1-col('ok')+col('stop')
        summary.append(dict(method=k,ok=col('ok').sum(),clear=col('ok')[::8].sum(),min_block=col('ok').reshape(8,8).sum(1).min(),stop=col('stop').sum(),fall=col('fall').sum(),collisions=col('collision').sum(),dx=col('dx').mean(),work=col('work').mean(),slip=col('slip').mean(),CVaR=np.sort(loss)[-7:].mean(),d=d,lo=lo,hi=hi,p=p,ms50=np.median(ms) if ms else '',ms99=np.percentile(ms,99) if ms else '',slack99=np.percentile(res[k],99) if k in ('WB','Hybrid') else ''))
        if (D/'ppo'/k).exists():
            q=read(D/'ppo'/k/'curve.json');assert sum(i['steps'] for i in q)==8192
            learning.extend([dict(method=k,**{u:v for u,v in r.items() if u!='cases'}) for r in q])
        print(k,summary[-1]['ok'],summary[-1]['clear'],summary[-1]['min_block'],round(p,4),round(float(summary[-1]['ms99'] or 0),4),summary[-1]['slack99'])
    table(D/'policy_raw.csv',data);table(D/'policy.csv',summary);table(D/'learning.csv',learning)
    print('elapsed',sum(u['seconds'] for u in learning))
def main():
    out=[];fail=[];diag=[];factors=[]
    for split in ('M2','M3'):
        cases=plan(split);episodes=rows(split+'_episodes.csv');post=read(D/(split+'_decisions.json'))
        good=np.array([not set(c['fault'])&{4,5} for c in cases])
        def ys(m):return np.array([int(i['ok']) for i in episodes if i['method']==m])
        for m in ['FrozenA','FrozenB','FrozenC','Cwait','B','A']:
            row=ys(m)[good];ref=ys('FrozenC')[good]
            out.append(dict(split=split,method=m,ok=row.sum(),n=len(row),win_vs_C=sum(row>ref),loss_vs_C=sum(row<ref),clean=ys(m)[::8].sum()))
        print(split,[(r['method'],int(r['ok']),r['n']) for r in out[-6:]])
        for c,r in zip(cases,post):
            ok=np.array(r['success'][:3]);e=next(i for i in episodes if i['key']==c['key'] and i['method']=='F')
            a=r['choice']['F'][1];b=r['choice']['mask'][1]
            s=dict(key=r['key'],available=int(r['available']),wait_any=ok[0].max(),probe_any=ok[1].max(),load_any=ok[2].max(),different=int(a!=b),gain=ok[1,a]-ok[1,b],correct=int(np.array_equal(np.array(r['cause'])>=.5,r['truth'])),selected=int(e['ok']),alternative=int(ok.max()))
            diag.append(s)
            if int(e['ok']):continue
            kind='preempted' if not r['available'] else 'ranking' if ok[1].any() else 'probe_lost' if ok[0].any() else 'load_only' if ok[2].any() else 'none_of_12'
            fail.append(dict(split=split,key=c['key'],kind=kind,terrain=c['terrain'],fault=c['fault'],assigned=r['leg'],action=a,when=e['time'],stop=e['stop'],collision=e['collision'],lat=e['lat'],advance=e['dx'],final=e['last'],peak=e['peak']))
        for m in ('straight','slow','detour','sweep','sense') if split=='M2' else ():
            a=[v for v in rows('manipulation.csv') if v['mode']==m]
            factors.append(dict(method=m,ok=sum(int(v['ok']) for v in a),**{q:np.mean([float(v[q]) for v in a]) for q in ('peak_move','dx','front_impulse','work','action_effort')}))
        b=[r for r in diag if r['key'].startswith(split)]
        print('first-loss,first-gain,diagnosed,fail counts,ms',sum(r['wait_any']>r['probe_any'] for r in b),sum(r['wait_any']<r['probe_any'] for r in b),sum(r['available']*r['correct'] for r in b),[sum(r['kind']==k and r['split']==split for r in fail) for k in ['preempted','ranking','probe_lost','load_only','none_of_12']],np.percentile([r['ms'] for r in post],[50,99]))
    table(D/'failures.csv',fail);table(D/'opportunity.csv',diag);table(D/'same_hardware.csv',out);table(D/'push_summary.csv',factors)
    q=rows('sensitivity.csv');ans=[]
    for k in dict.fromkeys(r['cond'] for r in q):
        a=[r for r in q if r['cond']==k];b=[r for r in q if r['cond']=='base']
        ans.append(dict(cond=k,ok=sum(int(v['ok']) for v in a),changed=sum(v['ok']!=u['ok'] for v,u in zip(a,b)),peak=np.mean([float(v['peak']) for v in a]),stop=sum(int(v['stop']) for v in a)))
    table(D/'sensitivity_sum.csv',ans)
    b=rows('matched.csv');z=[]
    for k in dict.fromkeys(r['id'] for r in b):
        a=[r for r in b if r['id']==k]
        z.append(dict(case=k,common_ms=a[0]['ms'],first=a[0]['first'],different=sum(v['G']!=v['P'] for v in a),g_only=sum(v['G']>v['P'] for v in a),p_only=sum(v['P']>v['G'] for v in a),both=sum(v['G']==v['P']=='1' for v in a)))
    table(D/'identity.csv',z)
    for k in ('M2','M3'):
        with np.load(D/(k+'_pred.npz')) as q:
            y=q['truth'][:,1];z=q['F1'];print('stop forecasts nonmonotonic',k,np.sum((np.diff(z[...,1],axis=2)<0).any(2)))
if __name__=='__main__':policy();main()
