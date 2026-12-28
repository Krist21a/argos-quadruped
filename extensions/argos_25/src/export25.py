from results25 import *
from scipy.optimize import isotonic_regression
def conv(v):return np.round(np.array(v,dtype=float),4).tolist()
def package():
    scenarios=[];distribution=[]
    for split in ('M2','M3'):
        with np.load(D/f'{split}_pred.npz') as z:
            # Cumulative stop incidence sensitivity (post-hoc projection; no changes to actions).
            q=z['F1'][...,1];y=z['truth'][:,1,:,:,1]
            f=np.array([isotonic_regression(a).x for a in q.reshape(-1,4)]).reshape(q.shape).clip(0,1)
            np.savez(D/(split+'_incidence.npz'),raw=q,truth=y,cdf=f,pmf=np.diff(np.concatenate((np.zeros_like(f[...,:1]),f,np.ones_like(f[...,:1])),axis=-1),axis=2))
            distribution.append(dict(split=split,n=q.shape[0]*4,violations=(np.diff(q,axis=2)<0).any(2).sum(),before=((q.clip(0,1)-y)**2).mean(),after=((f-y)**2).mean()))
            pred=np.stack([z[m+str(j)][:,:,-1,:5] for m in ['F','mask','C','D','E','mem'] for j in range(3)],axis=1)
        for i,(c,decision) in enumerate(zip(plan(split),read(D/(split+'_decisions.json')))):
            item=dict(key=c['key'],v=c['v'],T=c['terrain'],leg=LEGS[decision['leg']],fault=c['fault'],decision=decision['available'],scores=conv(pred[i]),cause=conv(decision['cause']),r=[])
            with np.load(BR/(c['key']+'.npz')) as z:
                for p in range(3):
                    for a in range(4):
                        r=z[f'r{p}{a}'];v=stats(r,c['v']);probe=r[:161][-16:];ids=np.unique(np.r_[np.arange(0,len(r),8),len(r)-1])
                        path=np.c_[(ids+1)*.01,r[ids,3],r[ids,0]-r[0,0],np.cumsum(r[:,7:11].sum(1))[ids]*.01,np.cumsum(r[:,11:15].sum(1))[ids]*.01,r[ids,1]]
                        item['r'].append(dict(ok=v['ok'],reason='通过' if v['ok'] else '非足接触' if v['collision'] else '跌倒' if v['fall'] else '姿态或进度',trace=conv(path),stat=conv([v[k] for k in ('time','dx','peak','slip','moving','work','lat')]),press=conv(probe[:,27:43].mean(0))))
            scenarios.append(item)
    table(D/'incidence.csv',distribution)
    a=np.load(VID/'response.npz');assert np.allclose(a['t'],np.arange(1,1492)*.01)
    with np.load(D/'missions/8_active.npz') as orig:
        for k in ['estimated','truth','scans','policy_log','diagnostic']:assert np.array_equal(orig[k],a[k]),k
    nav=dict(map=conv(a['map_xy']),path=conv(a['estimated'][::3,:2]),truth=conv(a['truth'][::3,:2]),trace=conv(np.c_[a['t'],a['tilt'],a['policy_log'][:,1:5],a['pressure'].sum(-1),a['slip'],a['moving']][::3]),diag=conv(a['diagnostic']))
    data=dict(dataset=scenarios,mission=nav,learn=rows('learning.csv'),pol=rows('policy.csv'),M2=rows('M2_summary.csv'),M3=rows('M3_summary.csv'),equal=rows('equal.csv'))
    (R/'lab.js').write_text('const DATA='+json.dumps(data,separators=(',',':'),ensure_ascii=False)+';',encoding='utf-8')
    print('response',np.argmax(a['tilt'])/100+.01,np.where(a['policy_log'][:,1]==0)[0],a['diagnostic'][a['diagnostic'][:,1]==16,:4]);print(distribution)
if __name__=='__main__':package()
