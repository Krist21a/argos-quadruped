"""Re-integrate heat and thermal states from archived power, score tail windows, audit comparisons."""
from run import *
def audit():
    plan=read(H/'plan.json');cases={q['id']:q for q in plan['plan']['cases']}
    data=[];summary=[]
    for p in [H,H/'long']:
        for row in rows(p/'episodes.csv'):
            mode=row['mode'];c=cases[row['case']];n=int(row.get('horizon',24))
            name=c['id']+'_'+mode+('_'+str(n) if p!=H else '')+'.npz'
            with np.load((p if p!=H else H/'runs')/name) as z:
                pp=z['pos'][:,0];v=c['v'];N=len(pp);f=z['fall'];w=z['winding'];h=z['housing'];u=z['power'];cap=z['capacity']
                assert not f[:-1].any() and (N==100*n or f[-1]) and np.all(np.isfinite(w))
                ok=int(N==n*100 and not f[-1] and z['tilt'][-100:].max()<=20 and pp[-1,0]-pp[-101,0]>=.35*v and pp[-1,0]-pp[0,0]>=.45*v*(n-.5))
                assert ok==int(row['ok']) and abs(u.sum()*.01-float(row['heat_J']))<1e-5
                d=(w[:-1]-h[:-1])/2.4
                err=max(abs((w[1:]-w[:-1])-.01*(u[1:]-d)/c['C']).max(),abs((h[1:]-h[:-1])-.01*(d-(h[:-1]-25)/3.2)/86).max())
                assert err<1e-9
                if mode!='fixed_plant':assert abs(cap[1:]-np.clip(1.-.022*(w[:-1]-70.),.30,1.)).max()<1e-8
                for x in ['energy','work']:assert np.diff(z[x]).min()>=-1e-8
                assert np.diff(z['soc']).max()<=1e-10
                data.append(dict(mode=mode,case=c['id'],horizon=n,n=N,thermal_error=err,sha=hashf((p if p!=H else H/'runs')/name)))
    write(H/'checks.csv',data)
    reports=rows(H/'episodes.csv')+[r for r in rows(H/'long/episodes.csv') if r['horizon']=='24']
    for name in ('blind','fixed_tag','adaptive','probe','mpc','fixed_plant','speed','reverse'):
        a=[q for q in reports if q['mode']==name]
        assert len(a)==8
        summary.append(dict(mode=name,n=8,ok=sum(int(q['ok']) for q in a),fall=sum(int(q['fall']) for q in a),
            **{k:np.mean([float(q[k]) for q in a if q[k]]) for k in ['dx','end_s','thermal_peak','energy_J','heat_J','stress_deg_s','mae','future_mae','ctrl_p99']},
            future_n=sum(bool(q['future_mae']) for q in a),hot_fraction=np.mean([float(q['load_fraction']) for q in a[:4]])))
    write(H/'summary.csv',summary)
    # Early endpoints censor mechanical work. Compare joules at the same duration within each matched pair.
    out=[]
    for c in cases.values():
        a,b=[np.load(H/'runs'/(c['id']+'_'+m+'.npz')) for m in ['blind','mpc']]
        idx=min(len(a['t']),len(b['t']))-1
        def part(z):
            return [z['energy'][idx],z['pos'][idx,0,0]-z['pos'][0,0,0],z['winding'][:idx+1].max(),z['load'][:idx+1,c['leg']].sum()/z['load'][:idx+1].sum()]
        z=np.array(part(b))-np.array(part(a))
        out.append(dict(case=c['id'],common_time=(idx+1)/100,delta_J=z[0],delta_X=z[1],delta_peakT=z[2],delta_load_share=z[3]))
        a.close();b.close()
    write(H/'paired.csv',out)
    print(len(data),max(v['thermal_error'] for v in data),sum(v['n'] for v in data))
if __name__=='__main__':audit()
