"""No old evaluation imports. Independently reconstruct M1 primary pair and dense windows."""
from body import *
import re,collections
A=E/'audit'
def main():
    sums=(R/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines()
    for s in sums:
        h,p=s.split('  ',1);assert hashf(R/p)==h,p
    for name,sha in read(D/'model.json')['sources'].items():assert hashf(R.parent/name)==sha
    old=R.parent/'13_Aliengo_Decision'
    for name,q in read(old/'research_manifest.json').items():assert hashf(old/name)==q['sha256']
    for f,v in read(old/'long/manifest.json').items():assert hashf(old/'long'/f)==v
    primary=rows(R/'audit/choices.csv')
    hist={k:[sum(int(q[i]) for q in primary if q['group']=='M' and q['method']==k) for i in ['hit','fall']] for k in ['legacy','proposed','local_hazard','keep']}
    ppo=list((D/'ppo').glob('*/curve.json'));steps=sum(t['steps'] for f in ppo for t in read(f));assert steps==140592
    test=read(D/'test.json');ep={(q['key'],q['method']):q for q in rows(D/'episodes.csv')}
    def success(z,v):
        return int(len(z)==800 and not z[-1,4] and np.min(z[-100:,2])>=.17 and max(z[-100:,3])<=25 and z[-1,0]-z[0,0]>=3.75*v and z[-1,0]-z[-100,0]>=.2*v)
    m1=[];dense=[];grid={q['key']:q for q in rows(D/'dense.csv')}
    for c in test:
        k=c['key'];v=c['v'];out={'key':k}
        with np.load(D/'branches'/(k+'.npz')) as z:
            for method in ['Observe','Masked']:
                q=ep[k,method];a=z['r'+q['p']+q['action']]
                ok=success(a[:,[0,1,2,3,14]],v);assert int(q['ok'])==ok
                out[method]=ok;out[method+'_choice']=int(q['action']);assert q['p']=='1'
            assert all(np.array_equal(z[f'r1{i}'][:170],z['r10'][:170]) for i in [1,2,3])
            out['eligible']=int(len(z['r10'])>=170)
        m1.append(out)
        if k in grid:
            with np.load(D/'timing'/(k+'_dense.npz')) as z:
                bits=''.join(str(success(z[str(t)],v)) for t in range(160,251))
                assert bits==grid[k]['grid']
                dense.append(dict(key=k,mask=bits,reopened=int(bool(re.search('111.*000.*111',bits)))))
    write(A/'primary.csv',m1);write(A/'windows.csv',dense)
    diag=rows(D/'diagnosis.csv');errors=[]
    for method in ('history','memory'):
        part=[q for q in diag if q['method']==method]
        errors.append(dict(method=method,n=len(part),**{m:np.mean([float(q[m]) for q in part]) for m in ['mu_mae','gain_mae','delay_brier','wet_acc']}))
    write(A/'diagnosis.csv',errors)
    contact=rows(R/'film/contact/audit.csv')
    q=rows(R/'audit/confirmation.csv')
    audit=dict(files=len(sums),history=len(read(old/'research_manifest.json')),legacy_hit_fall=hist,
       M1={m:sum(r[m] for r in m1) for m in ['Observe','Masked','eligible']},
       changed=[r['key'] for r in m1 if r['Observe']!=r['Masked']],different_choices=sum(r['Observe_choice']!=r['Masked_choice'] and r['eligible'] for r in m1),
       dense_n=len(dense),dense_positive=sum(r['reopened'] for r in dense),ppo_steps=steps,ppo_fits=len(ppo),
       Q06={v['key']:v['last1s_confirmed'] for v in q if v['key'].startswith('Q06')},
       navigation_prior_rows=len(rows(R/'navigation/results.csv')),contact={k:sum(float(z[k]) for z in contact) for k in ['total_point_m','total_center_m','total_proxy_m']})
    dump(A/'legacy.json',audit);print(audit)
    ens=rows(A/'engines.csv');summary=[]
    for i in range(0,len(ens),9):
        block=ens[i:i+9];e=block[0]
        summary.append(dict(**{k:e[k] for k in ['dt_ms','solver','delay_ms','obs_hz']},n=len(block),same=sum(int(q['same_event']) for q in block),
            n_confirm=sum(int(q['confirm']) for q in block),max_tail=max(float(q['peak_tail']) for q in block)))
    write(A/'engine_summary.csv',summary)
    # Resample the newly archived Webots 1 kHz streams. Do not extrapolate beyond the last physical sample.
    samples=[]
    for path in sorted((R/'audit').glob('**/physics/*.npz')):
        with np.load(path) as z:
            r,p,h=z['rph_1ms'].T;flag=(abs(r)>np.pi/3)|(abs(p)>np.pi/3)|(h<.17)
            assert np.array_equal(flag[9::10],z['fallen'])
            if flag.any():
                sample={'path':path.relative_to(R).as_posix(),'true_ms':np.flatnonzero(flag)[0]+1}
                for stride in [2,5,10,20,40]:
                    ii=np.flatnonzero(flag[stride-1::stride])
                    sample['at_'+str(stride)+'ms']=(ii[0]+1)*stride if len(ii) else None
                samples.append(sample)
    write(A/'sampling.csv',samples)
if __name__=='__main__':main()
