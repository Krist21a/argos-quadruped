from results25 import *
r=rows('delay0.csv')+rows('delay1.csv');assert len(r)==296
q={};summary=[]
for dt in ['0.001','0.0005','0.002']:
    for seed in range(13 if dt=='0.001' else 1):
        for j in [0,1,2,3,4,5,10,20,40] if not seed and dt=='0.001' else [0,5]:
            b=[a for a in r if a['dt']==dt and int(a['seed'])==seed and int(a['lag'])==j]
            assert len(b)==8
            u=[[''.join(a[k] for a in b if int(a['owner'])==side) for side in (0,1)] for k in ['ok65','ok80','ok100']]
            q[f'{dt}_{seed}_{j}']=dict(diff=float(b[0]['atchoice']),ok=u)
            summary.append(dict(dt=dt,seed=seed,lag_ms=10*j,obs_max=float(b[0]['atchoice']),G65=u[0][0],P65=u[0][1],G80=u[1][0],P80=u[1][1],G100=u[2][0],P100=u[2][1]))
table(D/'delay.csv',summary)
(R/'pair.js').write_text('const PAIR='+json.dumps(q)+';',encoding='utf-8')
