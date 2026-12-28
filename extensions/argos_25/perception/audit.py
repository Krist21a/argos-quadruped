"""Read-only signal validation. Geometry truth and raw contacts enter only as reference labels."""
from pathlib import Path
import csv,os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import numpy as np
D=Path(__file__).resolve().parent
R=D.parent
def dump(file,rows):
    with (D/file).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def mag(x):return np.linalg.norm(x,axis=-1)
def walls():
    rect=np.array([(3,-1.66,4,.05),(3,1.66,4,.05),(-1,0,.05,1.66),(7,0,.05,1.66),(1.6,-1.36,.22,.25),(2.9,.93,.22,.44),(4.45,-.8,.23,.54),(5.48,1.25,.15,.3)])
    surface=[]
    for x,y,dx,dy in rect:
        for s in [-1,1]:
            surface.extend((u,y+s*dy) for u in np.arange(x-dx,x+dx,.02))
            surface.extend((x+s*dx,u) for u in np.arange(y-dy,y+dy,.02))
    records=[];all_err=[]
    for file in sorted((R/'data/nav').glob('*.npz')):
        with np.load(file) as z:p=z['map_xy']
        # unsigned point-to-perimeter, including points strictly inside the box
        q=np.abs(p[:,None,:]-rect[None,:,:2])-rect[None,:,2:]
        e=np.abs(mag(q.clip(min=0))+np.minimum(q.max(axis=2),0)).min(1)
        d=np.concatenate([mag(s[:,None,:]-p[None,:,:]).min(1) for s in np.array_split(np.array(surface),24)])
        all_err.extend(e)
        records.append(dict(run=file.stem,n=len(e),mean_m=e.mean(),rms_m=np.mean(e**2)**.5,median_m=np.median(e),
                    p95_m=np.percentile(e,95),max_m=e.max(),within_5cm=(e<=.05).mean(),surface_5cm=(d<=.05).mean()))
    dump('map.csv',records)
    e=np.array(all_err)
    print('map',len(records),len(e),np.mean(e),np.median(e),np.percentile(e,95),np.max(e),np.mean(e<=.05),
        'coverage',np.mean([r['surface_5cm'] for r in records]),'worst',max(records,key=lambda r:r['p95_m']))
def lag(a,k=1):return a if k==0 else np.concatenate([a[:1].repeat(k,axis=0),a[:-k]])
def signals(p,s,delta):
    pads=np.array([[11,10],[11,-10],[-11,10],[-11,-10]])
    n=p.sum(2);w=p/np.maximum(n[:,:,None],1)
    cop=w@pads
    edge=np.max(abs(cop)/[11,10],axis=-1)>.75
    ratio=s/np.maximum(n[:,:,None],10)
    slope=(n-lag(n))*100
    curvature=n-2*lag(n)+lag(n,2)
    vib=np.mean([lag(curvature,k)**2 for k in range(5)],axis=0)**.5
    eff=1/np.maximum((w*w).sum(axis=2),.25)
    features=np.concatenate([w,s,ratio,delta*1000,(delta-lag(delta))*1000,
            (s-lag(s)),np.stack([n,mag(s),mag(ratio),slope,abs(slope),vib,eff,mag(delta[:,:,:2]),mag(delta-lag(delta))],axis=2)],axis=2)
    return dict(features=features,cop=cop,edge=edge,n=n,active=(p>5).sum(axis=2),neff=eff,
                slope=slope,vib=vib,s=s,dmm=mag(delta[:,:,:2])*1000)
def read(i):
    with np.load(R/f'evidence/t{i}.npz') as d,np.load(D/f't{i}.npz') as raw:
        a=signals(d['pressure'],d['shear'],raw['disp'])
        normal=raw['normal_local']
        theta=np.rad2deg(np.arctan2(normal[:,:,:2],normal[:,:,2:]))
        load=raw['load'];total=load.sum(2)
        center=1000*raw['center_local'][:,:,:2]
        truecop=load@np.array([[11.,10],[11,-10],[-11,10],[-11,-10]])/np.maximum(total[:,:,None],1)
        a.update(terrain=np.full(total.shape,i),time=np.broadcast_to(d['t'][:,None],total.shape),
            leg=np.broadcast_to(np.arange(4)[None,:],total.shape),theta=theta,ref=total,
            refactive=(load>5).sum(2),refcenter=center,refcop=truecop,refedge=np.max(abs(truecop)/[11,10],axis=-1)>.75,
            refshear=raw['shear_true'],refslip=d['slip'],refdefl=mag(d['defl'][:,:,:2])*1000)
    return {k:v.reshape((-1,*v.shape[2:])) for k,v in a.items()}
def auc(score,label):
    pos=score[label];neg=np.sort(score[~label])
    if len(pos)*len(neg)==0:return np.nan
    return np.mean((np.searchsorted(neg,pos,'left')+np.searchsorted(neg,pos,'right'))*.5/len(neg))
def foot():
    ts=list(range(11))+[12]
    batches=[read(i) for i in ts]
    a={k:np.concatenate([r[k] for r in batches]) for k in batches[0]}
    on=a['n']>=20
    ref=a['ref']>=20
    valid=on & ref
    u=a['refslip'];small=(u>=.005)&(u<.05)
    tr=(a['terrain']<=4)&valid
    def fit(y,mask):
        X=a['features'];mu=X[mask].mean(0);std=X[mask].std(0).clip(min=1e-7)
        X=np.column_stack([np.ones(len(X)),(X-mu)/std])
        w=np.linalg.solve(X[mask].T@X[mask]+np.eye(X.shape[1])*3,X[mask].T@y[mask])
        return X@w
    tilt=fit(a['theta'],tr)
    score=fit(small.astype(float),tr & (u<.05))
    slide=fit((u>=.05).astype(float),tr)
    a.update(tilt=tilt,micro_score=score,slide_score=slide)
    out=[];a['cop_err']=mag(a['cop']-a['refcenter'])
    for name,group in [(f't{i}',a['terrain']==i) for i in ts]+[('held',a['terrain']>4),('fit',a['terrain']<=4)]:
        m=group & valid;b=m&(u<.05)
        rec=dict(group=name,n=int(group.sum()),paired=int(m.sum()),contact_precision=m.sum()/sum(group&on),contact_recall=m.sum()/sum(group&ref),
          normal_mae_N=abs(a['n'][m]-a['ref'][m]).mean(),cop_grid_mm=mag(a['cop'][m]-a['refcop'][m]).mean(),cop_contact_mm=a['cop_err'][m].mean(),
          active_cell_exact=(a['active'][m]==a['refactive'][m]).mean(),edge_agree=(a['edge'][m]==a['refedge'][m]).mean(),edge_prevalence=a['refedge'][m].mean(),
          shear_error_N=mag(a['s'][m]-a['refshear'][m]).mean(),shear_deflection_mae_mm=abs(a['dmm'][m]-a['refdefl'][m]).mean(),
          tilt_mae_deg=abs(tilt[m]-a['theta'][m]).mean(),zero_mae_deg=abs(a['theta'][m]).mean(),
          micro_pos=int(sum(small&b)),micro_neg=int(sum(~small&b)),micro_auc=auc(score[b],small[b]),gross_auc=auc(slide[m],u[m]>=.05),
          impact_p95_Nps=np.percentile(a['slope'][m],95),vib_median_N=np.median(a['vib'][m]))
        out.append(rec)
    dump('foot.csv',out)
    np.savez_compressed(D/'features.npz',**a)
    print(out[-2])
if __name__=='__main__':foot();walls()
