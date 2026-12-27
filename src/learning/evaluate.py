"""Read a locked experiment and score all methods on identical held-out parent states."""
import json, time
from pathlib import Path
import numpy as np
from .common import (ROOT,BENCH,OUT,P,A,C,HORIZONS,CHANNELS,METRICS,SEEDS,digest,load_rows,subset,dump_json,
                     csv_out,physical_y,class_target,pair_ci,keyed_payload)
from .model import load,run_offline,decision_table
from .posttrain import infer_post,MODES
from .train import verify,LOCK
from .mechanisms import causal_breakdown,symptom_check,cycle_baseline
from .delay import evaluate_delay

def groups(d):
    for k in ('test','ood'):
        m=d['split']==k
        if m.any():
            yield k,m
            for c in C:
                mask=m&(d['ground_truth']==c)
                if mask.any():yield k+'_'+c,mask
            if k=='ood':
                for c in np.unique(d['subtype'][m]):
                    mask=m&(d['subtype']==c);yield k+'_group_'+c,mask

def label(d,i):
    return dict(parent_id=d['parent_id'][i],family=d['family'][i],split=d['split'][i],
                subtype=d['subtype'][i],ground_truth=d['ground_truth'][i])

def outcomes(d,plans):
    n=len(d['split']);rows=np.arange(n)
    results={}
    for method,(p,a) in plans.items():
        ix=rows,p,a
        scores={k:d[k][ix].astype(float) for k in METRICS if k in d}
        scores['regret']=np.max(d['utility'],axis=(1,2))-scores['utility']
        scores['probe_rate']=(p==2).astype(float)
        scores['delay_fraction']=(p!=0).astype(float)
        results[method]=scores
    return results

def summarise(d,results):
    rows=[]
    for group,mask in groups(d):
        for name,scores in results.items():
            rows.append(dict(group=group,method=name,parents=int(mask.sum()),families=len(set(d['family'][mask])),
                    completed=int(scores['success'][mask].sum()),**{k:float(v[mask].mean()) for k,v in scores.items()}))
    return rows

def comparisons(d,out):
    rows=[]
    pairs=[('active',name) for name in ('nominal','immediate','wait','probe','active_masked','no_body','no_rollout','open_plan')]
    pairs.extend([('probe','probe_masked'),('wait','wait_masked'),('probe','wait'),('probe_masked','immediate'),
                  ('probe_masked','wait_masked'),('open_plan','nominal')])
    for group,mask in groups(d):
        if group not in ('test','ood'):continue
        for i,j in pairs:
            y=out[i]['success'][mask];z=out[j]['success'][mask]
            delta,lo,hi=pair_ci(y-z,d['family'][mask])
            ds,sl,sh=pair_ci(out[i]['utility'][mask]-out[j]['utility'][mask],d['family'][mask])
            rows.append(dict(group=group,method=i,control=j,parents=len(y),wins=int((y>z).sum()),
                      losses=int((y<z).sum()),success_pp=100*delta,lo95_pp=100*lo,hi95_pp=100*hi,
                      utility_delta=ds,utility_lo95=sl,utility_hi95=sh))
    return rows

def audit(model,d,pred,plans):
    # Poison post-decision observations and permute score-only fields. Only adaptive
    # branches may change. The exposed before() interface cannot receive any such fields.
    n=len(d['split'])
    rng=np.random.default_rng(552)
    remix={k:(v if k=='pre_history' else v[rng.permutation(n)]) for k,v in d.items()}
    other=run_offline(model,remix)
    masked=decision_table(other)
    for name in ('active_masked','probe_masked','immediate','wait_masked','open_plan'):
        assert all(np.array_equal(x,y) for x,y in zip(plans[name],masked[name]))
    assert np.array_equal(plans['active'][0],plans['active_masked'][0])
    for k in ('belief','ranked','future','probe','values','precommit'):
        np.testing.assert_array_equal(other[0][k],pred[0][k])
    assert np.array_equal(plans['active'][1][~pred[0]['probe']],plans['immediate'][1][~pred[0]['probe']])
    # Independently replay only the observation branch actually requested. This rules
    # out an accidental dependence on unchosen post observations in batched scoring.
    lat=[];lat_probe=[];max_error=0.
    for i in range(n):
        t=time.perf_counter_ns()
        out=model.before(d['pre_history'][i:i+1]);ask=bool(out['probe'][0])
        duration=(time.perf_counter_ns()-t)*1e-6;lat.append(duration)
        max_error=max(max_error,float(abs(out['future'][0]-pred[0]['future'][i]).max()))
        if ask:
            t=time.perf_counter_ns()
            a=model.after(d['probe_history'][i:i+1,2],2)['ranked'][0].argmax()
            lat_probe.append((time.perf_counter_ns()-t)*1e-6)
        else:a=out['precommit'][0,0]
        assert int(ask)*2==plans['active'][0][i] and a==plans['active'][1][i]
    assert max_error<1e-8
    def times(v):
        return dict(n=len(v),p50_p95_p99_ms=np.percentile(v,[50,95,99]).tolist() if v else [],
                    calls_over_10_ms=int((np.array(v)>10.).sum()))
    return dict(checked=n,masked_post_invariant=True,first_decision_post_invariant=True,
        selected_only_equals_batch=True,one_vs_batch_max_abs=max_error,
        before=times(lat),after_probe=times(lat_probe))

def world(d,pred,period=None):
    n=len(d['split'])
    future=np.take(d['future'],CHANNELS,axis=-1).reshape(n,12,4,len(CHANNELS)).copy()
    future[:,:,:,5]-=d['pre_history'][:,-1,None,None,7]
    valid=d['future_valid'].reshape(n,12,4).astype(bool)
    actual=d['success'].astype(float).reshape(n,12)
    pre=pred[0];forecast=pre['future'];prob=pre['success']
    hold=np.take(d['pre_history'][:,-1],CHANNELS,axis=1).copy()
    hold[:,5]=0.
    methods={'action_conditional':(forecast,prob),
             'state_only':(np.broadcast_to(forecast.mean(1,keepdims=True),forecast.shape),np.broadcast_to(prob.mean(1,keepdims=True),prob.shape)),
             'hold':(np.broadcast_to(hold[:,None,None],forecast.shape),None)}
    if period is not None:methods['periodic']=(cycle_baseline(d,period),None)
    rows=[];bins=[];raw=[]
    for group,mask in groups(d):
        if group not in ('test','ood'):continue
        for name,(est,p) in methods.items():
            brier=float(np.square(p[mask]-actual[mask]).mean()) if p is not None else None
            for h,ms in enumerate(HORIZONS):
                ok=valid[:,:,h]&mask[:,None]
                err=est[:,:,h]-future[:,:,h]
                e=err[ok]
                def rmse(x):return np.sqrt(np.square(x).mean())
                rows.append(dict(group=group,model=name,ms=ms,valid_branches=len(e),
                    angle_rad_rmse=rmse(e[:,:2]),gyro_rad_s_rmse=rmse(e[:,2:4]),
                    velocity_mps_rmse=rmse(e[:,4]),odometry_m_rmse=rmse(e[:,5]),
                    fz_N_rmse=rmse(e[:,6:]),branch_success_brier=brier))
        for b in range(10):
            hit=mask[:,None]&(np.minimum((prob*10).astype(int),9)==b)
            if hit.any():bins.append(dict(group=group,bin=b,count=int(hit.sum()),mean_prediction=prob[hit].mean(),
                                          observed_rate=actual[hit].mean()))
    for i in range(n):
        for j in range(12):
            raw.append(dict(**label(d,i),pre_action=P[j//4],action=A[j%4],predicted_p=prob[i,j],
                observed_success=int(actual[i,j]),predicted_value=pre['value'][i,j],rank_score=pre['ranked'][i,j],
                observed_utility=d['utility'][i,j//4,j%4],estimated_dx_1000ms_m=forecast[i,j,-1,5],
                observed_dx_1000ms_m=future[i,j,-1,5],valid_1000ms=bool(valid[i,j,-1])))
    csv_out('world.csv',rows);csv_out('reliability.csv',bins);csv_out('planned_branches.csv',raw)
    arrays={'parent_id':d['parent_id'],'channels':CHANNELS,'ms':HORIZONS,'observed':future,'valid':valid}
    for p,stage in enumerate(pred):
        for k,v in stage.items():arrays[P[p]+'_'+k]=v
    np.savez_compressed(OUT/'predictions.npz',**arrays)
    return rows

def diagnostic(d,pred):
    y=class_target(d);rows=[];forecasts=[];conf=[]
    for p,stage in enumerate(pred):
        prob=stage['belief'];cl=prob.argmax(1);gt=y.argmax(1)
        ground=prob[:,1]+prob[:,3];weak=prob[:,2]+prob[:,3]
        gy=y[:,1]+y[:,3];wy=y[:,2]+y[:,3]
        for i in range(len(y)):
            forecasts.append(dict(**label(d,i),stage=P[p],diagnosis=C[cl[i]],p_slip=ground[i],p_weak=weak[i],
                       **{'class_'+name:prob[i,j] for j,name in enumerate(C)}))
        for group,mask in groups(d):
            rows.append(dict(group=group,stage=P[p],n=mask.sum(),accuracy=(gt[mask]==cl[mask]).mean(),
                    multiclass_brier=np.square(prob-y).sum(1)[mask].mean(),
                    ground_accuracy=((ground>=.5)==gy)[mask].mean(),weak_accuracy=((weak>=.5)==wy)[mask].mean(),
                    ground_brier=np.square(ground-gy)[mask].mean(),weak_brier=np.square(weak-wy)[mask].mean()))
            if group not in ('test','ood'):continue
            for j,name in enumerate(C):
                label_mask=mask&(gt==j)
                conf.append(dict(group=group,stage=P[p],ground_truth=name,**{c:int((cl[label_mask]==k).sum()) for k,c in enumerate(C)}))
    csv_out('beliefs.csv',forecasts);csv_out('diagnosis.csv',rows);csv_out('confusion.csv',conf)
    return rows

def post_eval(d):
    probabilities=infer_post(d['probe_history'][:,2]);n=len(d['split'])
    plans={k:(np.full(n,2),v.argmax(1)) for k,v in probabilities.items()}
    results=outcomes(d,plans)
    by_seed=[];paired=[];raw=[]
    for (seed,name),(p,a) in plans.items():
        r=results[seed,name]
        for i in range(n):
            raw.append(dict(**label(d,i),training_seed=seed,method=name,pre_action='probe',action=A[a[i]],
                    success=int(r['success'][i]),utility=r['utility'][i],**{'p_'+k:probabilities[seed,name][i,j] for j,k in enumerate(A)}))
        for group,mask in groups(d):
            by_seed.append(dict(group=group,seed=seed,method=name,parents=int(mask.sum()),
                     success=float(r['success'][mask].mean()),utility=float(r['utility'][mask].mean()),
                     changed_from_frozen=int((a[mask]!=plans[seed,'frozen'][1][mask]).sum())))
    for group,mask in groups(d):
        def avg(key, metric):
            return np.mean([results[s,key][metric][mask] for s in SEEDS],axis=0)
        for name in MODES:
            controls=['frozen'] if name!='diagnostic' else ['frozen','uniform_all','uniform_failure','boundary']
            for control in controls:
                delta,lo,hi=pair_ci(avg(name,'success')-avg(control,'success'),d['family'][mask])
                paired.append(dict(group=group,method=name,control=control,parents=mask.sum(),
                    families=len(np.unique(d['family'][mask])),success=avg(name,'success').mean(),
                    utility=avg(name,'utility').mean(),delta_pp=100*delta,lo95_pp=100*lo,hi95_pp=100*hi))
    csv_out('post_episodes.csv',raw);csv_out('post_seeds.csv',by_seed);csv_out('post_paired.csv',paired)
    return paired

def score(d,model,period=None):
    pred=run_offline(model,d)
    plans=decision_table(pred)
    checks=audit(model,d,pred,plans)
    # Only after policy decisions are sealed may the scorer construct oracle or access results.
    oracle=physical_y(d).reshape(len(d['split']),12).argmax(1)
    plans['oracle']=(oracle//4,oracle%4)
    out=outcomes(d,plans)
    rows=[];stage=pred[0]
    for name,(p,a) in plans.items():
        scores=out[name]
        for i in range(len(p)):
            rows.append(dict(**label(d,i),method=name,pre_action=P[p[i]],action=A[a[i]],success=int(scores['success'][i]),
                      **{k:v[i] for k,v in scores.items() if k!='success'},predicted_now=stage['values'][i,0],
                      predicted_after_probe=stage['values'][i,1],margin=model.margin,
                      blind_commitment=A[stage['precommit'][i,p[i]]]))
    csv_out('decisions.csv',rows);csv_out('selected.csv',[r for r in rows if r['method']=='active'])
    table=summarise(d,out);pairs=comparisons(d,out)
    csv_out('performance.csv',table);csv_out('paired.csv',pairs)
    forecasts=world(d,pred,period);diag=diagnostic(d,pred);post=post_eval(d)
    mechanisms=causal_breakdown(d,plans,out)
    delay=evaluate_delay(d,pred,plans)
    main=lambda x:[row for row in x if row['group'] in ('test','ood')]
    return dict(checks=checks,performance=main(table),paired=pairs,dynamics=forecasts,diagnostics=main(diag),post=main(post),
                mechanisms=mechanisms,delay=delay)

def evaluate():
    verify()
    file=BENCH/'branches.npz'
    # Assert that the blind archive reuses the exact training prehistories and branch outcomes.
    locked=json.loads((OUT/'training.json').read_text(encoding='utf8'))
    training=load_rows(file,('train','val'))
    if keyed_payload(training)!=locked['train_payload']:raise RuntimeError('Training subset changed during assembly')
    data=load_rows(file,('test','ood'))
    assert not set(training['family'])&set(data['family']) and not set(training['parent_id'])&set(data['parent_id'])
    model=load();report=score(data,model,locked['period'])
    design=json.loads((BENCH.parent/'freeze'/'design.json').read_text(encoding='utf8'))
    report['checks']['pre_fault']=symptom_check(data,model,design['prefix_steps']-design['onset'])
    report.update(branches_sha256=digest(file),lock_sha256=digest(LOCK),parents=len(data['split']))
    dump_json('summary.json',report)
    for name in ('test','ood'):
        print(name,{r['method']:round(100*r['success'],2) for r in report['performance'] if r['group']==name})
        print('diagnosis',{r['stage']:round(100*r['accuracy'],2) for r in report['diagnostics'] if r['group']==name})
        print('posttraining',{r['method']:round(100*r['success'],2) for r in report['post'] if r['group']==name})
    print('audit',report['checks'])

if __name__=='__main__':evaluate()
