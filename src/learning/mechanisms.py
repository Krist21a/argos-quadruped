"""Additional pre-specified causal contrasts and a cycle-matched forecast comparator."""
import numpy as np
from .common import BENCH, CHANNELS, HORIZONS, P, csv_out, pair_ci

def cycle_estimate(tr):
    """Infer period solely from the history of phase sin/cos available to the controller."""
    h=tr['pre_history']
    angle=np.unwrap(np.arctan2(h[:,:,29],h[:,:,30]),axis=1)
    period=int(round(2*np.pi/np.median(np.diff(angle,axis=1))))
    if not (2<=period<=79):raise ValueError('estimated cycle longer than available prefix')
    return period

def cycle_baseline(d,period):
    # This comparator gets the LONGER observed prefix. No saved post-decision samples
    # are read. Odometer is unwrapped by adding the most recent full-cycle increment.
    pre=[]
    with np.load(BENCH/'prefixes.npz',allow_pickle=False) as prefixes:
        for i,key in enumerate(d['parent_id']):
            h=prefixes[key]
            assert np.array_equal(d['pre_history'][i],h[-32:])
            pre.append(h)
    pre=np.stack(pre)
    ts=np.array(HORIZONS)//10
    cycles=(ts+period-1)//period
    idx=len(pre[0])-1+ts-cycles*period
    assert idx.max()<pre.shape[1] and idx.min()>=0
    forecast=np.take(pre[:,idx],CHANNELS,axis=-1).copy()
    forecast[:,:,5]+=cycles[None,:]*(pre[:,-1,7]-pre[:,-period-1,7])[:,None]-pre[:,-1,7,None]
    return np.broadcast_to(forecast[:,None],(len(pre),12,4,len(CHANNELS)))

def causal_breakdown(d,plans,out):
    records=[];changes=[];gated=[]
    for group in ('test','ood'):
        mask=d['split']==group;fam=d['family'][mask]
        if not mask.any():continue
        for name,blind in (('probe','probe_masked'),('wait','wait_masked'),('active','active_masked')):
            assert np.array_equal(plans[name][0],plans[blind][0])
            for key in ('success','utility'):
                x=out[name][key][mask]
                y=out[blind][key][mask]
                z=out['immediate'][key][mask]
                assert np.allclose(x-z,(x-y)+(y-z))
                for component,a,b in [('net',x,z),('information',x,y),('blind_vs_immediate',y,z)]:
                    v,lo,hi=pair_ci(a-b,fam)
                    records.append(dict(group=group,method=name,metric=key,term=component,
                        delta=v,lo95=lo,hi95=hi,n=len(x),gain_count=int((a>b).sum()),loss_count=int((a<b).sum())))
            changed=plans[name][1][mask]!=plans[blind][1][mask]
            changes.append(dict(group=group,method=name,changed=int(changed.sum()),parents=len(changed),
                                acquired=int((plans[name][0][mask]!=0).sum())))
        # Difference between waiting and probing controls for a 100 ms time cost.
        for a,b in (('probe','wait'),('probe_masked','wait_masked'),('active','immediate'),
                    ('active','no_body'),('active','no_rollout')):
            changed=np.any(np.stack([plans[a][k][mask]!=plans[b][k][mask] for k in (0,1)]),axis=0)
            changes.append(dict(group=group,method=a+'_vs_'+b,changed=int(changed.sum()),parents=len(changed),
                          acquired=int((plans[a][0][mask]!=0).sum())))
        for i in np.flatnonzero(mask):
            now=out['immediate']['success'][i];probe=out['probe']['success'][i]
            active=out['active']['success'][i];sel=plans['active'][0][i]==2
            gated.append(dict(group=group,parent_id=d['parent_id'][i],family=d['family'][i],acquired=int(sel),
                success_now=int(now),success_probe=int(probe),success_active=int(active),
                could_gain=int(probe>now),could_lose=int(probe<now),
                decision_regret=int(max(now,probe)-active)))
    csv_out('mechanism.csv',records);csv_out('action_changes.csv',changes);csv_out('gate_decisions.csv',gated)
    return dict(effect_terms=records,changes=changes)

def symptom_check(d,model,onset_history):
    """Confirm siblings agree before the fault; this control never enters the policy."""
    h=d['pre_history'].copy()
    if onset_history>0:
        h[:,-onset_history:]=h[:,-onset_history-1:-onset_history]
    for f in np.unique(d['family']):
        members=h[d['family']==f]
        assert len(members)==4 and np.array_equal(members,np.broadcast_to(members[:1],members.shape))
    p=model.before(h)['belief']
    labels=np.column_stack([d['ground_truth']==name for name in ('normal','slip','weak','both')]).argmax(1)
    return dict(cut_last_ticks=onset_history,equal_prefixes=True,pre_fault_top1=float((p.argmax(1)==labels).mean()))
