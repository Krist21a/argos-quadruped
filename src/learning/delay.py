"""Secondary, independent decision experiment: can the controller afford 100 ms of passive waiting?"""
import numpy as np
from .common import ROOT,P,A,csv_out,physical_y,pair_ci
from .model import fit_head,emit,fit_kernel,apply_kernel,features

def fit_delay(tr,labels,fold):
    v=physical_y(tr)
    actual=tr['success'][:,:2].any(axis=2)
    missed=actual[:,0]&~actual[:,1]
    gained=~actual[:,0]&actual[:,1]
    # OOF policy payoff and physical feasibility are different labels. Predict both.
    wait_label=np.empty(len(v));wait_action=np.empty(len(v),int)
    for group in np.unique(fold):
        hold=fold==group
        data={k:x[~hold] for k,x in tr.items()}
        head=fit_head(data,1)
        choice=emit(head,tr['probe_history'][hold,1])['ranked'].argmax(1)
        wait_action[hold]=choice
        wait_label[hold]=v[hold,1,choice]
    target=np.column_stack([labels[:,0],wait_label,missed,gained])
    gate=fit_kernel(features(tr['pre_history']),target,.27)
    np.savez_compressed(ROOT/'delay.npz',**gate)
    csv_out('delay_oof.csv',[dict(parent_id=pid,fold=fold[i],wait_action=A[wait_action[i]],
        immediate_value=labels[i,0],wait_value=wait_label[i],lose_option=int(missed[i]),gain_option=int(gained[i]))
        for i,pid in enumerate(tr['parent_id'])])

def gate_scores(h):
    with np.load(ROOT/'delay.npz',allow_pickle=False) as z:params={k:z[k] for k in z.files}
    y=apply_kernel(params,features(h))
    y[:,2:]=np.clip(y[:,2:],0.,1.)
    return y

def evaluate_delay(d,pred,plans):
    y=gate_scores(d['pre_history'])
    now,wait,lost,gain=y.T
    net=wait-now
    # Conditions are fixed in advance, no test-label access. Both procedures use the
    # exact immediate and wait action selectors evaluated in the main experiment.
    choices={'immediate':np.zeros(len(y),bool),'always_wait':np.ones(len(y),bool),
             'value_only':net>.02,'window_aware':net+.5*(gain-lost)>.02}
    raw=[];summary=[]
    feasible=d['success'][:,:2].any(2)
    missed=feasible[:,0]&~feasible[:,1];gained=~feasible[:,0]&feasible[:,1]
    successes={}
    for name,use in choices.items():
        p=use.astype(int)
        a=np.where(use,plans['wait'][1],plans['immediate'][1])
        ix=(np.arange(len(d['split'])),p,a)
        successes[name]=d['success'][ix].astype(float)
        for i,pid in enumerate(d['parent_id']):
            raw.append(dict(parent_id=pid,family=d['family'][i],split=d['split'][i],method=name,
                pre_action=P[p[i]],action=A[a[i]],pred_now=now[i],pred_wait=wait[i],pred_lost=lost[i],pred_gain=gain[i],
                success=int(successes[name][i]),real_lost=int(missed[i]),real_gain=int(gained[i]),utility=d['utility'][ix][i]))
    for group in ('test','ood'):
        m=d['split']==group
        if not m.any():continue
        fam=d['family'][m]
        for name,use in choices.items():
            delta,lo,hi=pair_ci((successes[name]-successes['value_only'])[m],fam)
            summary.append(dict(group=group,method=name,n=int(m.sum()),wait=int(use[m].sum()),success=successes[name][m].mean(),
                changed=int(np.sum(use[m]!=choices['value_only'][m])),lost_options=int(missed[m].sum()),
                gained_options=int(gained[m].sum()),waited_despite_loss=int(np.sum(use[m]&missed[m])),
                waited_and_gained=int(np.sum(use[m]&gained[m])),delta_vs_value_pp=100*delta,lo95_pp=100*lo,hi95_pp=100*hi,
                lost_brier=np.mean(np.square(lost[m]-missed[m])),gain_brier=np.mean(np.square(gain[m]-gained[m]))))
    csv_out('delay_decisions.csv',raw);csv_out('delay_summary.csv',summary)
    return summary
