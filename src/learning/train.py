"""Train, validate and freeze before opening the blind benchmark."""
from datetime import datetime,timezone
from pathlib import Path
import argparse
import json
import numpy as np
from .common import ROOT,OUT,BENCH,digest,load_rows,subset,csv_out,dump_json,physical_y,keyed_payload
from .model import fit_heads,gate_training,Policy,load,run_offline,decision_table
from .posttrain import train_post
from .mechanisms import cycle_estimate
from .delay import fit_delay
LOCK=ROOT/'freeze.json'

def train():
    # Separate file supplied by benchmark generator. Do not use the blind archive here.
    source=BENCH/'train.npz'
    data=load_rows(source,('train','val'),training=True)
    tr=subset(data,data['split']=='train');va=subset(data,data['split']=='val')
    assert len(va['split'])>0 and not set(tr['family'])&set(va['family'])
    print('Training on',len(tr['family']),'validation',len(va['family']),flush=True)
    heads=fit_heads(tr)
    gate,labels,a,fold=gate_training(tr)
    csv_out('gate_oof.csv',[dict(parent_id=s,family=tr['family'][i],fold=fold[i],
        immediate_action=a[i,0],probe_action=a[i,1],immediate_target=labels[i,0],probe_target=labels[i,1])
        for i,s in enumerate(tr['parent_id'])])
    policy=Policy(heads,gate,0.)
    validation=run_offline(policy,va)
    before=validation[0]
    scores=[]
    for tau in (0.,.02,.05,.10):
        before['probe']=before['values'][:,1]-before['values'][:,0]>tau
        p,a=decision_table(validation)['active']
        ix=np.arange(len(p)),p,a
        scores.append(dict(margin=tau,rate=float((p==2).mean()),completion=float(va['success'][ix].mean()),
                           value=float(physical_y(va)[ix].mean())))
    best=max(scores,key=lambda row:(row['value'],row['margin']))
    policy.margin=best['margin']
    policy.save(ROOT/'policy.npz')
    baseline=load()
    check=baseline.before(va['pre_history'][:4])
    np.testing.assert_allclose(check['ranked'],before['ranked'][:4],atol=1e-8,rtol=0.)
    print('Gate fit',scores,flush=True)
    updates=train_post(tr)
    fit_delay(tr,labels,fold)
    report={'train_parents':len(tr['family']),'validation_parents':len(va['family']),'gate_validation':scores,
            'best':best,'posttrain':updates,'train_payload':keyed_payload(data),'period':cycle_estimate(tr)}
    dump_json('training.json',report)
    return report

def freeze():
    files=['__init__.py','common.py','protocol.md','train.py','model.py','posttrain.py','evaluate.py',
           'mechanisms.py','delay.py','delay.npz',
           'policy.npz','post.npz','results/training.json','results/gate_oof.csv','../bench/data/train.npz',
           '../bench/freeze/design.json','../bench/freeze/families.json']
    hashes={f:digest(ROOT/f) for f in files}
    info=dict(utc=datetime.now(timezone.utc).isoformat(),fields=hashes,version='ARGOS-L1')
    if LOCK.exists():
        old=json.loads(LOCK.read_text(encoding='utf8'))
        if old['fields']!=hashes:raise RuntimeError('Archive already frozen with different inputs')
    else:LOCK.write_text(json.dumps(info,indent=2),encoding='utf8')
    print('Frozen',digest(LOCK))

def verify():
    info=json.loads(LOCK.read_text(encoding='utf8'))
    changed=[f for f,d in info['fields'].items() if digest(ROOT/f)!=d]
    if changed:raise RuntimeError('Changed after freeze: '+str(changed))
    print('Verified',len(info['fields']),'frozen files',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('train','freeze','verify'))
    cmd=parser.parse_args().command
    if cmd=='train':train()
    if cmd=='freeze':freeze()
    if cmd=='verify':verify()
