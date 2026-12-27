"""Read-only replication checks. Run from any directory with Python 3.12."""
from pathlib import Path
import sys, os, csv, json, math, hashlib, statistics
BASE = Path(__file__).resolve().parent
DATA = BASE / 'evidence'
sys.dont_write_bytecode = True
if not __debug__:
    raise RuntimeError('Run without -O to enable validation.')

def read(name, **filters):
    with (DATA / (name+'.csv')).open(encoding='utf-8-sig', newline='') as fd:
        return [r for r in csv.DictReader(fd) if all(r[k] == v for k,v in filters.items())]

def flag(x):
    assert x in ('True','False','1','0'), x
    return int(x in ('True','1'))

def paired(rows, group, key, field, expected, n):
    outcomes = {}
    for arm, count in expected.items():
        group_rows = [x for x in rows if x[group]==arm]
        by_id = {r[key]:flag(r[field]) for r in group_rows}
        assert len(group_rows)==len(by_id)==n, arm
        if outcomes:
            assert by_id.keys()==next(iter(outcomes.values())).keys()
        assert sum(by_id.values())==count, (arm, sum(by_id.values()), count)
        outcomes[arm] = by_id
    names=list(expected)
    a,b=[outcomes[k] for k in names[:2]]
    w=sum(a[k]>b[k] for k in a)
    l=sum(a[k]<b[k] for k in a)
    print(f'{field} / {n}: {expected} | {names[0]} vs {names[1]} +{w} -{l} ={n-w-l}')
    return outcomes

def audit():
    for split,counts in [('test', [248,249,234,196,180,160]), ('ood',[198,202,193,None,159,None])]:
        data=read('decisions', split=split)
        assert len(data)==384*12 and len({r['family'] for r in data})==96
        methods=['active','open_plan','immediate','wait','probe','probe_masked']
        paired(data,'method','parent_id','success',{m:c for m,c in zip(methods,counts) if c is not None},384)

def deep():
    import numpy as np
    sys.path.insert(0, str(BASE/'src'))
    from learning.model import load, run_offline, decision_table
    from learning.common import P,A
    from physics.core import Bench, Scenario
    rows={(r['parent_id'],r['method']):r for r in read('decisions', split='test')}
    with np.load(DATA/'holdout.npz', allow_pickle=False) as z:
        inputs={k:z[k] for k in ('pre_history','probe_history')}
        choices=decision_table(run_offline(load(), inputs))
        n=0
        for method,(prefix,action) in choices.items():
            for i,name in enumerate(z['parent_id'].astype(str)):
                r=rows[name,method]
                assert (P[prefix[i]],A[action[i]])==(r['pre_action'],r['action']), (name,method)
                assert int(z['success'][i,prefix[i],action[i]])==int(r['success'])
                n+=1
        assert n==4224
        print('Frozen policy, actions and outcomes matched:',n)
    sim=Bench()
    st=sim.prefix(Scenario(seed=10,cause='both'))
    saved=sim.serialize(st)
    ref=sim.finish(st,'normal')
    for action in A:
        alt=sim.finish(sim.restore(saved),action)
        assert np.isfinite(alt.obs).all()
        if action=='normal':
            np.testing.assert_allclose(alt.obs,ref.obs,atol=1e-10,rtol=0)
    print('MuJoCo snapshot and four continuations passed')

if __name__=='__main__':
    audit()
    if '--deep' in sys.argv:
        deep()
    print('PASS')
