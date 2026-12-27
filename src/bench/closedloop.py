"""Live MuJoCo integration from reset with the frozen learned policy and fixed memory read.

No evaluation table is read until each parent has produced actual actions and outcomes.
This adds an execution check; it does not train or retune either policy.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from physics.core import Scenario, ACTIONS
from learning.model import load
from learning.train import LOCK as LEARNER_LOCK, verify
from .design import DATA, RESULTS, ROOT, LOCK, CAUSES, PRE, DELAYS, checksum, locked, write_json
from .generate import require, digest, vector_hash, worker
from .transfer import MODES,controller,infer,save_csv


@lru_cache(maxsize=1)
def policies():
    with np.load(RESULTS/"belief.npz",allow_pickle=False) as z:
        memory=tuple(z[k] for k in ("center","scale","w","bias"))
    return load(),memory


def integrate(params):
    config,cause=params
    b=worker()
    policy,memory=policies()
    root=b.prefix(Scenario(**config,cause=cause))
    pre_key=vector_hash(root)
    t0=time.perf_counter_ns()
    first=policy.before(root.obs[None,-32:])
    ask=bool(first["probe"][0])
    before_us=(time.perf_counter_ns()-t0)/1000
    after_us=None
    if ask:
        prefix=b.advance(root,"probe")
        t0=time.perf_counter_ns()
        second=policy.after(prefix.obs[None,-32:],2)
        a=int(np.argmax(second["ranked"][0]))
        after_us=(time.perf_counter_ns()-t0)/1000
    else:
        prefix=root
        a=int(first["precommit"][0,0])
    out=b.finish(prefix,ACTIONS[a])
    result=dict(pre_hash=pre_key,post_hash=vector_hash(prefix),leaf_hash=digest(out),
                pre_action="probe" if ask else "immediate",action=ACTIONS[a],success=int(out.success),
                utility=out.score,progress=out.progress,fall=int(out.fall),
                before_us=before_us,after_us=after_us)
    # Independent mechanism branch, run at the prescribed fixed delay from the same reset.
    wait=b.advance(root,"wait")
    p=infer(wait.obs[None],memory)[0]
    delayed=b.advance(wait,"wait",steps=50)
    options=[controller(delayed.obs,p,m) for m in MODES]
    digests={k:digest(b.finish(delayed,ACTIONS[k])) for k in set(options)}
    return result,options,digests,vector_hash(delayed)


def main(workers):
    verify()
    plan=locked()
    rows=[(r["config"],c) for r in plan if r["split"] in ("test","ood") for c in CAUSES]
    t0=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        generated=[]
        for idx,r in enumerate(pool.map(integrate,rows,chunksize=4)):
            generated.append(r)
            if idx%128==0:
                print("from reset",idx+1,len(rows),round(time.monotonic()-t0,2),flush=True)
    # Only now use the archived decisions and offline labels to check the run.
    selected=ROOT/"learning"/"results"/"selected.csv"
    with selected.open(encoding="utf-8-sig",newline="") as f:
        ref={row["parent_id"]:row for row in csv.DictReader(f)}
    with (RESULTS/"memory_actions.csv").open(encoding="utf-8",newline="") as f:
        ref_mem={(r["parent_id"],r["mode"]):r["action"] for r in csv.DictReader(f)}
    with np.load(DATA/"windows.npz",allow_pickle=False) as z:
        index=DELAYS.index(60)
        delayed=z["state_hash"][:,index]
        memory_leaf=z["leaf_hash"][:,index]
        target=z["parent_id"]
    with np.load(DATA/"branches.npz",allow_pickle=False) as z:
        blind=np.isin(z["split"],("test","ood"))
        truth={k:z[k][blind] for k in ("parent_id","pre_hash","post_hash","leaf_hash","split")}
    require(np.array_equal(target,truth["parent_id"]) and len(target)==len(ref)==len(generated),"coverage")
    outputs=[]
    memory_count=0
    choices=[]
    for i,(entry,actions,hashes,post_hash) in enumerate(generated):
        pid=target[i]
        rr=ref[pid]
        a=ACTIONS.index(entry["action"])
        p=PRE.index(entry["pre_action"])
        require(entry["pre_hash"]==truth["pre_hash"][i] and entry["post_hash"]==truth["post_hash"][i,p],
                f"physical input mismatch {pid}")
        require(all(rr[k]==entry[k] for k in ("action","pre_action")),f"choice mismatch {pid}")
        require(entry["leaf_hash"]==truth["leaf_hash"][i,p,a] and int(rr["success"])==entry["success"],
                f"trajectory mismatch {pid}")
        require(post_hash==delayed[i],f"incorrect delay {pid}")
        for m,j in zip(MODES,actions):
            require(ACTIONS[j]==ref_mem[pid,m] and hashes[j]==memory_leaf[i,j],f"map mismatch {pid}/{m}")
        memory_count+=len(hashes)
        choices.append(dict(parent_id=pid,**dict(zip(MODES,[ACTIONS[j] for j in actions])),delay_hash=post_hash))
        outputs.append(dict(parent_id=pid,split=truth["split"][i],**entry))
    save_csv("from_reset.csv",outputs)
    save_csv("from_reset_memory.csv",choices)
    def lat(field):
        a=[o[field] for o in outputs if o[field] is not None]
        return dict(n=len(a),microsecond_p50_p95_p99=np.percentile(a,[50,95,99]).round(1).tolist(),
                    above_10ms=int(sum(x>10000 for x in a)))
    report=dict(active_matches=len(outputs),prefix_matches=len(outputs),absolute_observation_replay=True,
                pre_action_counts=dict(Counter(r["pre_action"] for r in outputs)),
                memory_mode_comparisons=len(outputs)*len(MODES),memory_distinct_integrations=memory_count,
                learner_lock=checksum(LEARNER_LOCK),physical_lock=checksum(LOCK/"design.json"),
                belief_sha256=checksum(RESULTS/"belief.npz"),selected_sha256=checksum(selected),
                workers=workers,before=lat("before_us"),after=lat("after_us"),
                note="Inference timing only. Concurrent CPU work and process scheduling affect timings.")
    write_json(RESULTS/"from_reset.json",report)
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=2)
    main(p.parse_args().workers)
