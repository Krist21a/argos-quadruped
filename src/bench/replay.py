"""Reintegrate selected leaves from physical snapshots and audit learning decisions."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
from functools import lru_cache
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from physics.core import ACTIONS, PREFIX_STEPS, PROBE_STEPS
from .design import PRE, FUTURE, DATA, LOCK, RESULTS, ROOT, HERE, locked, checksum, write_json
from .generate import digest, last32, require, vector_hash, worker, NAMES


@lru_cache(maxsize=1)
def checked():
    locked()
    return checksum(LOCK/"design.json")


def snapshot(parent_id):
    checked()
    if not re.fullmatch(r"[TVEX]\d{3}_[0-9a-f]{10}",str(parent_id)):
        raise ValueError("Unknown physical parent id")
    return (DATA/"snapshots"/f"{parent_id}.npz").read_bytes()


def run(raw,pre_action,action,delay=None):
    b=worker()
    root=b.restore(raw)
    if delay is not None:
        if pre_action!="immediate":
            raise ValueError("Explicit wait and probe cannot be combined in this audit")
        post=b.advance(root,"wait",steps=int(delay)) if delay else root
    else:
        post=root if pre_action=="immediate" else b.advance(root,pre_action)
    out=b.finish(post,action)
    return root,post,out


def execute(parent_id,pre_action="immediate",action="normal"):
    """Reintegrate one recorded branch from restorable history. Returns physics.core.Result."""
    if pre_action not in PRE or action not in ACTIONS:
        raise ValueError((pre_action,action))
    raw=snapshot(str(parent_id))
    root,post,out=run(raw,pre_action,action)
    family=parent_id.split("_")[0]
    with np.load(DATA/"parts"/(family+".npz"),allow_pickle=False) as z:
        i,=np.flatnonzero(z["parent_id"]==parent_id)
        pi,ai=PRE.index(pre_action),ACTIONS.index(action)
        require(hashlib.sha256(raw).hexdigest()==z["snapshot_sha256"][i],"snapshot mismatch")
        require(vector_hash(post)==z["post_hash"][i,pi],"history mismatch")
        require(digest(out)==z["leaf_hash"][i,pi,ai],"physical replay mismatch")
    return out


def verify_one(job):
    pid,p,a,expected=job
    raw=snapshot(pid)
    pre,post,out=run(raw,p,a)
    require(hashlib.sha256(raw).hexdigest()==expected["snapshot_sha256"],f"bad snapshot {pid}")
    require(vector_hash(pre)==expected["pre_hash"] and vector_hash(post)==expected["post_hash"],
            f"wrong causal parent {pid}")
    require(np.array_equal(last32(pre.obs),expected["pre_history"]),f"wrong pre history {pid}")
    require(np.array_equal(last32(post.obs),expected["probe_history"]),f"wrong observed history {pid}")
    ix=PREFIX_STEPS-1+np.asarray(FUTURE)
    require(np.array_equal(out.obs[ix],expected["future"]),f"forecast target mismatch {pid}")
    fingerprint=digest(out)
    require(fingerprint==expected["leaf_hash"],f"wrong trajectory {pid}")
    deltas={k:abs(float(getattr(out,v))-float(expected[k])) for k,v in NAMES.items()}
    require(max(deltas.values())<1e-10,f"wrong outcome {pid}")
    return dict(parent_id=pid,pre_action=p,action=a,matched=True,sha256=fingerprint,
                max_error=max(deltas.values()),success=int(out.success),utility=out.score,progress=out.progress,
                fall=int(out.fall),actual_probe_steps=post.step-pre.step)


def read_number(x):
    if x.lower() in ("true","false"):
        return float(x.lower()=="true")
    return float(x)


def audit_selected(path,workers):
    checked()
    with path.open(encoding="utf-8-sig",newline="") as f:
        selected=list(csv.DictReader(f))
    with np.load(DATA/"branches.npz",allow_pickle=False) as archive:
        names=["parent_id","split","pre_history","probe_history","pre_hash","post_hash","future",
               "leaf_hash","snapshot_sha256",*NAMES]
        data={k:archive[k] for k in names}
    ids={k:i for i,k in enumerate(data["parent_id"]) if data["split"][i] in ("test","ood")}
    require(len(selected)==len(ids) and set(r["parent_id"] for r in selected)==set(ids),
            "selected.csv must contain exactly one command per held-out parent")
    jobs=[]
    max_reported_delta=0.
    for row in selected:
        pid,p,a=row["parent_id"],row["pre_action"],row["action"]
        i,pi,ai=ids[pid],PRE.index(p),ACTIONS.index(a)
        require(row["split"]==data["split"][i],f"crossed split {pid}")
        expected={k:data[k][i,pi,ai] for k in ("future","leaf_hash",*NAMES)}
        expected.update({k:data[k][i,pi] for k in ("probe_history","post_hash")})
        expected.update({k:data[k][i] for k in ("pre_history","pre_hash","snapshot_sha256")})
        for k in ("success","utility","progress","fall"):
            diff=abs(read_number(row[k])-float(expected[k]))
            require(diff<1e-6,f"reported {k} differs {pid}: {diff}")
            max_reported_delta=max(diff,max_reported_delta)
        jobs.append((pid,p,a,expected))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(verify_one,jobs,chunksize=8))
    with (RESULTS/"replay_selected.csv").open("w",encoding="utf-8",newline="") as file:
        w=csv.DictWriter(file,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    report=dict(selected_sha256=checksum(path),design_sha256=checked(),
                selected=len(rows),exact_physical_digests=sum(r["matched"] for r in rows),
                exact_history_pairs=len(rows),max_metric_error=max(r["max_error"] for r in rows),
                max_csv_roundoff=max_reported_delta,pre_actions=dict(Counter(r["pre_action"] for r in rows)),
                split_counts=dict(Counter(r["split"] for r in selected)),
                results_sha256=checksum(RESULTS/"replay_selected.csv"))
    write_json(RESULTS/"replay_selected.json",report)
    print(report)


def export(parent_id,pre_action,action,path):
    out=execute(parent_id,pre_action,action)
    final=path.resolve()
    if not final.is_relative_to(HERE) or final.suffix!=".npz":
        raise ValueError("Export into bench as an .npz file")
    final.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(final,parent_id=parent_id,pre_action=pre_action,action=action,
                       design_sha256=checked(),digest=digest(out),obs=out.obs,
                       success=out.success,progress=out.progress,utility=out.score,fall=out.fall,**out.trace)
    print(parent_id,pre_action,action,"success",out.success,"progress",out.progress,"saved",final.name)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--parent")
    p.add_argument("--pre",choices=PRE,default="immediate")
    p.add_argument("--action",choices=ACTIONS,default="normal")
    p.add_argument("--output",type=Path,default=RESULTS/"one_replay.npz")
    p.add_argument("--selected",type=Path,nargs="?",const=ROOT/"learning"/"results"/"selected.csv")
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    if args.selected:
        audit_selected(args.selected,args.workers)
    elif args.parent:
        export(args.parent,args.pre,args.action,args.output)
    else:
        p.error("choose --selected or --parent")
