"""Measured discrete recovery windows. No binary search and no adaptive delay selection."""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path

import numpy as np

from physics.core import ACTIONS, DT, PROBE_STEPS
from .design import (DATA, DELAYS, RESULTS, LOCK, checksum, locked, write_json)
from .generate import NAMES, digest, require, worker, vector_hash


def task(pid):
    b=worker()
    raw=(DATA/"snapshots"/f"{pid}.npz").read_bytes()
    root=b.restore(raw)
    arrays={k:np.zeros((len(DELAYS),len(ACTIONS)),dtype=bool if k in ("success","fall","revisit") else float)
            for k in NAMES}
    branch_hash=np.empty((len(DELAYS),len(ACTIONS)),dtype="<U64")
    state_hash=[]
    post=root
    prev=0
    for j,d in enumerate(DELAYS):
        if d!=prev:
            post=b.advance(post,"wait",steps=d-prev)
        prev=d
        before=vector_hash(post)
        for a,action in enumerate(ACTIONS):
            out=b.finish(post,action)
            for key,attr in NAMES.items():
                arrays[key][j,a]=getattr(out,attr)
            branch_hash[j,a]=digest(out)
        require(vector_hash(post)==before,f"{pid}: mutable delayed state")
        state_hash.append(before)
    return dict(parent_id=pid,leaf_hash=branch_hash,state_hash=state_hash,**arrays)


def intervals(mask):
    i=0
    runs=[]
    for val,entries in groupby(mask):
        count=sum(1 for _ in entries)
        if val:
            runs.append([DELAYS[i],DELAYS[i+count-1]])
        i+=count
    return runs


def classify(mask):
    runs=intervals(mask)
    if not runs:
        return "never"
    if np.all(mask):
        return "always"
    if len(runs)>1:
        return "reopened"
    if mask[0]:
        return "closes"
    return "late_open"


def boot(vector,families):
    ids=np.unique(families)
    block=np.stack([vector[families==key].mean(axis=0) for key in ids])
    rng=np.random.default_rng(17051)
    idx=rng.integers(0,len(block),(2000,len(block)))
    return np.quantile(block[idx].mean(axis=1),[.025,.975],axis=0).round(5).tolist()


def summarize(arrays):
    success=arrays["success"]
    masks=success.any(axis=2)
    normal=success[:,0,0]
    family=arrays["family"]
    output=dict(delays_ms=[round(d*DT*1000) for d in DELAYS],actions=list(ACTIONS),
                new_branches=int(success.size),identical_normal=int(np.prod(masks.shape)),
                bitwise_duplicates=int(len(masks)*2*len(ACTIONS)),groups={})
    rows=[]
    categories=np.array([classify(x) for x in masks])
    for i,(pid,mask,kind) in enumerate(zip(arrays["parent_id"],masks,categories)):
        rows.append(dict(parent_id=pid,split=arrays["split"][i],subtype=arrays["subtype"][i],
                         cause=arrays["ground_truth"][i],nominal_success=bool(normal[i]),kind=kind,
                         mask="".join("1" if x else "0" for x in mask),right_censored=bool(mask[-1]),
                         observed_runs_ms=json.dumps([[10*a,10*b] for a,b in intervals(mask)]),
                         action_masks=" / ".join("".join(str(int(x)) for x in row) for row in success[i].T)))
    with (RESULTS/"windows.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for split in ("test","ood"):
        for failed_only in (False,True):
            subset=(arrays["split"]==split)&(~normal if failed_only else True)
            m=masks[subset]
            if not len(m):
                continue
            counts=Counter(categories[subset])
            out=dict(n=len(m),families=len(np.unique(family[subset])),patterns=dict(counts),
                     right_censored=int(m[:,-1].sum()),recoverable=m.sum(axis=0).tolist(),
                     paired_family_ci=boot(m,family[subset]),per_action_counts=success[subset].sum(axis=0).tolist(),
                     lost_by_100ms=int(np.sum(m[:,0]&~m[:,DELAYS.index(PROBE_STEPS)])),
                     gained_by_100ms=int(np.sum(~m[:,0]&m[:,DELAYS.index(PROBE_STEPS)])))
            key=split+("_nominal_failed" if failed_only else "")
            output["groups"][key]=out
            print(key,out["n"],counts,out["recoverable"])
        for name in np.unique(arrays["ground_truth"]):
            subset=(arrays["split"]==split)&(arrays["ground_truth"]==name)
            output["groups"][split+"_"+name]=dict(n=int(subset.sum()),patterns=dict(Counter(categories[subset])),
                                                        recoverable=masks[subset].sum(axis=0).tolist())
    write_json(RESULTS/"windows.json",output)


def generate(workers):
    locked()
    with np.load(DATA/"branches.npz",allow_pickle=False) as z:
        blind=np.isin(z["split"],["test","ood"])
        keys=("parent_id","split","subtype","family","ground_truth","leg")
        meta={k:z[k][blind] for k in keys}
        expected=z["leaf_hash"][blind]
        roots=z["post_hash"][blind]
        snaps=z["snapshot_sha256"][blind]
    folder=DATA/"windows_parts"
    folder.mkdir(exist_ok=True)
    for name,h in zip(meta["parent_id"],snaps):
        require(checksum(DATA/"snapshots"/(str(name)+".npz"))==h,"state hash mismatch")
    todo=[pid for pid in meta["parent_id"] if not (folder/(pid+".npz")).exists()]
    t=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n,entry in enumerate(pool.map(task,todo,chunksize=2)):
            path=folder/(entry["parent_id"]+".npz")
            with path.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(f,**entry,design_sha256=checksum(LOCK/"design.json"))
            path.with_suffix(".tmp").replace(path)
            if n%48==0:
                print("delays",n+1,len(todo),round(time.monotonic()-t,1),"s",flush=True)
    arrays={}
    for pid in meta["parent_id"]:
        with np.load(folder/(pid+".npz"),allow_pickle=False) as z:
            require(str(z["design_sha256"])==checksum(LOCK/"design.json"),"wrong delay lock")
            for k in z.files:
                if k!="design_sha256":
                    arrays.setdefault(k,[]).append(z[k])
    arrays={k:np.stack(values) for k,values in arrays.items()}
    require(np.array_equal(arrays["parent_id"],meta["parent_id"]),"delay parent order")
    arrays.update(meta)
    arrays["delays"]=np.array(DELAYS)
    arrays["actions"]=np.array(ACTIONS)
    for a,d in enumerate((0,PROBE_STEPS)):
        j=DELAYS.index(d)
        require(np.array_equal(arrays["leaf_hash"][:,j],expected[:,a]),f"daylight at {d}: rerun differs")
        require(np.array_equal(arrays["state_hash"][:,j],roots[:,a]),"delay root drift")
    require(np.all(arrays["leaf_hash"][:,:,0]==expected[:,0,0,None]),"normal branch changed with delay")
    locked()
    np.savez_compressed(DATA/"windows.npz",**arrays,design_sha256=checksum(LOCK/"design.json"))
    summarize(arrays)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--summarize",action="store_true")
    args=parser.parse_args()
    if args.summarize:
        with np.load(DATA/"windows.npz",allow_pickle=False) as z:
            summarize(dict(z))
    else:
        generate(args.workers)
