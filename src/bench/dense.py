"""Post-F1 sensitivity audit, 10 ms grid. This never changes primary F1 decisions."""
from __future__ import annotations
import argparse
import csv
import json
import time
from datetime import datetime,timezone
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby

import numpy as np
from physics.core import ACTIONS, GOAL_SCALE, HORIZON, DT
from .design import DATA, RESULTS, HERE, LOCK, DELAYS, locked, write_json, checksum
from .generate import require, worker, digest, vector_hash
from .replay import snapshot

EXTRA=tuple(i for i in range(91) if i not in DELAYS)
FOLDER=HERE/"dense"


def freeze():
    locked()
    if (FOLDER/"lock.json").exists():
        raise FileExistsError("Sensitivity spec already locked")
    with np.load(DATA/"windows.npz",allow_pickle=False) as z:
        chosen=np.flatnonzero(~z["success"][:,0,0])
        ids=z["parent_id"][chosen]
    write_json(FOLDER/"lock.json",dict(tag="F1-D10",status="post-hoc sensitivity analysis",
       frozen_utc=datetime.now(timezone.utc).isoformat(),script=checksum(__file__),
       grid=EXTRA,windows=checksum(DATA/"windows.npz"),base=checksum(LOCK/"design.json"),
       selection="Every test and OOD parent failing nominal no-intervention control.",
       ids=ids.tolist(),actions=list(ACTIONS[1:]),constant_normal="Retain physically identical normal without mode change.",
       sensitivity="Retain passing leaves with >=5 mm extra progress, then discard rescue runs shorter than three sampled ticks."))


def execute_one(pid):
    b=worker()
    root=b.restore(snapshot(pid))
    post=root
    labels=np.zeros((len(EXTRA),3),bool)
    progress=np.zeros((len(EXTRA),3),float)
    hashes=np.empty((len(EXTRA),3),dtype="S32")
    normal=b.finish(root,ACTIONS[0])
    require(not normal.success,"unexpected nominal success")
    goal=root.sc.speed*HORIZON*DT*GOAL_SCALE
    prev=0
    for idx,d in enumerate(EXTRA):
        post=b.advance(post,"wait",steps=d-prev)
        prev=d
        for j,a in enumerate(ACTIONS[1:]):
            out=b.finish(post,a)
            labels[idx,j]=out.success
            progress[idx,j]=out.progress-goal
            hashes[idx,j]=bytes.fromhex(digest(out))
        if d in (1,45,89):
            require(digest(b.finish(post,ACTIONS[0]))==digest(normal),"normal continuation diverged")
    return dict(parent_id=pid,additional=labels,margin=progress,leaf_digest=hashes,
                nominal_digest=digest(normal),goal=goal)


def runs(x):
    first=0
    out=[]
    for v,g in groupby(x):
        n=sum(1 for _ in g)
        if v:
            out.append([first*10,(first+n-1)*10])
        first+=n
    return out


def main(n):
    locked()
    lock=json.loads((FOLDER/"lock.json").read_text())
    require(lock["script"]==checksum(__file__) and lock["windows"]==checksum(DATA/"windows.npz"),"D10 drift")
    temp=FOLDER/"parts"
    temp.mkdir(exist_ok=True)
    start=time.monotonic()
    todo=[pid for pid in lock["ids"] if not (temp/f"{pid}.npz").exists()]
    with ProcessPoolExecutor(max_workers=n) as pool:
        for idx,r in enumerate(pool.map(execute_one,todo,chunksize=1)):
            path=temp/f"{r['parent_id']}.npz"
            with path.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(f,**r,lock=checksum(FOLDER/"lock.json"))
            path.with_suffix(".tmp").replace(path)
            if idx%20==0:
                print(f"{idx+1}/{len(todo)}  {time.monotonic()-start:.1f}s",flush=True)
    collected={}
    for pid in lock["ids"]:
        with np.load(temp/f"{pid}.npz",allow_pickle=False) as z:
            require(str(z["lock"])==checksum(FOLDER/"lock.json"),"stale D10 item")
            for k in z.files:
                if k!="lock":
                    collected.setdefault(k,[]).append(z[k])
    rows={k:np.stack(v) for k,v in collected.items()}
    with np.load(DATA/"windows.npz",allow_pickle=False) as z:
        ids=np.flatnonzero(~z["success"][:,0,0])
        require(np.array_equal(rows["parent_id"],z["parent_id"][ids]),"D10 identity")
        require(np.array_equal(rows["nominal_digest"],z["leaf_hash"][ids,0,0]),"root mismatch")
        split=z["split"][ids]
        actual=np.zeros((len(ids),91,3),bool)
        actual[:,DELAYS]=z["success"][ids,:,1:]
        actual[:,EXTRA]=rows["additional"]
        margin=np.zeros(actual.shape)
        margin[:,DELAYS]=z["progress"][ids,:,1:]-rows["goal"][:,None,None]
        margin[:,EXTRA]=rows["margin"]
    np.savez_compressed(FOLDER/"grid.npz",parent_id=rows["parent_id"],split=split,
                        success=actual,margin=margin,actions=np.asarray(ACTIONS[1:]),delay_ms=np.arange(91)*10,
                        extra_digest=rows["leaf_digest"],extra_ms=10*np.array(EXTRA))
    report=dict(fine_branches=int(rows["additional"].size), control_replays=len(ids)*4, groups={})
    lines=[]
    for i,pid in enumerate(rows["parent_id"]):
        full=actual[i].any(axis=1)
        stricter=(actual[i]&(margin[i]>=.005)).any(axis=1)
        before=runs(full[list(DELAYS)])
        intervals=runs(full)
        robust=[(a,b) for a,b in runs(stricter) if b-a>=20]
        lines.append(dict(parent_id=pid,split=split[i],sparse_reopen=int(len(before)>=2),
                          dense_reopen=int(len(intervals)>=2),robust_reopen=int(len(robust)>=2),
                          missed_by_sparse=int(full.any() and not full[list(DELAYS)].any()),
                          count_sparse=int(full[list(DELAYS)].sum()),count_fine=int(full.sum()),
                          fine_runs_ms=json.dumps(intervals),robust_runs_ms=json.dumps(robust)))
    with (FOLDER/"intervals.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=lines[0].keys())
        w.writeheader()
        w.writerows(lines)
    for part in ("test","ood"):
        group=[r for r in lines if r["split"]==part]
        report["groups"][part]=dict(n=len(group),
            sparse_with_robust_reopening=sum(r["sparse_reopen"]*r["robust_reopen"] for r in group),
            **{k:sum(r[k] for r in group) for k in ("sparse_reopen","dense_reopen","robust_reopen","missed_by_sparse")})
    write_json(FOLDER/"summary.json",report)
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cmd",choices=("lock","run"))
    p.add_argument("--workers",type=int,default=6)
    args=p.parse_args()
    if args.cmd=="lock":
        freeze()
    else:
        main(args.workers)
