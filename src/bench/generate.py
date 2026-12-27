"""Collect 3x4 paired continuations per saved MuJoCo state. No learned policy."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from physics import core
from physics.core import Scenario, Bench, OBS, ACTIONS, PROBE_STEPS
from .design import (PRE, CAUSES, FUTURE, HERE, DATA, ROOT, LOCK, RESULTS, scenario_row,
                     locked, checksum, write_json)

NAMES = {"success":"success","utility":"score","progress":"progress","fall":"fall",
         "slip":"slip","work":"work","peak_tilt":"peak_tilt","time":"time","revisit":"revisit"}
TRACES = ("qpos","q_end","qvel","foot","force","mu","contact_mu","in_patch","tau","u","t",
          "t_sample","patch","work","slip","ref","body_force","substep_mu")
BENCH = None


def worker():
    global BENCH
    if BENCH is None:
        BENCH=Bench()
    return BENCH


def require(expr, message):
    if not expr:
        raise RuntimeError(message)


def last32(obs):
    obs=np.asarray(obs)
    require(obs.ndim==2 and obs.shape[1]==len(OBS) and np.isfinite(obs).all(), "bad observation")
    return np.pad(obs[-32:],((max(0,32-len(obs)),0),(0,0)),mode="edge")


def vector_hash(snapshot):
    h=hashlib.sha256()
    for arr in [snapshot.state,snapshot.obs,*(snapshot.trace[k] for k in sorted(snapshot.trace))]:
        h.update(np.asarray(arr).tobytes())
    return h.hexdigest()


def digest(out):
    h=hashlib.sha256()
    for arr in (out.obs, *(out.trace[k] for k in TRACES)):
        h.update(np.asarray(arr).tobytes())
    h.update(np.asarray([getattr(out,n) for n in NAMES.values()],dtype="<f8").tobytes())
    return h.hexdigest()


def equal(a,b):
    return a.step==b.step and a.sc==b.sc and vector_hash(a)==vector_hash(b)


def parent(row, cause, pilot=False, replay=False):
    b = worker()
    sc=Scenario(**row["config"],cause=cause)
    # Opaque suffix avoids encoding the intervention index in filenames.
    suffix=hashlib.sha256((row["family"]+"/"+cause).encode()).hexdigest()[:10]
    pid=f"{row['family']}_{suffix}"
    pre=b.prefix(sc)
    prefix_hash=vector_hash(pre)
    packed=b.serialize(pre)
    restored=b.restore(packed)
    require(equal(pre,restored), f"{pid}: serialization altered state")
    if not pilot:
        snap_path=DATA/"snapshots"/f"{pid}.npz"
        snap_path.parent.mkdir(exist_ok=True,parents=True)
        snap_path.write_bytes(packed)
    ready=[restored,b.advance(restored,"wait"),b.advance(restored,"probe")]
    require(equal(pre,restored),f"{pid}: advance mutated input")
    if replay:
        require(equal(ready[1],b.prefix(sc,delay=PROBE_STEPS)), f"{pid}: wait != delayed prefix")
    pre_len=len(pre.obs)
    labels={name:np.zeros((3,len(ACTIONS)),dtype=bool if name in ("success","fall","revisit") else float)
            for name in NAMES}
    leaf_hash = np.empty((3,len(ACTIONS)),dtype="<U64")
    future=np.zeros((3,len(ACTIONS),len(FUTURE),len(OBS)))
    valid=np.zeros(future.shape[:-1],dtype=bool)
    trace, before_hash = {}, []
    for pi,post in enumerate(ready):
        require(np.array_equal(post.obs[:pre_len],pre.obs),f"{pid}: unequal pre-action history")
        require(post.step==pre.step+(PROBE_STEPS if pi else 0), "unexpected pre-action duration")
        before_hash.append(vector_hash(post))
        for ai,action in enumerate(ACTIONS):
            out=b.finish(post,action)
            require(np.array_equal(out.obs[:len(post.obs)],post.obs),f"{pid}: future modified history")
            require(np.isfinite(out.obs).all() and len(out.obs)<=core.END,"invalid physical horizon")
            for key,attr in NAMES.items():
                labels[key][pi,ai]=getattr(out,attr)
            leaf_hash[pi,ai]=digest(out)
            ids=pre_len-1+np.array(FUTURE)
            valid[pi,ai]=ids < len(out.obs)
            future[pi,ai]=out.obs[np.minimum(ids,len(out.obs)-1)]
            if pi==0 and ai==0:
                trace={"obs":np.asarray(out.obs),**{k:np.asarray(out.trace[k]) for k in TRACES}}
            if replay and ai==(pi+1)%len(ACTIONS):
                another=Bench()
                root=another.restore(packed)
                fork=root if pi==0 else another.advance(root,PRE[pi])
                other=another.finish(fork,action)
                require(digest(other)==leaf_hash[pi,ai],f"{pid}: replay mismatch {pi}/{ai}")
        require(vector_hash(post)==before_hash[-1],f"{pid}: finish modified root")
    require(all(np.isfinite(x).all() for x in labels.values()),f"{pid}: non-finite labels")
    require(vector_hash(pre)==prefix_hash, f"{pid}: root mutation")
    out=dict(pre_history=last32(pre.obs),probe_history=np.stack([last32(s.obs) for s in ready]),
             future=future,future_valid=valid,pre_valid=min(32,len(pre.obs)),
             probe_valid=[min(32,len(s.obs)) for s in ready],parent_id=pid,family=row["family"],
             split=row["split"],subtype=row["subtype"],ground_truth=cause,leg=sc.leg,
             pre_hash=prefix_hash, post_hash=np.array(before_hash),leaf_hash=leaf_hash,
             snapshot_sha256=hashlib.sha256(packed).hexdigest(),replay_checked=replay,**labels)
    return out, trace


def family(row):
    key=row["family"]
    rows, raw=[],[]
    start=time.monotonic()
    for cause in CAUSES:
        r,t=parent(row,cause,replay=(int(key[1:])%12==0))
        rows.append(r)
        raw.append(t)
    require(all(np.array_equal(x["obs"][:core.ONSET],raw[0]["obs"][:core.ONSET]) for x in raw),
            f"{key}: before-fault mismatch within quartet")
    out_path=DATA/"parts"/(key+".npz")
    arrays = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    arrays.update({"trace_"+k:np.stack([t[k] for t in raw]) for k in raw[0]})
    arrays["design_sha256"]=np.asarray(checksum(LOCK/"design.json"))
    tmp=out_path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**arrays)
    tmp.replace(out_path)
    return key,round(time.monotonic()-start,4)


def assemble(plan,filename):
    data={}
    trace={}
    for row in plan:
        with np.load(DATA/"parts"/(row["family"]+".npz"),allow_pickle=False) as part:
            require(str(part["design_sha256"])==checksum(LOCK/"design.json"),"wrong part provenance")
            for k in part.files:
                if k=="design_sha256":
                    continue
                target=trace if k.startswith("trace_") else data
                target.setdefault(k,[]).append(part[k])
    data={k:np.concatenate(v,axis=0) for k,v in data.items()}
    trace={k[6:]:np.concatenate(v,axis=0) for k,v in trace.items()}
    data.update(obs_names=np.asarray(OBS),pre_actions=np.asarray(PRE),actions=np.asarray(ACTIONS),
                future_ms=np.asarray(FUTURE)*core.DT*1000,dt=core.DT,design_sha256=checksum(LOCK/"design.json"))
    require(len(np.unique(data["parent_id"]))==len(plan)*4,"duplicate parents")
    require(np.array_equal(data["pre_history"],data["probe_history"][:,0]),"leaked immediate history")
    for nm,payload in ((filename, data), (filename+"_normal",dict(parent_id=data["parent_id"],**trace))):
        tmp=DATA/(nm+".writing")
        with tmp.open("wb") as f:
            np.savez_compressed(f,**payload)
        tmp.replace(DATA/(nm+".npz"))
        print("READY",nm,flush=True)
    write_json(RESULTS/(filename+"_manifest.json"),dict(
        parents=len(data["parent_id"]),family_counts=Counter(r["split"] for r in plan),
        branches=data["success"].size,bitwise_replays=int(data["replay_checked"].sum())*3,
        files={nm+".npz":checksum(DATA/(nm+".npz")) for nm in (filename,filename+"_normal")},
        fields={k:list(np.asarray(val).shape) for k,val in data.items()}))


def pilot(n):
    start=time.monotonic()
    rows=[]
    for i in range(n):
        setting=scenario_row("pilot",i)
        raw=[]
        for cause in CAUSES:
            row,t=parent(setting,cause,pilot=True,replay=(i==0))
            raw.append(t)
            rows.append(dict(family=setting["family"],cause=cause,success=row["success"].astype(int).tolist(),
                       fall=row["fall"].astype(int).tolist(),revisit=row["revisit"].astype(int).tolist(),
                       min_progress=float(row["progress"].min()),max_progress=float(row["progress"].max()),
                       shape=list(t["obs"].shape)))
        require(all(np.array_equal(x["obs"][:core.ONSET],raw[0]["obs"][:core.ONSET]) for x in raw),
                "before-fault pilot observations vary")
    rates={c:np.mean([r["success"] for r in rows if r["cause"]==c],axis=0).round(3).tolist()
           for c in CAUSES}
    result=dict(core_sha256=checksum(ROOT/"physics"/"core.py"),replay_equal=True, n=n,
                seconds=time.monotonic()-start,rates=rates,pilot=rows)
    write_json(HERE/"pilot"/"summary.json",result)
    print("Pilot",n,"families in",round(result["seconds"],2),"s",rates)


def go(stage,workers):
    plan=locked()
    (DATA/"parts").mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    for block in (["fit","blind"] if stage=="all" else [stage]):
        group=[r for r in plan if (r["split"] in ("train","val"))==(block=="fit")]
        pending=[r for r in group if not (DATA/"parts"/(r["family"]+".npz")).exists()]
        print(f"{block}: {len(pending)} families, {workers} workers",flush=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for j,(name,elapsed) in enumerate(pool.map(family,pending)):
                if j%8==0 or j==len(pending)-1:
                    print(f"{j+1}/{len(pending)} {name} {elapsed:.2f}s  elapsed {time.monotonic()-start:.1f}s",flush=True)
        locked()
        assemble(group if block=="fit" else plan,"train" if block=="fit" else "branches")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("pilot","fit","blind","all"))
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--n",type=int,default=4)
    args=parser.parse_args()
    if args.stage=="pilot":
        pilot(args.n)
    else:
        go(args.stage,args.workers)
