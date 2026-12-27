"""Separate longitudinal push sweep on new families. Fits no policy and changes no dynamics."""
from __future__ import annotations
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from physics.core import ACTIONS, DT, ONSET, PREFIX_STEPS, Scenario
from .design import HERE, LOCK, CAUSES, checksum, write_json, locked
from .generate import worker, require, digest
import json

BASE=HERE/"stress"
FORCES=tuple(range(-200,201,40))


def proposed():
    rows=[]
    for i in range(8):
        rng=np.random.default_rng([93280137,i])
        f=lambda a,b:round(float(rng.uniform(a,b)),6)
        rows.append(dict(seed=2401000+i,leg=i%2,mu=f(.03,.14),strength=f(.39,.66),
                         speed=f(.62,.82),phase=int(rng.integers(-4,5)),length=f(.23,.40),offset=f(-.04,.04)))
    return rows


def one(job):
    index,config,push,cause=job
    b=worker()
    sc=Scenario(**config,cause=cause,push=push)
    state=b.prefix(sc)
    leaves=[]
    for a in ACTIONS:
        out=b.finish(state,a)
        x=out.trace["q_end"][PREFIX_STEPS-1:]
        require(np.isfinite(x).all(),"nonfinite pressure rollout")
        roll_pitch=np.linalg.norm(x[:,2:4],axis=1)
        low,tilt=x[:,1]<.19,roll_pitch>.62
        events=np.flatnonzero(low|tilt)
        require(out.fall==bool(len(events)),"fall event definition mismatch")
        leaves.append(dict(family=f"S{index:02}",cause=cause,push_N=push,nominal_impulse_Ns=push*.10,
                           action=a,success=int(out.success),fall=int(out.fall),low=int(low.any()),
                           high_tilt=int(tilt.any()),first_fall_ms=int(events[0]*10) if len(events) else None,
                           peak_tilt=out.peak_tilt,min_z=float(x[:,1].min()),progress=out.progress,
                           physical_hash=digest(out)))
    return leaves


def lock():
    locked()
    if (BASE/"lock.json").exists():
        raise FileExistsError("Do not overwrite the pressure sweep design")
    # An explicit development pilot not reused in the subsequent 8 blocks.
    pilot=[]
    for level in (-160,-85,-50,60,100,150,230):
        for cause in ("normal","weak","both"):
            b=worker()
            out=b.finish(b.prefix(Scenario(seed=996003,cause=cause,leg=0,strength=.42,mu=.052,push=level)),"normal")
            pilot.append(dict(push=level,cause=cause,fall=out.fall,peak_tilt=out.peak_tilt,progress=out.progress))
    write_json(BASE/"pilot.json",pilot)
    write_json(BASE/"lock.json",dict(tag="ARGOS-stress-S1",time_utc=datetime.now(timezone.utc).isoformat(),
                design=checksum(LOCK/"design.json"),script=checksum(Path(__file__)),pilot=checksum(BASE/"pilot.json"),
                notes="Separate stress test. Equal additional body force for 100 ms. No learner evaluation.",
                forces=FORCES,configurations=proposed(),causes=CAUSES,actions=ACTIONS,
                onset_sample=ONSET,pulse_duration_ms=100))


def main(n):
    locked()
    spec=json.loads((BASE/"lock.json").read_text())
    require(spec["design"]==checksum(LOCK/"design.json") and spec["script"]==checksum(Path(__file__)),
            "S1 lock mismatch")
    jobs=[(i,sc,force,cause) for i,sc in enumerate(spec["configurations"])
          for force in spec["forces"] for cause in spec["causes"]]
    with ProcessPoolExecutor(max_workers=n) as pool:
        groups=list(pool.map(one,jobs,chunksize=4))
    flat=[r for g in groups for r in g]
    with (BASE/"branches.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=flat[0].keys())
        w.writeheader()
        w.writerows(flat)
    levels=[]
    for force in FORCES:
        rows=[g for g in groups if g[0]["push_N"]==force]
        levels.append(dict(push_N=force,parents=len(rows),normal_fall=sum(g[0]["fall"] for g in rows),
            all_four_fall=sum(all(r["fall"] for r in g) for g in rows),
            normal_success=sum(g[0]["success"] for g in rows),any_success=sum(any(r["success"] for r in g) for g in rows),
            falls_by_action=[sum(g[j]["fall"] for g in rows) for j in range(4)]))
    out=dict(total=len(flat),branches_with_fall=sum(r["fall"] for r in flat),
             branch_hash=checksum(BASE/"branches.csv"),levels=levels)
    write_json(BASE/"summary.json",out)
    print(out)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cmd",choices=("lock","run"))
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    if args.cmd=="lock":
        lock()
    else:
        main(args.workers)
