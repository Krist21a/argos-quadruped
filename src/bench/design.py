"""Lock the physical design before running any real split. Never import the learner."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

import mujoco
import numpy as np

from physics import core
from physics.core import ACTIONS, DT, OBS, PROBE_STEPS, Scenario

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOCK = HERE / "freeze"
DATA = HERE / "data"
RESULTS = HERE / "results"
COUNTS = dict(train=256, val=64, test=96, ood=96)
CAUSES = ("normal", "slip", "weak", "both")
PRE = ("immediate", "wait", "probe")
FUTURE = (20, 40, 70, 100)
DELAYS = (0, 5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90)
SPLIT_TAGS = {"train": "T", "val":"V", "test":"E", "ood":"X", "pilot":"P"}
KEY = 81734109


def checksum(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_json(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False,
                            default=lambda x:x.item()) + "\n", encoding="utf-8")


def scenario_row(split, i):
    """A single disturbance/initialization block. No outcomes can affect this mapping."""
    code = list(SPLIT_TAGS).index(split)
    rng = np.random.default_rng([KEY, code, i])
    group = "iid" if split!="ood" else ("drift","severe","location","rear")[(i//2)%4]
    sign = 1 if (i//8)%2 else -1
    value = lambda a,b:round(float(rng.uniform(a,b)),6)
    sc = Scenario(seed=(10+code)*100000+i, leg=i%2 + (2 if group=="rear" else 0),
                  mu=value(.03,.14) if group!="severe" else value(.012,.029),
                  strength=value(.39,.66) if group!="severe" else value(.12,.21),
                  speed=value(.62,.82), phase=int(rng.integers(-4,5)), length=value(.23,.40),
                  offset=value(-.04,.04) if group!="location" else sign*value(.055,.095),
                  push=value(-20,20), drift=sign*value(.13,.19) if group=="drift" else 0.)
    return dict(split=split, family=f"{SPLIT_TAGS[split]}{i:03d}", subtype=group,
                config={k:v for k,v in vars(sc).items() if k != "cause"})


def plan():
    rows=[scenario_row(s,i) for s,n in COUNTS.items() for i in range(n)]
    for key in ("family", "seed"):
        vals=[r[key] if key=="family" else r["config"][key] for r in rows]
        if len(vals)!=len(set(vals)):
            raise ValueError(f"duplicate {key}")
    return rows


def inputs():
    tracked = [HERE/n for n in ("design.py","generate.py","windows.py","transfer.py","preregister.md")]
    tracked += [ROOT/"physics"/"core.py"]
    for p in (ROOT/"physics").iterdir():
        if p.suffix == ".xml":
            tracked.append(p)
    return {p.relative_to(ROOT).as_posix():checksum(p) for p in sorted(tracked)}


def locked():
    spec = json.loads((LOCK/"design.json").read_text(encoding="utf-8"))
    if spec["sha256"] != inputs() or spec["plan_sha256"] != checksum(LOCK/"families.json"):
        raise RuntimeError("Locked source/plan changed. Keep existing results and version the design.")
    if (np.__version__,mujoco.__version__) != (spec["numpy"],spec["mujoco"]):
        raise RuntimeError("Runtime mismatch")
    return json.loads((LOCK/"families.json").read_text(encoding="utf-8"))


def freeze():
    if (LOCK/"design.json").exists():
        raise FileExistsError("This freeze already exists. Do not overwrite.")
    h=inputs()
    rows=plan()
    pilot=HERE/"pilot"/"summary.json"
    explored=json.loads(pilot.read_text(encoding="utf-8"))
    if explored["core_sha256"] != checksum(ROOT/"physics"/"core.py") or not explored["replay_equal"]:
        raise RuntimeError("Pilot and frozen plant differ, or snapshot continuity failed")
    write_json(LOCK/"families.json",rows)
    spec=dict(tag="ARGOS-F1", created_utc=datetime.now(timezone.utc).isoformat(),
              splits=COUNTS, causes=CAUSES, pre_actions=PRE, actions=ACTIONS, obs=OBS,
              history=32, future_steps=FUTURE, dt=DT, probe_steps=PROBE_STEPS, delays=DELAYS,
              prefix_steps=core.PREFIX_STEPS, end=core.END, onset=core.ONSET,
              horizon=core.HORIZON, numpy=np.__version__, mujoco=mujoco.__version__,
              python=platform.python_version(), plan_sha256=checksum(LOCK/"families.json"),
              pilot_sha256=checksum(pilot), sha256=h)
    write_json(LOCK/"design.json",spec)
    print("Frozen", checksum(LOCK/"design.json"), "families", len(rows))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cmd",choices=("lock","verify","preview"))
    cmd=parser.parse_args().cmd
    if cmd=="lock":
        freeze()
    elif cmd=="verify":
        print("Verified locked inputs and",len(locked()),"families")
    else:
        print(json.dumps([scenario_row(s,0) for s in SPLIT_TAGS],indent=2))
