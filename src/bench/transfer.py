"""Cross-foot association and physical intervention at fixed +600 ms.

The controller reads proprioception only. World-coordinate traces enter the
separate contact report after all commands have been chosen.
"""
from __future__ import annotations

import csv
from collections import Counter

import numpy as np

from physics.core import ACTIONS, OBS, DT, PREFIX_STEPS, PROBE_STEPS, ONSET
from .design import DATA, RESULTS, DELAYS, locked, write_json
from .generate import require
from .windows import boot

WRITE=PREFIX_STEPS+PROBE_STEPS-1
READ=PREFIX_STEPS+60-1
MODES=("separate","shifted","no_map","both_legs","leg_only","place_only","merged")
RADIUS=.155
SHIFT=.325


def estimates(obs):
    """Body-frame geometry plus noisy proprioceptive dead reckoning, not true x."""
    cols=[OBS.index("q_"+s+"_x") for s in ("FL","FR","RL","RR")]
    a=obs[...,OBS.index("pitch"),None]
    x=obs[...,OBS.index("x_est"),None]
    return x+np.cos(a)*(obs[...,cols]+[.201,.201,-.201,-.201])+np.sin(a)*(obs[...,np.array(cols)+1]-.272)


def features(obs):
    # 16 samples through the end of the wait. Never use later contacts.
    p=obs[:,WRITE-15:WRITE+1,:].copy()
    p[:,:,OBS.index("x_est")]-=p[:,0:1,OBS.index("x_est")].copy()
    leg=p[:,-1,OBS.index("alarm_leg")].astype(int)
    # Align four leg blocks by the publicly reported alarm, and append nonlinear summaries.
    aligned=[]
    for n,i in enumerate(leg):
        order=[i,i^1,i^2,i^3]
        aligned.append(np.concatenate([p[n,:,:8],p[n,:,8:16].reshape(16,4,2)[:,order].reshape(16,-1),
            p[n,:,16:24].reshape(16,4,2)[:,order].reshape(16,-1),p[n,:,24:28][:,order],p[n,:,28:]],axis=-1))
    x=np.stack(aligned)
    return np.c_[x.reshape(len(x),-1),np.std(x,axis=1),np.ptp(x,axis=1)]


def fit(obs,labels):
    x=features(obs)
    center=x.mean(axis=0)
    scale=x.std(axis=0).clip(.001)
    x=(x-center)/scale
    y=np.stack([np.isin(labels,("slip","both")),np.isin(labels,("weak","both"))],axis=1).astype(float)
    w=np.linalg.solve(x.T@x+80*np.eye(x.shape[1]),x.T@(y-y.mean(axis=0)))
    return center,scale,w,y.mean(axis=0)


def infer(obs,model):
    center,scale,w,bias=model
    return np.clip((features(obs)-center)/scale@w+bias,0.,1.)


def write_map(observations):
    p=observations[:WRITE+1]
    leg=int(p[WRITE,OBS.index("alarm_leg")])
    xs=estimates(p)
    fz=p[ONSET:,24+leg]
    confident=fz>5.
    if not confident.any():
        return leg,None
    return leg,float(np.average(xs[ONSET:,leg][confident],weights=fz[confident]))


def associate(mode,p,alarm,query,x,origin):
    slip,weak=p
    same=query==alarm
    side=query%2==alarm%2
    here=side and origin is not None and abs(x-origin-(SHIFT if mode=="shifted" else 0.))<=RADIUS
    if mode=="no_map":
        return 0.,float(weak*same)
    if mode=="both_legs":
        return float(slip*side),float(weak*same)
    if mode=="leg_only":
        return float(slip*same),float(weak*same)
    if mode=="place_only":
        return float(slip*here),float(weak*here)
    if mode=="merged":
        combined=max(slip,weak)
        return float(combined*here),float(combined*same)
    return float(slip*here),float(weak*same)


def controller(obs,p,mode):
    leg,origin=write_map(obs)
    xy=estimates(obs[READ])
    # Fixed same-side query regardless of whether a rear contact will occur.
    other=leg^2
    g,_=associate(mode,p,leg,other,xy[other],origin)
    _,w=associate(mode,p,leg,leg,xy[leg],origin)
    return int(g>=.5)+2*int(w>=.5)


def contact_record(tr,idx,leg,t):
    controls=tr["u"][idx,t,2*leg:2*leg+2]
    actual=tr["tau"][idx,t,2*leg:2*leg+2]
    mag=float(np.linalg.norm(controls))
    ratio=float(np.linalg.norm(actual)/mag) if mag>1e-5 else None
    return dict(t=int(t),leg=int(leg),x=float(tr["foot"][idx,t,leg,0]),
                mu=float(tr["contact_mu"][idx,t,leg]),force=float(tr["force"][idx,t,leg]),
                ratio=ratio)


def crossing_events(tr,i,leg):
    """Independent measurements. Require actual contact, and lift before same-leg retouch."""
    contact=(tr["force"][i]>1.)&(tr["contact_mu"][i]>0.)
    inside=tr["in_patch"][i]>.5
    first=np.flatnonzero(contact[ONSET:,leg]&inside[ONSET:,leg])
    if not len(first):
        return {}
    first=int(first[0]+ONSET)
    result={"initial":contact_record(tr,i,leg,first)}
    rear=leg^2
    second=np.flatnonzero(contact[first+1:,rear]&inside[first+1:,rear])
    if len(second):
        result["same_region_other_leg"]=contact_record(tr,i,rear,first+1+int(second[0]))
    airborne=0
    lifted=False
    for t in range(first+1,len(contact)):
        if not contact[t,leg]:
            airborne+=1
            lifted|=airborne>=3
            continue
        if airborne>=3 and lifted and not inside[t,leg] and abs(tr["foot"][i,t,leg,0]-result["initial"]["x"])>=.12:
            result["same_leg_new_region"]=contact_record(tr,i,leg,t)
            break
        airborne=0
    return result


def aggregate(records):
    if not records:
        return {"n":0}
    def avg(key):
        valid=[r[key] for r in records if r[key] is not None]
        return float(np.mean(valid)) if valid else None
    return dict(n=len(records),mu=avg("mu"),actuator_gain=avg("ratio"),observed_gain=sum(r["ratio"] is not None for r in records),
                normal_force_N=avg("force"),delta_x_m=avg("distance"),low_mu=sum(r["mu"]<.5 for r in records),
                attenuated=sum(r["ratio"] is not None and r["ratio"]<.8 for r in records))


def save_csv(name,rows):
    with (RESULTS/name).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    locked()
    with np.load(DATA/"branches.npz",allow_pickle=False) as z:
        meta={k:z[k] for k in ("parent_id","family","split","ground_truth","subtype")}
    train=meta["split"]=="train"
    blind=np.isin(meta["split"],("test","ood"))
    with np.load(DATA/"branches_normal.npz",allow_pickle=False) as z:
        require(np.array_equal(z["parent_id"],meta["parent_id"]),"trace order changed")
        obs=z["obs"]
        model=fit(obs[train,:WRITE+1],meta["ground_truth"][train])
        np.savez_compressed(RESULTS/"belief.npz",center=model[0],scale=model[1],w=model[2],bias=model[3])
        histories=obs[blind]
        belief=infer(histories[:,:WRITE+1],model)
        require(np.array_equal(belief,infer(histories,model)),"diagnosis used future")
        commands=np.array([[controller(h[:READ+1],p,m) for m in MODES] for h,p in zip(histories,belief)])
        require(np.array_equal(commands,np.array([[controller(h,p,m) for m in MODES] for h,p in zip(histories,belief)])),
                "control used future")
        trace={k:z[k][blind] for k in ("u","tau","mu","contact_mu","foot","in_patch","force")}
    contact=trace["contact_mu"]>0
    require(np.allclose(trace["mu"][contact],trace["contact_mu"][contact],rtol=0,atol=1e-10),
            "material coefficient differs from effective contact")
    meta={k:v[blind] for k,v in meta.items()}
    with np.load(DATA/"windows.npz",allow_pickle=False) as z:
        require(np.array_equal(meta["parent_id"],z["parent_id"]),"mismatched windows")
        options={k:z[k][:,DELAYS.index(60)] for k in ("success","utility","fall","progress","slip","work")}
    events=[]
    selected=[]
    family=meta["family"]
    for i,(obs,p) in enumerate(zip(histories,belief)):
        alarm,origin=write_map(obs)
        record={k:v[i] for k,v in meta.items()}
        phys=crossing_events(trace,i,alarm)
        for kind,entry in phys.items():
            t,leg=entry["t"],entry["leg"]
            x=float(estimates(obs[t])[leg])
            row=dict(**record,kind=kind,**entry,distance=abs(entry["x"]-phys["initial"]["x"]),
                     x_est=x,write_est=origin,evaluable=bool(t>WRITE))
            for m in MODES:
                ground,body=associate(m,p,alarm,leg,x,origin)
                row[m+"_slip"]=ground if t>WRITE else None
                row[m+"_weak"]=body if t>WRITE else None
            events.append(row)
        for j,mode in enumerate(MODES):
            a=commands[i,j]
            selected.append(dict(**record,mode=mode,alarm=alarm,write_est=origin,
                                 p_ground=p[0],p_weak=p[1],read_est=estimates(obs[READ])[alarm^2],
                                 action=ACTIONS[a],**{k:v[i,a] for k,v in options.items()}))
    save_csv("crossings.csv",events)
    save_csv("memory_actions.csv",selected)
    report=dict(write_ms=round(1000*DT*(WRITE+1-PREFIX_STEPS)),
                read_ms=round(1000*DT*(READ+1-PREFIX_STEPS)),radius_m=RADIUS,misalignment_m=SHIFT,
                groups={},history_only_decisions=True)
    for split in ("test","ood"):
        active=meta["split"]==split
        fam=family[active]
        ii=np.flatnonzero(active)
        base=options["success"][ii,commands[active,0]].astype(float)
        sub=dict(n=len(ii),families=len(set(fam)),action={},contact={},event_brier={})
        for j,m in enumerate(MODES):
            ai=commands[active,j]
            score=options["success"][ii,ai].astype(float)
            sub["action"][m]=dict(histogram=dict(Counter(str(ACTIONS[a]) for a in ai)),
                changed_vs_separate=int(np.sum(ai!=commands[active,0])),success=int(sum(score)),
                wins_vs_separate=int(sum(score>base)),losses_vs_separate=int(sum(score<base)),
                paired_ci_vs_separate=boot(score-base,fam),
                mean_progress=float(options["progress"][ii,ai].mean()),
                falls=int(options["fall"][ii,ai].sum()),mean_utility=float(options["utility"][ii,ai].mean()))
        for cause in ("normal","slip","weak","both"):
            ev=[r for r in events if r["split"]==split and r["ground_truth"]==cause]
            sub["contact"][cause]={k:aggregate([r for r in ev if r["kind"]==k]) for k in
                                    ("initial","same_region_other_leg","same_leg_new_region")}
        for kind in ("same_region_other_leg","same_leg_new_region"):
            usable=[r for r in events if r["kind"]==kind and r["split"]==split and r["evaluable"]
                    and r["ratio"] is not None]
            sub["event_brier"][kind]=dict(n=len(usable))
            if usable:
                for m in MODES:
                    sub["event_brier"][kind][m]=dict(
                      slip=float(np.mean([(r[m+"_slip"]-float(r["mu"]<.5))**2 for r in usable])),
                      weak=float(np.mean([(r[m+"_weak"]-float(r["ratio"]<.8))**2 for r in usable])))
        report["groups"][split]=sub
        print(split,sub["n"],{m:(v["success"],v["changed_vs_separate"]) for m,v in sub["action"].items()})
    write_json(RESULTS/"memory.json",report)


if __name__=="__main__":
    main()
