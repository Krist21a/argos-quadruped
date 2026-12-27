"""Data contracts shared by fitting and held-out reporting. No file is opened at import."""
from pathlib import Path
from hashlib import sha256
import csv, json
import numpy as np
ROOT=Path(__file__).resolve().parent
BENCH=ROOT.parent/'bench'/'data'
OUT=ROOT/'results'
P=('immediate','wait','probe')
A=('normal','gentle','unload','hybrid')
C=('normal','slip','weak','both')
SEEDS=(11,29,47)
HORIZONS=(200,400,700,1000)
# Predicted physical sensory channels in the same order as core.OBS.
CHANNELS=(0,1,2,3,6,7,24,25,26,27)
METRICS=('success','fall','progress','utility','slip','work','peak_tilt','time','revisit')
def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()

def dump_json(name,obj):
    OUT.mkdir(exist_ok=True)
    (OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,
        default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item(),allow_nan=False),encoding='utf8')

def csv_out(name,rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def load_rows(path,parts,training=False):
    allowed=set(parts)
    if training:assert allowed<=set(('train','val'))
    needed=('pre_history','probe_history','future','success','fall','progress','utility','family','split',
            'parent_id','ground_truth','slip','work','peak_tilt','time','revisit','future_valid','subtype')
    with np.load(path,allow_pickle=False) as f:
        selection=np.isin(f['split'].astype(str),list(allowed))
        if not selection.any():raise ValueError(f'Missing split {parts}')
        data={k:f[k][selection] for k in needed if k in f.files}
        for k,v in (('actions',A),('pre_actions',P)):
            if k in f.files:assert tuple(f[k].astype(str).tolist())==v
        if 'obs_names' in f.files:assert tuple(f['obs_names'].astype(str)[:8])==('roll','pitch','gyro_roll','gyro_pitch','acc_x','acc_z','v_est','x_est')
    for k in ('ground_truth','family','parent_id','split','subtype'):
        if k in data:data[k]=data[k].astype(str)
    x=data['pre_history'];n=len(x)
    assert x.shape==(n,32,32) and data['probe_history'].shape==(n,3,32,32)
    assert data['future'].shape==(n,3,4,4,32) and data['success'].shape==(n,3,4)
    assert np.isfinite(x).all() and np.isfinite(data['probe_history']).all()
    assert np.allclose(x,data['probe_history'][:,0],rtol=0,atol=1e-6)
    if 'future_valid' not in data:data['future_valid']=np.ones((n,3,4,4),bool)
    if 'subtype' not in data:data['subtype']=data['split']
    assert len(set(data['parent_id']))==n
    return data

def subset(data,sel):
    return {k:v[sel] for k,v in data.items()}

def physical_y(data):
    # Equal-unit completion probability leads. A bounded additive score only resolves near ties.
    return data['success'].astype(float)+.05*np.tanh(data['utility'].astype(float))

def class_target(data):
    return np.stack([data['ground_truth']==c for c in C],axis=-1).astype(float)

def pair_ci(delta,groups,seed=15513):
    group,ids=np.unique(groups,return_inverse=True)
    vals=np.bincount(ids,weights=np.asarray(delta,dtype=float))/np.bincount(ids)
    idx=np.random.default_rng(seed).integers(len(vals),size=(2000,len(vals)))
    return [float(vals.mean()),*map(float,np.percentile(vals[idx].mean(1),[2.5,97.5]))]

def keyed_payload(data):
    h=sha256()
    for key in sorted(data):
        x=data[key]
        if x.dtype.kind in ('O','U','S'):raw=json.dumps(x.tolist(),ensure_ascii=False).encode()
        else:raw=x.tobytes()
        h.update(key.encode());h.update(raw)
    return h.hexdigest()
