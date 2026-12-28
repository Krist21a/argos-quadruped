"""Replay the 12 previously captured presentations. Save omitted simulator truth as audit only."""
from pathlib import Path
import sys,os,json
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
HERE=Path(__file__).resolve().parent
R=HERE.parent
sys.path.insert(0,str(R/'src'))
from sim import np,Sim,base,mj,table

def extra(s):
    d=s.d
    moment=np.zeros((4,3));n=np.zeros((4,3));f=np.zeros(6)
    for i,cp in enumerate(d.contact):
        a,b=cp.geom
        if a in s.mapping:l,j=s.mapping[a];sign=-1
        elif b in s.mapping:l,j=s.mapping[b];sign=1
        else:continue
        mj.mj_contactForce(s.m,d,i,f)
        if f[0]<1e-5:continue
        normal=sign*cp.frame[:3]
        n[l]+=normal*f[0]
        moment[l]+=(cp.pos-d.xpos[s.pads[l]])*f[0]
    rot=d.xmat[s.pads].reshape(4,3,3)
    def local(v):return np.einsum('ij,ijk->ik',v,rot)
    return dict(load=s.loads.copy(),shear_true=local(s.force)[:,:2],normal_local=local(n),
                center_local=local(moment)/np.maximum(1,s.normal)[:,None],disp=s.obs.disp.copy())
def run(path):
    with np.load(path) as d:
        c=json.loads(str(d['metadata']));s=Sim(c,c['kind']).warm()
        q=d['qpos'];p=d['pressure'];e=[];v=[]
        for k in range(len(q)):
            s.step(base(s.obs.x))
            v.append(extra(s))
            e.append((np.max(abs(s.d.qpos-q[k])),np.max(abs(s.obs.normal-p[k]))))
    qerr,perr=np.max(e,axis=0)
    assert qerr<1e-8 and perr<1e-6,(path,qerr,perr)
    np.savez_compressed(HERE/(path.stem+'.npz'),**{k:np.array([x[k] for x in v]) for k in v[0]})
    print(path.name,len(e),qerr,perr,flush=True)
    return dict(name=path.stem,n=len(e),qerr=qerr,perr=perr)
if __name__=='__main__':
    table(HERE/'replay.csv',[run(p) for p in sorted((R/'evidence').glob('t[0-9]*.npz'))])
