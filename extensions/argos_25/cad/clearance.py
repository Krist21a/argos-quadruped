"""Offline geometry checks. World Z=0 only, not a collision checker for elevated surfaces."""
from pathlib import Path
import numpy as np,json,sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'film'))
from studio import load,calf,pr
from scipy.spatial import ConvexHull
def extreme(v,z,rot):
    v=np.unique(v.reshape(-1,3),axis=0)
    v=v[ConvexHull(v).vertices]
    return (rot.reshape(-1,3)@v.T).min(1).reshape(z.shape)+1000*z
def clearance(name):
    z=load(name)
    s=extreme(calf[:,:3]*1000,z['pos'][:,3::3,2],z['rot'][:,3::3,2,:])
    a=extreme(pr.arr[0],z['foot'][:,:,2],z['padrot'][:,:,2,:])
    b=extreme(pr.arr[6],z['pad'][:,:,2],z['padrot'][:,:,2,:])
    low=extreme(pr.arr[7],z['pad'][:,:,2],z['padrot'][:,:,2,:])
    zmm=z['defl'].reshape(-1,3)*1000
    out=(abs(zmm[:,0])>3)|(abs(zmm[:,1])>3)|(zmm[:,2]<-1)|(zmm[:,2]>5)
    return dict(name=name,samples=len(s),min_calf_mm=s.min(),min_socket_mm=a.min(),min_carrier_mm=b.min(),min_tread_mm=low.min(),min_defl_mm=zmm.min(0).tolist(),max_defl_mm=zmm.max(0).tolist(),outside_soft_limits_foot_samples=int(out.sum()),foot_samples=len(zmm))
def section(radius):
    x=np.linspace(-25,25,10001)
    d=np.sqrt(np.clip(radius**2-(abs(x)-11)**2,0,None))
    return float(np.trapezoid(np.where(d>10,2*(d+10),4*d),x))
r=dict(projected_union_mm2=section(14),geometric_cut_mm2={str(i):section(np.sqrt(28*i-i*i)) for i in [0,.25,.5,1,2]},filter_Hz=100*np.arccos(1-.69**2/(2*.31))/(2*np.pi),clearance=[clearance(n) for n in ['t0','mission','response','arm0','arm2']])
(D/'clearance.json').write_text(json.dumps(r,indent=2,default=float))
print(r)
