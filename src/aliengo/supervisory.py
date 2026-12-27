"""A compact four-future model. Supervision comes only from independently replayed responses."""
import numpy as np
from pathlib import Path
import sys
from functools import lru_cache
def encode(hist,hide=False):
    x=np.asarray(hist[:191],dtype=float).copy()
    # Both observation windows have ten frames and stop at or before the decision.
    windows=[x[132:170],x[170:180],x[170:180] if hide else x[181:191]]
    out=[]
    for a in windows:
        t=a[:,13]+.7854;u=t+a[:,14]-1.5708
        slip=a[:,0]/2-.25*(np.cos(t)*a[:,25]+np.cos(u)*(a[:,25]+a[:,26]))/.05-.36*4*a[:,4]-.15*4*a[:,5]
        raw=a[:,36:39]*.25-a[:,12:15]
        s=np.column_stack([a[:,0:2],a[:,3:5],a[:,6:8],slip,raw,a[:,24:27]])
        out.extend([s.mean(0),np.sqrt((s*s).mean(0))])
    return np.concatenate(out)
def affinity(X,Z):
    dist=np.mean((X[:,None,:]-Z[None,:,:])**2,axis=2)
    return np.exp(-.5*dist)
@lru_cache(None)
def load():
    with np.load(Path(__file__).with_name('forward.npz')) as z:return dict(z)
def forecast(h,kind):
    d=load()
    p='p' if kind=='silent' else ('m' if kind=='blind' else 'a')
    x=(encode(h,kind=='blind')-d[p+'mu'])/d[p+'sd']
    k=affinity(x[None,:],d[p+'X'])
    return (k@d[p+'W']+d[p+'avg']).reshape(4,-1)
def cost(z):
    fall,angle,dev,advance,rmse=z.T[:5]
    return 4*np.clip(fall,0,1)+.012*angle+dev-.35*advance+rmse
class Supervisor:
    def __init__(self,method,alarm,speed):
        self.method=method
        self.speed=speed;self.hist=[];self.mode=0
        self.probe=method.startswith('sweep') or method in ('active','blind')
    def act(self,x,k,previous,raw):
        self.hist.append(x.copy());out=raw.copy();cmd=self.speed
        if self.probe and 180<=k<190:
            out[1]+=.22*np.sin(2*np.pi*(k-180+.5)/10)
        if k==190:
            if self.method.startswith(('sweep','static')):self.mode=int(self.method[-1])
            elif self.method!='original':self.mode=int(np.argmin(cost(forecast(self.hist,self.method))))
        if self.mode&2:
            w=min(1.,(k-189)*.10)
            out[:3]+=w*.55*(raw[:3]-x[12:15]/.25-2*x[24:27]/(.05*.25*np.array([40.,55.,55.])))
        if self.mode&1 and k<267:
            cmd*=1-.27*min(1.,(k-189)/12,(267-k)/12)
        return out,cmd,float(x[7]),int(self.mode)
