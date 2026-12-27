"""Direct multi-horizon empirical model and a cost-sensitive action ranker.

Prediction consumes a single prefix. All training rows carry complete sets of four
independently integrated futures. "wet"/"weak" fields are withheld even at fit:
the local model groups examples entirely by measured kinematic signatures.
"""
from pathlib import Path
import numpy as np
from supervisory import affinity,encode,forecast,cost
ROOT=Path(__file__).resolve().parent
MARGINS=np.array([.010,.020,.050,.100,.200])
def signature(x):
    x=np.asarray(x,dtype=float)
    assert x.shape==(191,53)
    t=x[:,13]+.7854;u=t+x[:,14]-1.5708
    slip=x[:,0]/2-.25*(np.cos(t)*x[:,25]+np.cos(u)*(x[:,25]+x[:,26]))/.05-.36*4*x[:,4]-.15*4*x[:,5]
    s=slip[171:191]
    gravity=np.mean(abs(x[144:165,7]))
    phase=x[170:191]
    # First two elements are inferred discrete context, not a simulator label.
    return np.r_[float(s.mean()>.37 or np.std(s)>.55),float(gravity>.046),
                 .5*x[190,9],gravity,np.mean(abs(x[142:169,13]-.25*x[142:169,37])),
                 s.mean(),s.std(),phase[:,1].mean(),x[190,1],x[190,7],np.std(phase[:,3]),
                 np.mean(abs(phase[:,25])),x[190,0]-x[190,9],x[190,3],x[190,6]]
def data(x):
    return np.stack([signature(v) for v in x]),np.stack([encode(v) for v in x])
def design(arr,take=None):
    x,y=arr['x'],arr['y']
    if take is None:take=np.arange(len(x))
    sig,hist=data(x[take]);yy=y[take]
    # Global model is trained on the same rows. No test-set normalization.
    mu=hist.mean(0);sd=np.maximum(hist.std(0),.001)
    z=(hist-mu)/sd;yyflat=yy.reshape(len(yy),-1);avg=yyflat.mean(0)
    w=np.linalg.solve(affinity(z,z)+.13*np.eye(len(z)),yyflat-avg)
    return dict(sig=sig,hist=hist,y=yy,mu=mu,sd=sd,z=z,avg=avg,w=w)
def krr(m,h):
    z=(h-m['mu'])/m['sd']
    v=(affinity(z[None,:],m['z'])@m['w']+m['avg']).reshape(4,5,5)
    v[:,:,0]=v[:,:,0].clip(0,1)
    return v
def weights(m,f,h):
    # Three views: command and early response, command and probe response,
    # and the complete baseline feature vector. Distances are squared.
    df=m['sig']-f
    speed=(df[:,2]/.036)**2
    early=np.mean((df[:,3:5]/[.032,.06])**2,axis=1)
    response=np.mean((df[:,5:]/[.31,.27,.16,.23,.08,.035,.067,.32,.15,.06])**2,axis=1)
    full=np.mean(((m['hist']-h)/m['sd'])**2,axis=1)
    distance=np.stack([speed+early,.65*speed+early+response,.55*speed+1.65*full])
    match=np.all(df[:,:2]==0,axis=1)
    if not match.any():match[:]=True
    return distance,match
def empirical(distance,match,scale=.65,partition=True,view=-1):
    score=-.5*distance/(scale**2)
    if partition:score[:,~match]=-np.inf
    w=np.exp(score-score.max(1,keepdims=True))
    w/=w.sum(1,keepdims=True)
    return w[view] if view>=0 else w.mean(0)
def prepare(y):
    # y first dimension indexes contexts; final point is 3.60 s or absorbing termination.
    last=y[:,:,-1]
    f,tilt,lateral,advance,rmse=np.moveaxis(last,-1,0)
    smooth=.012*tilt+lateral-.35*advance+rmse
    # Bounded paired disadvantage. A few outliers cannot dominate all four ranks.
    gap=(smooth[:,:,None]-smooth[:,None,:])
    rank=np.mean(np.tanh(gap/.08),axis=-1)
    regret=np.maximum(smooth-smooth.min(1,keepdims=True),0).clip(0,.30)
    danger=np.maximum(f,np.clip((tilt-36)/20,0,1))
    return dict(rank=rank,regret=regret,smooth=smooth,fall=f,danger=danger)
def components(y,prepared,w):
    ys=(w@y.reshape(len(y),-1)).reshape(4,5,5)
    return ys,{k:w@v for k,v in prepared.items()}
def score(z,fall=.65,soft=.12,rank=.12,regret=.8):
    return rank*z['rank']+regret*z['regret']+fall*z['fall']+soft*z['danger']
def predict(m,x,extra=True):
    f=signature(x);h=encode(x);d,match=weights(m,f,h)
    y=m['y'];prepared=prepare(y)
    refit=krr(m,h)
    # Enforce increasing cumulative fall incidence while preserving the final fitted probability.
    refit[:,:,0]=np.minimum(np.maximum.accumulate(refit[:,:,0],axis=1),refit[:,[-1],0])
    def local(blend=.75,**kw):
        w=empirical(d,match,**kw)
        curve,z=components(y,prepared,w)
        # Only transport global risk to strata for which development saw a termination.
        pool=match if kw.get('partition',True) else np.ones_like(match)
        if prepared['fall'][pool].any():
            curve[:,:,0]=(1-blend)*curve[:,:,0]+blend*refit[:,:,0]
            z['fall']=curve[:,-1,0]
        return curve,z,w
    curve,z,w=local()
    results={'proposed':int(np.argmin(score(z)))}
    preds={'proposed':curve}
    details=dict(kinematics=f,score=score(z),danger=z['danger'],rank=z['rank'],weights=w,regret=z['regret'])
    if extra:
        base=forecast(x,'active')[:,:5]
        results.update(legacy=int(np.argmin(cost(base))),dense_krr=int(np.argmin(cost(refit[:,-1]))),
                       keep=0,compensate=2,diagnostic=2*int(f[0] or f[1]),
                       empirical=int(np.argmin(cost(curve[:,-1]))),
                       no_hazard=int(np.argmin(score(z,fall=0,soft=0))),
                       no_ranking=int(np.argmin(z['smooth']+.65*z['fall']+.12*z['danger'])))
        preds.update(legacy=base[:,None],dense_krr=refit)
        for k,kw in [('no_partition',{'partition':False}),('single_view',{'view':0}),('local_hazard',{'blend':0.})]:
            q,u,_=local(**kw)
            results[k]=int(np.argmin(score(u)));preds[k]=q
    return results,preds,details

