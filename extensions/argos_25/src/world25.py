"""Action-conditioned multivariate regression and decision audit, no scene label at inference."""
from branches25 import *
from scipy.spatial.distance import cdist
from itertools import product
from control import jac
H=[220,360,500,650]
def summarize(x):
    return np.concatenate([np.r_[x[-k:].mean(0),x[-k:].std(0)] for k in (10,38,86)])
def memory(x):
    # Dead reckoned longitudinal grid. Use prior contacts on the same and other feet separately.
    cells={};last={};values=[[],[]];pos=np.cumsum(x[:,0])*.005
    for k in range(60,len(x),3):
        q=x[k];r,J=jac(Q+q[12:24]);load=q[53:69].reshape(4,4).sum(1)
        for i in np.flatnonzero(load>.25):
            key=round((pos[k]+r[i,0])/.18);ratio=np.linalg.norm(q[69+2*i:71+2*i])/load[i]
            peers=[v for j,v in cells.get(key,{}).items() if j!=i]
            if peers:values[0].append(abs(ratio-np.mean(peers)))
            if i in last and last[i][0]!=key:values[1].append(abs(ratio-last[i][1]))
            cells.setdefault(key,{})[i]=ratio;last[i]=(key,ratio)
    return np.array([v for group in values for v in (len(group)/40,np.mean(group) if group else 0.,max(group,default=0))])
def encode(x,mode,leg):
    x=x.astype(float).copy()
    if mode=='pre':x=x[:145]
    if mode=='mask' and len(x)>145:x[145:,53:89]=x[129:129+len(x)-145,53:89]
    y=x[:,:53];t=x[:,53:89];d=x[:,89:]
    foot=np.eye(4)[leg]
    if mode=='vision':return summarize(d)
    if mode=='touch':return summarize(t)
    if mode=='prop':return np.r_[summarize(y),foot]
    if mode=='C':return np.r_[summarize(np.c_[y,d]),foot]
    if mode=='D':return np.r_[summarize(np.c_[y,d,t[:,:16]]),foot]
    if mode=='E':return np.r_[summarize(np.c_[y,d,t[:,16:24]]),foot]
    if mode=='mem':return np.r_[summarize(x),foot,memory(x)]
    return np.r_[summarize(x),foot]
def target_vector(r,c):
    out=[]
    for h in H:
        s=stats(r,c['v'],h);tail=r[:h][-20:]
        out.extend([s['ok'],s['stop'],s['dx'],s['peak'],s['slip'],s['moving'],s['displacement'],s['sink'],s['work'],s['time'],s['compression'],*tail[:,71:74].mean(0),*(tail[:,23:27]>5).mean(0),*tail[:,27:43].mean(0),*tail[:,43:51].mean(0),*tail[:,74:78].mean(0)])
    return out
WIDTH=46
def truth(c):return np.array([int(i in c['fault']) for i in range(1,9)])
def load(split):
    data=[]
    for c in plan(split):
        with np.load(BR/(c['key']+'.npz')) as z:
            row=dict(c=c,leg=int(z['leg']),obs=[z['x'+str(i)] for i in range(3)])
            groups=['r0','r1','r2']+(['A','B'] if 'Ax' in z else [])
            row['Y']=np.array([[target_vector(z[p+str(a)],c) for a in range(4)] for p in groups])
            row['stats']=[[stats(z[p+str(a)],c['v']) for a in range(4)] for p in groups]
            for k in groups[3:]:row[k]=[z[k+'x'],int(z[k+'leg'])]
            data.append(row)
    return data
def features(rows,mode,p):
    if p in ('A','B'):return np.array([encode(a[p][0],mode,a[p][1]) for a in rows])
    return np.array([encode(a['obs'][p],mode,a['leg']) for a in rows])
class KRR:
    def __init__(self,x,y):
        self.x=x;self.sd=x.std(0).clip(.01);self.mu=y.mean(0);self.w=np.linalg.solve(self.kernel(x)+np.eye(len(x))*.20,y-self.mu)
    def kernel(self,x):return np.exp(-.4*cdist(x/self.sd,self.x/self.sd,'sqeuclidean')/self.x.shape[1])
    def __call__(self,x):return self.mu+self.kernel(x)@self.w
def model(train):
    nets={};pack={}
    for p in range(3):
        y=np.array([r['Y'][p] for r in train]);causes=np.array([truth(r['c']) for r in train])
        label=np.column_stack([y.reshape(len(train),-1),causes,y[:,:,3*WIDTH].max(1)])
        for m in ['F','mask','C','D','E','prop','vision','touch','pre','mem']:
            x=features(train,m,p)
            net=nets[m,p]=KRR(x,label)
            for k,v in vars(net).items():pack[f'{m}_{p}_{k}']=v
    np.savez_compressed(D/'weights25.npz',**pack);return nets
def unpack(pred):
    y=pred[:,:-9].reshape(-1,4,len(H),WIDTH)
    return y,np.clip(pred[:,-9:-1],0,1),np.clip(pred[:,-1],0,1)
def pair(a):
    n=len(a)//8;x=np.array(a).reshape(n,8).mean(1)
    ci=np.quantile(x[np.random.default_rng(25).integers(n,size=(5000,n))].mean(1),[.025,.975])
    p=(np.abs(np.array(list(product([-1,1],repeat=n)))@x)>=abs(x.sum())-1e-8).mean()
    return x.mean(),*ci,p
def evaluate(train,rows,nets,split):
    tic=time.perf_counter_ns()
    preds={(m,p):unpack(net(features(rows,m,p))) for (m,p),net in nets.items()}
    for k in ['A','B']:preds[k,0]=unpack(nets['C',0](features(rows,'C',k)))
    y=np.stack([r['Y'] for r in rows]).reshape(len(rows),5,4,len(H),WIDTH)
    causes=np.stack([truth(r['c']) for r in rows])
    report=[];cases=[];summary=[];risks=[];scores=[];policy={};pairs=[];times=[];post=[]
    for (m,p),(v,f,recov) in preds.items():
        Y=y[:,p if m not in 'AB' else (3 if m=='A' else 4)]
        if p==1 or m in 'AB':
            for j,h in enumerate(H):
                e=np.abs(v[:,:,j]-Y[:,:,j])
                risks.append(dict(mode=m,h=h,ok_brier=np.mean((np.clip(v[:,:,j,0],0,1)-Y[:,:,j,0])**2),stop_brier=np.mean((np.clip(v[:,:,j,1],0,1)-Y[:,:,j,1])**2),dx=e[:,:,2].mean(),peak=e[:,:,3].mean(),slip=e[:,:,4].mean(),moving=e[:,:,5].mean(),support=e[:,:,6].mean(),sink=e[:,:,7].mean(),pressure=e[:,:,18:34].mean(),shear=e[:,:,34:42].mean(),capacity=e[:,:,42:46].mean(),rec_brier=np.mean((recov-Y[:,:,-1,0].max(1))**2)))
        if m in 'AB':continue
        ambiguous=np.any((f>.34)&(f<.66),axis=1);correct=((f>=.5)==causes).all(1)
        scores.append(dict(mode=m,probe=p,exact=correct.mean(),brier=((f-causes)**2).mean(),rejected=ambiguous.mean(),accuracy_kept=correct[~ambiguous].mean() if (~ambiguous).any() else '',**{'F'+str(j+1):np.mean((f[:,j]>=.5)==causes[:,j]) for j in range(8)}))
    # Learn how much diagnostic loss and decision value each pre-action will yield using only OOF predictions.
    pre=features(train,'pre',0);testpre=features(rows,'pre',0)
    voi=np.zeros((len(train),3));dec=np.zeros_like(voi)
    for p in range(3):
        x=features(train,'F',p)
        for block in range(8):
            idx=np.arange(len(train))//8==block
            labels=np.column_stack([[r['Y'][p,:,3*WIDTH] for r in train],[truth(r['c']) for r in train]])
            pr=KRR(x[~idx],labels[~idx])(x[idx])
            voi[idx,p]=-((np.clip(pr[:,4:],0,1)-labels[idx,4:])**2).mean(1)
            dec[idx,p]=labels[idx,:4][np.arange(idx.sum()),pr[:,:4].argmax(1)]
    vi=KRR(pre,voi)(testpre).argmax(1);vd=KRR(pre,dec)(testpre).argmax(1)
    for i,r in enumerate(rows):
        c=r['c'];z=dict(key=c['key'],block=c['block'],slot=c['slot'])
        for p in range(5):
            for a in range(4):
                cases.append(dict(**z,probe=p,action=a,**r['stats'][p][a]))
        actions={}
        def choice(m,p):return int(preds[m,p][0][i,:,-1,0].argmax())
        for m in ['F','mask','C','D','E','prop','vision','touch','mem']:actions[m]=(1,choice(m,1))
        actions.update(A=(3,choice('A',0)),B=(4,choice('B',0)),Cwait=(0,choice('C',0)),FrozenA=(3,0),FrozenB=(4,0),FrozenC=(0,0),Slow=(0,1),Compensate=(0,2),PulseOnly=(1,0),Wait=(0,choice('F',0)),Load=(2,choice('F',2)))
        for method,p in [('Info',int(vi[i])),('Decision',int(vd[i])),('Random',int(np.random.default_rng(752+i).integers(3)))]:actions[method]=(p,choice('F',p))
        actions['TruthCause']=(1,int(2 in c['fault'])*2+int(1 in c['fault'] or 3 in c['fault']))
        actions['Oracle']=(1,int(y[i,1,:,-1,0].argmax()))
        for k,(p,a) in actions.items():
            outcome=r['stats'][p][a]
            policy.setdefault(k,[]).append(outcome)
            report.append(dict(**z,method=k,probe=p,action=a,regret=y[i,p,:,-1,0].max()-outcome['ok'],**outcome))
        tic=time.perf_counter_ns()
        j=int(nets['F',1](encode(r['obs'][1],'F',r['leg'])[None,:])[0,:-9].reshape(4,4,WIDTH)[:,-1,0].argmax());assert j==actions['F'][1]
        times.append((time.perf_counter_ns()-tic)/1e6)
        post.append(dict(**z,truth=causes[i],cause=preds['F',1][1][i],leg=r['leg'],choice=actions,available=len(r['obs'][1])==161,success=y[i,:,:,-1,0],forecast=preds['F',1][0][i,:,-1,:11],outcomes=y[i,1,:,-1,:11],ms=times[-1]))
    for k,r in policy.items():
        def a(field):return np.array([q[field] for q in r])
        loss=1-a('ok')+a('stop')
        summary.append(dict(method=k,**{f:int(a(f).sum()) for f in ('ok','task','stop','collision','fall','stop36','stop5')},**{f:np.mean(a(f)) for f in ('dx','stable','last','slip','center','moving','work','peak','peakN','compression')},CVaR=np.sort(loss)[-math.ceil(.1*len(loss)):].mean(),worst=loss.max()))
        for ref in ['mask','FrozenC','Wait','C','F']:
            dif=a('ok')-np.array([v['ok'] for v in policy[ref]])
            d,lo,hi,p=pair(dif);pairs.append(dict(method=k,ref=ref,d=d,lo=lo,hi=hi,p=p,wins=sum(dif>0),losses=sum(dif<0)))
    for key,data in [('episodes',report),('cases',cases),('diagnosis',scores),('pairs',pairs),('scores',risks),('summary',summary)]:table(D/(split+'_'+key+'.csv'),data)
    dump(D/(split+'_decisions.json'),post)
    np.savez_compressed(D/(split+'_pred.npz'),truth=y,**{m+str(p):v[0] for (m,p),v in preds.items()})
    # Near-neighbours under standardized early proprioception; retain different causes and disjoint success sets.
    x=features(rows,'prop',1);sd=features(train,'prop',1).std(0).clip(.01);dist=cdist(x/sd,x/sd)/np.sqrt(x.shape[1])
    hard=[]
    for i,j in zip(*np.triu_indices(len(rows),1)):
        yi=y[i,1,:,-1,0];yj=y[j,1,:,-1,0]
        if (causes[i]!=causes[j]).any() and yi.any() and yj.any() and not (yi*yj).any():
            hard.append(dict(a=post[i]['key'],b=post[j]['key'],rms=dist[i,j],in_a=''.join(map(str,yi.astype(int))),in_b=''.join(map(str,yj.astype(int)))))
    dump(D/(split+'_hard.json'),sorted(hard,key=lambda a:a['rms']))
    print(split,[(k['method'],k['ok'],k['stop']) for k in summary],pairs[0],len(hard),np.percentile(times,[50,99]))
if __name__=='__main__':
    train=load('train');nets=model(train)
    for split in sys.argv[1:]:evaluate(train,load(split),nets,split)
