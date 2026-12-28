"""Probe, adapt, manipulate or detour around a free obstacle. No writes to the object state."""
from branches25 import *
PUSH=D/'push';PUSH.mkdir(exist_ok=True)
modes=['straight','slow','detour','sweep','sense']
def run(i,film=False):
    c=case(12,[],seed=3800+i,start=.62+.018*(i%3),side=.16 if i%2==0 else -.16,mass=[.35,.75,1.35,2.35][i//3],v=.53,shift=(i%3)*8,perturb=.01*(i%3-1))
    s0,r0,_=start(c,until=89);results=[];data={}
    for mode in modes:
        side=1 if i%2==0 else -1 # visible obstacle bearing cue, randomized but given in this subtask
        leg=0 if side>0 else 1;j=leg*3
        s=s0.fork();h=r0.copy();tip=[];hits=np.zeros(4);trace=[];frames=[]
        p=s.d.xpos[s.ids[0]].copy();first=-1;peak=0;aux=0.
        while s.k<650 and not s.fall:
            k=s.k;u=base(s.obs.x);cmd=[c['v'],0.,0.]
            if mode=='slow' and k<255:cmd[0]*=.55
            if mode=='detour':
                cmd[1]=(-.32*side if k<224 else .3*side if k<363 else 0.)
            if mode in ['sweep','sense'] and 100<=k<192:
                # Open-loop phase gate and a tactile release. No object state to the policy.
                flag=s.obs.x[48+leg]
                gain=.5 if mode=='sense' else 1.
                impulse=gain*np.array([.32*side,-.44,.26])
                if s.obs.normal[leg].sum()>24 and mode=='sense':impulse*=-.28
                u[j:j+3]+=impulse*(.35+.65*flag);aux+=float(impulse@impulse)
            s.step(u,cmd);h.append(rec(s))
            if first==-1 and s.hit.max()>1:first=int(s.hit.argmax())
            hits+=s.hit*.01
            disp=s.d.xpos[s.ids[0]]-p;peak=max(peak,np.linalg.norm(disp))
            trace.append(np.r_[s.d.xpos[s.ids[0]],s.hit,s.d.qpos[:3]])
            if film and mode=='sweep':frames.append(s.frame())
        a=np.array(h);z=stats(a,c['v'])
        # Require forward progress past the obstacle and stable confirmation
        results.append(dict(case=i,mode=mode,**z,mass=c['mass'],first=first,front_impulse=hits[leg],block_dx=disp[0],block_dy=disp[1],peak_move=peak,action_effort=aux))
        data[mode]=np.array(trace)
        if film and mode=='sweep':save(s,frames,'manipulate')
    np.savez_compressed(PUSH/f'{i}.npz',**data)
    table(PUSH/f'{i}.csv',results);print(i,[(r['ok'],round(r['peak_move'],2),r['first']) for r in results],flush=True)
def evaluate():
    rows=[r for i in range(12) for r in csv.DictReader((PUSH/f'{i}.csv').open(encoding='utf-8-sig'))]
    table(D/'manipulation.csv',rows)
    for mode in modes:
        a=[r for r in rows if r['mode']==mode];print(mode,[np.mean([float(r[k]) for r in a]) for k in ('ok','stop','peak_move','dx','work','front_impulse')])
    # Held-out heavier objects. Model has bearing, gait phase and mode, not mass or contact truth.
    X=[];Y=[]
    for r in rows:
        i=int(r['case']);a=np.eye(5)[modes.index(r['mode'])]
        X.append(np.r_[i%2,(i%3)/2,a]);Y.append([float(r[k]) for k in ('peak_move','dx','work','ok')])
    from scipy.spatial.distance import cdist
    X=np.array(X);Y=np.array(Y);K=np.exp(-cdist(X,X[:45])**2*.5)
    w=np.linalg.solve(K[:45]+.2*np.eye(45),Y[:45]-Y[:45].mean(0));pred=Y[:45].mean(0)+K[45:]@w
    np.savez(D/'push_world.npz',inputs=X,labels=Y,weights=w,pred=pred)
    print('heldout mae',abs(pred-Y[45:]).mean(0))
if __name__=='__main__':
    if sys.argv[1]=='eval':evaluate()
    else:
        for i in range(12):run(i,i==0)
