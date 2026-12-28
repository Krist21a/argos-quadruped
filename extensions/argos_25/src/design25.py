from sim import *
import datetime
def plan(split):
    group=['train','dev','M2','M3'].index(split)
    speeds=[[.36,.42,.48,.54,.6,.66,.72,.78],[.425,.645],[.395,.45,.505,.56,.62,.675,.735,.81],[.405,.465,.525,.585,.655,.765]][group]
    # Paired ground, interface, body, sensor and mixed causes at every speed
    out=[]
    for b,v in enumerate(speeds):
        for j in range(8):
            seed=251000+1000*group+b*10+j;gen=np.random.default_rng(seed)
            terrain,f=[(0,[]),(1,[1]),(0,[3]),(0,[2]),([2,3,7][b%3],[8]),([4,5,6,8][b%4],[4] if b%2==0 else [5]),(1,[1,2] if b%2 else [1,6]),([2,7,9][b%3],[8,3] if b%2 else [8,7])][j]
            if group==3:
                terrain,f=[(0,[]),(10,[1,8,2]),(1,[1,3,6]),(2,[8,4,2]),(7,[8,6,3]),(5,[5,7]),(10,[1,8,6]),(3,[8,3,7])][j]
            if terrain==9:f=f+[1]
            out.append(case(terrain,f,seed,key=f'{split}_{b}_{j}',block=b,slot=j,v=v,on=int(gen.integers(84,125)),leg=(b+j+group)%4,shift=int(gen.integers(0,41)),start=float(gen.uniform(.43,.63) if group!=3 else gen.uniform(.65,.77)),mass=float(gen.uniform(1.2,3.1) if group!=3 else gen.uniform(3.2,4.2)),mu=float(gen.uniform(.042,.128)),gain=float(gen.uniform(.41,.69)),coat=float(gen.uniform(.035,.135)),load=.95 if group==3 else .35*(b%2),noise=.005 if group==3 else .002,perturb=float(gen.uniform(-.035,.035)),push=(-1)**b*65 if j in (3,6,7) else 0.))
    return out
if __name__=='__main__':
    files=[Path(__file__),R/'src/sim.py',R/'M2.md',R/'src/branches25.py']
    for s in ('train','dev','M2','M3'):
        p=D/(s+'.json');assert not p.exists();dump(p,plan(s));files.append(p)
    dump(R/'lock.json',dict(utc=str(datetime.datetime.now(datetime.timezone.utc)),sha256={p.relative_to(R).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}))
