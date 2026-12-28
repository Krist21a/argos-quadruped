"""Posthoc test of heat adaptation sign and longer exposures. Original locked controller is not modified."""
from run import *
Original=Controller.action
def run_one(c,mode,n):
    def alternate(self,x,k):
        a,cmd,probe=Original(self,x,k)
        if k>=100:
            if mode=='reverse':a=2*base(x)-a
            if mode=='speed':a=base(x)
        return a,cmd,probe
    Controller.action=alternate
    try:a,p=simulate(c,'mpc' if mode in ('reverse','speed') else mode,n)
    finally:Controller.action=Original
    out=summarize(c,mode,a,p,n);out['horizon']=n
    save_trace(H/'long'/f"{c['id']}_{mode}_{n}.npz",a)
    return out
def main():
    out=[];folder=H/'long';folder.mkdir(exist_ok=True)
    schedule=[(i,m,120) for i in (0,4) for m in ('blind','mpc','speed','reverse')]+[(i,m,24) for i in range(8) for m in ('speed','reverse')]
    lock=folder/'lock.json'
    if not lock.exists():dump(lock,dict(schedule=schedule,run=hashf(H/'run.py'),src=hashf(Path(__file__)),utc=datetime.now(timezone.utc).isoformat()))
    assert read(lock)['src']==hashf(Path(__file__)) and read(lock)['run']==hashf(H/'run.py')
    for i,m,n in schedule:
        out.append(run_one(cases()[i],m,n));write(folder/'episodes.csv',out)
        print(i,m,n,out[-1]['end_s'],flush=True)
if __name__=='__main__':main()
