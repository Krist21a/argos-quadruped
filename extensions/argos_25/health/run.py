"""E9. Representative thermal and battery surrogate, 12 real PD channels. No OEM calibration."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'audit'))
from body import *
H=E/'health'
def derate(t):return np.clip(1.-(t-70.)*.022,.30,1.)
class Drive:
    """Plant only. 10-ms slow thermal update and 1 ms MuJoCo PD, 5 ms voltage envelope."""
    def __init__(self,b,c,reference):
        self.b=b;self.reference=reference
        self.kT=c['Kt'];self.R=c['R'];self.C=c['C'];self.rb=c['Rb'];self.soc=c['soc'];self.V=22.+7.*self.soc
        self.tw=np.full(12,31.);self.th=np.full(12,30.)
        if c['warm']:
            leg=slice(3*c['leg'],3*c['leg']+3);self.tw[leg]=c['warm'];self.th[leg]=c['warm']-10
        self.fixed=derate(self.tw);self.before=self.tw.copy()
        self.work=0.;self.battery=0.;self.heat=0.;self.age=np.zeros(12);self.saturation=0
        self.delay=c['lag'];self.play=c['play'];self.last=None;self.previous=None
        b.m.dof_damping[6:18]=.012;b.m.dof_frictionloss[6:18]=.035
    def step(self,u,cmd):
        b=self.b;d=b.d;m=b.m;k=b.k
        desired=Q+.25*np.clip(u,-100,100)
        if self.last is None:self.last=desired
        target=self.last if self.delay and k>=120 else desired;self.last=desired
        if self.previous is None:self.previous=target.copy()
        self.previous=np.clip(self.previous,target-self.play,target+self.play)
        d.ctrl[:12]=self.previous
        cap=self.fixed if self.reference else derate(self.tw)
        scale(m,cap)
        r=self.R*(1+.0039*(self.tw-25))
        iq=np.zeros(12);cu=np.zeros(12);abswork=0.;draw=0.;elapsed=0.
        for _ in range(2):
            # Voltage feasibility |R*I + K*omega| <= V, zero-current overrun allowed.
            emf=self.kT*d.qvel[6:18]
            lo=np.minimum(0.,(-self.V-emf)*self.kT/r)
            hi=np.maximum(0.,(self.V-emf)*self.kT/r)
            if not self.reference:
                m.actuator_forcerange[:,0]=np.maximum(-LIM*cap,lo)
                m.actuator_forcerange[:,1]=np.minimum(LIM*cap,hi)
            mj.mj_step(m,d,nstep=5)
            tau=d.actuator_force;omega=d.qvel[6:18];ii=tau/self.kT;watts=tau*omega
            iq+=.5*abs(ii);cu+=.5*r*ii**2
            abswork+=.005*abs(watts).sum();draw+=.005*np.maximum(0,watts+ii**2*r).sum()
            self.saturation+=int(np.count_nonzero((abs(tau-m.actuator_forcerange[:,0])<1e-7)|(abs(tau-m.actuator_forcerange[:,1])<1e-7)))
        self.work+=abswork;self.battery+=draw+.01*18;self.heat+=.01*cu.sum()
        ibat=(draw*100+18)/self.V
        self.soc=max(0.,self.soc-.01*ibat/(3600*12.6))
        self.V=max(18.,22+7*self.soc-self.rb*ibat)
        q=(self.tw-self.th)/2.4
        self.tw+=.01*(cu-q)/self.C
        self.th+=.01*(q-(self.th-25)/3.2)/86.
        self.age+=.01*np.maximum(self.tw-70,0)
        b.u=u;b.k+=1;b.obs(cmd)
        return iq,cap,cu
class Controller:
    """No plant reference, latent labels or true temperature are passed here."""
    def __init__(self,mode,v):
        self.mode=mode;self.v=v;self.t=None;self.e=np.zeros(12);self.i2=np.zeros(12);self.rate=1.;self.leg=0;self.alpha=0.;self.lat=[];self.horizon=6.
    def sense(self,housing,current,V):
        if self.t is None:self.t=housing+6.
        self.i2=.97*self.i2+.03*current**2
        self.t+=.01*(.105*(1+.0039*(self.t-25))*current**2-(self.t-housing)/2.4)/25
        self.est=derate(self.t);self.voltage=V
        self.future=self.t+self.horizon*(.105*(1+.0039*(self.t-25))*self.i2-(self.t-housing)/2.4)/25
    def action(self,x,k):
        t=time.perf_counter_ns();u=base(x);probe=False
        if self.t is not None and k%20==0:
            health=self.est.reshape(4,3).min(1);leg=health.argmin()
            if self.mode=='fixed_tag' and k==100:self.leg=leg;self.alpha=.55;self.rate=.80
            elif self.mode in ('adaptive','probe'):
                self.leg=leg;self.alpha=np.clip((1-health[leg])*1.8,0,.85);self.rate=1-.24*self.alpha
            elif self.mode=='mpc':
                # Enumerate receding 6 s block-constant load plans. No future plant access.
                rates=np.array([1.,.83,.66]);shift=np.array([0.,.50,.85])
                candidates=np.stack(np.meshgrid(rates,shift),-1).reshape(-1,2);r,s=candidates.T
                demand=(.60+.40*r[:,None])*np.ones((9,12))
                demand+=s[:,None]*.07;demand[:,3*leg:3*leg+3]-=.32*s[:,None]
                tpred=np.tile(self.t,(9,1))
                score=.28*(1-r)+.035*s*s+.1*(r-self.rate)**2
                for _ in range(6):
                    heat=.105*(1+.0039*(tpred-25))*self.i2*demand**2
                    tpred+=(heat-(tpred-self.housing)/2.4)/25
                    score+=np.square(np.maximum(tpred.max(1)-72,0)/20)*.06+.00001*heat.sum(1)
                self.rate,self.alpha=candidates[np.argmin(score)];self.leg=leg
        if k>=100 and self.mode in ('probe','adaptive','mpc','fixed_tag'):
            # Retract the most heat-constrained leg and extend its peers slightly.
            delta=np.full(4,-.035*self.alpha);delta[self.leg]=.105*self.alpha
            u[1::3]+=delta;u[2::3]-=2*delta
            if self.mode=='probe' and (k-120)%400<10:
                u[3*self.leg+1]+=.15*np.sin(2*np.pi*((k-120)%400+.5)/10);probe=True
        self.lat.append((time.perf_counter_ns()-t)/1e6)
        return u,self.v*self.rate,probe
def simulate(c,mode,duration):
    b=Body(compile_xml(xml(c['payload'])),c['v'],c['vy'])
    while b.k<0:b.step(base(b.x),c['v'])
    plant=Drive(b,c,mode=='fixed_plant');controller=Controller(mode,c['v'])
    records=[];rng=np.random.default_rng(c['seed'])
    while b.k<100*duration:
        u,v,probe=controller.action(b.x,b.k)
        amp,cap,heat=plant.step(u,v)
        measured=plant.th+rng.normal(0,.25,12)
        controller.housing=measured
        controller.sense(measured,np.maximum(amp+rng.normal(0,.13,12),0.),plant.V+rng.normal(0,.05))
        z=b.pose()
        z.update(fall=int(b.fall),winding=plant.tw.copy(),housing=plant.th.copy(),current=amp.copy(),capacity=cap.copy(),
          estimate=controller.est.copy(),future=controller.future.copy(),load=b.load(),power=heat.copy(),volts=plant.V,soc=plant.soc,work=plant.work,
          energy=plant.battery,cmd=v,alpha=controller.alpha,leg=controller.leg,probe=int(probe),ctrl_ms=controller.lat[-1])
        records.append(z)
        if b.fall:break
    return records,plant
def summarize(c,mode,a,p,duration):
    o=measures(a,c['v'],duration);z={k:np.array([q[k] for q in a]) for k in a[0]}
    leg=c['leg'];s=np.s_[leg*3:leg*3+3]
    impulse=z['load'].sum(0);hot=impulse[leg]/max(1,impulse.sum())
    err=np.mean(abs(z['capacity']-z['estimate']))
    fwd=np.mean(abs(derate(z['future'][:-600])-z['capacity'][600:])) if len(a)>600 else None
    return dict(case=c['id'],mode=mode,hot_leg=leg,**o,thermal_peak=z['winding'].max(),max_rise=np.max(z['winding']-p.before),
        heat_J=p.heat,energy_J=p.battery,work_J=p.work,J_per_m=p.battery/max(.05,o['dx']),min_v=z['volts'].min(),
        initial_soc=c['soc'],end_soc=p.soc,capacity_min=z['capacity'].min(),mae=err,future_mae=fwd,stress_deg_s=p.age.sum(),saturated=p.saturation,
        load_fraction=hot,FL=impulse[0]*.01,FR=impulse[1]*.01,RL=impulse[2]*.01,RR=impulse[3]*.01,probes=z['probe'].sum(),
        ctrl_p50=np.median(z['ctrl_ms']),ctrl_p99=np.percentile(z['ctrl_ms'],99))
def cases():
    out=[]
    for i in range(8):
        out.append(dict(id=f'H{i:02}',seed=250910+i,leg=i%4,v=[.5,.57,.63,.47][i%4],vy=(-1)**i*.018,payload=[1.5,3.,5.5,2.8][i%4],
            Kt=[.9287,.92,.87,.95][i%4],R=[.065,.095,.145,.115][i%4],Rb=.035+.005*(i%3),C=[32.,28.,18.,22.][i%4],soc=.8-.045*i,
            warm=[76,81,86,89,0,0,0,0][i],play=[.001,.002,.0025,.0015][i%4],lag=int(i in (1,5))))
    return out
if __name__=='__main__':
    if 'pilot' in sys.argv:
        for mode in ['blind','mpc']:
            c=cases()[0];a,p=simulate(c,mode,10);print(summarize(c,mode,a,p,10))
        sys.exit()
    modes=['blind','mpc','adaptive','probe','fixed_tag','fixed_plant']
    lock(H,dict(cases=cases(),duration_s=24,design='4 paired hot and cool loads; health mode by case, same sensor noise stream',ok='no fall, tail tilt<=20, last X>=.35*v, X>=.45*23.5*v',modes=modes))
    out=[];(H/'runs').mkdir(exist_ok=True)
    for c in cases():
        for mode in modes:
            path=H/'runs'/(c['id']+'_'+mode+'.npz')
            a,p=simulate(c,mode,24);save_trace(path,a)
            out.append(summarize(c,mode,a,p,24));write(H/'episodes.csv',out)
            if mode=='mpc' and c['id']=='H00':
                import shutil
                shutil.copyfile(path,H/'demo.npz')
            print(c['id'],mode,out[-1]['end_s'],out[-1]['ok'],flush=True)
