"""ARGOS: physical forkable quadruped. Public units are SI. Python 3.12 + MuJoCo 3.3.7."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import io, json
import numpy as np
import mujoco as mj

DT=.01
GOAL_SCALE=.81
PROBE_STEPS=10
ACTIONS=('normal','gentle','unload','hybrid')
LEGS=('FL','FR','RL','RR')
OBS=('roll','pitch','gyro_roll','gyro_pitch','acc_x','acc_z','v_est','x_est') + tuple(
    f'{field}_{leg}_{axis}' for field in ('q','dq') for leg in LEGS for axis in ('x','z')) + tuple(
    'fz_'+leg for leg in LEGS) + ('speed','sin_phase','cos_phase','alarm_leg')
PREFIX_STEPS=80
HORIZON=110
ONSET=PREFIX_STEPS-3
CYCLE=44
END=PREFIX_STEPS+HORIZON

@dataclass(frozen=True)
class Scenario:
    seed:int=0
    cause:str='slip'
    leg:int=0
    mu:float=.07
    strength:float=.45
    speed:float=.7
    offset:float=0.
    length:float=.35
    phase:int=0
    push:float=0.
    drift:float=0.
    goal:float | None=None

@dataclass
class Snapshot:
    sc:Scenario
    step:int
    state:np.ndarray
    obs:np.ndarray
    trace:dict[str,np.ndarray]

@dataclass
class Result:
    success:bool
    score:float
    progress:float
    fall:bool
    slip:float
    work:float
    peak_tilt:float
    time:float
    revisit:bool
    obs:np.ndarray
    trace:dict[str,np.ndarray]

from functools import lru_cache
from pathlib import Path
from math import sin,cos,pi
BASE_MU=.93
SUB=.005
_SIG=mj.mjtState.mjSTATE_INTEGRATION
HX=np.array((.201,.201,-.201,-.201))
HY=np.array((.141,-.141,.141,-.141))
PATCH_HALF_WIDTH=.112
_PATH=Path(__file__).with_name('rig.xml')
KBASE=np.tile([1070.,3950.],4)
DBASE=np.tile([18.,28.],4)
CAP=np.tile([58.,94.],4)
_TRACE={'qpos':(12,), 'qvel':(12,), 'foot':(4,3), 'force':(4,), 'mu':(4,),
        'in_patch':(4,), 'tau':(8,), 'u':(8,), 't':(), 't_sample':(), 'patch':(),
        'slip':(), 'work':(), 'ref':(8,), 'body_force':(), 'substep_mu':(2,4), 'contact_mu':(4,), 'q_end':(12,)}
_NOISE=np.array([.004,.004,.028,.028,.22,.24,.022,0]+[.0007]*8+[.035]*8+[1.6]*4+[0.]*4)

def phase0(sc):
    # Crossing starts just after the nominated foot's commanded touchdown.
    return (1+sc.phase-ONSET-(CYCLE//2 if sc.leg in (1,2) else 0))%CYCLE

@lru_cache(maxsize=256)
def _schedule(speed,phase,leg,action):
    n=np.arange(-1,END+2,dtype=float)[:,None]
    u=((n+phase)/CYCLE+np.array([0.,.5,.5,0.]))%1.
    pace=np.full((1,4),speed)
    duty=np.full((1,4),.638)
    height=np.full((1,4),.044)
    offload=action in ('unload','hybrid')
    soft=action in ('gentle','hybrid')
    if soft:
        pace*=1.04
    t=u/duty
    swing=(u-duty)/(1.-duty)
    r=np.clip(swing,0,1)
    S=pace*DT*CYCLE*duty
    X=np.where(t<1,S*(.5-t),S*(-.5+r*r*(3.-2*r))-pace*DT*CYCLE*(1.-duty)*r*(1.-r)*(1.-2.*r))
    Z=-.0095+height*np.sin(np.pi*r)**2
    if offload:
        Z[:,leg]+=.0028
        Z[:,3-leg]+=.0014
        Z[:,[i for i in range(4) if i not in (leg,3-leg)]]-=.0005
    q=np.stack([X,Z],-1).reshape(len(n),8)
    v=(q[2:]-q[:-2])/(2*DT)
    return q[1:-1],v,u[1:-1]

@lru_cache(maxsize=64)
def _common(seed):
    rng=np.random.default_rng(int(seed))
    noise=rng.standard_normal((END,len(OBS)))*_NOISE
    # Scheduled exogenous loads. Same absolute-time array in every fork.
    loads=rng.normal(0.,.64,END)
    loads[ONSET:ONSET+12]+=rng.uniform(-19.,-9.)
    return noise,loads,rng.uniform(-.007,.007,2),float(rng.uniform(-.035,.035))

def _validate(sc):
    if sc.cause not in ('normal','slip','weak','both'): raise ValueError('unknown cause')
    if sc.goal is not None and sc.goal<=0: raise ValueError("goal must be positive")
    if sc.leg not in range(4): raise ValueError('leg must be 0..3')
    if not (.01<=sc.mu<=2. and .01<=sc.strength<=1. and .1<sc.speed<1. and sc.length>0.):
        raise ValueError('invalid friction, strength, speed or patch length')

def _collect(sc,step,state,obs,trace):
    t0=PREFIX_STEPS-1
    x=trace['q_end'][:,0]
    z=trace['q_end'][:,1]
    tilt=np.linalg.norm(trace['q_end'][:,2:4],axis=1)
    progress=float(x[-1]-x[t0])
    peak=float(np.max(tilt[t0:]))
    fall=bool((z[t0:]<.19).any() or peak>.62)
    goal=float(sc.goal if sc.goal is not None else sc.speed*HORIZON*DT*GOAL_SCALE)
    finish=(x[t0:]-x[t0]>=goal)&(tilt[t0:]<.16)&(z[t0:]>.245)
    success=bool(finish[-1] and peak<.32 and not fall)
    t_hit=(float(np.flatnonzero(finish)[0])*DT) if success else (END-PREFIX_STEPS)*DT
    slip=float(np.sum(trace['slip'][t0+1:]))
    work=float(np.sum(trace['work'][t0+1:]))
    contact=(trace['in_patch']>.5)&(trace['force']>1.)
    first=np.flatnonzero(contact[ONSET:,sc.leg])
    second=np.flatnonzero(contact[ONSET:,sc.leg^2])
    revisit=bool(len(first) and len(second) and second[-1]>first[0])
    score=float(success)+.30*min(1.1,progress/goal)-.4*peak-.1*slip-.001*work-.5*float(fall)
    return Result(success,float(score),progress,fall,slip,work,peak,t_hit,revisit,obs,trace)

class Bench:
    """One mutable simulator per worker. All input snapshots remain immutable."""
    def __init__(self):
        self.model=mj.MjModel.from_xml_string(_PATH.read_text(encoding='utf8'))
        self.data=mj.MjData(self.model)
        self._size=mj.mj_stateSize(self.model,_SIG)
        self._foot_ids=self.model.pair_geom2.copy()
        assert all(self.model.geom(int(k)).name=='foot_'+s for k,s in zip(self._foot_ids,LEGS))
    def prefix(self,sc:Scenario,delay:int=0) -> Snapshot:
        _validate(sc)
        if delay<0 or int(delay)!=delay: raise ValueError('delay in whole nonnegative ticks')
        return self._run(sc,None,'normal',PREFIX_STEPS+int(delay))
    def advance(self,pre:Snapshot,action:str='probe',steps:int=PROBE_STEPS) -> Snapshot:
        if action not in ('wait','probe')+ACTIONS: raise ValueError(action)
        if steps<0 or int(steps)!=steps: raise ValueError('steps must be nonnegative ticks')
        return self._run(pre.sc,pre,action,pre.step+int(steps))
    def finish(self,pre:Snapshot,action:str='normal') -> Result:
        if action not in ACTIONS: raise ValueError(action)
        out=self._run(pre.sc,pre,action,END)
        return _collect(out.sc,out.step,out.state,out.obs,out.trace)
    def _run(self,sc,pre,mode,end):
        if end>END: raise ValueError('intervention past absolute deadline')
        m,d=self.model,self.data
        mj.mj_resetData(m,d)
        s0=0 if pre is None else pre.step
        phase=phase0(sc)
        leg=sc.leg
        jt=leg*2
        noise,loads,att0,dv0=_common(sc.seed)
        nom,nom_v,phases=_schedule(sc.speed,phase,leg,'normal')
        ctrl=mode if mode in ACTIONS else 'normal'
        qref,vref,_=_schedule(sc.speed,phase,leg,ctrl)
        obs=np.empty((end,len(OBS)))
        tr={key:np.empty((end,)+shape) for key,shape in _TRACE.items()}
        if pre is not None:
            mj.mj_setState(m,d,pre.state,_SIG)
            obs[:s0]=pre.obs
            for k in tr: tr[k][:s0]=pre.trace[k]
        else:
            d.qpos[1]=.301
            d.qpos[2:4]=att0
            d.qpos[4:]=nom[0]
            d.qvel[0]=sc.speed+dv0
            d.qvel[4:]=nom_v[0]
            d.userdata[1]=sc.speed
        kp=KBASE.copy()
        kd=DBASE.copy()
        cap=CAP.copy()
        if ctrl in ('gentle','hybrid'):
            kp[::2]*=.97
            kd[::2]*=.96
            cap[::2]=40.
        if ctrl in ('unload','hybrid'):
            kp[jt:jt+2]*=2.15
            kd[jt:jt+2]*=2.11
            cap[jt:jt+2]=[85.,132.]
        weak=sc.cause in ('weak','both')
        slick=sc.cause in ('slip','both')
        row=0 if leg%2==0 else 1
        q=d.qpos
        v=d.qvel
        fgeom=self._foot_ids
        fric=m.pair_friction
        fric[:,:2]=BASE_MU
        u=d.ctrl
        sensors=d.sensordata
        memory=d.userdata
        lateral_center=.141 if row==0 else -.141
        oldfoot=None if s0==0 else pre.trace['foot'][-1]
        geom_xpos=d.geom_xpos
        action_number=4 if mode=='probe' else ACTIONS.index(ctrl)
        if int(memory[3])!=action_number:
            memory[3]=action_number
            memory[4]=0.
        for n in range(s0,end):
            transient=int(memory[4])
            memory[4]+=1.
            ref=qref[n].copy()
            vel=vref[n]
            if ctrl!='normal' and transient<6:
                w=(transient+1)/6.
                ref=nom[n]+w*(ref-nom[n])
                vel=nom_v[n]+w*(vel-nom_v[n])
            if mode=='probe':
                r=min(1.,(transient+.5)/PROBE_STEPS)
                ref[jt]+=.028*sin(2*pi*r)
                ref[jt+1]-=.009*sin(pi*r)**2
            tr['ref'][n]=ref
            f=kp*(ref-q[4:])+kd*(vel-v[4:])
            # Outrigger feedback, using only attitude and body rates.
            f[1::2]+=(610*q[2]+34*v[2])*HY-(580*q[3]+28*v[3])*HX
            np.clip(f,-cap,cap,out=u)
            if ctrl in ('gentle','hybrid'):
                for j in (leg,leg^2):
                    if phases[n,j]<.62:
                        hold=max(-7.5,min(7.5,u[2*j]))
                        u[2*(3-j)]+=.9*(u[2*j]-hold)
                        u[2*j]=hold
            if ctrl in ('unload','hybrid') and phases[n,leg]<.59:
                hold=max(-8.,min(8.,u[jt]))
                u[2*(3-leg)]+=u[jt]-hold
                u[jt]=hold
            if ctrl!='normal':
                np.clip(u,-cap,cap,out=u)
            tr['u'][n]=u
            if n>=ONSET and weak:
                u[jt:jt+2]*=sc.strength
            ext=loads[n]+(sc.push if ONSET<=n<ONSET+10 else 0.)-(8. if n>=ONSET else 0.)
            d.qfrc_applied[0]=ext
            tr['body_force'][n]=ext
            for sub in (0,1):
                xf=q[0]+cos(q[3])*(HX+q[4::2])+sin(q[3])*(q[5::2]-.272)
                if n==ONSET and sub==0:
                    memory[0]=xf[leg]+sc.offset
                    # Prior to activation this is a bookkeeping region, never a sensor.
                    tr['patch'][:n]=memory[0]
                center=memory[0]+sc.drift*((n-ONSET)*DT+sub*SUB)
                yfoot=cos(q[2])*HY-sin(q[2])*(-sin(q[3])*(HX+q[4::2])+cos(q[3])*(q[5::2]-.272))
                inside=(np.abs(yfoot-lateral_center)<=PATCH_HALF_WIDTH) & (np.abs(xf-center)<=.5*sc.length) & (n>=ONSET)
                mu=np.where(inside,sc.mu,BASE_MU) if slick else np.full(4,BASE_MU)
                fric[:,:2]=mu[:,None]
                tr['substep_mu'][n,sub]=mu
                if sub==1:
                    tr['qpos'][n]=q
                    tr['qvel'][n]=v
                    tr['patch'][n]=center
                    tr['in_patch'][n]=inside
                    tr['mu'][n]=mu
                mj.mj_step(m,d)
            tr['q_end'][n]=q
            foot=geom_xpos[fgeom]
            tr['contact_mu'][n]=0.
            for ci in range(d.ncon):
                contact=d.contact[ci]
                li=contact.geom2-fgeom[0]
                if contact.geom1==0 and 0<=li<4: tr['contact_mu'][n,li]=contact.friction[0]
            tr['foot'][n]=foot
            tr['tau'][n]=d.actuator_force
            tr['force'][n]=fz=sensors[6:10]
            tr['t'][n]=(n+1)*DT
            tr['t_sample'][n]=(n+1)*DT-SUB
            tr['work'][n]=np.abs(d.actuator_force*tr['qvel'][n,4:]).sum()*DT
            tr['slip'][n]=0. if oldfoot is None else np.sum(np.abs(foot[:,0]-oldfoot[:,0])*(fz>3.))
            oldfoot=foot
            y=obs[n]
            y[:2]=tr['qpos'][n,2:4]
            y[2:4]=sensors[:2]
            y[4]=sensors[3]
            y[5]=sensors[5]
            y[8:16]=tr['qpos'][n,4:]
            y[16:24]=tr['qvel'][n,4:]
            y[24:28]=fz
            alpha=phases[n,0]*2*pi
            y[28:]=sc.speed,sin(alpha),cos(alpha),leg
            y[6:8]=0.
            y+=noise[n]
            weight=np.maximum(0.,y[24:28]-3.)
            estimate=memory[1]+DT*(y[4]+9.81*sin(y[1]))
            if weight.sum()>1.:
                vleg=-np.dot(weight,y[16:24:2]+y[3]*(y[9:16:2]-.272))/weight.sum()
                estimate=.81*estimate+.19*vleg
            memory[1]=estimate
            memory[2]+=DT*estimate
            y[6]=estimate+noise[n,6]
            y[7]=memory[2]
        state=np.empty(self._size)
        mj.mj_getState(m,d,state,_SIG)
        return Snapshot(sc,end,state,obs,tr)

    @staticmethod
    def serialize(pre:Snapshot) -> bytes:
        buf=io.BytesIO()
        np.savez(buf,scenario=json.dumps(vars(pre.sc),default=lambda x:x.item()),step=pre.step,
            state=pre.state,obs=pre.obs,**{'trace_'+k:v for k,v in pre.trace.items()})
        return buf.getvalue()
    @staticmethod
    def restore(data:bytes) -> Snapshot:
        with np.load(io.BytesIO(data),allow_pickle=False) as z:
            return Snapshot(Scenario(**json.loads(str(z['scenario']))),int(z['step']),z['state'],z['obs'],
                            {k[6:]:z[k] for k in z.files if k.startswith('trace_')})
