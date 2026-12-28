"""Exploratory transfer of Webots Q06/Q07/b50 schedules, preserving original torso/joint geometry."""
from body import *
A=E/'audit'
def model(dt,solver):
    x=xml();x.find('option').attrib.update(timestep=str(.001*dt),solver=solver)
    w=x.find('worldbody');w.remove(w.find('geom'))
    for i,(lo,hi,bot,top) in enumerate([(-15,.67,-5,5),(1.15,15,-5,5),(.67,1.15,-5,.004),(.67,1.15,.44,5),(.67,1.15,.004,.44)]):
        ET.SubElement(w,'geom',name=f'tile{i}',type='box',pos=fmt([(lo+hi)/2,(bot+top)/2,-.025]),size=fmt([(hi-lo)/2,(top-bot)/2,.025]),
          priority='2',friction=('.045' if i==4 else '.9')+' .002 .0001',solref='.008 1')
    return compile_xml(x)
def branch(name,v,gain,at,dt,solver,delay,refresh):
    b=Body(model(dt,solver),v);d=b.d;m=b.m;d.qpos[1]=-.0100506;d.qpos[2]=.37;mj.mj_forward(m,d)
    last=b.x.copy();record=[];applied=[]
    while b.k<800:
        k=b.k
        if k==132:scale(m,np.r_[[gain]*3,np.ones(9)])
        x=b.x.copy()
        if k>=0 and k%refresh:x=last.copy()
        else:last=x.copy()
        u=base(x);cmd=v
        if 180<=k<190:u[1]+=.22*np.sin((k-179.5)*np.pi/5)
        if k>=190 and at is not None:
            if k<at:cmd*=1-.27*min(1.,(k-189)/12,(267-k)/12)
            else:u[:3]+=.55*(u[:3]-4*x[12:15]-160*x[24:27]/KP[:3])
        applied.append((u,cmd))
        if k>=190 and delay:u,cmd=applied[-1-delay]
        b.step(u,cmd,int(round(10/dt)))
        if k>=0:record.append([b.k/100,*d.qpos[:3],b.tilt,int(b.fall),*b.load()])
        if b.fall:break
    a=np.array(record);assert len(a)>0
    y=a[-1,1]-a[-101,1] if len(a)>100 else 0.
    return a,dict(case=name,dt_ms=dt,solver=solver,delay_ms=10*delay,obs_hz=100//refresh,fall=int(b.fall),end_s=b.k/100,dx=a[-1,1]-a[0,1],
       tail_progress=y,peak_tail=a[-100:,4].max(),confirm=int(not b.fall and y>=.25 and a[-100:,4].max()<=15))
def main():
    cases=[('Q06_'+str(t),.485,.51,t) for t in [229,230,231,232,235]]+[('Q07_keep',.492,.5,None)]+[('b50_'+str(t),.5,.51,t) for t in (210,220,230)]
    cfg=[(1.,'Newton',0,1),(.5,'Newton',0,1),(2.,'Newton',0,1),(1.,'CG',0,1),(1.,'Newton',1,1),(1.,'Newton',0,2)]
    lock(A,dict(cases=[list(v) for v in cases],cfg=[list(v) for v in cfg],end=8))
    history={v['key'].replace('Q06_t','Q06_').replace('direct0','keep'):v for v in rows(R/'audit/confirmation.csv')}
    history.update({v['key']:v for v in rows(R/'audit/replay.csv') if v['key'].startswith('b50_')})
    save=[];traces={}
    for i,c in enumerate(cfg):
        for job in cases:
            name=job[0];a,z=branch(*job,*c);traces[name+'__'+str(i)]=a
            h=history[name];web=int(h['fall500'] if name.startswith('b50') else h['fall8'])
            horizon=5 if name.startswith('b50') else 8
            save.append(dict(**z,webots_horizon=horizon,webots_fall=web,webots_end_s=h['end_s'],same_event=int(web==int(a[:100*horizon,5].any()))))
        write(A/'engines.csv',save);print(c,sum(v['fall'] for v in save[-len(cases):]),flush=True)
    np.savez_compressed(A/'engines.npz',**traces)
if __name__=='__main__':main()
