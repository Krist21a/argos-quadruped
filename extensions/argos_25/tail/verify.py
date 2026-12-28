"""Aerial actuation and contact-aware verification independent of controller success."""
from run import *
def impulse(kind,axis):
    m=compile_xml(design(kind,True));b=Body(m,.5);d=b.d
    m.opt.gravity[:]=0.;m.opt.timestep=.00025
    d.qpos[2]=4.;d.ctrl[:12]=Q
    peak=0.;states=[];mom=np.empty((3,m.nv));ncon=0
    for j in range(640):
        demand={'slider':15.,'wheel':1.,'pitch':2.,'gimbal':2.}[kind]
        d.ctrl[12+axis]=demand if j<160 else -demand if j<320 else 0
        mj.mj_step(m,d);mj.mj_forward(m,d)
        mj.mj_angmomMat(m,d,mom,1)
        total=mom@d.qvel;internal=mom[:,18:]@d.qvel[18:]
        states.append([d.time,*d.qvel[3:6],d.qpos[19+axis],d.qvel[18+axis],*total,*internal]);ncon+=d.ncon
    a=np.array(states);np.save(T/f'impulse_{kind}_{axis}.npy',a)
    assert ncon==0
    return dict(kind=kind,axis=axis,peak_rate_L2=np.linalg.norm(a[:,1:4],axis=1).max(),roll_rad_s=max(abs(a[:,1])),
      pitch_rad_s=max(abs(a[:,2])),yaw_rad_s=max(abs(a[:,3])),H_residual=np.linalg.norm(a[:,6:9],axis=1).max(),H_appendage_term=np.linalg.norm(a[:,9:],axis=1).max(),
      peak_motion=max(abs(a[:,4])),peak_qd=max(abs(a[:,5])))
def report():
    val=[impulse(k,i) for k in ('pitch','gimbal','wheel','slider') for i in range(2 if k=='gimbal' else 1)]
    write(T/'momentum.csv',val)
    sums=[];allrows=rows(T/'episodes.csv');cases=read(T/'plan.json')['plan']['cases']
    assert len(allrows)==108
    cases={c['id']:c for c in cases}
    for k in ('bare','pitch','gimbal','wheel','slider'):
        for mode in ([0,1] if k!='bare' else [0]):
            sel=[q for q in allrows if q['kind']==k and int(q['live'])==mode];assert len(sel)==12
            avg=lambda m:np.mean([float(q[m]) for q in sel])
            count=lambda m:sum(float(q[m])>0 for q in sel)
            maxi=lambda m:max(float(q[m]) for q in sel)
            for q in sel:
                with np.load(T/'runs'/(q['case']+'_'+k+('_active' if mode else '_fixed')+'.npz')) as z:
                    pos=z['pos'][:,0,0];v=cases[q['case']]['v'];f=z['fall']
                    assert not f[:-1].any() and int(f[-1])==int(q['fall'])
                    assert int(q['ok'])==int(len(f)==800 and not f[-1] and max(z['tilt'][-100:])<=20 and pos[-1]-pos[-101]>=.35*v and pos[-1]-pos[0]>=.45*v*7.5)
                    assert abs(np.sum(abs(z['tau']*z['qd']))*.01-float(q['attachment_work_J']))<1e-6
            sums.append(dict(kind=k,live=mode,n=len(sel),ok=count('ok'),fall=count('fall'),dx=avg('dx'),work=avg('attachment_work_J'),sat_cases=count('sat_frames'),near_cases=count('near_frames'),
                 max_limit_overshoot=maxi('limit_overshoot'),ground_cases=count('ground_points'),interference_cases=count('robot_points'),
                 clear_success=sum(int(q['ok']) and not int(q['ground_points']) and not int(q['robot_points']) for q in sel),max_rate=maxi('max_rate')))
    write(T/'summary.csv',sums)
if __name__=='__main__':report()
