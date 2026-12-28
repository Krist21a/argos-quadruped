"""E11: attachments on unmodified 24.937 kg Aliengo. Active vs fixed geometry, actual dynamics."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'audit'))
from body import *
T=E/'tail'
def geom(b,name,shape,mass,**kw):
    return ET.SubElement(b,'geom',name=name,type=shape,mass=str(mass),contype='2',conaffinity='1',**kw)
def design(kind,live):
    x=xml();trunk=x.find('.//body');act=x.find('actuator')
    if kind=='bare':return x
    mount=ET.SubElement(trunk,'body',name='mount',pos='-.385 0 .035')
    geom(mount,'bridge','box',.075,size='.0375 .025 .0175',pos='.0375 0 0')
    def axis(b,name,vec,limit,damp,arm,cap,ty='hinge'):
        if not live:return
        j=ET.SubElement(b,'joint',type=ty,name=name,axis=vec,damping=str(damp),armature=str(arm))
        if limit is not None:j.set('range',fmt(limit));j.set('solreflimit','.004 1')
        ET.SubElement(act,'motor',joint=name,ctrlrange=fmt([-cap,cap]))
    if kind in ('pitch','gimbal'):
        geom(mount,'mountcase','cylinder',.53 if kind=='gimbal' else .11,size='.047 .022')
        yaw=ET.SubElement(mount,'body',name='yaw_axis')
        if kind=='gimbal':axis(yaw,'yaw','0 0 1',[-.82,.82],.10,.002,12.)
        geom(yaw,'fork','box',.065,size='.0525 .012 .011',pos='-.0525 0 0')
        geom(yaw,'pitchcase','cylinder',.53,size='.047 .022',pos='-.105 0 0',euler='1.570796 0 0')
        rod=ET.SubElement(yaw,'body',name='rod',pos='-.105 0 0')
        axis(rod,'pitch','0 1 0',[-.58,.95],.10,.002,12.)
        geom(rod,'beam','capsule',.12,size='.012',fromto='0 0 0 -.34 0 0')
        geom(rod,'ball','sphere',.35,size='.043',pos='-.34 0 0')
    elif kind=='wheel':
        geom(mount,'hub','cylinder',.53,size='.047 .022',euler='0 1.570796 0')
        rot=ET.SubElement(mount,'body',name='wheel',pos='-.05 0 0')
        axis(rot,'roll','1 0 0',None,.001,.001,3.)
        geom(rot,'disc','cylinder',.48,size='.085 .014',euler='0 1.570796 0')
    elif kind=='slider':
        geom(mount,'track','box',.53,size='.02 .122 .018')
        cart=ET.SubElement(mount,'body',name='cart',pos='-.05 0 0')
        axis(cart,'side','0 1 0',[-.09,.09],1.,.02,36.,'slide')
        geom(cart,'mass','box',.48,size='.025 .025 .025')
    return x
def authority():
    rows=[];base_com=None
    for kind in ('bare','pitch','gimbal','wheel','slider'):
        for live in ([False] if kind=='bare' else [False,True]):
            name=kind+('_active' if live else '_fixed')
            x=design(kind,live);m=compile_xml(x);b=Body(m,.5);d=b.d
            ET.indent(x);ET.ElementTree(x).write(T/(name+'.xml'))
            MM=np.empty((m.nv,m.nv));mj.mj_fullM(m,MM,d.qM)
            # With the 12 limb joints stationary, free trunk twist per appendage velocity from zero spatial momentum.
            J=-np.linalg.solve(MM[:6,:6],MM[:6,18:])[3:]
            if kind=='bare':base_com=d.subtree_com[1].copy()
            com=d.subtree_com[1]-base_com
            row=dict(model=name,added_kg=sum(m.body_mass)-24.937,com_x_mm=com[0]*1000,com_z_mm=com[2]*1000,
              roll_per_unit=fmt(J[0]),pitch_per_unit=fmt(J[1]),yaw_per_unit=fmt(J[2]),axis_inertia=fmt(np.diag(MM)[18:]),native_dofs=m.nv-6)
            rows.append(row)
    write(T/'authority.csv',rows)
def servo(b,kind):
    x=b.x;w=x[3:6]*4;q=b.d.qpos[19:];v=b.d.qvel[18:]
    pitch=9*w[1]+9*x[6]
    if kind=='pitch':target=np.array([pitch])+1.37
    elif kind=='gimbal':target=np.array([5*w[2],pitch+1.37])
    elif kind=='wheel':
        target=np.array([4*w[0]-5*x[7]])-.017*v
        return np.clip(target,-3,3)*np.clip(1-np.sign(target)*v/30,0,1)
    else:
        # Vertical moment arm about the COM is positive. A lateral slider acceleration reacts in roll.
        target=np.array([-40*w[0]+75*x[7]])-950*q-21*v
        return np.clip(target,-36,36)*np.clip(1-np.sign(target)*v/1.8,0,1)
    target-=14*q+1.4*v
    return np.clip(target,-12,12)*np.clip(1-np.sign(target)*v/30,0,1)
def execute(j,kind,live):
    m=compile_xml(design(kind,live));b=Body(m,j['v'],j['vy']);d=b.d
    ids=[m.body(k).id for k in ('mount','yaw_axis','rod')] if kind=='gimbal' else []
    weighted=0.;tau_peak=0.;sat=0;near=0;ground=0;robot=0;rows=[];maxrate=0.;maxq=0.;min_gap=100.;lim=0.
    geom_ids=[i for i in range(m.ngeom) if m.geom_contype[i]==2]
    while b.k<800:
        k=b.k
        if k==j['on']:
            g=np.ones(12);g[3*j['leg']:3*j['leg']+3]=j['gain'];scale(m,g);m.geom_friction[0,0]=j['mu']
        if k==j['on']+130:m.geom_friction[0,0]=.85
        d.xfrc_applied[1]=j['wrench'] if 0<=k-j['on']-12<10 else 0.
        if live:
            u=servo(b,kind);d.ctrl[12:]=u
            sat+=int(k>=0 and np.any(abs(u)>=.99*m.actuator_ctrlrange[12:,1]))
        b.step(base(b.x),j['v'])
        if k<0:continue
        r=b.pose();r['fall']=int(b.fall);r['q']=d.qpos[19:].copy();r['qd']=d.qvel[18:].copy()
        r['tau']=d.actuator_force[12:].copy();r['load']=b.load()
        if live:
            q=d.qpos[19:];qd=d.qvel[18:]
            maxrate=max(maxrate,np.max(abs(qd)));maxq=max(maxq,np.max(abs(q)))
            weighted+=.01*abs(r['tau']*qd).sum();tau_peak=max(tau_peak,max(abs(r['tau'])))
            if kind!='wheel':
                lo,hi=m.jnt_range[13:].T;gap=np.min(np.minimum(q-lo,hi-q))
                near+=int(gap<.05*(hi-lo).min());lim=max(lim,-gap)
        if ids:
            r['tail_pos']=d.xpos[ids].copy();r['tail_rot']=d.xmat[ids].copy().reshape(3,3,3)
            min_gap=min(min_gap,d.geom_xpos[m.geom('ball').id,2]-.043)
        for ct in d.contact:
            a,h=ct.geom
            if a in geom_ids or h in geom_ids:
                if min(a,h)==0:ground+=1
                else:robot+=1
        rows.append(r)
        if b.fall:break
    name=kind+('_active' if live else '_fixed')
    e=measures(rows,j['v'],8)
    save_trace(T/'runs'/f"{j['id']}_{name}.npz",rows)
    return dict(case=j['id'],kind=kind,live=int(live),**e,attachment_work_J=weighted,effort_peak=tau_peak,max_position=maxq,max_rate=maxrate,limit_overshoot=lim,
            near_frames=near,sat_frames=sat,ground_points=ground,robot_points=robot,min_ball_z=min_gap if ids else None)
def cases():
    data=[]
    for i in range(12):
        j=i%4
        w=[0,0,0,0,0,0];w[[4,3,5,1][j]]=[34,19,24,115][j]*(-1 if i//4==1 else 1)
        data.append(dict(id=f'T{i:02}',v=[.45,.54,.65][i//4],vy=[.01,-.04,.03][i//4],leg=i%4,on=132+i*3,
           gain=[1.,.59,.46][i//4],mu=[.85,.23,.155][i//4],wrench=w))
    return data
if __name__=='__main__':
    authority()
    if 'prepare' in sys.argv:sys.exit(0)
    (T/'runs').mkdir(exist_ok=True)
    lock(T,dict(cases=cases(),duration_s=8,ok='survive, tail tilt <=20, last X>=.35*v, X>=.45*7.5*v',control='torque 100Hz, physical PD 1kHz'))
    out=[]
    for j in cases():
        for kind in ('bare','gimbal','pitch','wheel','slider'):
            for live in ([False] if kind=='bare' else [False,True]):
                out.append(execute(j,kind,live))
                if j['id']=='T00' and kind=='gimbal' and live:
                    import shutil
                    shutil.copyfile(T/'runs/T00_gimbal_active.npz',T/'demo.npz')
        write(T/'episodes.csv',out);print(j['id'],[v['ok'] for v in out[-9:]],flush=True)

