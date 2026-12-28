"""Independent cross-product check of the last physical step of each 100 Hz observation."""
from body import *
sys.path.insert(0,str(E/'src'))
from sim import Sim
A=E/'audit';U=E/'data'
def one(c):
    k=c['key'];s=Sim(c,'C').warm();m=s.m;d=s.d
    with np.load(U/'branches'/(k+'.npz')) as z:a=z['r00']
    mats=[];contacts=[];state=[];nr=0;ns=0
    for j in range(len(a)):
        s.step(base(s.obs.x))
        assert bool(a[j,4])==s.fall
        assert np.max(abs(a[j,:3]-d.qpos[:3]))<1e-5
        # MuJoCo cvel, xipos and contacts are sampled at the final force solve, before integration.
        def velocity(body,point):
            if not body:return np.zeros(3),np.zeros(3)
            u=np.empty(6);mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_BODY,int(body),u,0)
            return u[3:]+np.cross(u[:3],point-d.xipos[body]),u[3:]
        den=np.zeros(4);cross=np.zeros(4);ground=np.zeros(4);toe=np.zeros(4);dyn=np.zeros(4);no_spin=np.zeros(4);shape=np.zeros(4)
        for i,cp in enumerate(d.contact):
            p,q=cp.geom;foot=None
            for g,h in ((p,q),(q,p)):
                nm=m.geom(g).name
                if len(nm)==3 and nm[:2] in LEGS and nm[2].isdigit():foot=LEGS.index(nm[:2]);break
            if foot is None:continue
            wrench=np.zeros(6);mj.mj_contactForce(m,d,i,wrench);fn=wrench[0]
            if fn<1e-5:continue
            a_id,b_id=m.geom_bodyid[g],m.geom_bodyid[h]
            vf,cf=velocity(a_id,cp.pos);vg,cg=velocity(b_id,cp.pos)
            nf=cp.frame[:3]
            def tangential(v):return np.linalg.norm(v-nf*np.dot(v,nf))
            den[foot]+=fn;cross[foot]+=fn*tangential(vf-vg);ground[foot]+=fn*tangential(vg);toe[foot]+=fn*tangential(vf)
            no_spin[foot]+=fn*tangential(cf-cg)
            shape[foot]+=fn*tangential(vf-vg-(cf-cg))
            if b_id:
                dyn[foot]+=fn;nr+=1
                contacts.append(dict(key=k,frame=j+1,leg=LEGS[foot],body=m.body(b_id).name,normal_N=fn,
                    point_speed=tangential(vf),ground_speed=tangential(vg),relative_speed=tangential(vf-vg),
                    COM_only=tangential(cf-cg),spin_term=tangential(vf-vg-(cf-cg)),normal_velocity=(vf-vg)@nf))
            else:ns+=1
        scale=np.maximum(1.,den);cross/=scale;ground/=scale;toe/=scale;no_spin/=scale;shape/=scale
        err=[np.max(abs(cross-s.slip)),np.max(abs(ground-s.moving)),np.max(abs(toe-s.vfoot)),np.max(abs(dyn-s.dynamic)),
             np.max(abs(cross-a[j,7:11])),np.max(abs(ground-a[j,11:15])),np.max(abs(den-a[j,23:27])),np.max(abs(dyn-a[j,63:67]))]
        state.append(err)
        mats.append([cross.sum(),ground.sum(),toe.sum(),no_spin.sum(),shape.sum(),sum(abs(cross-no_spin))])
    errs=np.max(state,axis=0)
    assert max(errs[:4])<1e-8 and max(errs[4:6])<1e-4 and max(errs[6:])<1e-3,errs
    stat=dict(zip(['relative_m','ground_m','foot_m','COM_only_m','spin_m','abs_COM_error_m'],np.sum(mats,axis=0)*.01))
    return dict(key=k,terrain=c['terrain'],n=len(a),dynamic=nr,static=ns,**stat,max_cross_error=max(errs[:3]),dyn_force_error=errs[3],
        max_float32_slip_error=max(errs[4:6]),max_float32_force_error=max(errs[6:])),contacts
if __name__=='__main__':
    out=[];log=[]
    for split in ['M2','M3']:
        for c in read(U/(split+'.json')):
            if c['key'] not in ['M2_0_4','M2_1_4','M2_2_4','M2_2_5','M2_3_5','M3_0_1','M3_2_4','M3_4_5','M3_5_7']:continue
            if not (U/'branches'/(c['key']+'.npz')).exists():continue
            row,contacts=one(c);out.append(row);log.extend(contacts)
            print(c['key'],row['dynamic'],row['max_cross_error'],flush=True)
    write(A/'kinematics.csv',out);write(A/'contact_points.csv',log)
