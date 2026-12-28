"""Run e.g. python -B labs.py 7 or python -B labs.py all. Read-only, 1 CPU thread."""
import csv,os,sys,json,itertools
from pathlib import Path
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[key]="1"
import numpy as np
R=Path(__file__).resolve().parents[1]
OLD=R.parents[1]
def rows(file):
    with file.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def evidence(name):
    with np.load(R/"evidence"/(name+".npz")) as z:return dict(z)
def branch(name):
    with np.load(R/"data"/"branches"/(name+".npz")) as z:return dict(z)
def lab01():
    z=evidence('t2')
    nq,nv=z['qpos'].shape[1],z['qvel'].shape[1]
    assert (nq,nv)==(19+12+1,18+12+1)
    mass=json.loads((OLD/'data/model.json').read_text())['mass']
    return f'原机 {mass:.3f} kg，柔足新增 {4*(.012+.05):.3f} kg，T2 整个场景 nq={nq}, nv={nv}'
def lab02():
    z=evidence('t2')
    a=branch('train_0_4')['r00']
    return (f"T2 示范轨迹支撑切向累计 {z['moving'].sum()*.01:.3f} m，"
            f"相对滑移 {z['slip'].sum()*.01:.3f} m。另取 train_0_4，"
            f"足心代理 {a[:,15:19].sum()*.01:.3f} m，相对滑移 {a[:,7:11].sum()*.01:.3f} m")
def lab03():
    z=evidence('t2')
    p=z['pressure'][:,0,:]
    i=p.sum(1).argmax()
    cells=np.array([[11,10],[11,-10],[-11,10],[-11,-10]])
    cop=p[i]@cells/p[i].sum()
    assert np.all(np.abs(cop)<=[11,10])
    return f"FL 在 {z['t'][i]:.2f}s 法向读数峰值 {p[i].sum():.2f} N，压力中心 {cop.round(2)} mm，剪切 {z['shear'][i,0].round(2)} N"
def lab04():
    z=evidence('t7');f=z['pressure'].sum(2)
    c=np.zeros(4,bool);contacts=[]
    for v in f:
        c=(c & (v>5)) | (v>12)
        contacts.append(c.copy())
    truth_proxy=z['force'][:,:,2]>10
    return f"迟滞接触占比 {np.mean(contacts):.3f}，与世界竖向力阈值分歧 {np.mean(contacts!=truth_proxy):.3%}"
def lab05():
    z=evidence('t0')
    x=z['qpos'][:,0];dt=.01
    # synthetic biased accelerometer and virtual position fixes for a fusion exercise
    v=np.gradient(x,dt);a=np.gradient(v,dt)+.08
    pred=x[0]+np.cumsum(v[0]+np.cumsum(a)*dt)*dt
    fused=pred.copy()
    for i in range(20,len(x),20):fused[i:]+=.6*(x[i]-fused[i])
    return f"虚拟传感教学，终点误差由 {abs(pred[-1]-x[-1]):.3f} m 变为 {abs(fused[-1]-x[-1]):.3f} m"
def lab06():
    rng=np.random.default_rng(7);x=.5;P=.16;Rz=.04
    particles=rng.normal(x,np.sqrt(P),20000)
    z=.1;K=P/(P+Rz);mean=x+K*(z-x)
    w=np.exp(-.5*(particles-z)**2/Rz);w/=w.sum()
    assert abs(w@particles-mean)<.015
    return f'一维线性校验，EKF {mean:.4f}，粒子后验 {w@particles:.4f}，ESS={1/(w@w):.0f}'
def lab07():
    # Additive proxy with a fixed healthy reference. Columns are patch A and foot FL.
    X=np.array([[1,1],[1,0],[0,1]],float)
    ranks=[int(np.linalg.matrix_rank(X[:n])) for n in range(1,4)]
    y=X@np.array([.3,.2]);beta=np.linalg.lstsq(X,y,rcond=None)[0]
    assert ranks==[1,2,2]
    return f"教学设计矩阵秩 {ranks}，交叉重访后两系数 {beta.round(2)}"
def lab08():
    a=rows(OLD/'data/episodes.csv')
    def group(m):return {r['key']:r for r in a if r['method']==m}
    p,b=group('Observe'),group('Masked')
    assert set(p)==set(b)
    delta=np.array([int(p[k]['ok'])-int(b[k]['ok']) for k in p])
    a=rows(R/'data/M2_episodes.csv')
    f,m=group('F'),group('mask')
    assert set(f)==set(m) and len(f)==64
    changed=[k for k in f if f[k]['action']!=m[k]['action']]
    flips=sorted(k for k in changed if f[k]['ok']!=m[k]['ok'])
    return f"M1 读取独胜 {(delta>0).sum()}，屏蔽独胜 {(delta<0).sum()}，配对净差 {delta.mean():.3%}。M2 动作改变 {len(changed)}/64，结局改变 {flips}"
def lab09():
    z=evidence('t0')
    f=z['force'];r=z['pad']-z['qpos'][:,None,:3]
    moment=np.cross(r,f).sum(axis=1)
    return f"以机身原点和足垫中心近似，T0 俯仰接触力矩 RMS {np.mean(moment[:,1]**2)**.5:.2f} N·m"
def lab10():
    c=branch('train_0_6')
    choices=[c[f'r1{a}'] for a in range(4)]
    assert all(np.array_equal(t[:161],choices[0][:161]) for t in choices)
    return '相同试探后四动作 (终止秒, 停止标志) '+str([(len(t)/100,int(t[-1,4])) for t in choices])
def lab11():
    train=list((OLD/'data/ppo').glob('*/curve.json'))
    n=sum(t['steps'] for path in train for t in json.loads(path.read_text()))
    curves=sorted((R/'data/ppo').glob('*/curve.json'))
    steps=[sum(v['steps'] for v in json.loads(p.read_text())) for p in curves]
    assert len(curves)==8 and set(steps)=={8192}
    A=np.array([2.,-2.]);ratio=np.full(2,1.35)
    clip=np.minimum(ratio*A,np.clip(ratio,.8,1.2)*A)
    return f"M1 共 {len(train)} 组 {n} 步，2.5 共 {len(curves)} 组 {sum(steps)} 步。裁剪教学样本 {clip.round(2)}"
def lab12():
    a=rows(OLD/'data/calibration.csv')
    sub=[r for r in a if r['model']=='prob' and r['bin']=='-1' and r['group'] in ('all','chosen')]
    scores=rows(R/'data/M2_scores.csv')
    result={r['mode']:round(float(r['ok_brier']),4) for r in scores if r['h']=='650' and r['mode'] in ('F','mask')}
    return 'M1 '+', '.join(f"{r['group']} n={r['n']}, Brier={float(r['brier']):.4f}" for r in sub)+f"。M2 末窗全动作 Brier {result}"
def lab13():
    r=rows(OLD/'audit/confirmation.csv')
    z=next(x for x in rows(OLD/'data/dense.csv') if x['key']=='test_0_1')
    n=('0'+z['grid']).count('01')
    return f"Q06 "+str(sorted((x['key'],x['end_s'],x['fall8']) for x in r if x['key'] in ('Q06_t229','Q06_t230')))+f"。另一个 MuJoCo 场景有 {n} 段成功"
def lab14():
    losses=np.array([0.,1.,2.,8.])
    alpha=.75
    val=min(x+np.maximum(losses-x,0).mean()/(1-alpha) for x in losses)
    assert val==8
    return f"教学损失均值 {losses.mean():.2f}，最坏四分之一均值 {val:.2f}"
def lab15():
    # Nominal observer values; no measured winding temperatures are claimed.
    T,H=55.,45.;hist=[]
    for I in (4.,12.):
        T,H=55.,45.
        for _ in range(2000):
            q=(T-H)/2.4;Rohm=.105*(1+.0039*(T-25))
            T+=.01*(I*I*Rohm-q)/25
            H+=.01*(q-(H-25)/3.2)/86
        hist.append(round(T,2))
    return f"教学参数，4 A 与 12 A 各持续 20 s 的绕组代理 {hist} °C"
def lab16():
    z=evidence('t12');obj=z['body'][:,0,:3]
    displacement=np.linalg.norm(obj-obj[0],axis=1)
    return f"T12 物块相对首帧最大位移 {displacement.max():.3f} m，末位移 {displacement[-1]:.3f} m，机身前进 {np.ptp(z['qpos'][:,0]):.3f} m 跨度"
def lab17():
    # 1-D pose graph. Fix x0=0. Edges 0->1,1->2,2->3 and 0->3 loop.
    A=np.array([[1,0,0],[-1,1,0],[0,-1,1],[0,0,1.]])
    z=np.array([1.1,1.,-1.9,0.])
    odom=np.cumsum(z[:3]);opt=np.linalg.lstsq(A,z,rcond=None)[0]
    return f"合成回环，里程计 {odom.round(3)}，等权图优化 {opt.round(3)}"
def lab18():
    a=rows(OLD/'navigation/results.csv')
    nav=rows(R/'data/navigation.csv')
    runs=sorted(set(t['mode'] for t in nav))
    scores={m:sum(int(t['success']) for t in nav if t['mode']==m) for m in runs}
    def mean(m,ids,k):return np.mean([float(t[k]) for t in a if t['mode']==m and int(t['case']) in ids])
    diff=mean('astar',[6,7],'time_s')-mean('straight',[6,7],'time_s')
    return f"M1 地图误报绕行额外 {diff:.2f} s，湿区直行/绕行足心代理 {mean('straight',range(6),'slip'):.2f}/{mean('astar',range(6),'slip'):.2f} m。2.5 共 {len(nav)} 次，成功数 {scores}"
def lab19():
    a=rows(R/'tail/episodes.csv')
    groups=[{r['case']:r for r in a if r['kind']=='pitch' and r['live']==str(l)} for l in [0,1]]
    assert set(groups[0])==set(groups[1]) and groups[0]
    return f"单轴尾同质量配对 {len(groups[0])} 例，锁死/主动成功 {[sum(int(r['ok']) for r in g.values()) for g in groups]}"
def lab20():
    results=[]
    for name,B in [('M1',8),('M2',8),('M3',6)]:
        path=OLD/'data/episodes.csv' if name=='M1' else R/f'data/{name}_episodes.csv'
        a=rows(path)
        def vals(m):return {r['key']:int(r['ok']) for r in a if r['method']==m}
        p,b=map(vals,('Observe','Masked') if name=='M1' else ('F','mask'))
        assert set(p)==set(b) and len(p)==B*(9 if name=='M1' else 8)
        block={r['key']:int(r['block']) for r in a}
        if name!='M1':
            v={c['key']:c['v'] for c in json.loads((R/f'data/{name}.json').read_text())}
            for r in a:
                if r['method'] not in ('F','mask'):continue
                key=r['key']
                assert int(r['probe'])==1
                with np.load(R/f'data/branches/{key}.npz') as z:
                    traj=z['r1'+r['action']]
                dx=traj[-1,0]-traj[0,0]
                safe=len(traj)==650 and not traj[:,4].any() and abs(traj[-1,1])<=1
                ok=safe and dx>=3*v[key] and traj[-100:,3].max()<=25 and traj[-1,0]-traj[-100,0]>=.2*v[key]
                assert int(ok)==int(r['ok']),key
        d=np.array([np.mean([p[k]-b[k] for k in p if block[k]==i]) for i in sorted(set(block.values()))])
        assert len(d)==B and np.isfinite(d).all()
        signs=np.array(list(itertools.product([-1,1],repeat=B)))
        prob=np.mean(np.abs(signs@d)>=abs(d.sum())-1e-10)
        results.append(f"{name} 读取/屏蔽 {sum(p.values())}/{sum(b.values())}，n={len(p)}，块差 {d.round(3)}，双侧 p={prob:.4f}")
    return '\n'.join(results)
if __name__=='__main__':
    arg=sys.argv[1] if len(sys.argv)>1 else 'all'
    for i in range(1,21) if arg=='all' else [int(arg)]:
        print(f"{i:02d}",globals()[f'lab{i:02d}']())
