"""ARGOS 2.5 | 20 scenes. No motion synthesis. Chapter 2 is a static CAD diagram."""
from studio import *
from continuous import encoder,out
import edit as prev
from edit import Scene,white,ink,sub,rule,bg,violet,teal,rose,pale,sea,peach,font
import time,csv,imageio_ffmpeg as ff
S=D/'chapters';S.mkdir(exist_ok=True)
FPS=20;size=(1440,810)
legs=['左前','右前','左后','右后']
navy='#181631';lilac='#bba3ff';mint='#92ecd9'
titles=['原机与工业测试台','触觉足垫装配','着地压缩','压力与剪切','接触点相对滑移','地面移动与足端滑动','平移与转动','地面故障和足垫故障','前足主动试探','跨足接触记忆','四种动作的条件预测','相差 10 ms 的选择','断裂的时间窗口','用脚移动障碍物','多足支撑与恢复','热衰减和支撑负载','残差 PPO 后训练','双轴主动惯性尾','扫描、建图与绕行','连续巡检任务']
durations=[4,5,4,5,4,6,5,5,4,5,7,7,6,6,8,6,5,5,6,12]
data=[]
def track(name,k):data.append((frame,name,k))
def top(s,n,code='MUJOCO    /    100 Hz'):
    for k in range(3):s.box(54+12*k,47-k*7,8,12+k*7,violet,3)
    s.tx(103,45,'ARGOS 2.5',27,ink,'s');s.tx(317,46,f'{n:02d}    /    '+titles[n-1],22,violet,'b')
    s.tx(1386,45,code,20,sub,'m','rm');s.ln(54,81,1386,81)
def index(z,t):return int(np.argmin(abs(z['t']-t)))
def camera(s,n,t,x=54,y=119,w=830,h=504,az=.36,el=.42,width=1.32):
    z=load(n);i=index(z,t);track(n,i)
    a,pts=render(n,i,(w,h),az,el,width,1.25)
    s.paste(a,x,y);s.tag(x+15,y+34,f"{z['t'][i]:.2f} s",ink)
    if z['fallen'][i]:s.tag(x+143,y+34,'终止',rose)
    return z,i,pts+[x,y]
def stats(s,items,x=941):
    for j,(label,val,col) in enumerate(items):
        y=156+j*154;s.tx(x,y,label,23,sub)
        s.tx(x,y+64,val,45,col,'d')
def chart(s,vals,x,y,w,h,lim,color=violet):
    s.ln(x,y+h,x+w,y+h,rule,2)
    pts=[(x+u*w/len(vals),y+h-v/lim*h) for u,v in enumerate(vals)]
    if len(pts)>1:s.pen.line(pts,color,4,joint='curve')
    if pts:s.dot(*pts[-1],5,color)
@lru_cache(maxsize=8)
def plate(name):return Image.open(D/'plates'/name).convert('RGBA')
def intro(v):
    s=Scene(navy);k=60+3*min(39,int(v*40));track('ARGOS_II/film_long',k-1)
    s.tx(56,76,'EMBODIED TERRAIN INTELLIGENCE',22,lilac,'m')
    s.tx(56,225,'ARGOS',105,white,'s');s.tx(56,332,'2.5',91,lilac,'l')
    s.tx(58,472,'是脚滑了，',38,white,'b');s.tx(58,537,'还是地面在动？',38,white,'b')
    s.paste(plate(f'hall{k:03d}.png').convert('RGB'),552,147,20)
    s.ln(56,669,1383,669,'#4b4668')
    s.tx(56,723,'原型 Aliengo    /    载荷步态',24,'#ddd3ff','b');s.tx(1384,723,f'ARGOS II    •    {k/100:.2f} s    /    BLENDER CYCLES',21,lilac,'m','rm')
    return s
def assembly(v):
    s=Scene();top(s,2,'CAD   /   10 PART GROUPS')
    im=plate('layers.png').resize((596,718),Image.Resampling.LANCZOS)
    s.im.paste(im,(20,85),im);track('CAD',-1)
    s.tx(640,150,'四个触区，共用一块活动底板。',37,ink,'b')
    entries=[('01','斜套筒与法兰','以原足心定位，安装角 45°'),('02','霍尔阵列与磁体','测量弹性层两端的相对位移'),('03','弹性柱与硬限位','额定压缩行程 5 mm，横移 ±3 mm'),('04','活动底板与橡胶面','四个球冠半径 14 mm，中心距 22 × 20 mm')]
    for j,(k,title,msg) in enumerate(entries):
        y=254+j*118;s.tx(640,y,k,25,violet,'m');s.tx(713,y,title,27,ink,'b');s.tx(713,y+44,msg,22,sub)
    s.tx(640,742,'仿真使用等效传感器模型。尚未实物标定。',20,violet)
    return s
def micro(v,n):
    z=load('t0');i=126+min(23,int(v*24)) if n==3 else 134+min(15,int(v*16))
    s=Scene();top(s,n,'BLENDER   /   FL   •   T0')
    im=plate(f'pad{i+1:03d}.png').convert('RGB');s.paste(im,54,125);track('t0',i)
    s.tag(73,166,f"{z['t'][i]:.2f} s",ink)
    y=z['defl'][:,0,2]*1000 if n==3 else z['slip'][:,0]*1000
    s.tx(843,171,'左前足压缩量' if n==3 else '左前足相对滑移速度',26,sub)
    s.tx(840,264,(f'{y[i]:.2f} mm' if n==3 else f'{y[i]:.1f} mm/s'),63,violet,'d')
    m,b=(5,126) if n==3 else (250,134)
    x=842;h=173;w=496
    for j in [0,.5,1]:s.ln(x,390+j*h,x+w,390+j*h)
    pts=[(x+(k-b)/(149-b)*w,563-h*y[k]/m) for k in range(b,i+1)]
    if len(pts)>1:s.pen.line(pts,violet,5,joint='curve')
    s.dot(*pts[-1],7,violet);s.tx(843,601,f'{(b+1)/100:.2f} s',19,sub,'m');s.tx(1338,601,'1.50 s',19,sub,'m','rm')
    if n==3:s.bottom('落地瞬间，左前足压缩 4.51 毫米。','弹性柱按实测三轴位移做线性形变，底板和上座分别跟随仿真刚体。慢放覆盖 0.24 秒采样。')
    else:s.bottom('短时滑移在着地后很快衰减。','在接触点计算包含转动的刚体速度，减去支撑面速度后投影到切平面。这里的地面静止。')
    return s
def field(v):
    z=load('t0');i=126+min(23,int(v*24));s=Scene();top(s,4,'SENSOR READOUT    /    T0')
    s.paste(plate(f'pad{i+1:03d}.png').convert('RGB'),54,125);track('t0',i)
    s.tag(73,166,f"{z['t'][i]:.2f} s",ink)
    s.tx(836,140,'四区法向力 · N',24,ink,'b')
    u=z['pressure'][i,0];shear=z['shear'][i,0]
    for k in range(4):
        x=841+(k%2)*139;y=192+(k//2)*136
        color=tuple(np.uint8([240,235,255]+np.array([-143,-180,-50])*min(1,u[k]/65)))
        s.box(x,y,126,123,color,28);s.tx(x+63,y+61,f'{u[k]:.1f}',31,white if u[k]>35 else ink,'d','mm')
    s.tx(1260,146,'净剪切力',23,ink,'b','mm')
    s.pen.ellipse((1159,221,1359,421),outline=rule,width=3)
    s.ln(1259,221,1259,421);s.ln(1159,321,1359,321)
    d=np.array(shear)*min(2,90/(1e-5+np.linalg.norm(shear)))
    s.ln(1259,321,1259-d[1],321-d[0],teal,6);s.dot(1259-d[1],321-d[0],7,teal)
    s.tx(1259,486,f'{np.linalg.norm(shear):.1f} N',30,teal,'d','mm')
    s.tx(842,540,'前方朝上，左侧为 +Y',21,sub);s.tx(842,581,'四区之和',21,sub);s.tx(1359,581,f'{u.sum():.1f} N',30,violet,'d','rm')
    s.bottom('同一只足垫，同时读出法向载荷与剪切。','四个触区报告法向力。剪切通道给出整足二维合力，不能从它还原每个触区的剪切应力。')
    return s
def side(v,n,names,labels,t0,t1):
    s=Scene();top(s,n);t=t0+min(1,v/.94)*(t1-t0)
    for j,name in enumerate(names):
        x=54+678*j;col=[violet,teal][j]
        s.tx(x,129,labels[j],26,col,'b')
        z,i,pts=camera(s,name,t,x,172,654,362,.37,.42,1.32)
        if n==6:
            values=[('地面',z['moving'][i].max()),('滑移',z['slip'][i].max())]
            for m,(k,val) in enumerate(values):
                s.tx(x+m*314,593,k,20,sub);s.tx(x+64+m*314,593,f'{val:.2f} m/s',27,col,'d')
        if n==7:
            y=z['body'][:i+1,0,1] if j==0 else 2*np.arctan2(z['body'][:i+1,0,5],z['body'][:i+1,0,3])
            s.tx(x,595,(f'{y[-1]*1000:+.1f} mm' if j==0 else f'{np.degrees(y[-1]):+.2f}°'),28,col,'d')
            chart(s,abs(y),x+240,553,395,70,.24 if j==0 else .16,col)
        if n==8:
            if j==1 and t>1.01:
                xx,yy=pts[0];s.pen.ellipse((xx-15,yy-11,xx+15,yy+11),outline=rose,width=4)
            s.tx(x,590,'左前足相对滑移',21,sub);s.tx(x+259,590,f"{z['slip'][i,0]:.2f} m/s",28,col,'d')
        if n in (15,17):
            s.tx(x,594,f"{z['pos'][i,0,0]-z['pos'][0,0,0]:.3f} m",29,col,'d')
            chart(s,z['tilt'][:i+1],x+225,551,405,68,30 if n==15 else 4,col)
            if n==15:
                for k,(xx,yy) in enumerate(pts):
                    if z['pressure'][i,k].sum()>10:s.dot(xx,yy,5,teal)
                if z['fallen'][i]:s.tag(x+253,206,'非足端接触',rose)
                elif i==len(z['t'])-1:s.tag(x+198,206,'通过 6.50 秒验收',teal)
    notes={6:('地面在动时，足端的世界速度不能直接当作滑移。','两组分别显示四足中最大的接触地面切向速率和相对滑移速率。数值可能来自不同足端。'),7:('横向滑轨和边缘铰链，产生两种支撑运动。','曲线分别为平移量和转角的绝对值。地砖由接触力驱动，运动受质量、惯量、弹簧和阻尼约束。'),8:('一处异常停在地面，另一处异常跟着左前足移动。','紫色区域固定在世界坐标。右侧在 1.01 秒后出现足垫低摩擦，红圈只供事后核查。'),15:('相同试探后，补偿分支通过了 6.50 秒验收。','青点表示法向力读数之和超过 10 N 的足端。左侧因非足端接触终止。右侧末端横向偏移 0.97 米。'),17:('两者均完成平地任务，后训练没有增加前进距离。','开发例 dev_0_0，种子 17。图示机身倾角，进度从首个样本起算。该例不能代表全部留出场景。')}
    s.bottom(*notes[n]);return s
pairs={6:(['t1','t2'],['固定低摩擦区','松动地砖'],1.,3.85),7:(['t2','t3'],['横向平移地砖','绕边缘转动的板'],1.1,3.08),8:(['t1','coat'],['低摩擦区域','左前足接触层异常'],.93,4.25),15:(['arm0','arm2'],['试探后保持原控制','试探后补偿估计弱腿'],1.39,6.5),17:(['before','after'],['冻结 PPO','触觉残差 PPO'],.65,6.50)}
def render_shot(n,v):
    if n==1:return intro(v)
    if n==2:return assembly(v)
    if n in (3,5):return micro(v,n)
    if n==4:return field(v)
    if n in pairs:return side(v,n,*pairs[n])
    return more(n,v)
def compile_one(n):
    global frame
    start=time.time();data.clear();w=encoder(S/f'{n:02d}.mp4',size,FPS);N=durations[n-1]*FPS
    for frame in range(N):
        s=render_shot(n,frame/(N-1))
        if n!=1:
            s.box(0,805,1440,5,rule);s.box(0,805,1440*(frame+1)/N,5,violet)
        if frame in (int(N*.48),N-1):s.im.save(S/f'{n:02d}{"_end" if frame==N-1 else ""}.jpg',quality=95)
        w.send(s.im.tobytes())
    w.close()
    with (S/f'{n:02d}.csv').open('w',encoding='utf8',newline='') as f:csv.writer(f).writerows(data)
    print(n,round(time.time()-start,1),len(data),flush=True)
if __name__=='__main__' and sys.argv[1]=='part1':
    for n in [*range(1,9),15,17]:compile_one(n)
@lru_cache(None)
def pointcloud(k):
    z=load('mission')
    cloud=[];a=np.arange(120)*np.pi/60
    for idx,r in zip(z['scan_t'][:k+1],z['scans'][:k+1]):
        x,y,theta=z['estimated'][idx,:3];good=(r>.12)&(r<8)
        cloud.append(np.column_stack((x+np.cos(a[good]+theta)*r[good],y+np.sin(a[good]+theta)*r[good])))
    return np.vstack(cloud)
def chartmap(s,i,area,contact=False):
    z=load('mission');x,y,w,h=area
    s.box(x,y,w,h,bg,15)
    def grid(points):
        return np.array([x+w/2,y+h/2])+(points-[3.,0])*[w/8.7,-h/3.94]
    k=int(np.searchsorted(z['scan_t'],i,side='right')-1)
    cloud=grid(pointcloud(k)).astype(int)
    mask=(cloud[:,0]>=x)&(cloud[:,0]<x+w)&(cloud[:,1]>=y)&(cloud[:,1]<y+h)
    pts=cloud[mask].tolist();s.pen.point(list(map(tuple,pts)),fill='#726a8a')
    lengths=z['length'];start=sum(lengths[:k])
    if not contact:
        route=z['plan'][start:start+lengths[k]]
        if len(route)>1:s.pen.line(list(map(tuple,grid(route))),teal,3)
    for row in z['risk']:
        if row[9]>i:continue
        px,py=grid(row[:2]);count=int(row[10]).bit_count()
        if contact:
            s.dot(px,py,max(4,w/130),violet if count>1 else '#c6bbdf')
        elif row[3]>.6:s.dot(px,py,4,rose)
    path=grid(z['estimated'][:i+1,:2])
    if len(path)>1:s.pen.line(list(map(tuple,path)),violet,3)
    s.dot(*path[-1],8,ink);s.dot(*grid(np.array([5.2,0])),6,teal)
def mission(s,v,n):
    z=load('mission');i=1186 if v==1 else min(1185,round(v*237)*5);track('mission',i)
    top(s,n,'SCAN   /   120 RAYS     •     10 Hz')
    if n in (10,19):
        chartmap(s,i,(54,111,1075,513),n==10)
        q=z['risk'];q=q[q[:,9]<=i]
        s.tx(1160,155,f"{z['t'][i]:.2f} s",32,ink,'d')
        if n==10:
            s.tx(1160,264,'已封存网格',22,sub);s.tx(1160,315,len(q),44,ink,'d')
            s.tx(1160,420,'多足踩过',22,sub);s.tx(1160,476,sum(int(row[10]).bit_count()>1 for row in q),44,violet,'d')
            s.bottom('87 个接触网格中，31 个曾被多只脚踩过。','深紫点代表跨足访问。按每格最后更新时间揭示记录，属于事后回看。足迹重叠不能单独证明诊断有效。')
        else:
            for j,(txt,col) in enumerate([('扫描点',sub),('估计轨迹',violet),('规划路径',teal),('高风险格',rose)]):
                s.dot(1171,263+72*j,7,col);s.tx(1197,263+72*j,txt,22,col)
            s.bottom('根据水平扫描与惯性、速度观测更新地图。','显示当时的估计位姿和 A* 路径。风险格在最后更新后标红。该例位置均方根误差 1.44 厘米，未做回环优化。')
    else:
        im=Image.open(out/f'{i}.jpg').resize((804,452),Image.Resampling.LANCZOS);s.paste(im,54,137)
        s.tag(70,169,f"{z['t'][i]:.2f} s",ink);chartmap(s,i,(889,144,497,242))
        for j,(label,b,c) in enumerate([('前进位置',f"{z['pos'][i,0,0]:.2f} m",violet),('机身倾角',f"{z['tilt'][i]:.2f}°",teal)]):
            s.tx(903+j*235,453,label,23,sub);s.tx(903+j*235,516,b,42,c,'d')
        title='低摩擦区与滑动地砖出现在连续路线中。'
        if i>=350:title='3.50 秒，左前腿输出能力降至 83%。'
        if i>=465:title='4.65 秒，机身受到 125 牛顿侧向扰动。'
        if i>=525:title='5.25 秒，系统触发短时试探。'
        if i>=752:title='连续行走到达目标附近，峰值倾角为 4.40°。'
        s.bottom(title,'同一条 11.87 秒轨迹，全程未发生严重失稳。这条巡检路线没有测试倒地自救。')
    return s
def model(s,v):
    top(s,11,'DEV 1·6    /    KERNEL RIDGE')
    pred=np.asarray(json.loads((R/'data/devfilm.json').read_text()))[:,-1]
    t=1.61+4.89*min(1,v/.85)
    for j,n in enumerate(['保持','减速','补偿估计弱腿','减速并补偿']):
        x=54+337*j
        col=teal if j==2 else violet
        s.tx(x,132,n,23,col,'b')
        z,i,_=camera(s,'arm'+str(j),t,x,167,316,226,.42,.42,1.24)
        actual=z['pos'][i,0,0]-z['pos'][0,0,0]
        for k,(label,value) in enumerate([('预测进度',f'{pred[j,2]:.2f} m'),('实际进度',f'{actual:.2f} m'),('预测终止风险',f'{np.clip(pred[j,1],0,1):.1%}')]):
            s.tx(x,445+k*55,label,20,sub);s.tx(x+309,445+k*55,value,24,col,'d','rm')
        if z['fallen'][i]:s.tag(x,615,'非足端接触',rose)
        elif i==649:s.tag(x,615,'任务通过',teal)
    s.bottom('模型选中了唯一通过验收的分支，却低估了终止风险。','四个分支来自同一母状态。核岭模型在 1.61 秒预测 6.50 秒结果。此开发案例按实测结果挑选。')
    return s
def more(n,v):
    s=Scene()
    if n in (10,19,20):return mission(s,v,n)
    if n==11:return model(s,v)
    if n in (12,13):
        prev.samples.clear();prev.frame=frame
        s=prev.timing(v) if n==12 else prev.window(v)
        for _,p,k,t,freeze in prev.samples:track(p,k)
        s.box(0,0,1440,96,white);top(s,n,'WEBOTS   /   ARGOS II    •    '+('Q06' if n==12 else 'b50'))
        return s
    top(s,n)
    if n==9:
        z,i,pts=camera(s,'probe',1+v*1.26)
        x,y=pts[0];s.pen.ellipse((x-17,y-12,x+17,y+12),outline=violet,width=5)
        stats(s,[('左前足法向力',f"{sum(z['pressure'][i,0]):.1f} N",violet),('左前足相对滑移',f"{z['slip'][i,0]:.2f} m/s",teal),('砖面横移',f"{z['body'][i,0,1]*1000:+.1f} mm",ink)])
        s.bottom('1.25 秒开始，左前腿执行 160 毫秒的预设试探。','动作在闭环步态上叠加。此镜头展示机械响应，触觉信息是否改善决策还需同动作屏蔽对照。')
    if n==14:
        z,i,pts=camera(s,'manipulate',.90+v*2.60,az=-.22,el=.52,width=1.6)
        d=z['body'][i,0,:3]-z['body'][0,0,:3]
        stats(s,[('自由块质量','0.35 kg',ink),('位移模长',f'{np.linalg.norm(d):.3f} m',violet),('左前足法向力',f"{sum(z['pressure'][i,0]):.0f} N",teal)])
        s.bottom('左前足主动扫推，物块移动约 56 厘米。','给定障碍物方位。扫推、绕行与减速各通过 12 场，绕行对物块的扰动更小。')
    if n==16:
        z,i,pts=camera(s,'health',.01+23.99*v)
        s.tx(926,146,'绕组温度代理',22,sub);s.tx(1362,146,'法向负载',22,sub,'c','rm')
        for j in range(4):
            y=219+97*j;s.tx(923,y,legs[j],21,ink,'b')
            val=max(z['winding'][i,j*3:j*3+3]);s.tx(1007,y,f'{val:.1f} °C',26,rose if val>75 else violet,'d')
            val=z['load'][i,j];s.tx(1360,y,f'{val:.0f} N',26,teal,'d','rm')
            s.box(923,y+31,438,9,rule,4)
            if val>1:s.box(923,y+31,438*min(1,val/260),9,teal,4)
        s.bottom('左前腿热启动，绕组温度代理峰值为 88.48 °C。','横条显示实时足端负载。温度由机电模型计算，未经原厂标定。运动与散热控制未显示稳定优势。')
    if n==18:
        z,i,_=camera(s,'tail',1.39+v*1.41,width=1.98,el=.33,az=.13)
        stats(s,[('俯仰轴角度',f"{np.degrees(z['q'][i,1]):+.1f}°",violet),('俯仰电机力矩',f"{z['tau'][i,1]:+.1f} N·m",teal),('机身倾角',f"{z['tilt'][i]:.1f}°",ink)])
        s.bottom('外力矩作用后，双轴尾摆与机身交换角动量。','独立改装实验 T08，1.68 秒起施加 34 N·m 扰动 0.10 秒。同质量锁定附件也通过了该支线验收。')
    return s
if __name__=='__main__' and sys.argv[1]=='part2':
    for n in [9,10,11,12,13,14,16,18,19,20]:compile_one(n)
