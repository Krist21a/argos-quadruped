const $=id=>document.getElementById(id),N=(v,k=2)=>Number(v).toFixed(k),sel=id=>$(id).selectedIndex;
const colors=['#6b38dc','#108d88','#da6041','#4277d1'], names=['保持','短时减速','响应补偿','减速＋补偿'];
function lines(id,series,maxX,focus,band=false,marks=[],offset=0){
 const c=$(id),mobile=c.clientWidth<560;c.width=mobile?660:1100;c.height=mobile?390:id==='curve'?265:315;
 const g=c.getContext('2d'),w=c.width-110,h=c.height-76;
 const ys=series.flatMap(q=>q.map(a=>a[1])).concat(marks),min=Math.min(0,...ys),max=Math.max(.001,...ys);
 const X=x=>75+w*((x-offset)/(maxX-offset)),Y=y=>25+h*(max-y)/(max-min);
 g.font=(mobile?23:16)+'px Segoe UI';g.fillStyle='#f1ecfe';if(band)g.fillRect(X(1.45),25,X(1.61)-X(1.45),h);
 for(let j=0;j<=4;j++){let v=min+j*(max-min)/4;g.fillStyle='#73688c';g.textAlign='right';g.fillText(N(v,max<.1?3:max>20?0:1),66,Y(v)+5);g.fillStyle='#e8e5f0';g.fillRect(75,Y(v),w,1)}
 for(let i=0;i<=4;i++){let v=offset+(maxX-offset)*i/4;g.fillStyle='#73688c';g.textAlign='center';g.fillText(maxX>100?N(v,0):N(v,2)+'s',X(v),h+59)}
 let order=series.map((v,i)=>i).sort((a,b)=>(a===focus)-(b===focus));
 for(const i of order){let q=series[i];g.strokeStyle=g.fillStyle=colors[i];g.globalAlpha=focus===i?1:.55;g.lineWidth=i===focus?4:2;g.beginPath();q.forEach(([x,y])=>g.lineTo(X(x),Y(y)));g.stroke();
 if(id==='curve')for(let [x,y] of q){g.beginPath();g.arc(X(x),Y(y),6,0,7);g.fill()}
 if(marks.length){g.setLineDash([6,7]);g.beginPath();g.moveTo(X(5.9),Y(marks[i]));g.lineTo(X(6.5),Y(marks[i]));g.stroke();g.setLineDash([])}}
}
for(let s of DATA.dataset)$('scene').add(new Option(s.key+'　T'+s.T,s.key));
let selected=-1;
function lab(reset=true){
 let z=DATA.dataset[sel('scene')],p=sel('pulse'),m=sel('mode'),axis=sel('axis')+1,r=z.r.slice(p*4,p*4+4),sc=z.scores[m*3+p],ix=sc.map(a=>a[0]).indexOf(Math.max(...sc.map(a=>a[0]))),valid=r[0].stat[0]>=1.61;
 if(reset)selected=valid?ix:0;
 $('cond').textContent='指令 '+z.v+' m/s　·　目标腿 '+z.leg+'　·　'+(valid?'高层选择 '+names[ix]:'未能运行至选择时刻，沿用终止记录')+'　·　四选项中 '+r.reduce((v,a)=>v+a.ok,0)+' 项通过';
 $('choices').innerHTML=r.map((a,i)=>'<button style="--c:'+colors[i]+'" class="'+(i===selected?'on':'')+'" data-a="'+i+'">'+names[i]+(valid&&i===ix?'　✓':'')+'<strong>'+(valid?N(sc[i][0],3):'—')+'</strong><span>'+a.reason+'　'+N(a.stat[0])+' s</span></button>').join('');
 let v=r[selected].stat,pr=axis===1?3:axis===2?2:axis===3?4:-1;
 lines('graph',r.map(a=>a.trace.map(q=>[q[0],q[axis]])),6.5,selected,true,pr<0||!valid?[]:sc.map(a=>a[pr]));
 $('verdict').textContent=names[selected]+'　前进 '+N(v[1])+' m　峰倾角 '+N(v[2],1)+'°　相对滑移 '+N(v[3])+' m　支撑运动 '+N(v[4])+' m　绝对机械功 '+N(v[5],0)+' J　横偏 '+N(v[6])+' m';
 $('hidden').innerHTML='仅评分可见　'+(z.fault.map(i=>['','局部低摩擦','电机衰减','足垫污染','松动','软化','测量漂移','响应延迟','支撑移动'][i]).join(' ＋ ')||'正常')+'<br>四项真实终点　'+r.map(a=>a.ok?'通过':a.reason).join('　/　')+'<br>对应 <a href="data/branches/'+z.key+'.npz">原始母状态记录 ↗</a>　·　读取 r'+p+selected;
}
for(let id of ['scene','pulse','mode','axis'])$(id).onchange=()=>lab(id!=='axis');
$('picks').onclick=e=>{if(e.target.dataset.id){$('scene').value=e.target.dataset.id;$('mode').selectedIndex=0;$('pulse').selectedIndex=1;lab()}};
$('choices').onclick=e=>{let b=e.target.closest('button');if(b){selected=+b.dataset.a;lab(false)}};$('scene').value='M2_6_4';lab();
const d=DATA.mission;
function map(){
 const g=$('map').getContext('2d'),X=x=>170+x*123,Y=y=>216-y*123,i=+$('progress').value,q=d.trace[i];
 g.clearRect(0,0,1080,435);g.fillStyle='#b6adc9';for(let [x,y] of d.map)g.fillRect(X(x)-2,Y(y)-2,5,5);
 for(let [pts,c,w] of [[d.truth,'#e98d42',9],[d.path,'#6b38dc',4]]){g.strokeStyle=c;g.lineWidth=w;g.beginPath();pts.slice(0,i+1).forEach(([x,y])=>g.lineTo(X(x),Y(y)));g.stroke()}
 g.fillStyle='#6130e0';g.beginPath();g.arc(X(d.path[i][0]),Y(d.path[i][1]),11,0,7);g.fill();g.font='bold 19px Segoe UI';g.fillText('START',X(0)-32,177);g.fillText('GOAL',X(5.2)-25,177);g.strokeStyle='#764bd9';g.beginPath();g.arc(X(5.2),216,21,0,7);g.stroke();
 $('time').textContent=N(q[0])+' s';$('readout').textContent='倾角 '+N(q[1],1)+'°　'+(q[2]>=0&&q[2]<16?'试探中':'')+'　'+(i*3<q[5]?'WBC 干预':'常规控制')+'　四足载荷 '+q.slice(6,10).map(v=>N(v,0)).join(' / ')+' N　·　合计滑移速率 '+N(q.slice(10,14).reduce((a,b)=>a+b))+' m/s';
}
let timer;function halt(){clearInterval(timer);timer=null;$('play').textContent='播放轨迹'}
$('progress').max=d.trace.length-1;$('progress').oninput=()=>{halt();map()};
document.querySelectorAll('[data-t]').forEach(b=>b.onclick=()=>{halt();$('progress').value=Math.round((b.dataset.t-.01)/.03);map()});
$('play').onclick=()=>{if(timer)return halt();if(+$('progress').value>=d.trace.length-1)$('progress').value=0;$('play').textContent='暂停';timer=setInterval(()=>{$('progress').value=+$('progress').value+1;map();if(+$('progress').value>=d.trace.length-1)halt()},30)};map();
for(let n of new Set(DATA.learn.map(r=>r.method)))$('run').add(new Option(n,n));
function learn(){let m=$('run').value,r=DATA.pol.find(u=>u.method===m);$('result').textContent='留出 '+r.ok+'/64　正常 '+r.clear+'/8　推理 p99 '+N(r.ms99,3)+' ms';lines('curve',[DATA.learn.filter(q=>q.method===m).map(q=>[+q.iter*1024,+q[$('measure').value]])],8192,0,false,[],1024)}
$('measure').onchange=$('run').onchange=learn;learn();window.onresize=()=>{lab(false);learn()};
for(let [name,src] of [['研究主片','Research'],['精华','Social'],['同初态对照','Split'],['无剪辑巡检','Continuous'],['技术复核','Technical'],['主动恢复全程','Response']]){
 let b=document.createElement('button');b.textContent=name;if(src==='Research')b.className='on';b.onclick=()=>{for(let e of $('films').children)e.className='';b.className='on';let v=document.querySelector('video');v.removeAttribute('poster');v.src='film/'+src+'.mp4';v.load()};$('films').append(b)}
for(let [a,b] of [['论文与方法','report.html'],['增量文献库','literature/index.html'],['20 节进阶课','course/index.html'],['运行指南','README.md'],['版本差异','STATUS.md'],['独立复算','audit/README.md'],['机械复核','cad/README.md'],['触觉与地图','perception/README.md'],['完整测试矩阵','data/M2_episodes.csv'],['失败案例库','data/failures.csv'],['电热试验','health/README.md'],['尾部与配重','tail/README.md']])$('archive').innerHTML+='<a href="'+b+'">'+a+'<span>↗</span></a>';
