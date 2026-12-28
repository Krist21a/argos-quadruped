$('draw').add(new Option('原始 · 1 ms','0.001_0'));
for(let i=1;i<13;i++)$('draw').add(new Option('新噪声 '+i,'0.001_'+i));
for(let d of ['0.0005','0.002'])$('draw').add(new Option('步长 '+(+d*1000)+' ms',d+'_0'));
function buildLags(){$('lag').replaceChildren();for(let i of (sel('draw')===0?[0,1,2,3,4,5,10,20,40]:[0,5]))$('lag').add(new Option(i*10+' ms',i));witness()}
function witness(){let q=PAIR[$('draw').value+'_'+$('lag').value],s=q.ok[sel('until')],both=names.filter((v,i)=>s[0][i]==='1'&&s[1][i]==='1');
let h='';for(let a of ['归属','保持','减速','补偿','组合'])h+='<b>'+a+'</b>';for(let j=0;j<2;j++){h+='<b>'+(j?'右前脚':'地砖')+'</b>';for(let v of s[j])h+='<span style="border-radius:7px;padding:8px 0;background:'+(v==='1'?'#d5f5e9;color:#075c48">通过':'#f4f2f9;color:#746b82">未过')+'</span>'}
$('pairresult').innerHTML=h;$('pairresult').style.cssText='display:grid;grid-template-columns:repeat(5,1fr);gap:6px;text-align:center;font-size:14px;align-items:center;margin:12px 0 22px';
$('paircaption').textContent='此拍观测最大绝对差 '+(q.diff===0?'0':N(q.diff,4))+'　·　'+(both.length?'两侧均通过的动作有 '+both.join('、'):'当前四个动作中没有共同通过项')}
$('draw').onchange=buildLags;$('until').onchange=$('lag').onchange=witness;buildLags();
function more(j){for(let b of $('waits').children)b.className=+b.dataset.j===j?'on':'';$('transfer').innerHTML=['本体诊断正确','触觉诊断正确','按触觉诊断操作通过','固定补偿通过'].map((v,i)=>'<div><b>'+[[26,30,46],[27,40,48],[33,38,39],[45,44,45]][i][j]+' <small>/ 48</small></b>'+v+'</div>').join('')}
$('waits').onclick=e=>{if(e.target.dataset.j)more(+e.target.dataset.j)};more(2);
