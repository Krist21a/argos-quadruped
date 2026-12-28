from cut import *
import cut as c, subprocess
def combine(name,ns):
    cmds=[];meta=[';FFMETADATA1'];rows=[['global_frame','film_s','chapter','source','zero_based_index']];a=0
    for n in ns:
        b=a+(durations[n-1] if n<=20 else 7)*20
        cmds.append(f'file {n:02d}.mp4')
        meta+=['[CHAPTER]','TIMEBASE=1/20',f'START={a}',f'END={b}','title='+(titles[n-1] if n<=20 else '全身控制复核')]
        with (S/f'{n:02d}.csv').open(encoding='utf8') as f:
            for fr,src,k in csv.reader(f):rows.append([a+int(fr),(a+int(fr))/20,n,src,k])
        a=b
    with (D/f'{name}.csv').open('w',newline='',encoding='utf8') as f:csv.writer(f).writerows(rows)
    for suffix,lines in [('meta',meta),('cat',cmds)]:(S/(name+suffix+'.txt')).write_text('\n'.join(lines)+'\n',encoding='utf8')
    subprocess.run([ff.get_ffmpeg_exe(),'-v','error','-y','-f','concat','-safe','0','-i',str(S/(name+'cat.txt')),'-i',str(S/(name+'meta.txt')),'-map','0:v:0','-map_metadata','1','-map_chapters','1','-c','copy','-movflags','+faststart',str(D/(name+'.mp4'))],check=True)
    print(name,a,flush=True)
def wbc():
    data.clear();w=encoder(S/'21.mp4',size,20)
    for f in range(140):
        c.frame=f;s=Scene();s.mast(9,'全身控制复核','DEV 1 / 6     •     NO PROBE')
        s.box(0,0,320,80,white);s.tx(54,46,'ARGOS 2.5',27,ink,'s')
        for j,k in enumerate(['wbc_before','wbc_after']):
            x=54+j*678;col=[violet,teal][j]
            z,i,_=camera(s,k,min(6.5,.01+.05*f),x,165,654,362,.32,.42,1.46)
            s.tx(x,124,['原始策略','全身控制'][j],26,col,'b')
            s.tx(x,580,f"{z['tilt'][i]:.1f}°",32,col,'d')
            chart(s,z['tilt'][:i+1],x+167,546,450,71,50,col)
        s.bottom('两者都没有触发安全停机，只有右侧通过全部验收。','相同初态，全程无试探。曲线为机身倾角。左侧最终横向偏移 1.92 米，右侧为 0.12 米。')
        if f==132:s.im.save(S/'21.jpg')
        w.send(s.im.tobytes())
    w.close()
    with (S/'21.csv').open('w',newline='',encoding='utf8') as r:csv.writer(r).writerows(data)
def technical():
    z=load('mission');w=encoder(D/'Technical.mp4',size,20)
    for j,i in enumerate(range(0,1187,5)):
        s=Scene(navy);s.tx(50,56,'ARGOS 2.5    /    接触力学复核',29,white,'b');s.tx(1380,56,f"MISSION   /   {z['t'][i]:05.2f} s",27,lilac,'m','rm')
        s.paste(Image.open(out/f'{i}.jpg').resize((740,416)),48,115)
        s.tx(50,592,'机身倾角',24,white);s.tx(205,592,f"{z['tilt'][i]:.2f}°",30,mint,'d')
        s.tx(447,592,'机身前向位置',24,white);s.tx(781,592,f"{z['pos'][i,0,0]:.3f} m",30,lilac,'d','rm')
        chart(s,z['tilt'][:i+1],50,632,730,97,20,mint)
        s.tx(856,125,'足垫读数     /     四象限法向力 N',24,lilac,'b')
        for k in range(4):
            y=217+k*140;s.tx(857,y,legs[k],22,white,'b')
            for a,b in enumerate(z['pressure'][i,k]):
                xx=925+a%2*64;yy=y-39+a//2*43;s.box(xx,yy,60,39,teal if b>=10 else '#383451',7);s.tx(xx+30,yy+19,f'{b:.1f}',18,white,'m','mm')
            for a,(txt,val) in enumerate([('剪切合力',f"{np.linalg.norm(z['shear'][i,k]):.1f} N"),('垂直位移',f"{1000*z['defl'][i,k,2]:+.2f} mm"),('相对滑移',f"{z['slip'][i,k]:.3f} m/s")]):
                yy=y-36+a*36;s.tx(1100,yy,txt,20,'#d5cde4');s.tx(1385,yy,val,22,mint,'m','rm')
        s.tx(858,750,'青色表示读数 ≥ 10 N。剪切为整足二维合力的模。',19,lilac)
        if j==99:s.im.save(D/'Technical.jpg')
        w.send(s.im.tobytes())
    w.close()
if __name__=='__main__':
    combine('Research',list(range(1,21)))
    board=Image.new('RGB',(1600,1125))
    for n in range(20):board.paste(Image.open(S/f'{n+1:02d}.jpg').resize((400,225)),(400*(n%4),225*(n//4)))
    board.save(D/'board.jpg',quality=94)
    wbc();combine('Split',[12,15,21,17]);technical()
