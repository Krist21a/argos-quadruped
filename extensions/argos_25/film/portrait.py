from cut import *
import hashlib
from PIL import ImageOps
def social():
    w=encoder(D/'Social.mp4',(720,1280),20)
    rows=[['portrait_frame','source_chapter','source_chapter_frame']]
    for n,a,b,h1,h2,title,desc in [
       (1,0,60,'是脚滑了，','还是地面在动？','从足底读懂地面','Aliengo 原型  /  Blender Cycles'),
       (3,0,80,'落地这一刻','压缩 4.51 mm','四块触区，一块底板','弹性形变来自三轴位移观测'),
       (6,10,90,'脚在滑，','地面也会动。','静止湿区  /  滑动地砖','比较接触点与支撑面的相对速度'),
       (14,10,70,'主动扫推','改变下一步。','物块移动约 56 厘米','指定目标的 0.35 千克推物实验'),
       (15,0,160,'同一瞬间，','两种选择。','保持原控制  /  补偿弱腿','开发例中，仅补偿分支通过验收'),
       (20,134,214,'穿过湿区，','继续巡检。','连续 11.87 秒','单次仿真通过，未发生严重失稳')]:
        reader=ff.read_frames(str(S/f'{n:02d}.mp4'),input_params=['-threads','1'],output_params=['-threads','1']);next(reader)
        for k,raw in enumerate(reader):
            if k<a:continue
            if k>=b:break
            im=Image.frombytes('RGB',size,raw)
            s=Scene();s.im=Image.new('RGB',(720,1280),navy);s.pen=ImageDraw.Draw(s.im)
            s.tx(40,65,'ARGOS 2.5',35,lilac,'s');s.tx(680,65,f'FIELD NOTES   /   {n:02d}',19,mint,'m','rm')
            s.tx(40,163,h1,54,white,'b');s.tx(40,234,h2,54,lilac,'b')
            if n in [6,15]:
                for j in range(2):
                    x=54+678*j;r=im.crop((x,172,x+654,534)).resize((624,345));y=306+j*363;s.paste(r,48,y)
                    s.tag(49+624-125,y+34,(['湿区','松动地砖'] if n==6 else ['保持','补偿'])[j], [violet,teal][j])
            else:
                area={1:(552,147,1384,615),3:(54,125,770,597),14:(54,119,884,623),20:(54,119,884,623)}[n]
                r=im.crop(area);s.paste(r.resize((672,round(672*r.height/r.width))),24,394)
                if n==3:s.tx(48,939,'FL    /    100 Hz     •     SLOW MOTION',21,mint,'m')
                if n==20:s.tx(48,939,'MISSION    /    120 RAYS     •     10 Hz',21,mint,'m')
            s.tx(40,1104,title,35,white,'b');s.tx(40,1168,desc,26,lilac,'c')
            s.box(40,1235,640,4,'#514868');s.box(40,1235,640*(k-a+1)/(b-a),4,mint)
            if k==(a+b)//2:s.im.resize((360,640)).save(S/f'portrait{n}.jpg')
            rows.append((len(rows)-1,n,k));w.send(s.im.tobytes())
        reader.close()
    w.close()
    with (D/'Social.csv').open('w',newline='',encoding='utf8') as f:csv.writer(f).writerows(rows)
def verify():
    result={}
    for name,count in zip(['Research','Social','Split','Continuous','Technical','Response'],[2300,520,540,1187,238,1491]):
        p=D/f'{name}.mp4'
        r=ff.read_frames(str(p),input_params=['-threads','1'],output_params=['-threads','1','-s','160x90'])
        meta=next(r);std=[np.frombuffer(b,np.uint8).std() for b in r]
        result[name]=dict(frames=len(std),expected=count,size=meta['source_size'],fps=meta['fps'],duration=meta['duration'],minimum_std=min(std),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        print(name,result[name],flush=True)
        assert len(std)==count and min(std)>5
    z=json.loads((D/'blender_audit.json').read_text())
    result['blender']=dict(scenes=len(z),frames=sum(t['frames'] for t in z),max_translation=max(t['meters'] for t in z),max_rotation_component=max(t['matrix'] for t in z))
    (D/'verify.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    if 'check' not in sys.argv:social()
    verify()

