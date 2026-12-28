from studio import *
import imageio_ffmpeg as ff,time
out=D/'response';out.mkdir(exist_ok=True)
def encoder(path,size,fps):
    w=ff.write_frames(str(path),size,fps=fps,codec='libx264',pix_fmt_in='rgb24',pix_fmt_out='yuv420p',macro_block_size=1,quality=None,output_params=['-preset','veryfast','-crf','16','-threads','1','-movflags','+faststart'])
    w.send(None);return w
if __name__=='__main__':
    size=(960,540)
    mission=load('response');w=encoder(D/'Response.mp4',size,100)
    assert np.allclose(mission['t'],np.arange(1,1492)/100)
    start=time.perf_counter()
    for i in range(1491):
        im=render('response',i,size,az=.42,el=.52,width=1.56,ss=1)[0].copy()
        if i%5==0 or i==1490:im.save(out/f'{i}.jpg',quality=97,subsampling=0)
        pen=ImageDraw.Draw(im);pen.rounded_rectangle((18,17,283,54),8,'#251d42')
        pen.text((32,36),f'ARGOS 2.5   /   {mission["t"][i]:05.2f} s',font=ImageFont.truetype('C:/Windows/Fonts/consola.ttf',19),anchor='lm',fill='white')
        w.send(im.tobytes())
        if i%100==0:print(i,time.perf_counter()-start,flush=True)
    w.close()

