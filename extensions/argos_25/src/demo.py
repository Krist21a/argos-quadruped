from sim import *
def make(t,f,name):
    s=Sim(case(t,f,start=.62,v=.53,mass=1.4 if t!=12 else .48)).warm();h=[]
    for k in range(520):
        u=base(s.obs.x)
        if name=='probe' and 125<=k<141:u[1]+=.34*np.sin((k-125)*np.pi/8)
        s.step(u);h.append(s.frame())
        if s.fall:break
    save(s,h,name)
    print(name,len(h),s.d.qpos[:3],max(abs(r['body'][:,1]).max(initial=0) for r in h),max(r['slip'].max() for r in h),flush=True)
if __name__=='__main__':
    for i in list(range(11))+[12]:make(i,[],'t'+str(i))
    make(0,[3],'coat');make(2,[],'probe')
