/* Orthographic rasterizer for Aliengo CAD. The screen axes are right, down, viewer.
   Positions and normals are transformed separately. The depth buffer uses metres. */
#include <math.h>
typedef unsigned char byte;
static inline float dot(const float *a,const float *b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
static inline byte clamp(float a){return a>=255?255:a<=0?0:(byte)a;}
__declspec(dllexport) void draw(int w,int h,byte *rgb,float *z,float *tr,float *a,int n,int mat,int tw,int th,byte *texture) {
  for(int j=0;j<n;j+=3,a+=24){
    float p[3][8];
    for(int i=0;i<3;i++){
      const float *v=a+8*i;
      for(int d=0;d<3;d++){
        p[i][d]=dot(tr+3*d,v)*(d==2?1:tr[12])+tr[9+d];
        p[i][d+3]=dot(tr+3*d,v+3);
      }
      p[i][6]=v[6];p[i][7]=v[7];
    }
    float *r=p[0],*s=p[1],*t=p[2];
    float sx=s[0]-r[0],sy=s[1]-r[1],tx=t[0]-r[0],ty=t[1]-r[1];
    float det=sx*ty-sy*tx;
    if(fabsf(det)<1e-5f)continue;
    int xmin=fmaxf(0,ceilf(fminf(r[0],fminf(s[0],t[0])))),xmax=fminf(w-1,fmaxf(r[0],fmaxf(s[0],t[0])));
    int ymin=fmaxf(0,ceilf(fminf(r[1],fminf(s[1],t[1])))),ymax=fminf(h-1,fmaxf(r[1],fmaxf(s[1],t[1])));
    for(int y=ymin;y<=ymax;y++)for(int x=xmin;x<=xmax;x++){
      float u=((x-r[0])*ty-(y-r[1])*tx)/det;
      float v=(sx*(y-r[1])-sy*(x-r[0]))/det;
      if(u<0||v<0||u+v>1)continue;
      #define L(k) (r[k]+u*(s[k]-r[k])+v*(t[k]-r[k]))
      int idx=y*w+x;float depth=L(2);if(depth<=z[idx])continue;
      z[idx]=depth;
      float nx=L(3),ny=L(4),nz=L(5);
      float norm=1.0f/sqrtf(nx*nx+ny*ny+nz*nz+1e-12f);
      nx*=norm;ny*=norm;nz=fabsf(nz*norm);
      float k=fmaxf(0,-.36f*nx-.77f*ny+.52f*nz);
      float l=.51f+.53f*k-.14f*ny;
      float rim=(1-nz)*(1-nz);
      float h1=expf(-48*(1-fminf(1,-.26f*nx-.46f*ny+.849f*nz)));
      float h2=expf(-69*(1-fminf(1,.85f*nx-.32f*ny+.418f*nz)));
      float h3=expf(-49*(1-fminf(1,-.93f*nx+.1f*ny+.354f*nz)));
      float light=12+rim*41+102*h1+66*h2+52*h3;
      int m=mat==1?37:mat==2?201:mat==3?56:mat==4?81:84;
      int cr=m,cg=m+2,cb=m+12;
      if(mat>=5){
        const byte palette[][3]={{94,51,201},{16,147,135},{216,142,28},{181,184,196},{19,24,43},{163,178,201},{235,231,218},{78,98,125},{255,130,37},{219,59,106}};
        const byte* c=palette[mat-5];cr=c[0];cg=c[1];cb=c[2];
      }
      if(mat==0){
        int x0=(int)(L(6)*tw),y0=(int)((1-L(7))*th);
        byte *tex=texture+3*(((x0%tw+tw)%tw)+((y0%th+th)%th)*tw);
        cr=tex[0];cg=tex[1];cb=tex[2];
      }
      byte *b=rgb+3*idx;
      b[0]=clamp(cr*l+light+18*h3);
      b[1]=clamp(cg*l+light+30*h2-13*h3);
      b[2]=clamp(cb*l+light*1.19f+14*rim+24*h3+33*h2);
    }
  }
}

