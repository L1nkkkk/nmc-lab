#include <algorithm>
#include <cstdint>
#include <cmath>
#include <vector>
// For each native texel, find a common indexed chart at the original and reduced UV.
// Repeated charts on different U tiles feed the same physical texel.
struct V{float x,y,z;};
static V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
static V operator*(V a,float q){return {a.x*q,a.y*q,a.z*q};}
static float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static V unit(V a){return a*(1.f/std::sqrt(std::max(1e-25f,dot(a,a))));}
static V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
struct Basis{V n,t;float w;};
struct Hit{int f=-1;float a,b;};
struct TBN{V t,b,n;};
static bool basis(const Basis* vert,int stride,const int* f,Hit q,TBN& out){
 const int* tri=f+4*q.f;
 const Basis& a=vert[tri[0]*stride];const Basis& b=vert[tri[1]*stride];const Basis& c=vert[tri[2]*stride];
 const float r=1-q.a-q.b;
 V n=a.n*r+b.n*q.a+c.n*q.b;
 V t=a.t*r+b.t*q.a+c.t*q.b;
 const float w=a.w*r+b.w*q.a+c.w*q.b;
 if (dot(n,n)<1e-10f || std::abs(w)<0.999f)return false;
 n=unit(n);t=t+n*(-dot(t,n));
 if (dot(t,t)<1e-10f)return false;
 t=unit(t);
 out={t,cross(n,t)*(w<0?-1.f:1.f),n};return true;
}
static void raster(int s,int r0,int h,int tile,const float* uv,const int* f,int nf,Hit* hit){
 for(int i=0;i<nf;i++){
  auto g=f+4*i;
  double x0=(double(uv[2*g[0]])-tile)*s-.5, y0=double(uv[2*g[0]+1])*s-.5;
  double x1=(double(uv[2*g[1]])-tile)*s-.5, y1=double(uv[2*g[1]+1])*s-.5;
  double x2=(double(uv[2*g[2]])-tile)*s-.5, y2=double(uv[2*g[2]+1])*s-.5;
  int l=std::max(0,int(std::ceil(std::min({x0,x1,x2})))), rr=std::min(s-1,int(std::floor(std::max({x0,x1,x2}))));
  int t=std::max(r0,int(std::ceil(std::min({y0,y1,y2})))), bb=std::min(r0+h-1,int(std::floor(std::max({y0,y1,y2}))));
  if (l>rr||t>bb)continue;
  double dx=x1-x0,dy=y1-y0,ex=x2-x0,ey=y2-y0;
  double det=dx*ey-dy*ex;
  if(std::abs(det)<1e-12)continue;
  double inv=1.0/det;
  for(int y=t;y<=bb;y++)for(int x=l;x<=rr;x++){
   double a=((x-x0)*ey-(y-y0)*ex)*inv;
   double b=(dx*(y-y0)-dy*(x-x0))*inv;
   if(a< -1e-10||b< -1e-10||a+b>1.0000000001)continue;
   Hit& p=hit[(y-r0)*s+x];
   if(p.f==-1)p={i,float(a),float(b)};else p.f=-2;
  }
 }
}
static uint32_t hash32(uint32_t i){
 i^=i>>16; i*=0x7feb352dU; i^=i>>15; i*=0x846ca68bU; return i^(i>>16);
}
static unsigned char tobyte(float x){
 return (unsigned char)std::min(255.f,std::max(0.f,std::floor(x*127.5f+128.f)));
}
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif
EXPORT int bake(int s,int start,int end,const unsigned char* xy,const float* uvh,const int* fh,int nh,const Basis* vh,
 const float* uvl,const int* fl,int nl,const Basis* vl,unsigned char* baked,unsigned char* mask,
 int cap,float* samples,int64_t* counts){
 int ns=0;
 for(int y0=0;y0<s;y0+=128){
  int h=std::min(s-y0,128),n=h*s;
  std::vector<V> sum(n*3);
  for(int tile=start;tile<end;tile++){
   std::vector<Hit> hi(n),lo(n);
   raster(s,y0,h,tile,uvh,fh,nh,hi.data());raster(s,y0,h,tile,uvl,fl,nl,lo.data());
   for(int j=0;j<n;j++){
    int hf=hi[j].f,lf=lo[j].f;
    if(hf==-1)continue;
    counts[0]++;
    if(hf<0||lf<0){counts[1]++;continue;}
    if(fh[hf*4+3]!=fl[lf*4+3]){counts[2]++;continue;}
    TBN a,b[3];
    if(!basis(vh,1,fh,hi[j],a)||!basis(vl,3,fl,lo[j],b[0])||
       !basis(vl+1,3,fl,lo[j],b[1])||!basis(vl+2,3,fl,lo[j],b[2])){counts[3]++;continue;}
    int pix=y0*s+j;
    float x=xy[2*pix]*(2.f/255.f)-1.f, y=xy[2*pix+1]*(2.f/255.f)-1.f;
    float z=std::sqrt(std::max(0.f,1-x*x-y*y));
    V target=unit(a.t*x+a.b*y+a.n*z);
    bool sample=(hash32(pix+7919u)&63)==0;
    if(sample && ns>=cap)return -1;
    if(sample)samples[ns*10]=float(pix);
    for(int k=0;k<3;k++){
     V q={dot(target,b[k].t),dot(target,b[k].b),dot(target,b[k].n)};
     sum[j*3+k]=sum[j*3+k]+q;
     if(sample){samples[ns*10+1+3*k]=q.x;samples[ns*10+2+3*k]=q.y;samples[ns*10+3+3*k]=q.z;}
     if(q.z<0)counts[5+k]++;
    }
    if(sample)ns++;
    counts[4]++;mask[pix]++;
   }
  }
  for(int j=0;j<n;j++)for(int k=0;k<3;k++){
   int pix=y0*s+j;
   V v=sum[3*j+k]; v.z=std::max(v.z,0.f);
   auto p=baked+(k*s*s+pix)*2;
   if(!mask[pix]||dot(v,v)<1e-16f){p[0]=xy[2*pix];p[1]=xy[2*pix+1];continue;}
   v=unit(v);p[0]=tobyte(v.x);p[1]=tobyte(v.y);
  }
 }
 return ns;
}
