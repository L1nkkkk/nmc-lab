#include <algorithm>
#include <cmath>
#include <cstdint>
// Bake decoded eight-channel vertex signals. Adapted from NSC09 geo_uv.cpp.
// Keep file triangle order on overlaps. Cyclic index rotations normalized by caller.
extern "C" void bake(const float *v,const uint32_t *f,int nf,float *o,int dim,const float *tint,int *count) {
 for(int i=0;i<nf;i++){
  auto a=v+12*f[3*i],b=v+12*f[3*i+1],c=v+12*f[3*i+2];
  float x0=dim*a[10]-.5f,y0=dim*a[11]-.5f,x1=dim*b[10]-.5f,y1=dim*b[11]-.5f,x2=dim*c[10]-.5f,y2=dim*c[11]-.5f;
  float den=(x1-x0)*(y2-y0)-(x2-x0)*(y1-y0);
  if(std::abs(den)<1.e-8f)continue;
  for(int y=std::max(0,int(std::ceil(std::min({y0,y1,y2}))));y<=std::min(float(dim-1),std::max({y0,y1,y2}));y++)
  for(int x=std::max(0,int(std::ceil(std::min({x0,x1,x2}))));x<=std::min(float(dim-1),std::max({x0,x1,x2}));x++){
   float u=((x-x0)*(y2-y0)-(y-y0)*(x2-x0))/den,t=((y-y0)*(x1-x0)-(x-x0)*(y1-y0))/den,w=1-u-t;
   if(std::min({u,t,w})<0)continue;
   int p=y*dim+x;
   for(int j=0;j<8;j++)o[p*8+j]=w*tint[8*f[3*i]+j]+u*tint[8*f[3*i+1]+j]+t*tint[8*f[3*i+2]+j];
   count[p]++;
  }
 }
}
