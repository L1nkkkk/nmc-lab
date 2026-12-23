// CPU reference matcher for circular UV addressing. Each address owns a list of
// surface uses. Never collapse coincident copies before correspondence.
#include <cstdint>
#include <vector>
#include <cmath>
#include <algorithm>
#include <limits>
#include <stdexcept>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
struct V { float x,y,z; };
static V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
static V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
static V operator*(V a,float b){return {a.x*b,a.y*b,a.z*b};}
static float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
static V unit(V v){return v*(1.f/std::sqrt(std::max(1.e-25f,dot(v,v))));}
struct Vertex {V pos,n,t; float sign,u,v;};
struct Face {int i,j,k,part,chart;};
struct Mesh {const Vertex* v;const Face* f;int nf;};
struct Hit {int face,next,u,v;float a,b;};
struct Sample {int pix,h,l;float a,b,c,d;};
struct Basis {V t,b,n;};
static_assert(sizeof(Vertex)==48 && sizeof(Face)==20 && sizeof(Sample)==28,"incompatible buffers");
static V interp(Mesh m, const Hit &h, V Vertex::*key) {
    auto f=m.f[h.face];
    return (m.v[f.i].*key)*(1-h.a-h.b)+(m.v[f.j].*key)*h.a+(m.v[f.k].*key)*h.b;
}
static bool frame(Mesh m,const Hit& h,Basis& out){
    V n=unit(interp(m,h,&Vertex::n)),t=interp(m,h,&Vertex::t);
    t=unit(t-n*dot(n,t));
    auto f=m.f[h.face];
    float s=(1-h.a-h.b)*m.v[f.i].sign+h.a*m.v[f.j].sign+h.b*m.v[f.k].sign;
    if(!(std::abs(s)>1.e-5f && dot(t,t)>.99f && dot(n,n)>.99f))return false;
    out={t,cross(n,t)*(s<0?-1.f:1.f),n};
    return true;
}
static int floordiv(int x,int n){return x<0 ? -1-((-1-x)/n):x/n;}
struct Hits{
    std::vector<int> head;
    std::vector<Hit> entries;
    explicit Hits(int n):head(n,-1){}
    void raster(Mesh m,int w,int h,int row,int rows){
        for(int i=0;i<m.nf;i++){
            auto f=m.f[i];
            Vertex a=m.v[f.i],b=m.v[f.j],c=m.v[f.k];
            double x=double(a.u)*w-.5,y=double(a.v)*h-.5;
            double x1=double(b.u)*w-.5,y1=double(b.v)*h-.5;
            double x2=double(c.u)*w-.5,y2=double(c.v)*h-.5;
            double dx=x1-x,dy=y1-y,ex=x2-x,ey=y2-y,det=dx*ey-dy*ex;
            if(std::abs(det)<1.e-14)continue;
            int xmin=int(std::ceil(std::min({x,x1,x2}))),xmax=int(std::floor(std::max({x,x1,x2})));
            int ymin=int(std::ceil(std::min({y,y1,y2}))),ymax=int(std::floor(std::max({y,y1,y2})));
            // Top-left rule: adjacent triangles cannot double-count a shared edge.
            auto inc=[&](double u,double v){return det>0?(v>0||(v==0&&u<0)):(v<0||(v==0&&u>0));};
            const bool ac=inc(-ex,-ey),ab=inc(dx,dy),bc=inc(ex-dx,ey-dy);
            for(int ty=floordiv(ymin,h);ty<=floordiv(ymax,h);ty++){
                int base=ty*h+row;
                for(int py=std::max(ymin,base);py<=std::min(ymax,base+rows-1);py++){
                    for(int px=xmin;px<=xmax;px++){
                        double r=((px-x)*ey-(py-y)*ex)/det,s=(dx*(py-y)-dy*(px-x))/det,t=1-r-s;
                        if(r< -1.e-11||s< -1.e-11||t< -1.e-11)continue;
                        if((r<=1.e-11&&!ac)||(s<=1.e-11&&!ab)||(t<=1.e-11&&!bc))continue;
                        int tx=floordiv(px,w),k=(py-base)*w+(px-tx*w);
                        if(entries.size()>=16000000)throw std::runtime_error("overlap limit");
                        entries.push_back({i,head[k],tx,ty,float(r),float(s)});
                        head[k]=int(entries.size())-1;
                    }
                }
            }
        }
    }
};
// Disambiguate only within the same primitive, source chart and unwrapped tile.
// Exact spatial ties are reported, never resolved using traversal order.
static int pick(const Hit& a,Mesh m,Mesh other,const Hits& set,int index){
    auto fa=m.f[a.face];int best=-1;float d0=INFINITY,d1=INFINITY;
    V p=interp(m,a,&Vertex::pos);
    for(int k=index;k>=0;k=set.entries[k].next){
        auto b=set.entries[k];auto fb=other.f[b.face];
        if(fa.part!=fb.part||fa.chart<0||fa.chart!=fb.chart||a.u!=b.u||a.v!=b.v)continue;
        V diff=p-interp(other,b,&Vertex::pos);
        float d=dot(diff,diff);
        if(d<d0){d1=d0;d0=d;best=k;}else d1=std::min(d1,d);
    }
    if(best>=0 && d1<=d0+std::max(1.e-20f,1.e-6f*d0))return -2;
    return best;
}
static unsigned char encode(float a){return (unsigned char)std::min(255.f,std::max(0.f,std::floor(128.f+127.5f*a)));}
API int pair16(int w,int h,const Vertex* hv,const Face* hf,int nh,const Vertex* lv,const Face* lf,int nl,
 const unsigned char* xy,const unsigned char* sample,const float* scales,unsigned char* baked,Sample* out,int cap,
 int64_t* stats,int64_t* totals){
 try{
    Mesh hi={hv,hf,nh},lo={lv,lf,nl};
    int n=0;
    for(int y0=0;y0<h;y0+=64){
        int rows=std::min(64,h-y0);
        Hits src(w*rows),dst(w*rows);
        src.raster(hi,w,h,y0,rows);dst.raster(lo,w,h,y0,rows);
        for(int j=0;j<w*rows;j++){
            int pix=y0*w+j,first=src.head[j];
            if(first<0)continue;
            bool multi=src.entries[first].next>=0;
            totals[0]++;totals[1]+=multi;
            V sum={0,0,0}; int matched=0,seen=0;
            float scale=1;
            for(int k=first;k>=0;k=src.entries[k].next){
                Hit a=src.entries[k];int part=hf[a.face].part;int64_t* m=stats+part*10;
                m[0]++;m[1]+=multi;seen++;
                int t=pick(a,hi,lo,dst,dst.head[j]);
                if(t==-1){m[2]++;continue;}
                if(t<0 || pick(dst.entries[t],lo,hi,src,first)!=k){m[3]++;continue;}
                Hit b=dst.entries[t]; Basis s,d;
                if(!frame(hi,a,s)||!frame(lo,b,d)){m[4]++;continue;}
                scale=scales[part];
                float u=(xy[pix*2]*(2.f/255.f)-1)*scale,v=(xy[pix*2+1]*(2.f/255.f)-1)*scale;
                V world=unit(s.t*u+s.b*v+s.n*std::sqrt(std::max(0.f,1-u*u-v*v)));
                V q={dot(world,d.t),dot(world,d.b),dot(world,d.n)};
                sum=sum+q;matched++;m[5]++;m[6]+=multi;m[7]+=q.z<0;
                if(sample[pix]){
                    if(n>=cap)return -1;
                    out[n++]={pix,a.face,b.face,a.a,a.b,b.a,b.b};
                    m[8]++;m[9]+=multi;
                }
            }
            if(!matched)continue;
            totals[2]++;totals[3]+=matched>=2;totals[4]+=matched<seen;
            sum.z=std::max(0.f,sum.z);
            if(dot(sum,sum)<1.e-20f){totals[5]++;continue;}
            V local=unit(sum);
            baked[2*pix]=encode(local.x/scale);baked[2*pix+1]=encode(local.y/scale);
        }
    }
    return n;
 }catch(...){return -2;}
}
