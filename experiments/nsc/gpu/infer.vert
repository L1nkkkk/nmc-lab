#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D stream;
out vec4 q0;out vec4 q1;out vec4 q2;
float R(int i){return texelFetch(stream,ivec2(i%512,i/512),0).r;}
// Source layout shared by ES310 compute and WebGL2 transform feedback.
// Header [kind,channels,width,stages,count,rows,weights,parents_or_book].
// Level D reads normalized parents and decoded residual. F consumes packed pairs.
void surface(int i,out vec4 q0,out vec4 q1,out vec4 q2) {
 int mode=int(R(0)),c=int(R(1)),h=int(R(2)),stages=int(R(3));
 int row=int(R(5)),wt=int(R(6)),context=int(R(7)),cols=c;
 float x[22],y[12];
 for(int j=0;j<22;++j)x[j]=0.;
 for(int j=0;j<12;++j)y[j]=0.;
 if(mode==0){
  cols=2*c;
  int z=row+i*(8+c);
  for(int j=0;j<c;++j){
   float lo=1.e20,hi=-1.e20,avg=0.;
   for(int t=0;t<4;++t){
    float v=R(context+int(R(z+t))*c+j);
    lo=min(lo,v);hi=max(hi,v);avg+=R(z+4+t)*v;
   }
   x[j]=avg;x[j+c]=hi-lo;y[j]=avg+R(z+8+j);
  }
 }else{
  int z=row+i*(stages/2);
  for(int t=0;t<stages;++t){
   int id=(int(R(z+t/2))>>((t%2)*4))&15;
   for(int j=0;j<c;++j)x[j]+=R(context+(t*16+id)*c+j);
  }
  for(int j=0;j<c;++j)y[j]=x[j];
 }
 int b=wt+cols*h,o=b+h,last=o+h*c;
 for(int j=0;j<c;++j)y[j]+=R(last+j);
 for(int t=0;t<h;++t){
  float s=R(b+t);
  for(int j=0;j<cols;++j)s+=x[j]*R(wt+j*h+t);
  s=max(s,0.);
  for(int j=0;j<c;++j)y[j]+=s*R(o+t*c+j);
 }
 // Return physical displacement/XYZ delta and PBR rather than normalized values.
 for(int j=0;j<c;++j)y[j]=R(8+j)+y[j]*R(8+c+j);
 q0=vec4(y[0],y[1],y[2],y[3]);q1=vec4(y[4],y[5],y[6],y[7]);q2=vec4(y[8],y[9],y[10],y[11]);
}

void main(){surface(gl_VertexID,q0,q1,q2);gl_Position=vec4(0.,0.,0.,1.);}
