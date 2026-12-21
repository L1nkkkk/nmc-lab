#version 300 es
precision highp float;
in vec3 vc; in vec3 nrm;
in vec4 tanv;
in vec2 uv;
uniform sampler2D albedoAO, detail, glow;
uniform vec3 eye, sun;
uniform int withGlow;
out vec4 color;
vec3 linearize(vec3 c){return mix(c/12.92,pow((c+.055)/1.055,vec3(2.4)),step(vec3(.04045),c));}
vec3 srgb(vec3 c){return mix(c*12.92,1.055*pow(max(c,vec3(0.)),vec3(1./2.4))-.055,step(vec3(.0031308),c));}
void main(){
 vec4 a=texture(albedoAO,uv),d=texture(detail,uv);
 vec3 z=normalize(nrm), x=normalize(tanv.xyz-z*dot(tanv.xyz,z)),y=cross(z,x)*tanv.w;
 vec2 xy=d.xy*2.-1.;
 vec3 N=normalize(x*xy.x+y*xy.y+z*sqrt(max(0.,1.-dot(xy,xy))));
 vec3 base=linearize(a.rgb)*vc,H=normalize(eye+sun);
 float r=max(.09,d.z),metal=d.w,aa=r*r*r*r,k=(r+1.)*(r+1.)*.125;
 float nl=max(0.,dot(N,sun)), nv=max(.001,dot(N,eye)),nh=max(0.,dot(N,H)),vh=max(.001,dot(eye,H));
 float den=nh*nh*(aa-1.)+1.,D=aa/(3.14159265*den*den);
 vec3 f0=mix(vec3(.04),base,metal),F=f0+(1.-f0)*pow(max(0.,1.-vh),5.);
 float vis=.25/((nl*(1.-k)+k)*(nv*(1.-k)+k));
 vec3 L=3.0*nl*((1.-F)*(1.-metal)*base/3.14159265+F*D*vis)+a.a*(base*.19+f0*.08);
 if(withGlow==1)L+=linearize(texture(glow,uv).rgb);
 color=vec4(srgb(L/(1.+L)),1.);
}
