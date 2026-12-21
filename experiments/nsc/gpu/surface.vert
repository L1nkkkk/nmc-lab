#version 300 es
precision highp float;
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec4 tangent;
layout(location=3) in vec2 texcoord;
layout(location=4) in vec3 vcolor;
out vec3 vc;
uniform vec3 center,rightAxis,upAxis,eye;
uniform float magnify;
out vec3 nrm;
out vec4 tanv;
out vec2 uv;
void main(){
 vec3 p=position-center;
 gl_Position=vec4(dot(p,rightAxis)*magnify,dot(p,upAxis)*magnify,-dot(p,eye)*magnify*.36,1.);
 vc=vcolor;uv=texcoord; nrm=normal; tanv=tangent;
}
