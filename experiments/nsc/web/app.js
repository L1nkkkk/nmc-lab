'use strict'
const $=id=>document.getElementById(id),can=$('screen'),g=can.getContext('webgl2',{antialias:false,alpha:false,preserveDrawingBuffer:true})
const names={R:'原始参考',T:'传统 · 高档 ASTC',TP4:'精确位置 + ASTC',TPR:'精确位置 + 原细节',I:'独立 NTC',L:'显式层间预测',A:'A · 共享双头',AF:'A · 冻结',AS:'A · 分离',B:'B · 三平面',C:'C · 连续面片',D:'D · 渐进预测',DS:'D · 分离',E:'E · 神经簇',EQ:'E · 局部量化',F:'F · 残差码本',FS:'F · 分码本',FW:'F · 冻结码本',AX:'A · 补残差',BX:'B · 补残差',BP:'B · 冲突点例外',CX:'C · 补残差',FX:'F · 补残差',DPX:'D · 例外与残差'}
let store,render,tf,display,targets,orig,active,M,yaw,tilt,busy=false,resources=[],models=[],W=512
const tick=()=>new Promise(r=>requestAnimationFrame(r))
const fail=e=>{$('status').textContent='加载或测试失败';$('log').textContent=String(e);console.error(e)}
const U=(p,k)=>g.getUniformLocation(p,k)
function program(v,f,capture=false){
 const p=g.createProgram()
 for(const [type,source] of [[g.VERTEX_SHADER,v],[g.FRAGMENT_SHADER,f]]){
  const s=g.createShader(type);g.shaderSource(s,source);g.compileShader(s);if(!g.getShaderParameter(s,g.COMPILE_STATUS))throw Error(g.getShaderInfoLog(s));g.attachShader(p,s)
 }
 if(capture)g.transformFeedbackVaryings(p,['q0','q1','q2'],g.INTERLEAVED_ATTRIBS)
 g.linkProgram(p);if(!g.getProgramParameter(p,g.LINK_STATUS))throw Error(g.getProgramInfoLog(p));return p
}
const buffer=(ref,T=Uint8Array)=>new T(store,ref[0],ref[1]/T.BYTES_PER_ELEMENT)
function texture(w,h,data,linear=false,float=false){
 const t=g.createTexture();g.bindTexture(g.TEXTURE_2D,t)
 g.texImage2D(g.TEXTURE_2D,0,float?g.R32F:g.RGBA8,w,h,0,float?g.RED:g.RGBA,float?g.FLOAT:g.UNSIGNED_BYTE,data)
 for(let k of [g.TEXTURE_WRAP_S,g.TEXTURE_WRAP_T])g.texParameteri(g.TEXTURE_2D,k,g.CLAMP_TO_EDGE)
 if(linear)g.generateMipmap(g.TEXTURE_2D)
 g.texParameteri(g.TEXTURE_2D,g.TEXTURE_MIN_FILTER,linear?g.LINEAR_MIPMAP_LINEAR:g.NEAREST);g.texParameteri(g.TEXTURE_2D,g.TEXTURE_MAG_FILTER,linear?g.LINEAR:g.NEAREST)
 return t
}
function target(){
 let f=g.createFramebuffer(),t=texture(W,W,null),b=g.createRenderbuffer()
 g.bindFramebuffer(g.FRAMEBUFFER,f);g.framebufferTexture2D(g.FRAMEBUFFER,g.COLOR_ATTACHMENT0,g.TEXTURE_2D,t,0)
 g.bindRenderbuffer(g.RENDERBUFFER,b);g.renderbufferStorage(g.RENDERBUFFER,g.DEPTH_COMPONENT24,W,W)
 g.framebufferRenderbuffer(g.FRAMEBUFFER,g.DEPTH_ATTACHMENT,g.RENDERBUFFER,b);return {f,t}
}
function attach(p,k,i,t){g.activeTexture(g.TEXTURE0+i);g.bindTexture(g.TEXTURE_2D,t);g.uniform1i(U(p,k),i)}
function mesh(tag,l,off,style){
 const obj=M.cases[tag],q=obj.lod[l],v=buffer(q.v,Float32Array).slice(),f=buffer(q.f,Uint16Array)
 if(off&&obj.off&&l==2){
  const pos=buffer(obj.off,Float32Array);for(let j=0;j<pos.length/3;j++)v.set(pos.subarray(3*j,3*j+3),15*j)
 }
 let ib=f
 if(style==2){
  ib=new Uint16Array(2*f.length)
  for(let i=0;i<f.length;i+=3)ib.set([f[i],f[i+1],f[i+1],f[i+2],f[i+2],f[i]],2*i)
 }
 const va=g.createVertexArray();g.bindVertexArray(va);resources.push(()=>g.deleteVertexArray(va))
 for(let [kind,a] of [[g.ARRAY_BUFFER,v],[g.ELEMENT_ARRAY_BUFFER,ib]]){
  let buf=g.createBuffer();resources.push(()=>g.deleteBuffer(buf));g.bindBuffer(kind,buf);g.bufferData(kind,a,g.STATIC_DRAW)
 }
 let pos=0;[3,3,4,2,3].forEach((n,i)=>{g.enableVertexAttribArray(i);g.vertexAttribPointer(i,n,g.FLOAT,false,60,pos);pos+=4*n})
 const m=buffer(q.m),side=M.size,em=q.e&&buffer(q.e)
 let tex=[]
 for(let j=0;j<3;j++){
  let w=j==2&&!em?1:side,a=new Uint8Array(w*w*4)
  if(j!=2||em)for(let i=0;i<w*w;i++){
   if(j==2){a.set(em.subarray(i*3,i*3+3),i*4);a[4*i+3]=255}
   else a.set(m.subarray(i*8+j*4,i*8+j*4+4),i*4)
  }
  let t=texture(w,w,a,true);resources.push(()=>g.deleteTexture(t));tex.push(t)
 }
 return {va,tex,em:!!em,style,length:ib.length,faces:f.length/3}
}
function scene(dst,x){
 const p=render;g.useProgram(p);g.bindFramebuffer(g.FRAMEBUFFER,dst.f);g.viewport(0,0,W,W);g.enable(g.DEPTH_TEST);g.clearColor(.043,.059,.082,0);g.clear(g.COLOR_BUFFER_BIT|g.DEPTH_BUFFER_BIT)
 const b=yaw+(M.grid?0:Math.PI),s=Math.sin(b),c=Math.cos(b),e=Math.cos(tilt),a=Math.sin(tilt),z=+$('sun').value*Math.PI/180
 const eye=[s*e,a,c*e],rightAxis=[c,0,-s],upAxis=[-s*a,e,-c*a],sun=eye.map((v,i)=>.78*(Math.cos(z)*v+Math.sin(z)*rightAxis[i])+.6258*upAxis[i])
 for(let [k,v] of Object.entries({eye,rightAxis,upAxis,sun,center:M.center}))g.uniform3fv(U(p,k),v)
 g.uniform1f(U(p,'magnify'),M.scale*(+$('zoom').value));g.uniform1i(U(p,'withGlow'),+x.em);g.uniform1i(U(p,'style'),x.style)
 ;['albedoAO','detail','glow'].forEach((k,i)=>attach(p,k,i,x.tex[i]))
 g.bindVertexArray(x.va);g.drawElements(x.style==2?g.LINES:g.TRIANGLES,x.length,g.UNSIGNED_SHORT,0)
}
function draw(){
 if(!models.length||busy)return
 scene(targets[0],models[0]);scene(targets[1],models[1]);g.bindFramebuffer(g.FRAMEBUFFER,null);g.viewport(0,0,3*W,W);g.disable(g.DEPTH_TEST)
 g.useProgram(display);attach(display,'L',0,targets[0].t);attach(display,'R',1,targets[1].t);g.uniform1f(U(display,'amp'),+$('factor').value)
 g.bindVertexArray(null);g.drawArrays(g.TRIANGLES,0,3)
}
function wipe(){resources.forEach(f=>f());resources=[]}
const fmt=n=>n.toLocaleString('zh-CN')
function refresh(){
 if(!M||busy)return
 wipe()
 const r=$('right').value,l=+$('lod').value,o=M.cases[r],s=o.stats,style=+$('style').value
 $('off').disabled=!(o.off&&l==2)
 if($('off').disabled)$('off').checked=false
 models=[mesh($('left').value,l,false,style),mesh(r,l,$('off').checked,style)]
 $('hint').textContent=M.label+' · 右侧 '+fmt(models[1].faces)+' 面 · '+M.size+'² 材质'
 $('warn').textContent=$('off').checked?'神经几何已关闭，材质保持不变。下表仍为开启时的近档。':s?(s.passed?'近档开发视角通过工作门槛。':'近档未通过门槛。')+' 新增翻面 '+s.flips+'，新增自交对 '+s.new_pairs+'，焊接非流形边 '+s.nonman+'。':'统一参考网格和标准化 PBR。'
 $('title').textContent=names[r]+'　/　离线结果'
 $('metrics').innerHTML=s?['原始 KiB','传输 KiB','平均 dB','保留视角 dB','位置 P99 ppm','法线 P95 °'].map((k,i)=>'<div><small>'+k+'</small><strong>'+[s.raw/1024,s.gzip/1024,s.db,s.unseen_db,s.p99,s.n_p95][i].toFixed(2)+'</strong></div>').join(''):''
 $('detail').textContent=s?'固定相机指标不随拖动更新。'+(s.changed?'关闭几何分支改变 '+fmt(s.changed)+' 个顶点，位置变化 RMS 为 '+s.off_delta.toFixed(2)+' ppm。':'')+(s.prefix0?'远档与中档前缀 '+fmt(s.prefix0)+' / '+fmt(s.prefix1)+' B。':''):''
 draw()
}
function reset(){yaw=.44;tilt=.33;$('zoom').value=M.grid?1.14:(active=='rock'?1.42:1.12);$('sun').value=-35;draw()}
function choose(n){
 if(busy)return
 active=n;M=DATA.meta[n];models=[]
 for(let b of $('nav').children)b.classList.toggle('on',b.dataset.n==n)
 for(let k of ['left','right'])$(k).innerHTML=Object.keys(names).filter(x=>M.cases[x]).map(x=>'<option value="'+x+'">'+names[x]+'</option>').join('')
 $('right').value=M.cases.B?'B':'D';$('off').checked=false;$('lod').value=2;$('status').textContent='WebGL 2　/　'+M.label+'　/　'+M.size+'²'
 $('save').hidden=true;$('log').textContent='';reset();refresh()
}
function boot(){
 const dev=g.getExtension('WEBGL_debug_renderer_info');orig=dev?g.getParameter(dev.UNMASKED_RENDERER_WEBGL):g.getParameter(g.RENDERER)
 $('caps').textContent=orig+'　·　'+(timer?'支持 GPU 时间查询':'仅同步墙钟')
 render=program(DATA.vs,DATA.fs)
 tf=program(DATA.tf,'#version 300 es\nprecision highp float;out vec4 o;void main(){o=vec4(0.);}',true)
 display=program('#version 300 es\nout vec2 uv;void main(){uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(uv*2.-1.,0.,1.);}', '#version 300 es\nprecision highp float;in vec2 uv;uniform sampler2D L,R;uniform float amp;out vec4 o;void main(){vec2 st=vec2(fract(uv.x*3.),uv.y);vec4 a=texture(L,st),b=texture(R,st);vec3 d=amp>0.?abs(a.rgb-b.rgb)*amp:vec3(max(a.a-b.a,0.),max(b.a-a.a,0.),abs(a.a-b.a));o=vec4(uv.x<.333333?a.rgb:uv.x<.666667?b.rgb:d,1.);}')
 targets=[target(),target()]
 for(let [n,m] of Object.entries(DATA.meta)){const b=document.createElement('button');b.textContent=m.label;b.dataset.n=n;b.onclick=()=>choose(n);$('nav').append(b)}
 for(let id of ['left','right','style','off','lod'])$(id).onchange=refresh
 for(let id of ['zoom','sun','factor'])$(id).oninput=draw
 $('reset').onclick=reset
 let drag=null
 can.onpointerdown=e=>{can.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY]}
 can.onpointerup=can.onpointercancel=()=>drag=null
 can.onpointermove=e=>{if(!drag||busy)return;yaw-=(e.clientX-drag[0])*.012;tilt=Math.max(-1.5,Math.min(1.5,tilt+(e.clientY-drag[1])*.012));drag=[e.clientX,e.clientY];draw()}
 can.onwheel=e=>{e.preventDefault();$('zoom').value=+$('zoom').value*Math.exp(-e.deltaY*.001);draw()}
 $('bench').onclick=()=>benchmark().catch(fail)
 choose(Object.keys(DATA.meta)[0])
}
const timer=g&&g.getExtension('EXT_disjoint_timer_query_webgl2')
function percentile(x,v){const a=x.filter(Number.isFinite).sort((a,b)=>a-b);if(!a.length)return '—';const i=(a.length-1)*v,l=Math.floor(i);return (a[l]+(a[Math.ceil(i)]-a[l])*(i-l)).toFixed(3)}
async function benchmark(){
 if(busy)return
 busy=true;document.querySelectorAll('input,button,select').forEach(b=>b.disabled=true)
 const n=+$('count').value,log=$('log'),rows=[['asset','renderer','userAgent','task','rep','size','coverage','sync_ms','gpu_ms','max_error','input_B']]
 log.textContent='同步与 GPU 耗时　P50 / P95　ms\n';$('save').hidden=true
 const pix=new Uint8Array(4);let coverage=0
 async function measure(task,run,sync,size,nrep,error='',bytes=''){
  let a=[]
  for(let i=0;i<nrep;i++){
   if(i%6==0)await tick()
   let q=timer?g.createQuery():null
   if(q)g.beginQuery(timer.TIME_ELAPSED_EXT,q)
   const start=performance.now();run()
   if(q)g.endQuery(timer.TIME_ELAPSED_EXT)
   sync()
   let ms=performance.now()-start,gpu=null
   if(q){
    for(let j=0;j<25&&!g.getQueryParameter(q,g.QUERY_RESULT_AVAILABLE);j++)await tick()
    if(!g.getParameter(timer.GPU_DISJOINT_EXT)&&g.getQueryParameter(q,g.QUERY_RESULT_AVAILABLE)){
     const result=g.getQueryParameter(q,g.QUERY_RESULT)
     if(result>0&&result!==4294967295)gpu=result/1e6
    }
    g.deleteQuery(q)
   }
   const err=g.getError();if(err)throw Error(task+' GL '+err)
   rows.push([active,orig,navigator.userAgent,task,i,size,coverage,ms,gpu,error,bytes]);a.push([ms,gpu])
  }
  const pair=i=>[.5,.95].map(v=>percentile(a.map(x=>x[i]),v)).join(' / ')
  log.textContent+=task+'　同步 '+pair(0)+'　GPU '+pair(1)+'\n'
 }
 try{
  for(let spec of M.tests){
   const x=buffer(spec.x,Float32Array),ref=buffer(spec.ref,Float32Array),h=Math.ceil(x.length/512),padded=new Float32Array(512*h);padded.set(x)
   const t=texture(512,h,padded,false,true),npoints=x[4],channels=x[1],data=new Float32Array(npoints*12)
   const out=g.createBuffer();g.bindBuffer(g.TRANSFORM_FEEDBACK_BUFFER,out);g.bufferData(g.TRANSFORM_FEEDBACK_BUFFER,data.byteLength,g.DYNAMIC_READ)
   g.bindBufferBase(g.TRANSFORM_FEEDBACK_BUFFER,0,out);g.bindVertexArray(null);g.useProgram(tf);attach(tf,'stream',0,t);g.enable(g.RASTERIZER_DISCARD)
   const run=()=>{g.beginTransformFeedback(g.POINTS);g.drawArrays(g.POINTS,0,npoints);g.endTransformFeedback()}
   const sync=()=>g.getBufferSubData(g.TRANSFORM_FEEDBACK_BUFFER,0,data,0,1)
   const tag=spec.method+' · L'+spec.level
   await measure(tag+' 首次',run,sync,npoints,1,'',x.byteLength)
   g.getBufferSubData(g.TRANSFORM_FEEDBACK_BUFFER,0,data)
   let err=0
   for(let i=0;i<npoints;i++)for(let j=0;j<channels;j++)err=Math.max(err,Math.abs(data[i*12+j]-ref[i*channels+j]))
   if(!(err<1e-4))throw Error('数值误差 '+err)
   log.textContent+='最大绝对差 '+err.toExponential(3)+'\n'
   await measure(tag+' 热缓存',run,sync,npoints,n,err,x.byteLength)
   g.disable(g.RASTERIZER_DISCARD);g.bindBufferBase(g.TRANSFORM_FEEDBACK_BUFFER,0,null);g.bindBuffer(g.TRANSFORM_FEEDBACK_BUFFER,null);g.deleteBuffer(out);g.deleteTexture(t)
  }
  const sync=()=>g.readPixels(0,0,1,1,g.RGBA,g.UNSIGNED_BYTE,pix)
  for(let tag of ['T','D','F']){
   let near,mid
   const alloc=()=>{near=mesh(tag,2,false,0);mid=mesh(tag,1,false,0);scene(targets[0],near)}
   await measure(tag+' 上传与首次绘制',alloc,sync,W,1)
   const rgba=new Uint8Array(W*W*4);g.readPixels(0,0,W,W,g.RGBA,g.UNSIGNED_BYTE,rgba)
   let count=0;for(let i=3;i<rgba.length;i+=4)count+=rgba[i]>0
   coverage=count/W/W
   await measure(tag+' 近档常驻',()=>scene(targets[0],near),sync,W,n)
   let flip=0
   await measure(tag+' 缓存换档',()=>scene(targets[0],++flip%2?mid:near),sync,W,n)
   coverage=0
  }
  const text=rows.map(r=>r.map(v=>'"'+String(v??'').replaceAll('"','""')+'"').join(',')).join('\r\n')
  $('save').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([text],{type:'text/csv;charset=utf-8'}));a.download='NSC10-'+active+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1500)}
  $('save').hidden=false
 }finally{
  busy=false;g.disable(g.RASTERIZER_DISCARD);document.querySelectorAll('input,button,select').forEach(b=>b.disabled=false);refresh()
 }
}
async function init(){
 if(!g)throw Error('需要 WebGL 2')
 let b=atob(payload),u=new Uint8Array(b.length)
 for(let i=0;i<b.length;i++)u[i]=b.charCodeAt(i)
 store=await new Response(new Blob([u]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
 boot()
}
init().catch(fail)
