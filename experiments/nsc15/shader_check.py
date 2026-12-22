"""Test GLSL vs actual codec before the common object-space guard. No timings."""
import argparse,sys,platform
from pathlib import Path
import torch,numpy as np,moderngl as gl
import mesh14 as M,codec14 as C,network14 as N
def check(args,disp_src):
    meta,data=C.unpack(args.archive)
    net=N.Surface.restore(meta['net'],data['net'],'cpu')
    base=M.decode_base(data['base'],M.library(args.lib))
    _,x=M.carrier(base,meta['mapping'],2)
    inp=[torch.from_numpy(x[k]) for k in ('uv','group','feat')]
    with torch.no_grad():ref=net.displacement(*inp).numpy()*x['radius']
    nv=len(ref)
    ctx=gl.create_standalone_context(require=430,**({'backend':'egl'} if platform.system()=='Linux' else {}))
    print('renderer',ctx.info['GL_RENDERER'],'asset',meta.get('name'),'verts',nv)
    buf=np.zeros((nv,32),'f4')
    buf[:,:27]=np.c_[x['feat'],x['uv'],x['group'],x['radius']]
    weights=[];uniforms=dict(u_num_verts=nv,u_width=meta['net']['width'],u_coarse=meta['net']['coarse'])
    for i,mod in enumerate((net.geo[0],net.geo[2],net.geo[4]),1):
        for k,p in [('w',mod.weight),('b',mod.bias)]:
            uniforms['u_off_'+k+str(i)]=sum(a.size for a in weights)
            weights.append(p.detach().numpy().ravel())
    grid=data['net']['geo_low' if hasattr(net,'geo_low') else 'low']
    buffers=[ctx.buffer(a.tobytes()) for a in (grid,buf,np.concatenate(weights))]+[ctx.buffer(reserve=nv*16)]
    for i,b in enumerate(buffers):b.bind_to_storage_buffer(i)
    start=disp_src.index("    d = rad * tanh(d);")
    end=disp_src.index("    out_delta[gid]",start)
    patched_src=disp_src
    disp_src=disp_src[:start]+"""    float len = length(d);
    if (rad <= 0.0) d = vec3(0.0);
    else if (len > rad && len > 1e-8) d *= (rad / len);
"""+disp_src[end:]
    for name,src in [('reported',disp_src),('corrected',patched_src)]:
        s=ctx.compute_shader(src)
        for k,v in uniforms.items():s[k].value=int(v)
        s.run((nv+127)//128,1,1);ctx.memory_barrier();ctx.finish()
        out=np.frombuffer(buffers[-1].read(),'f4').reshape(-1,4)[:,:3].copy()
        e=abs(out-ref)
        print(name,'MAE',float(e.mean()),'max',float(e.max()),'reference mean abs',float(abs(ref).mean()))
        if name=='corrected':
            assert np.allclose(out,ref,rtol=1e-4,atol=2e-6)
            actual=M.limit_motion(x['pos'],x['pos']+out,x['faces'])[0]
            target=M.limit_motion(x['pos'],x['pos']+ref,x['faces'])[0]
            print('positions after same guard max abs',float(np.max(abs(actual-target))))
    ctx.release()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--lib',type=Path)
    a=p.parse_args()
    import ast
    src=Path(M.__file__).with_name("shader14.py").read_text(encoding="utf8")
    node=next(x for x in ast.parse(src).body if isinstance(x,ast.Assign) and getattr(x.targets[0],"id",None)=="DISP_CS")
    check(a,ast.literal_eval(node.value))
