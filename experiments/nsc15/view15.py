"""PBR evaluation using frozen NSC14 cameras. Material-only is full PBR, not just base color."""
import argparse,os,gc,time
from surface15 import *
import trial15 as trial
import render14 as R
from PIL import Image

class Bind:
    def __init__(self,tex,ren,layer):
        self.tex,self.ren,self.layer=tex,ren,layer
    def use(self,location):
        self.ren.prog['nsc15_layer'].value=self.layer
        self.tex.use(location=location)

def make_renderer(w,h):
    glsl=R.PR.PBR_FRAG
    key='vec2 txy = (nxy * 2.0 - 1.0) * u_norm_scale;'
    assert key in glsl
    shader=glsl.replace('out vec4 fragColor;',"""layout(binding=6) uniform sampler2DArray nsc15_tex;
uniform int nsc15_layer;
uniform int nsc15_cond;
out vec4 fragColor;""")
    R.PR.PBR_FRAG=shader.replace(key,key+"""
        if(nsc15_layer>=0){
            vec4 v=texture(nsc15_tex, vec3(v_uv, float(nsc15_layer)));
            float s = nsc15_cond == 0 ? 1.0 : (v_tan.w < 0.0 ? -1.0 : 1.0);
            txy = clamp(txy + .45 * tanh(v.xy + s*v.zw), vec2(-1.), vec2(1.));
        }""")
    try:ren=R.renderer(w,h)
    finally:R.PR.PBR_FRAG=glsl
    ren.prog['nsc15_layer'].value=-1
    ren.prog['nsc15_cond'].value=0
    return ren

def bind(ren,cfg,net,meta):
    with torch.no_grad():
        # Decoder weights are FP16 on disk, residual grid is signed int8 pre-interpolation.
        grid=net.mat(net.grid).cpu().numpy().astype('f4')
    ng,r,_,_=grid.shape
    tex=ren.ctx.texture_array((r,r,ng),4,grid.tobytes(),dtype='f4')
    tex.filter=(R.gl.LINEAR,R.gl.LINEAR)
    tex.repeat_x=tex.repeat_y=True
    tex.use(location=6)
    ren.prog['nsc15_cond'].value=int(meta['experiment']['variant'] in trial.COND)
    for i,slot in cfg.items():slot['t0']=Bind(slot['t0'],ren,meta['mapping'][i])
    return tex,grid.nbytes

def quant_frames(sc,rec):
    # Only legal for matching original topology. Count separately from the old stream.
    from frame_probe import enc,dec
    R.PR._perspective=sys.modules['frame_probe'].original_perspective
    data={};parts=[]
    for j,(a,b) in enumerate(zip(M.parts(sc),M.parts(rec))):
        ix=np.unique(a.faces)
        assert np.array_equal(np.sort(ix[b.faces],1),np.sort(a.faces,1))
        data[str(j)]=enc(a.normals[ix])
    blob=C.freeze(data);raw=C.thaw(blob)
    for j,b in enumerate(M.parts(rec)):
        n=dec(raw[str(j)])
        parts.append(replace(b,normals=n,tangents=GS._compute_fallback_tangents(b.pos,n,b.uv0,b.faces)))
    return regroup(rec,parts),blob

def draw_timing(ren,posed,cfg,mats,cam,light,reps):
    """GPU time elapsed around warmed draws. Buffer creation, readback and skinning excluded."""
    gpu=ren.build_gpu_prims(posed)
    fbo=ren.fbo
    class DrawFinished(Exception):pass
    class NoReadback:
        def __getattr__(self,key):return getattr(fbo,key)
        def read(self,*args,**kw):raise DrawFinished
    def draw():
        try:ren.render_frame(posed,gpu,cfg,mats,*cam,light_preset=light)
        except DrawFinished:return
        raise RuntimeError('Unexpected framebuffer readback path')
    try:
        ren.prog['u_debug'].value=0
        ren.fbo=NoReadback()
        for i in range(8):draw()
        ren.ctx.finish()
        queries=[]
        for i in range(reps):
            q=ren.ctx.query(time=True)
            with q:draw()
            queries.append(q)
        ren.ctx.finish()
        t=np.array([q.elapsed for q in queries])/1e6
        gl=ren.ctx.info['GL_RENDERER']
        if np.any(t<=0) or np.any(t>=4294.967) or ren.ctx.error!='GL_NO_ERROR':
            raise RuntimeError('Invalid GL timer query')
        return dict(renderer=gl,scope='warm_pbr_draw_only',warmup=8,reps=reps,
                    p50_ms=float(np.median(t)),p95_ms=float(np.percentile(t,95)),
                    uploaded_vertex_index_B=sum(v.size+i.size for v,i,_ in gpu),raw_ms=t.tolist())
    finally:
        ren.fbo=fbo
        for v,i,vao in gpu:vao.release();v.release();i.release()

def eval_views(a):
    mo=M.library(a.lib);out=a.out;out.mkdir(parents=True,exist_ok=True)
    src=GS.load_glb_scene(a.glb.stem,a.glb)
    ren=make_renderer(a.width,a.height)
    print(ren.ctx.info['GL_RENDERER'],flush=True)
    start=time.perf_counter()
    gt=GS.evaluate_posed_primitives(src,a.pose)
    cams=R.cameras(src.name,gt)
    default=list(R.NEAR.get(src.name.removesuffix('-4K'),{})) or ['arm_closeup','leg_wing_closeup','back_3q']
    views=a.views or ['front_full',*default]
    def frame(k,posed,cfg,mats,channel='pbr'):
        light='grazing_rim' if k in ('plate','horn','leg_wing_closeup') else 'key_fill'
        return R.frame(ren,posed,cfg,mats,cams[k],light,channel)
    ref,orig=R.upload(ren,src)
    preds=[];owned=[];bank=None;grid_B=0;extra=0
    path=a.archive
    if path.suffix=='.n15':
        rec,flat,net,meta,stats=trial.decode(path,mo,a.device)
        if src.file_sha256!=meta['bank']['input']:raise ValueError('GLB hash differs')
        bank=attach(rec,path.parent/(path.parent/'bank.txt').read_text(encoding='utf8'),meta['bank'])
        cfg,owned=R.upload(ren,rec)
        if net is not None:
            extra_tex,grid_B=bind(ren,cfg,net,meta)
            owned.append(extra_tex)
        preds=[('pbr',rec,cfg)]
        if a.isolate:
            preds.extend([('geo_only',rec,ref),('material_pbr',src,cfg)])
            preds.append(('off',trial.decode(path,mo,a.device,True)[0],cfg))
    elif path.suffix=='.n14':
        info=json.loads((path.parent/'run.json').read_text(encoding='utf-8-sig'))
        if info['input_sha256']!=src.file_sha256:raise ValueError('NSC14 source mismatch')
        rec,maps,mapping,aux,stats=C.decode(path,mo,a.device,level=2)
        cfg,owned=R.upload(ren,rec,maps,mapping,aux)
        preds=[('pbr',rec,cfg),('geo_only',rec,ref),('material_pbr',src,cfg)]
        if stats['mode']=='full':
            q,blob=quant_frames(src,rec)
            (out/'oct8.segment').write_bytes(blob);extra=len(blob)
            preds.extend([('oct8_decoded',q,cfg),('oct8_source',q,ref)])
        if stats['mode'] not in ('full','flat'):
            preds.append(('off',C.decode(path,mo,a.device,2,True,False)[0],cfg))
    elif path.suffix=='.ns13':
        import container13,runtime_eval13 as old
        data=container13.load_ns13(path)
        rec=old._decode_scene_asset_from_ns13(data,mo)
        if rec.name!=src.name:raise ValueError('NSC13 asset name mismatch')
        cfg,owned=old.upload_ns13_gpu_materials(ren,rec,data)
        preds=[('pbr',rec,cfg),('material_pbr',src,cfg)]
    else:raise ValueError(path)
    rows=[];boxes={};labels=[];timings=[]
    def time_draw(label,k,posed,mat,materials):
        if not a.reps:return
        light='grazing_rim' if k in ('plate','horn','leg_wing_closeup') else 'key_fill'
        try:obs=draw_timing(ren,posed,mat,materials,cams[k],light,a.reps)
        except Exception as e:obs={'error':str(e)}
        timings.append(dict(variant=label,view=k,width=a.width,height=a.height,**obs))
    for k in views:
        time_draw('ref',k,gt,ref,src.materials)
        refpic=frame(k,gt,ref,src.materials)
        box=R.crop_box(refpic);boxes[k]=list(map(int,box))
        R.save(out/f'{k}-ref.png',refpic)
        if a.isolate:
            for channel in ('color','clay'):R.save(out/f'{k}-ref-{channel}.png',frame(k,gt,ref,src.materials,channel))
    for tag,sc,mat in preds:
        pose=GS.evaluate_posed_primitives(sc,a.pose)
        labels.append(tag)
        for k in views:
            if tag=='pbr':time_draw('pbr',k,pose,mat,sc.materials)
            for channel in (['pbr','color','clay'] if a.isolate and tag=='pbr' else ['pbr']):
                label=tag if channel=='pbr' else channel
                ext='' if channel=='pbr' else '-'+channel
                with Image.open(out/f'{k}-ref{ext}.png') as f:y=np.asarray(f)
                if mat is ref:ren.prog['nsc15_layer'].value=-1
                z=frame(k,pose,mat,sc.materials,channel)
                l,t,r,b=boxes[k]
                gt_roi=y[t:b,l:r];rec_roi=z[t:b,l:r]
                full=R.metrics(y,z);roi=R.metrics(gt_roi,rec_roi)
                row=dict(variant=label,view=k,width=a.width,height=a.height,pose=a.pose,
                         grid_working_B=grid_B,oct8_extra_B=extra if tag.startswith('oct8') else 0,
                         x=l,y=t,**full,**{'roi_'+key:v for key,v in roi.items()})
                rows.append(row)
                print(label,k,round(roi['psnr_db'],3),round(roi['edge_corr'],3),flush=True)
                if label=='pbr' or a.keep_all:R.save(out/f'{k}-{label}.png',z)
                R.save(out/f'{k}-{label}-roi.png',rec_roi)
                R.save(out/f'{k}-ref{ext}-roi.png',gt_roi)
                if label=='pbr':
                    err=np.abs(gt_roi[:,:,:3].astype('i2')-rec_roi[:,:,:3])
                    R.save(out/f'{k}-err4.png',np.minimum(255,4*err).astype('u1'))
    if timings:E.writer(out/'warm_draw.csv',timings)
    E.writer(out/'views.csv',rows)
    (out/'render.json').write_bytes(C.js(dict(source=src.file_sha256,archive_sha=sha(path),
         windows=boxes,labels=labels,gl=ren.ctx.info['GL_RENDERER'],wall_s=time.perf_counter()-start)))
    for tex in orig+owned:tex.release()
    if bank:bank.close()
    ren.release()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('archive','glb','lib','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--width',type=int,default=3840);p.add_argument('--height',type=int,default=2160)
    p.add_argument('--pose',type=float,default=.25)
    p.add_argument('--views',nargs='+');p.add_argument('--isolate',action='store_true')
    p.add_argument('--reps',type=int,default=0)
    p.add_argument('--keep-all',action='store_true')
    eval_views(p.parse_args())
