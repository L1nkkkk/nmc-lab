"""Standalone decoder check and independently measured, paired visual audit."""
from common16 import *
import bundle16 as B
import view15 as V
import render14 as R
import views16 as views
import runtime_eval13 as H
from PIL import Image
import argparse, time

def renderer(w,h,device):
    old=R.PR.PBR_FRAG
    key='cross(Ngeom, T) * v_tan.w'
    require(old.count(key)==1,'unexpected TBN shader')
    R.PR.PBR_FRAG=old.replace(key,'cross(Ngeom, T) * (v_tan.w < 0.0 ? -1.0 : 1.0)')
    try:ren=V.make_renderer(w,h)
    finally:R.PR.PBR_FRAG=old
    gpu=ren.ctx.info['GL_RENDERER']
    if device=='cuda':
        require('5060 ti' in gpu.lower() and 'nvidia' in gpu.lower(),'wrong OpenGL device '+gpu)
    return ren

def upload(ren,sc,cap):
    if cap:
        # Linux software-renderer memory bound. Never enabled on the GPU path.
        decode=sc.decode_image_rgba
        def reduced(k):
            img=Image.fromarray(decode(k))
            img.thumbnail((cap,cap),Image.Resampling.BOX)
            return np.asarray(img)
        sc.decode_image_rgba=reduced
    try:return R.upload(ren,sc)
    finally:
        if cap:sc.decode_image_rgba=decode

def albedo(a,b):
    mask=(a[...,3]>0)&(b[...,3]>0)
    require(mask.any(),'empty color pass')
    return float(np.abs(a[mask,:3].astype('f4')-b[mask,:3]).mean(dtype='f8'))

def quality(rows,poses,lost,ratio):
    require(rows and poses and lost>=0 and ratio>0,'unmeasured quality')
    C.js([rows,poses,lost,ratio])
    views.check_rows(rows)
    geo=(lost==0 and all(q['reversed']==0 and q['degenerate']==0 and q['p99']<=1000 and q['angle']<=5 for q in poses))
    mat=(np.mean([q['psnr_db'] for q in rows])>=32 and all(q['iou']>=.99 and q['psnr_db']>=28
        and q['roi_db']>=28 and q['edge_corr']>=.90 and .9<=q['sharp_ratio']<=1.1
        and q['albedo_mae_u8']<=3 for q in rows))
    strict=(geo and mat and all(q['p99']<=500 and q['angle']<4 for q in poses)
            and all(q['roi_db']>=32 for q in rows))
    return dict(geometry=bool(geo),appearance=bool(mat),precheck=bool(geo and mat),
                strict_any_base=bool(strict),strict_le10=bool(strict and ratio<=.10))

def inspect(path,lib,device,out,ready=None,formal=False,cap=0,reps=0,camera_audit=False):
    # In source-free mode the process takes no GLB, stage path or checkpoint.
    require(not camera_audit or (ready is not None and not formal and device=='cpu' and reps==0),
            'camera audit requires CPU, reference and no timings')
    full_views=formal or camera_audit
    require(not cap or (device=='cpu' and not full_views),'preview cap forbidden')
    require(not formal or (ready is not None and device=='cuda' and reps>=20),'incomplete formal evaluation')
    out.mkdir(parents=True,exist_ok=True)
    mo=M.library(lib)
    width,height=views.SIZE if full_views else (384,256)
    ren=renderer(width,height,device)
    start=time.perf_counter()
    with B.decode(path,mo,device) as (rec,flat,net,no_frames,dec,info):
        if device=='cuda':torch.cuda.synchronize()
        unpack_s=time.perf_counter()-start
        meta=info['meta'];exp=meta['experiment'];name=rec.name
        pos=GS.evaluate_posed_primitives(rec,views.POSE)
        ref={};poses=[];gate=None
        if ready:
            src=GS.load_glb_scene(name,check_source(ready,name))
            require(src.file_sha256==meta['bank']['input'],'wrong reference')
            poses=S.pose_metrics(src,rec,flat,[.25,.65,.85] if full_views else [.25],100000 if full_views else 4096)
            # Regenerate the protection decision from the known input. Compare the exact
            # Q16 carrier arrays. Do not inherit lost=0 from any previous report.
            from stage16 import protected
            if exp['ratio']==1.:
                d,_,_,components=S.simplify(src,mo,1.,0,False,False)
            else:
                _,d,_,_,components=protected(src,mo,exp['ratio'],exp['level'])
            source_F=sum(len(p.faces) for p in M.parts(src))
            actual=sum(r['base_F'] for r in components)/source_F
            lost=sum(r['lost'] for r in components)
            require(info['carrier_sha']==digest_arrays(**C.thaw(d)),'carrier differs from source audit')
            gt=GS.evaluate_posed_primitives(src,views.POSE)
            plan=views.plan(name,gt)
            cfg0,owned=upload(ren,src,cap)
            for key,(cam,light) in plan.items():
                ref[key]=[R.frame(ren,gt,cfg0,src.materials,cam,light,channel) for channel in ('pbr','color')]
            for tex in owned:tex.release()
            del src,cfg0,owned,gt
        else:
            plan={'front_full':views.plan(name,pos)['front_full']}
        start=time.perf_counter()
        cfg,owned=upload(ren,rec,cap) if dec is None else H.upload_ns13_gpu_materials(ren,rec,dec)
        off={s:dict(m) for s,m in cfg.items()}
        grid_B=0
        if net:
            require(all(c['t0'] is not None for c in cfg.values()),'layer would be inherited across slots')
            tex,grid_B=V.bind(ren,cfg,net,meta)
            owned.append(tex)
        ren.ctx.finish()
        material_s=time.perf_counter()-start
        frames=[];changed=None;timing=None
        for key,(cam,light) in plan.items():
            rgb=R.frame(ren,pos,cfg,rec.materials,cam,light,'pbr')
            require(np.count_nonzero(rgb[:,:,3])>100,'empty PBR image')
            if key=='front_full':
                fingerprint=digest_arrays(rgb=rgb)
                if net is not None or no_frames is not None:
                    ren.prog['nsc15_layer'].value=-1
                    p=pos if net else GS.evaluate_posed_primitives(no_frames,views.POSE)
                    baseline=R.frame(ren,p,off,rec.materials,cam,light,'pbr')
                    changed=int(np.any(rgb[:,:,:3]!=baseline[:,:,:3],axis=2).sum())
                    require(changed>0,'no visible residual or frame effect')
                if reps:timing=V.draw_timing(ren,pos,cfg,rec.materials,cam,light,reps)
            if ready:
                color=R.frame(ren,pos,cfg,rec.materials,cam,light,'color')
                a,b=ref.pop(key)
                box=R.crop_box(a);i,j,k,l=box
                roi=R.metrics(a[j:l,i:k],rgb[j:l,i:k])
                shared=views.counts(a,rgb)
                roi_shared=views.counts(a[j:l,i:k],rgb[j:l,i:k])
                frames.append(dict(view=key,box=box,light=light,eye=cam[0].tolist(),target=cam[1].tolist(),
                                   fov=cam[2],albedo_mae_u8=albedo(b,color),roi_db=roi['psnr_db'],
                                   roi_valid=roi['valid'],roi_shared_px=roi_shared['shared_px'],
                                   roi_shared_fraction=roi_shared['shared_fraction'],**shared,**R.metrics(a,rgb)))
                save(out/'view-diagnostics.json',dict(protocol=views.PROTOCOL,asset=name,size=[width,height],
                     expected=list(views.keys(name)),views=frames))
                for tag,img in [('ref',a),('decoded',rgb)]:
                    Image.fromarray(img[j:l,i:k]).save(out/(key+'-'+tag+'-roi.png'))
                    if formal:Image.fromarray(img).save(out/(key+'-'+tag+'.png'))
        if ready:
            views.check_rows(frames,name)
            result=quality(frames,poses,lost,actual) if full_views else None
            gate=result if formal else None
            if camera_audit:info.update(camera_quality=result)
            info.update(lost=lost,source_F=source_F,base_ratio=actual)
        for tex in owned:tex.release()
        info.pop('meta')
        info.update(asset=name,mode=exp['variant'],hybrid=dec is not None,device=device,
            gpu=ren.ctx.info['GL_RENDERER'],size=[width,height],preview_cap=cap,formal=formal,
            protocol=views.PROTOCOL,camera_audit=camera_audit,
            unpack_and_decode_s=unpack_s,material_decode_plus_upload_s=material_s,warm_draw=timing,
            grid_B=grid_B,changed_pixels=changed,front_sha=fingerprint,poses=poses,views=frames,gate=gate)
        save(out/'verified.json',info)
        print('verified',name,info['mode'],info['archive_B'],changed,flush=True)
    ren.ctx.release()
    return info

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('file','lib','out','ready'):p.add_argument('--'+k,type=Path,required=k!='ready')
    p.add_argument('--device',choices=('cpu','cuda'),required=True)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--formal',action='store_true')
    mode.add_argument('--camera-audit',action='store_true',help='CPU, native materials, 4K, all views and poses. Never issues a GPU gate.')
    p.add_argument('--cap',type=int,default=0);p.add_argument('--reps',type=int,default=0)
    a=p.parse_args()
    inspect(a.file,a.lib,a.device,a.out,a.ready,a.formal,a.cap,a.reps,a.camera_audit)
