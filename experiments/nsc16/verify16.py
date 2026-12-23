"""Standalone decoder check and independently measured, paired visual audit."""
from common16 import *
import bundle16 as B
import view15 as V
import render14 as R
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
    require(all(q['valid'] and q['roi_valid'] and q['albedo_mae_u8']>=0 for q in rows),'invalid view')
    geo=(lost==0 and all(q['reversed']==0 and q['degenerate']==0 and q['p99']<=1000 and q['angle']<=5 for q in poses))
    mat=(np.mean([q['psnr_db'] for q in rows])>=32 and all(q['iou']>=.99 and q['psnr_db']>=28
        and q['roi_db']>=28 and q['edge_corr']>=.90 and .9<=q['sharp_ratio']<=1.1
        and q['albedo_mae_u8']<=3 for q in rows))
    strict=(geo and mat and all(q['p99']<=500 and q['angle']<4 for q in poses)
            and all(q['roi_db']>=32 for q in rows))
    return dict(geometry=bool(geo),appearance=bool(mat),precheck=bool(geo and mat),
                strict_any_base=bool(strict),strict_le10=bool(strict and ratio<=.10))

def inspect(path,lib,device,out,ready=None,formal=False,cap=0,reps=0):
    # In source-free mode the process takes no GLB, stage path or checkpoint.
    require(not cap or (device=='cpu' and not formal),'preview cap forbidden')
    require(not formal or (ready is not None and device=='cuda' and reps>=20),'incomplete formal evaluation')
    out.mkdir(parents=True,exist_ok=True)
    mo=M.library(lib)
    width,height=(3840,2160) if formal else (384,256)
    ren=renderer(width,height,device)
    start=time.perf_counter()
    with B.decode(path,mo,device) as (rec,flat,net,no_frames,dec,info):
        if device=='cuda':torch.cuda.synchronize()
        unpack_s=time.perf_counter()-start
        meta=info['meta'];exp=meta['experiment'];name=rec.name
        pos=GS.evaluate_posed_primitives(rec,.25)
        ref={};poses=[];gate=None
        if ready:
            src=GS.load_glb_scene(name,check_source(ready,name))
            require(src.file_sha256==meta['bank']['input'],'wrong reference')
            poses=S.pose_metrics(src,rec,flat,[.25,.65,.85] if formal else [.25],100000 if formal else 4096)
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
            gt=GS.evaluate_posed_primitives(src,.25)
            cams=R.cameras(name,gt)
            near=list(R.NEAR.get(name.removesuffix('-4K'),{})) or ['arm_closeup','leg_wing_closeup']
            views=['front_full',*near,'back_3q'] if formal else ['front_full',near[0]]
            cfg0,owned=upload(ren,src,cap)
            for key in views:
                light='grazing_rim' if key in ('horn','plate','leg_wing_closeup','back_3q') else 'key_fill'
                ref[key]=[R.frame(ren,gt,cfg0,src.materials,cams[key],light,channel) for channel in ('pbr','color')]
            for tex in owned:tex.release()
            del src,cfg0,owned,gt
        else:
            cams=R.cameras(name,pos);views=['front_full']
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
        for key in views:
            light='grazing_rim' if key in ('horn','plate','leg_wing_closeup','back_3q') else 'key_fill'
            rgb=R.frame(ren,pos,cfg,rec.materials,cams[key],light,'pbr')
            require(np.count_nonzero(rgb[:,:,3])>100,'empty PBR image')
            if key=='front_full':
                fingerprint=digest_arrays(rgb=rgb)
                if net is not None or no_frames is not None:
                    ren.prog['nsc15_layer'].value=-1
                    p=pos if net else GS.evaluate_posed_primitives(no_frames,.25)
                    baseline=R.frame(ren,p,off,rec.materials,cams[key],light,'pbr')
                    changed=int(np.any(rgb[:,:,:3]!=baseline[:,:,:3],axis=2).sum())
                    require(changed>0,'no visible residual or frame effect')
                if reps:timing=V.draw_timing(ren,pos,cfg,rec.materials,cams[key],light,reps)
            if ready:
                color=R.frame(ren,pos,cfg,rec.materials,cams[key],light,'color')
                a,b=ref.pop(key)
                box=R.crop_box(a);i,j,k,l=box
                roi=R.metrics(a[j:l,i:k],rgb[j:l,i:k])
                frames.append(dict(view=key,box=box,albedo_mae_u8=albedo(b,color),roi_db=roi['psnr_db'],
                                   roi_valid=roi['valid'],**R.metrics(a,rgb)))
                for tag,img in [('ref',a),('decoded',rgb)]:
                    Image.fromarray(img[j:l,i:k]).save(out/(key+'-'+tag+'-roi.png'))
                    if formal:Image.fromarray(img).save(out/(key+'-'+tag+'.png'))
        if ready:
            gate=quality(frames,poses,lost,actual) if formal else None
            info.update(lost=lost,source_F=source_F,base_ratio=actual)
        for tex in owned:tex.release()
        info.pop('meta')
        info.update(asset=name,mode=exp['variant'],hybrid=dec is not None,device=device,
            gpu=ren.ctx.info['GL_RENDERER'],size=[width,height],preview_cap=cap,formal=formal,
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
    p.add_argument('--formal',action='store_true')
    p.add_argument('--cap',type=int,default=0);p.add_argument('--reps',type=int,default=0)
    a=p.parse_args()
    inspect(a.file,a.lib,a.device,a.out,a.ready,a.formal,a.cap,a.reps)
