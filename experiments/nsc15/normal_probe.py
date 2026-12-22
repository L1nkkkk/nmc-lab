"""Real octahedral two-byte normal supplement, both full topology and 1:16 disp8."""
from frame_probe import *
import train14 as T
from PIL import Image
import io, base64

def variants(sc,mo,frac):
    org=M.parts(sc)
    base_stream=C.freeze(M.encode_base(sc,mo,frac))
    base=M.decode_base(C.thaw(base_stream),mo)
    normals={}
    for j,(hi,b) in enumerate(zip(org,base)):
        ids=np.unique(M.simplify(hi,mo,frac))
        assert len(ids)==len(b.pos)
        assert np.max(abs(hi.pos[ids]-b.pos))<max(1e-6,np.max(np.ptp(hi.pos,axis=0))/64000)
        normals[str(j)]=enc(hi.normals[ids])
    n_stream=C.freeze(normals)
    levels=2 if frac<1 else 0
    ref,x=M.carrier(base,[0]*len(sc.materials),levels)
    d_stream=b''
    if levels:
        d_stream=C.qdisp(base,ref,T.teacher(sc,ref,x))
    # Reconstruct using only the three encoded streams for the geometry and frame.
    base=M.decode_base(C.thaw(base_stream),mo)
    ref,x=M.carrier(base,[0]*len(sc.materials),levels)
    pos=x['pos']
    if levels:
        d=C.explicit(base,ref,C.thaw(d_stream))
        pos,rev,damp=M.limit_motion(pos,pos+x['radius']*d,x['faces'])
        print('raw flipped, damped',rev,damp,flush=True)
    default=M.deform(ref,pos)
    packed=C.thaw(n_stream);changed=[]
    for i,(b,p) in enumerate(zip(base,default)):
        n=dec(packed[str(i)])
        # Reuse the exact same edge order and midpoint rule, without touching the real UV1.
        if levels:
            n=M.normalize(M.refine(replace(b,uv1=n),levels)[0].uv1)
        t=GS._compute_fallback_tangents(p.pos,n,p.uv0,p.faces)
        changed.append(replace(p,normals=n,tangents=t))
    def scene(prims):
        groups=[[] for _ in sc.primitives]
        for p in prims:groups[p.mesh_id].append(p)
        return replace(sc,primitives=groups)
    name='disp8' if levels else 'full'
    dct={}
    for k,group,extra in [('recalc',default,0),('oct8_N',changed,len(n_stream))]:
        meta=dict(base_B=len(base_stream),disp_B=len(d_stream),N_B=extra,base_faces=sum(len(p.faces) for p in base),draw_faces=len(x['faces']))
        dct[name+'_'+k]=(scene(group),meta)
        print(name,k,meta,flush=True)
    return dct

def sample_image(imgs,max_bytes):
    # All five samples are native lossless pixels from a single GT-selected window.
    rgb=imgs['gt'][:,:,:3]
    for size in (224,192,160,144,128,112,96,80,64):
        def score(t,l):
            crop=rgb[t:t+size,l:l+size,1].astype('i2')
            return abs(np.diff(crop,axis=1)).sum()
        points=range(0,1025-size,32)
        _,t,l=max((score(t,l),t,l) for t in points for l in points)
        pics=[]
        for k,x in imgs.items():
            arr=x[t:t+size,l:l+size,:3]
            b=io.BytesIO()
            Image.fromarray(arr).save(b,'WEBP',lossless=True,method=6)
            assert np.array_equal(np.asarray(Image.open(io.BytesIO(b.getvalue()))),arr)
            pics.append((k,base64.b64encode(b.getvalue()).decode('ascii')))
        if sum(len(x) for k,x in pics)<max_bytes:break
    else:return
    page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Whirlwind 4K · 顶点法线对照</title>
<style>body{background:#101923;color:#e7eff4;font:16px/1.65 system-ui;margin:4vw}h1{font-size:1.55em}p{color:#b8d1dd}section{display:flex;gap:16px;flex-wrap:wrap}figure{margin:0}label{padding:5px 11px;background:#2f4758}input{margin:20px 6px 20px 12px}img{display:block;image-rendering:pixelated}#z:checked~section img{width:WIDTHpx}figcaption{margin:5px 0 14px;font-size:14px}</style>
<h1>Whirlwind　关节特写 · 顶点法线对照</h1>
<p>全部使用原始 PBR 贴图。上方保留原拓扑，下方以 6.25% 基模细分两级并叠加显式位移。原图为 3840 × 2160，以下是同一局部的无损原像素，按参考图的绿色通道水平梯度选取。<br>示例位置为 XY，窗口 SIZE × SIZE。放大时保留像素边缘。</p>
<input type="radio" id="one" name="zoom"><label for="one">1∶1</label>
<input type="radio" id="z" name="zoom" checked><label for="z">2∶1</label><section>""".replace('WIDTH',str(size*2)).replace('SIZE',str(size)).replace('XY',str((l+1408,t)))
    labels=['原始网格','全拓扑 · 重算法线','全拓扑 · 量化法线','细分 · 重算法线','细分 · 插值量化法线']
    for i,((k,data),label) in enumerate(zip(pics,labels)):
        if i==3:page+='</section><section>'
        page+=f'<figure><img src="data:image/webp;base64,{data}" alt="{k}"><figcaption>{label}</figcaption></figure>'
    page+='</section><p>本页独立检查法线处理。未读取本地神经权重，图中没有使用神经材质。PSNR 和边缘相关性在完整 1024² 窗口上测量。</p></html>'
    Path('joint.html').write_text(page,encoding='utf8')
    print('lossless example',size,t,l,len(page.encode()),flush=True)

def run(args):
    mo=M.library(args.lib)
    sc=GS.load_glb_scene(args.glb.stem,args.glb)
    scenes={'gt':(sc,{})}
    for frac in (1,1/16):scenes.update(variants(sc,mo,frac))
    views={'joint':(1408,0),'macro':(0,946),'plate':(281,757)}
    posed={k:GS.evaluate_posed_primitives(x,.25) for k,(x,info) in scenes.items()}
    ref=posed['gt'];cams=R.cameras(args.glb.stem,ref)
    ren=R.renderer(1024,1024);default=ren.fbo
    print(ren.ctx.info['GL_RENDERER'],flush=True)
    targets={(v,m):Crop(ren,*views[v]) for m in posed for v in views}
    order=sorted(range(len(ref)),key=lambda j:sc.materials[ref[j]['material_id']].alpha_mode=='BLEND')
    for j in order:
        mi=ref[j]['material_id']
        sc1=replace(sc,materials=[sc.materials[mi]])
        cfg,owned=R.upload(ren,sc1)
        for k,ps in posed.items():
            assert ps[j]['key']==ref[j]['key']
            for v in views:
                ren.fbo=targets[v,k]
                R.frame(ren,[ps[j]],cfg,sc.materials,cams[v],'grazing_rim' if v=='plate' else 'key_fill','pbr')
        ren.ctx.finish()
        for t in owned:t.release()
        del cfg,owned,sc1
        gc.collect()
        print('slot',mi,flush=True)
    ren.fbo=default
    rows=[]
    for v in views:
        imgs={k:targets[v,k].finish() for k in posed}
        for k in posed:
            if k=='gt':continue
            row=dict(view=v,mode=k,**scenes[k][1],**R.metrics(imgs['gt'],imgs[k]))
            rows.append(row);print(v,k,round(row['psnr_db'],3),round(row['edge_corr'],3),flush=True)
        if v=='joint':sample_image(imgs,args.limit)
    R.writer(Path('normals.csv'),rows)
    ren.release()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--glb',type=Path,required=True);p.add_argument('--lib',type=Path)
    p.add_argument('--limit',type=int,default=49000)
    run(p.parse_args())
