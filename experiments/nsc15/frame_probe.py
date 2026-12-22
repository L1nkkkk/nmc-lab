"""NSC14 full-topology control. Every arm uses the same ORIGINAL PBR maps.
Point PYTHONPATH at experiments/nsc14. This does not require trained weights.
"""
from pathlib import Path
import argparse,csv,gc
from dataclasses import replace
import numpy as np
import mesh14 as M, codec14 as C, render14 as R
from mesh14 import GS
class Crop:
    def __init__(self,ren,l,t):
        self.ctx=ren.ctx
        self.f=self.ctx.simple_framebuffer((1024,1024),components=4)
        self.f.clear(.06,.07,.09,0)
        self.viewport=(-l,t+1024-2160,3840,2160)
        self.blank=blank
    def use(self):
        self.f.use()
        self.ctx.viewport=self.viewport
    def clear(self,*args):pass
    def read(self,components):return self.blank
    def finish(self):
        pix=np.frombuffer(self.f.read(components=4),np.uint8).reshape(1024,1024,4)[::-1].copy()
        self.f.release()
        return pix
blank=bytes(1024*1024*4)
original_perspective=R.PR._perspective
R.PR._perspective=lambda f,aspect,n,b:original_perspective(f,3840/2160,n,b)
def sign(x):return np.where(x>=0,1.,-1.).astype('f4')
def fold(x):return (1-abs(x[:,::-1]))*sign(x)
def enc(x):
    a=x/np.maximum(1e-12,np.sum(abs(x),axis=1,keepdims=True))
    return np.rint(np.where(a[:,2:3]<0,fold(a[:,:2]),a[:,:2])*127).astype('i1')
def dec(q):
    a=q.astype('f4')/127
    z=1-abs(a).sum(1,keepdims=True)
    return M.normalize(np.c_[np.where(z<0,fold(a),a),z])
def read_adjunct(base,blob):
    aux=C.thaw(blob)
    out=[]
    for i,b in enumerate(base):
        q=aux[str(i)]
        n=dec(q[:,:2]); t=dec(q[:,2:4])
        t=M.normalize(t-n*(t*n).sum(1,keepdims=True))
        out.append(replace(b,normals=n,tangents=np.c_[t,q[:,4].astype('f4')]))
    return out
def setup(sc,mo):
    enc_base=C.freeze(M.encode_base(sc,mo,1))
    base=M.decode_base(C.thaw(enc_base),mo)
    orig=M.parts(sc)
    regen=[]; normal_only=[]; copied=[];extra={}
    for i,(b,p) in enumerate(zip(base,orig)):
        ids=np.unique(p.faces)
        assert len(ids)==len(b.pos)
        assert np.max(abs(p.pos[ids]-b.pos))<max(1e-6,np.max(np.ptp(p.pos,axis=0))/64000)
        assert np.array_equal(np.sort(ids[b.faces],axis=1),np.sort(p.faces,axis=1))
        n=p.normals[ids]; t=p.tangents[ids]
        regen.append(M.build(b,b.pos))
        normal_only.append(replace(b,normals=n,tangents=GS._compute_fallback_tangents(b.pos,n,b.uv0,b.faces)))
        copied.append(replace(b,normals=n,tangents=t))
        extra[str(i)]=np.c_[enc(n),enc(t[:,:3]),sign(t[:,3:4]).astype('i1')]
    blob=C.freeze(extra)
    compressed=read_adjunct(base,blob)
    def scene(pr):
        res=[[] for _ in sc.primitives]
        for p in pr:res[p.mesh_id].append(p)
        return replace(sc,primitives=res)
    print('base',len(enc_base),'extra',len(blob),'source',sc.file_sha256,flush=True)
    return dict(gt=sc,recomputed=scene(regen),original_N=scene(normal_only),original_TBN=scene(copied),oct8_TBN=scene(compressed)),len(enc_base),len(blob)
def main(args):
    mo=M.library(args.lib)
    sc=GS.load_glb_scene(args.glb.stem,args.glb)
    scenes,nb,na=setup(sc,mo)
    views={'joint':(1408,0),'macro':(0,946),'plate':(281,757)}
    posed={k:GS.evaluate_posed_primitives(x,.25) for k,x in scenes.items()}
    ref=posed['gt']
    cams=R.cameras(args.glb.stem,ref)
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
                light='grazing_rim' if v=='plate' else 'key_fill'
                R.frame(ren,[ps[j]],cfg,sc.materials,cams[v],light,'pbr')
        ren.ctx.finish()
        for t in owned:t.release()
        del cfg,owned,sc1
        gc.collect()
        print('slot',mi,flush=True)
    ren.fbo=default
    rows=[]
    for v in views:
        actual=targets[v,'gt'].finish()
        for k in posed:
            if k=='gt':continue
            candidate=targets[v,k].finish()
            row=dict(view=v,mode=k,base_B=nb,added_B=na if k=='oct8_TBN' else (0 if k=='recomputed' else 'oracle'),**R.metrics(actual,candidate))
            rows.append(row);print(v,k,round(row['psnr_db'],3),round(row['edge_corr'],3),flush=True)
    R.writer(Path('frame.csv'),rows)
    ren.release()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--glb',type=Path,required=True);p.add_argument('--lib',type=Path)
    main(p.parse_args())
