"""NSC15 geometry and material segments. The texture archive never contains a source mesh."""
from pathlib import Path
import sys,io,json,hashlib,zipfile
from dataclasses import replace
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'nsc14'))
import numpy as np
from PIL import Image
import torch,igl
import zstandard as zstd
import ispc_texcomp as ispc, texture2ddecoder as td
import mesh14 as M, codec14 as C, evaluate14 as E
from mesh14 import GS
import uv_probe
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

def sha(path):
    with open(path,'rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
        return h.hexdigest()

def texture_bank(sc,path,transform=None):
    ids=sorted(set(m.normal_img for m in sc.materials if m.normal_img is not None))
    if path.exists():
        with zipfile.ZipFile(path) as z:
            meta=json.loads(z.read('manifest.json'))
            if meta['input']!=sc.file_sha256:raise ValueError('texture bank input mismatch')
    else:
        path.parent.mkdir(exist_ok=True,parents=True)
        tmp=path.with_suffix('.partial')
        meta={'input':sc.file_sha256,'layout':[],'version':1}
        used={getattr(m,k) for m in sc.materials for k in ('base_img','mr_img','occ_img','emissive_img','clearcoat_img')}
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_STORED) as z:
            for i,im in enumerate(sc.images):
                w,h=im.width,im.height
                if i in ids and i not in used and w%4==0 and h%4==0:
                    a=sc.decode_image_rgba(i)[:,:,:2].copy();sc._img_cache.clear()
                    if transform is not None:a=transform(i,a)
                    block=ispc.compress_blocks_bc5(ispc.RGBASurface(a.tobytes(),w,h,w*2))
                    if len(block)!=w*h:raise ValueError('unexpected BC5 size')
                    blob=zstd.ZstdCompressor(level=9).compress(block);fmt='bc5'
                    del a
                else:
                    fmt='source';blob=im.raw_bytes
                z.writestr(zipfile.ZipInfo(str(i)),blob)
                meta['layout'].append([fmt,w,h,len(blob)])
            z.writestr(zipfile.ZipInfo('manifest.json'),C.js(meta))
        tmp.replace(path)
    return {'input':sc.file_sha256,'texture_sha':sha(path),'texture_B':path.stat().st_size,
            'bc5_zstd_B':sum(n for fmt,w,h,n in meta['layout'] if fmt=='bc5')}

def load_image(z,layout,i):
    fmt,w,h,_=layout[i];b=z.read(str(i))
    if fmt=='bc5':
        raw=zstd.ZstdDecompressor().decompress(b)
        if len(raw)!=w*h:raise ValueError('BC5 layout mismatch')
        return np.frombuffer(td.decode_bc5(raw,w,h),'u1').reshape(h,w,4)[:,:,[2,1,0,3]].copy()
    return np.asarray(Image.open(io.BytesIO(b)).convert('RGBA'))

def attach(sc,bank,info):
    if sha(bank)!=info['texture_sha']:raise ValueError('wrong common texture archive')
    archive=zipfile.ZipFile(bank)
    desc=json.loads(archive.read('manifest.json'))
    if desc['input']!=info['input']:raise ValueError('different source')
    def decode(i):
        if i not in sc._img_cache:sc._img_cache[i]=load_image(archive,desc['layout'],i)
        return sc._img_cache[i]
    sc.decode_image_rgba=decode
    return archive

def regroup(sc,ps):
    out=[[] for _ in sc.primitives]
    for p in ps:out[p.mesh_id].append(p)
    return replace(sc,primitives=out)

def components(p,weld=False):
    ids=np.arange(len(p.pos))
    if weld:ids=np.unique(p.pos,axis=0,return_inverse=True)[1].ravel()
    f=ids[p.faces]
    edges=coo_matrix((np.ones(f.size,dtype='u1'),(f.ravel(),np.roll(f,1,axis=1).ravel())),shape=(int(ids.max())+1,)*2)
    return connected_components(edges,directed=False)[1][ids]

def simplify(sc,mo,ratio,levels,protect,perm):
    ps=[];ids=[];depths=[];rows=[]
    for i,p in enumerate(M.parts(sc)):
        keep=protect and len(p.faces)<=512
        f=M.simplify(p,mo,1 if keep else ratio,perm)
        depth=0 if keep else levels
        labs=components(p,True)
        lost=np.setdiff1d(labs[p.faces[:,0]],labs[f].ravel())
        rows.append(dict(prim=i,name=sc.materials[p.material_id].name,source_F=len(p.faces),base_F=len(f),
                         draw_F=len(f)*4**depth,level=depth,protected=keep,lost=len(lost),
                         lost_F=int(np.isin(labs[p.faces[:,0]],lost).sum())))
        ids.append(np.unique(f));depths.append(depth);ps.append(replace(p,faces=f))
    return C.freeze(M.encode_base(regroup(sc,ps),mo,1)),ids,depths,rows

def refine(p,levels,style):
    # Conservative PN. Only bend edges with a smooth two-face neighborhood.
    radius=np.zeros(len(p.pos),'f4')
    for _ in range(levels):
        new,rad,_=M.refine(p,1)
        nv=len(p.pos)
        f=p.faces
        if style!='flat':
            ed=np.stack((f,np.roll(f,-1,axis=1)),axis=2).reshape(-1,2)
            edges,inv,cnt=np.unique(np.sort(ed,axis=1),axis=0,return_inverse=True,return_counts=True)
            inv=inv.ravel()
            a,b,c=p.pos[f].transpose(1,0,2)
            face=M.normalize(np.cross(b-a,c-a))
            n=M.normals(p.pos,f)
            lo=np.full(len(edges),len(f));hi=np.zeros(len(edges),'i8')
            np.minimum.at(lo,inv,np.repeat(np.arange(len(f)),3))
            np.maximum.at(hi,inv,np.repeat(np.arange(len(f)),3))
            ok=cnt==2
            if style=='crease':
                sharp=(face[lo]*face[hi]).sum(1)<np.cos(np.radians(38.))
                skip=np.zeros(nv,bool);skip[edges[sharp|~ok]]=True
                ok &= ~skip[edges].any(1)
            i,j=edges[ok].T;d=p.pos[j]-p.pos[i]
            delta=((d*n[j]).sum(1,keepdims=True)*n[j]-(d*n[i]).sum(1,keepdims=True)*n[i])*.125
            new.pos[nv+np.flatnonzero(ok)]+=delta
            new=replace(new,pos=M.limit_motion(M.refine(p,1)[0].pos,new.pos,new.faces)[0])
        radius=np.r_[radius,rad[nv:,0]]
        p=new
    return p,radius

def carrier(base,depths,style):
    ps=[];r=[];fs=[];features=[];offset=0
    for b,d in zip(base,depths):
        p,rad=refine(b,d,style);ps.append(p);r.append(rad)
        extent=max(float(np.linalg.norm(np.ptp(p.pos,axis=0))),1e-8)
        x=(p.pos-(p.pos.min(0)+p.pos.max(0))*.5)/extent
        n=M.normals(p.pos,p.faces)
        features.append(np.c_[x,n,rad/extent,np.sin(x*16),np.cos(x*16)])
        fs.append(p.faces.astype('i8')+offset);offset+=len(p.pos)
    return ps,dict(pos=np.vstack([p.pos for p in ps]),uv=np.vstack([p.uv0 for p in ps]),faces=np.vstack(fs),
                   feat=np.vstack(features).astype('f4'),rad=np.concatenate(r)[:,None].astype('f4'))

def teacher(sc,base,ps,ids,x,mo,method):
    rows=[];offset=0;targets=[]
    for i,(src,b,p,k) in enumerate(zip(M.parts(sc),base,ps,ids)):
        r=x['rad'][offset:offset+len(p.pos),0];offset+=len(p.pos)
        active=r>0
        near=igl.point_mesh_squared_distance(p.pos.astype('f8'),src.pos.astype('f8'),src.faces.astype('i8'))[2].astype('f4')
        ok=amb=np.zeros(len(r),bool)
        if method=='uv' and active.any():
            t,ok,amb=uv_probe.query(src,b,p,r,mo,k)
            near[ok]=t[ok]
        raw=(near-p.pos)/np.maximum(r[:,None],1e-16)
        rows.append(dict(prim=i,active=int(active.sum()),uv=int(ok.sum()),ambiguous=int(amb.sum()),
                         over=int((active&(abs(raw).max(1)>1)).sum())))
        targets.append(np.where(active[:,None],raw.clip(-1,1),0).astype('f4'))
    return np.vstack(targets),rows

def weights(sc):
    ids=sorted({m.normal_img for m in sc.materials if m.normal_img is not None})
    return [ids.index(m.normal_img) if m.normal_img in ids else -1 for m in sc.materials]

def pose_metrics(src,recovered,baseline,poses,samples):
    rows=[]
    for t in poses:
        a,b,flat=[E.triangles(GS.evaluate_posed_primitives(sc,t)) for sc in (src,recovered,baseline)]
        assert np.array_equal(b[1],flat[1])
        diag=np.linalg.norm(np.ptp(a[0],axis=0))
        n=E.area_vector(b);n0=E.area_vector(flat)
        row=dict(pose=t,draw_F=len(b[1]),samples=samples,
                 reversed=int(((n*n0).sum(1)<0).sum()),
                 degenerate=int((np.linalg.norm(n,axis=1)<=diag**2*1e-14).sum()))
        for k,A,B in [('fwd',a,b),('rev',b,a)]:
            d=E.directional(A,B,samples,diag,719)
            row.update({k+'_'+key:float(value) for key,value in d.items()})
        row['p99']=max(row['fwd_p99_ppm'],row['rev_p99_ppm'])
        row['angle']=max(row['fwd_angle_mean'],row['rev_angle_mean'])
        rows.append(row)
    return rows

def metadata(sc):
    # All texture bytes are in the separately charged common archive.
    meta,s=C.scene_info(replace(sc,materials=[replace(m,emissive_img=None,clearcoat_img=None) for m in sc.materials]),
                        [0 if m.alpha_mode=='OPAQUE' else -1 for m in sc.materials])
    from dataclasses import asdict
    meta['materials']=[asdict(m) for m in sc.materials]
    meta['mapping']=weights(sc)
    return meta,s['rig']

def analytic(base,ps,x,tgt,kind):
    if kind=='flat':return np.zeros_like(tgt),{}
    if kind=='dn':
        n=x['feat'][:,3:6]
        coeff=np.rint((tgt*n).sum(1,keepdims=True).clip(-1,1)*127).astype('i1')
        return n*(coeff.astype('f4')/127),{'dn':coeff}
    q=C.thaw(C.qdisp(base,ps,tgt))
    return C.explicit(base,ps,q),q
