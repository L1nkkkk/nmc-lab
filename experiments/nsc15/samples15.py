"""Fixed native texel splits. Pair source and decoded faces in each unwrapped UV tile."""
import numpy as np
import zipfile
from scipy.spatial import cKDTree
from surface15 import M,components,load_image,json
from uv_probe import cross

def hits(f,uv,points):
    tree=cKDTree(points)
    a,b,c=uv[f].astype('f8').transpose(1,0,2)
    l=np.minimum(a,np.minimum(b,c));h=np.maximum(a,np.maximum(b,c))
    e=b-a;g=c-a;det=cross(e,g)
    out=np.full(len(points),-1,'i8');bary=np.zeros((len(out),3),'f4')
    for start in range(0,len(f),512):
        sl=slice(start,start+512)
        cand=tree.query_ball_point((l[sl]+h[sl])*.5,(h[sl]-l[sl]).max(1)*.5+1e-10,p=np.inf)
        sizes=np.fromiter(map(len,cand),int)
        if not sizes.sum():continue
        face=np.repeat(start+np.arange(len(cand)),sizes)
        ids=np.fromiter((k for q in cand for k in q),int,len(face))
        good=abs(det[face])>1e-14
        face=face[good];ids=ids[good]
        d=points[ids]-a[face]
        s=cross(d,g[face])/det[face];t=cross(e[face],d)/det[face]
        keep=(s>=-1e-9)&(t>=-1e-9)&(s+t<=1+1e-9)
        ids=ids[keep];face=face[keep]
        s=s[keep];t=t[keep]
        used,idx,n=np.unique(ids,return_index=True,return_counts=True)
        multiple=(out[used]!=-1)|(n>1)
        out[used]=face[idx];out[used[multiple]]=-2
        bary[used]=np.c_[1-s[idx]-t[idx],s[idx],t[idx]]
    return out,bary

def interpolate(q,f,w):
    return np.einsum('ijk,ij->ik',q[f],w)

def shade(xy,n,t,scale):
    n=M.normalize(n)
    tangent=M.normalize(t[:,:3]-(n*t[:,:3]).sum(1,keepdims=True)*n)
    b=np.cross(n,tangent)*np.sign(t[:,3:])
    z=np.sqrt(np.maximum(0.,1-((xy*scale)**2).sum(1,keepdims=True)))
    return M.normalize(tangent*xy[:,:1]*scale+b*xy[:,1:]*scale+n*z)

def prepare(sc,base,ids,ps,depth,bank,count):
    src=M.parts(sc);off=np.cumsum([0]+[len(p.pos) for p in ps])
    images=sorted({m.normal_img for m in sc.materials if m.normal_img is not None})
    if not images:raise ValueError('No normal maps on this asset')
    arrays=[];stats=[];group_offset=0
    with zipfile.ZipFile(bank) as z:
        layout=json.loads(z.read('manifest.json'))['layout']
        for group,im in enumerate(images):
            w,h=layout[im][1:3]
            # Deterministic texel sampling without a full-resolution permutation.
            rng=np.random.default_rng(2027+group)
            pix=np.unique(rng.integers(0,w*h,size=count))
            ix,iy=pix%w,pix//w
            coords=np.c_[(ix+.5)/w,(iy+.5)/h]
            xy=sc.decode_image_rgba(im)[iy,ix,:2].astype('f4')*(2/255)-1
            sc._img_cache.clear()
            decoded=load_image(z,layout,im)[iy,ix,:2].astype('f4')*(2/255)-1
            which=[j for j,p in enumerate(src) if sc.materials[p.material_id].normal_img==im]
            # Rasterize the whole texture group at once. Intra-tile overlap is rejected.
            hf=[];lf=[];hu=[];lu=[];hc=[];lc=[];hi=[];li=[];slots=[]
            hf0=lf0=lab0=0
            for j in which:
                p,b,q=src[j],base[j],ps[j]
                lab=components(p)+lab0;lab0=int(lab.max())+1
                lbl=lab[ids[j][b.faces]]
                low=np.where(np.ptp(lbl,axis=1)==0,lbl[:,0],-1)
                hc.extend(lab[p.faces[:,0]]);lc.extend(np.repeat(low,4**depth[j]))
                hu.append(p.uv0);lu.append(q.uv0)
                hf.append(p.faces.astype('i8')+hf0);lf.append(q.faces.astype('i8')+lf0)
                hf0+=len(p.pos);lf0+=len(q.pos)
                hi.append(np.c_[p.normals,p.tangents]);li.append(q.faces.astype('i8')+off[j])
                slots.extend([p.material_id]*len(p.faces))
            hu,lu,hf,lf,hi,li=map(np.vstack,(hu,lu,hf,lf,hi,li))
            hc,lc,slots=map(np.asarray,(hc,lc,slots))
            lo=np.floor(hu.min(0)).astype(int);up=np.ceil(hu.max(0)).astype(int)
            if np.prod(up-lo)>64:raise ValueError('UV range exceeds 64 tiles; inspect asset')
            occupied=valid=amb=0;copies=np.zeros(len(pix),int)
            for u in range(lo[0],up[0]):
                for v in range(lo[1],up[1]):
                    points=coords+[u,v]
                    orig,wo=hits(hf,hu,points)
                    occupied+=int((orig!=-1).sum())
                    if not (orig>=0).any():continue
                    rec,wr=hits(lf,lu,points)
                    amb+=int(((orig==-2)|(rec==-2)).sum())
                    keep=np.flatnonzero((orig>=0)&(rec>=0)&(hc[orig]==lc[rec]))
                    if not len(keep):continue
                    data=interpolate(hi,hf[orig[keep]],wo[keep])
                    ok=(abs(data[:,6])>.999)&(np.linalg.norm(np.cross(data[:,:3],data[:,3:6]),axis=1)>1e-7)
                    keep=keep[ok];data=data[ok]
                    for s in np.unique(slots[orig[keep]]):
                        j=slots[orig[keep]]==s;k=keep[j]
                        m=sc.materials[s];scale=float(m.normal_scale)
                        gt=shade(xy[k],data[j,:3],data[j,3:],scale)
                        def sample(img,default):
                            if img is None:return np.broadcast_to(np.array(default,dtype='f4'),(len(k),3))
                            a=sc.decode_image_rgba(img)
                            x,y=(coords[k]*[a.shape[1],a.shape[0]]).astype(int).T
                            return a[y,x,:3].astype('f4')/255.
                        rgb=sample(m.base_img,[1,1,1])
                        color=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)*m.base_color_factor[:3]
                        mr=sample(m.mr_img,[1,1,1])[:,1:3]*[m.roughness_factor,m.metallic_factor]
                        sc._img_cache.clear()
                        # Validation partition depends only on group and physical address.
                        addr=pix[k]+group_offset
                        arrays.append(dict(face=li[rec[k]],bary=wr[k],uv=coords[k].astype('f4'),
                            xy=decoded[k],goal=gt.astype('f4'),scale=np.full((len(k),1),scale,'f4'),
                            material=np.c_[color,mr].astype('f4'),addr=addr,group=np.full(len(k),group,'i8')))
                        valid+=len(k);copies[k]+=1
            stats.append(dict(group=group,image=im,attempts=len(pix),occupied=occupied,matched=valid,
                   ambiguous_any=amb,single=int((copies==1).sum()),multi=int((copies>1).sum())))
            group_offset+=w*h
    if not arrays:raise ValueError('No matched surface samples')
    buf={k:np.concatenate([r[k] for r in arrays]) for k in arrays[0]}
    order=np.argsort(buf['addr'],kind='stable')
    buf={k:v[order] for k,v in buf.items()}
    addr,link,cnt=np.unique(buf['addr'],return_inverse=True,return_counts=True)
    # Use a deterministic address hash, independent of trial seed.
    h=addr.astype('u8');h=(h^(h>>16))*np.uint64(0x7feb352d);h=(h^(h>>15))*np.uint64(0x846ca68b)
    test=((h^(h>>16))%5)==0
    if not test.any() or test.all():raise ValueError('Too few groups in partition')
    buf.update(link=link.ravel(),cnt=cnt,holdout=test)
    return buf,stats
