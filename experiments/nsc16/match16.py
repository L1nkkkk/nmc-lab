"""One correspondence implementation for native rebaking and address-split training."""
from common16 import *
import ctypes as ct, subprocess, shutil, zipfile
from samples15 import shade
from collections import Counter

STAT='occupied_uses overlap_uses no_chart ambiguous bad_frame matched matched_overlap negative_z sampled sampled_overlap'.split()
TOTAL='occupied_texels repeated_texels matched_texels multi_matched_texels partial_texels cancelled_texels'.split()
def compile_matcher(folder):
    src=HERE/'match16.cpp'
    folder=folder.resolve();folder.mkdir(exist_ok=True,parents=True)
    lib=folder/('pair16-'+S.sha(src)[:14]+('.dll' if os.name=='nt' else '.so'))
    if not lib.exists():
        tmp=lib.with_name('new-'+lib.name)
        if os.name=='nt' and shutil.which('cl'):
            args=['cl','/nologo','/O2','/EHsc','/std:c++17','/LD',str(src),'/Fe:'+str(tmp)]
        else:args=[os.environ.get('CXX','g++'),'-std=c++17','-O3','-shared','-fPIC',str(src),'-o',str(tmp)]
        subprocess.run(args,cwd=folder,check=True)
        tmp.replace(lib)
    dll=ct.CDLL(str(lib))
    fn=dll.pair16
    I,P=ct.c_int,ct.c_void_p
    fn.argtypes=[I,I,P,P,I,P,P,I,P,P,P,P,P,I,P,P];fn.restype=I
    return fn

def match(fn,verts,faces,xy,scales,mask):
    h,w,channels=xy.shape
    require(channels==2 and 0<w<=8192 and 0<h<=8192 and xy.dtype==np.uint8,'bad normal map')
    require(mask.shape==(h,w) and mask.dtype==np.uint8,'bad physical sample mask')
    require(len(verts)==len(faces)==2 and len(scales)>0,'missing mesh')
    args=[w,h];keep=[]
    for v,f in zip(verts,faces):
        v=np.ascontiguousarray(v,'f4');f=np.ascontiguousarray(f,'i4')
        require(v.ndim==f.ndim==2 and v.shape[1]==12 and f.shape[1]==5,'mesh shape')
        require(np.isfinite(v).all() and np.abs(v[:,-2:]).max()<=64,'invalid UV or vertex')
        require(f[:,:4].min()>=0 and f[:,:3].max()<len(v) and f[:,3].max()<len(scales),'face bounds')
        keep.extend([v,f]);args.extend([v,f,len(f)])
    xy=np.ascontiguousarray(xy);scales=np.ascontiguousarray(scales,'f4')
    mask=np.ascontiguousarray(mask)
    stats=np.zeros((len(scales),len(STAT)),np.int64)
    totals=np.zeros(len(TOTAL),np.int64)
    cap=max(4096,2*int(mask.sum()))
    while True:
        require(cap<=8000000,'sample buffer too large')
        baked=xy.copy(); stats.fill(0);totals.fill(0)
        out=np.empty((cap,7),'i4')
        n=fn(*[a.ctypes.data if isinstance(a,np.ndarray) else a for a in
              [*args,xy,mask,scales,baked,out,cap,stats,totals]])
        if n!=-1:break
        cap*=2
    require(n>=0 and n==stats[:,8].sum(),'native match output overflow or wrong count')
    require(np.array_equal(stats[:,0],stats[:,2:6].sum(1)),'unaccounted source uses')
    return baked,out[:n].copy(),stats,dict(zip(TOTAL,map(int,totals)))

def buffers(src,base,rec,ids,depths,parts):
    vs=[[],[]];fs=[[],[]];offsets=[0,0];indices=[]
    global_start=np.cumsum([0]+[len(p.pos) for p in rec])
    for j in parts:
        orig=src[j];b=base[j];q=rec[j]
        lab=S.components(orig)
        corners=lab[ids[j][b.faces]]
        chart=np.where(np.ptp(corners,axis=1)==0,corners[:,0],-1)
        high=lab[orig.faces[:,0]]
        if depths[j]==0 and np.array_equal(np.sort(ids[j][b.faces],axis=1),np.sort(orig.faces,axis=1)):
            high=chart=np.arange(len(orig.faces))
        for i,(p,index) in enumerate(((orig,high),(q,np.repeat(chart,4**depths[j])))):
            vs[i].append(np.c_[p.pos,p.normals,p.tangents,p.uv0])
            fs[i].append(np.c_[p.faces.astype('i8')+offsets[i],np.full(len(p.faces),j),index])
            offsets[i]+=len(p.pos)
        indices.append(q.faces.astype('i8')+global_start[j])
    return [np.vstack(a).astype('f4') for a in vs],[np.vstack(a).astype('i4') for a in fs],np.vstack(indices)

def address_test(addr):
    h=addr.astype('u8')
    h=(h^(h>>16))*np.uint64(0x7feb352d)
    h=(h^(h>>15))*np.uint64(0x846ca68b)
    return ((h^(h>>16))%5)==0

def lookup_image(sc,img,coords):
    if img is None:return np.ones((len(coords),3),'f4')
    a=sc.decode_image_rgba(img)
    x,y=(coords*[a.shape[1],a.shape[0]]).astype(int).T
    return a[y,x,:3].astype('f4')/255

def required_coordinates(verts,faces,idx,ab):
    w=np.c_[1-ab.sum(1),ab]
    x=np.einsum('ijk,ij->ik',verts[faces[idx,:3],3:10],w)
    return x,w

def compute_conflict(n,goal,addr):
    # Fixed frames from the same quantized geometry for every allocation strategy.
    # Reuse the exact unit-vector minimum with and without tangent sign.
    normal=M.normalize(n[:,:3])
    t=M.normalize(n[:,3:6]-normal*(normal*n[:,3:6]).sum(1,keepdims=True))
    b=np.cross(normal,t)*np.sign(n[:,6:])
    q=M.normalize((np.stack([t,b,normal],axis=1)*goal[:,None,:]).sum(2)).astype('f8')
    def residual(index):
        _,link,count=np.unique(index,return_inverse=True,return_counts=True)
        link=link.ravel()
        sums=np.zeros((len(count),3));np.add.at(sums,link,q)
        v=M.normalize(sums)[link]
        return np.where(count[link]>1,np.maximum(0.,2*(1-(q*v).sum(1))),0.)
    return residual(addr),residual(2*addr+(n[:,6]>0))

def collect(sc,base,ids,depths,rec,bank,folder,points,fn):
    src=M.parts(sc);mapping=S.weights(sc)
    images=sorted(set(m.normal_img for m in sc.materials if m.normal_img is not None))
    require(images,'missing normal images')
    rows=[];prims=[];blocks=[];offset=0
    scales=np.array([sc.materials[p.material_id].normal_scale for p in src],dtype='f4')
    def rebake(im,xy):
        nonlocal offset
        group=images.index(im);h,w=xy.shape[:2]
        parts=[i for i,p in enumerate(src) if mapping[p.material_id]==group]
        require(len(parts) and np.all(scales[parts]==1),'expected used normals with unit scale')
        vs,fs,indices=buffers(src,base,rec,ids,depths,parts)
        rng=np.random.default_rng(2027+group)
        pix=np.unique(rng.integers(0,w*h,size=points))
        mask=np.zeros((h,w),'u1');mask.flat[pix]=1
        baked,raw,stats,tot=match(fn,vs,fs,xy,scales,mask)
        # Tiny preserved islands can be smaller than the random stride. Include a
        # small fixed neighborhood of their face centroids, never split by surface use.
        tiny=[j for j in parts if stats[j,5]>0 and stats[j,8]<16 and depths[j]==0]
        if tiny:
            for j in tiny:
                center=src[j].uv0[src[j].faces].astype('f8').mean(1)
                a,b=np.floor(center*[w,h]).astype('i8').T
                for di in range(-3,4):
                    for dj in range(-3,4):mask[(b+dj)%h,(a+di)%w]=1
            baked,raw,stats,tot=match(fn,vs,fs,xy,scales,mask)
        summary=dict(asset=sc.name,group=group,image=im,width=w,height=h,**tot,
                     **dict(zip(STAT,map(int,stats.sum(0)))))
        rows.append(summary)
        pid,high,low=raw[:,:3].T
        yz=raw.view('f4')[:,3:]
        hi,_=required_coordinates(vs[0],fs[0],high,yz[:,:2])
        lo,bary=required_coordinates(vs[1],fs[1],low,yz[:,2:])
        part=fs[0][high,3].astype('i8')
        require(np.array_equal(part,fs[1][low,3]),'wrong surface')
        addr=pid.astype('i8')+offset;offset+=w*h
        uv=np.c_[(pid%w+.5)/w,(pid//w+.5)/h].astype('f4')
        src_xy=xy.reshape(-1,2)[pid].astype('f4')*(2/255)-1
        goal=shade(src_xy,hi[:,:3],hi[:,3:],1.)
        decoded=S.load_image(z,layout,im).reshape(-1,4)[pid,:2].astype('f4')*(2/255)-1
        mt=np.zeros((len(pid),5),'f4')
        test=address_test(addr)
        cf,cw=compute_conflict(lo,goal,addr)
        for j in parts:
            a=part==j
            m=sc.materials[src[j].material_id]
            u,v,w0=src[j].uv0[src[j].faces].astype('f8').transpose(1,0,2)
            area=.5*w*h*abs(np.linalg.det(np.stack([v-u,w0-u],axis=1))).sum()
            r=dict(asset=sc.name,group=group,image=im,part=j,slot=m.slot_id,name=m.name,
                   depth=depths[j],uv_area_px=float(area),extra_sampling=int(j in tiny),
                   **dict(zip(STAT,map(int,stats[j]))))
            for label,subset in [('train',a&~test),('valid',a&test)]:
                count=int(subset.sum());r[label+'_uses']=count
                r[label+'_texels']=int(len(np.unique(addr[subset])))
                r[label+'_conflict']=float(cf[subset].mean()) if count else None
                r[label+'_signed_conflict']=float(cw[subset].mean()) if count else None
            prims.append(r)
            if a.any():
                rgb=lookup_image(sc,m.base_img,uv[a])
                mt[a,:3]=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)*m.base_color_factor[:3]
                mt[a,3:]=lookup_image(sc,m.mr_img,uv[a])[:,1:3]*[m.roughness_factor,m.metallic_factor]
        sc._img_cache.clear()
        summary.update(train_uses=int((~test).sum()),valid_uses=int(test.sum()),
                       match_rate=summary['matched']/max(1,summary['occupied_uses']))
        print(sc.name,im,'uses',summary['matched'],'of',summary['occupied_uses'],
              'train',summary['train_uses'],'valid',summary['valid_uses'],flush=True)
        blocks.append(dict(face=indices[low],bary=bary,uv=uv,xy=decoded,goal=goal.astype('f4'),
               scale=np.ones((len(pid),1),'f4'),material=mt,addr=addr,group=np.full(len(pid),group,'i8'),part=part))
        return baked
    with zipfile.ZipFile(bank) as z:
        layout=json.loads(z.read('manifest.json'))['layout']
        dest=folder/'rebake.textures'
        # Always produce a fresh rebake and regenerate statistics if interrupted.
        scratch=folder/'rebake.work'
        if scratch.exists():scratch.unlink()
        info=S.texture_bank(sc,scratch,rebake)
        scratch.replace(dest)
    E.writer(folder/'coverage.csv',rows)
    E.writer(folder/'parts.csv',prims)
    require(sorted(int(r['image']) for r in rows)==images,'missing rebaked groups')
    buf={k:np.concatenate([r[k] for r in blocks]) for k in blocks[0]}
    order=np.argsort(buf['addr'],kind='stable')
    buf={k:v[order] for k,v in buf.items()}
    unique,link,count=np.unique(buf['addr'],return_inverse=True,return_counts=True)
    buf.update(link=link.ravel(),cnt=count,holdout=address_test(unique))
    return buf,info,rows,prims

def validate(buf,rows,prims):
    require(len(rows)>0 and len(prims)>0,'no coverage evidence')
    unique,link,count=np.unique(buf['addr'],return_inverse=True,return_counts=True)
    require(np.all(np.diff(buf['addr'])>=0) and np.array_equal(buf['link'],link.ravel()) and
            np.array_equal(count,buf['cnt']) and np.array_equal(address_test(unique),buf['holdout']),'address grouping or split')
    require(all(np.isfinite(a).all() for a in buf.values()),'nonfinite training data')
    test=buf['holdout'][buf['link']]
    require(len({int(r['part']) for r in prims})==len(prims),'duplicate primitive')
    require(len({int(r['group']) for r in rows})==len(rows),'duplicate group')
    require({int(r['part']) for r in prims if int(r['occupied_uses'])>0}==set(buf['part'].tolist()),'missing or unsampled primitive')
    for r in rows:
        g=int(r['group']);m=buf['group']==g
        subset=[q for q in prims if int(q['group'])==g]
        require(bool(subset),'empty normal image')
        for k in STAT:
            require(int(r[k])==sum(int(p[k]) for p in subset),'inconsistent coverage '+k)
        require(int(r['valid_uses'])>=64 and int(r['train_uses'])>=256,'undersampled image')
        for name,subset in [('train',m&~test),('valid',m&test)]:
            require(int(r[name+'_uses'])==int(subset.sum())>0,'empty '+name+' group '+str(g))
    for r in prims:
        m=buf['part']==int(r['part'])
        occupied=int(r['occupied_uses']);matched=int(r['matched'])
        if occupied==0:
            require(int(r['depth'])==0 and 0<=float(r['uv_area_px'])<1 and
                    all(int(r[k])==0 for k in STAT+['train_uses','valid_uses']) and
                    any(int(q['slot'])==int(r['slot']) and int(q['occupied_uses'])>0 for q in prims),
                    'unexpected empty UV projection')
            continue
        require(occupied>0 and .70*occupied<=matched<=occupied,'low coverage '+str(r['name']))
        require(occupied==sum(int(r[k]) for k in ('matched','no_chart','ambiguous','bad_frame')),'bad counts')
        require(int(r['sampled'])==int(m.sum()) and np.all(buf['group'][m]==int(r['group'])),'invalid primitive coverage')
        require(int(r['train_uses'])==int((m&~test).sum())>0 and
                int(r['valid_uses'])==int((m&test).sum())>0,'empty primitive split')
        for field in ('train_conflict','train_signed_conflict'):
            require(0<=float(r[field])<=4,'missing conflict '+str(r['name']))
    require({int(r['group']) for r in rows}==set(buf['group'].tolist()),'group map')
    return True
