"""NSC14 controlled UV correspondence probe. Use from an NSC14 checkout with SciPy."""
from pathlib import Path
import os, argparse, csv, time
from dataclasses import replace
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import mesh14 as M, train14 as T, codec14 as C, evaluate14 as E
from mesh14 import GS

names=('nearest','uv','guarded_uv')
def cross(a,b):
    return a[:,0]*b[:,1]-a[:,1]*b[:,0]

def query(src,b,p,rad,mo,ids=None):
    # Connected components in the original per-primitive indexed topology.
    f=src.faces.astype('i8')
    i=f.ravel(); j=np.roll(f,1,axis=1).ravel()
    comp,lab=connected_components(coo_matrix((np.ones(len(i)),(i,j)),shape=(len(src.pos),)*2),directed=False)
    if ids is None: ids=np.unique(M.simplify(src,mo,1/16))
    assert np.allclose(b.pos,src.pos[ids],atol=max(1e-7,float(np.ptp(src.pos,axis=0).max()/65000)))
    high=lab[f[:,0]]
    corners=lab[ids[b.faces]]
    # Uniform 1:4 refinement keeps children of each parent contiguous.
    groups=p.faces.reshape(len(b.faces),-1)
    lo=np.full(len(p.pos),2**30); hi=np.full(len(p.pos),-1)
    np.minimum.at(lo,groups,corners.min(1)[:,None])
    np.maximum.at(hi,groups,corners.max(1)[:,None])
    q=np.flatnonzero(rad>0)
    uv=p.uv0[q].astype('f8')
    tree=cKDTree(uv)
    tri=src.uv0[f].astype('f8')
    l=tri.min(1); h=tri.max(1)
    cen=(l+h)*.5; radii=(h-l).max(1)*.5+1e-10
    v0=tri[:,0]; ab=tri[:,1]-v0; ac=tri[:,2]-v0
    den=cross(ab,ac)
    idxs=[]; ps=[]
    for a in range(0,len(f),1024):
        sl=slice(a,a+1024)
        rows=tree.query_ball_point(cen[sl],radii[sl],p=np.inf)
        lengths=np.fromiter(map(len,rows),int,len(rows))
        if lengths.sum()==0:continue
        face=np.repeat(np.arange(a,a+len(rows)),lengths)
        pt=np.fromiter((k for row in rows for k in row),int,len(face))
        keep=(np.abs(den[face])>1e-16)&(lo[q[pt]]==hi[q[pt]])&(lo[q[pt]]==high[face])
        face=face[keep];pt=pt[keep]
        d=uv[pt]-v0[face]
        u=cross(d,ac[face])/den[face]
        v=cross(ab[face],d)/den[face]
        w=np.column_stack([1-u-v,u,v])
        hit=(w.min(1)>=-1e-7)
        idxs.append(q[pt[hit]])
        ps.append(np.einsum('ij,ijk->ik',w[hit],src.pos[f[face[hit]]]))
    P=np.zeros_like(p.pos)
    nok=np.zeros(len(P),bool)
    ambiguous=np.zeros_like(nok)
    if idxs:
        k=np.concatenate(idxs); pos=np.vstack(ps)
        P[k]=pos
        # Multiple hits on a common edge are accepted only when the 3D positions agree.
        np.logical_or.at(ambiguous,k,np.linalg.norm(P[k]-pos,axis=1)>max(1e-12,1e-6*np.linalg.norm(np.ptp(src.pos,axis=0))))
        nok[k]=True
    return P,nok&~ambiguous,ambiguous

def run(src,mo,out,n,pose_list):
    base_data=M.encode_base(src,mo,1/16)
    base=M.decode_base(base_data,mo)
    refined,x=M.carrier(base,[0]*len(src.materials),2)
    r=x['radius'].ravel()
    geom=T.teacher(src,refined,x)
    rows=[]; off=0; qa=[]
    for orig,b,p in zip(M.parts(src),base,refined):
        sl=slice(off,off+len(p.pos));off+=len(p.pos)
        target,ok,amb=query(orig,b,p,r[sl],mo)
        qa.append((target,ok,amb))
    P=np.vstack([v[0] for v in qa]);ok=np.hstack([v[1] for v in qa]);amb=np.hstack([v[2] for v in qa])
    raw=(P-x['pos'])/np.maximum(x['radius'],1e-20)
    inside=(np.abs(raw).max(1)<=1)&ok
    delta=np.where(ok[:,None],np.clip(raw,-1,1),geom)
    gated=np.where(inside[:,None],delta,geom)
    stats=dict(asset=src.name,base_faces=sum(len(b.faces) for b in base),near_faces=len(x['faces']),
               movable=int((r>0).sum()),uv_hits=int(ok.sum()),ambiguous=int(amb.sum()),
               no_hit=int((r>0).sum()-ok.sum()-amb.sum()),beyond_radius=int((ok&~inside).sum()),
               accepted_guarded=int(inside.sum()))
    E.writer(out/'hits.csv',[stats]);print(stats,flush=True)
    posed={t:E.triangles(GS.evaluate_posed_primitives(src,t)) for t in pose_list}
    planar=M.deform(refined,x['pos'])
    flat=replace(src,primitives=regroup(src,planar))
    plane={t:E.triangles(GS.evaluate_posed_primitives(flat,t)) for t in pose_list}
    for name,y in zip(names,[geom,delta,gated]):
        stream=C.qdisp(base,refined,y); (out/(name+'.disp')).write_bytes(stream)
        dec=C.explicit(base,refined,C.thaw((out/(name+'.disp')).read_bytes()))
        v,rawflip,damped=M.limit_motion(x['pos'],x['pos']+x['radius']*dec,x['faces'])
        pred=replace(src,primitives=regroup(src,M.deform(refined,v)))
        np.save(out/(name+'.npy'),v)
        for t in pose_list:
            ref=posed[t];rec=E.triangles(GS.evaluate_posed_primitives(pred,t))
            diag=float(np.linalg.norm(np.ptp(ref[0],axis=0)))
            ra=E.area_vector(rec);pa=E.area_vector(plane[t])
            rev=int(((ra*pa).sum(1)<0).sum())
            row=dict(asset=src.name,method=name,pose=t,disp_bytes=len(stream),raw_object_reversed=rawflip,damped=damped,
                     posed_reversed=rev,degenerate=int((np.linalg.norm(ra,axis=1)<=diag**2*1e-14).sum()),n_samples=n)
            for key,a,b in [('fwd',ref,rec),('rev',rec,ref)]:
                row.update({key+'_'+k:v for k,v in E.directional(a,b,n,diag,719).items()})
            row['worst_p99_ppm']=max(row['fwd_p99_ppm'],row['rev_p99_ppm'])
            rows.append(row)
            print(name,t,rev,round(row['worst_p99_ppm'],2),len(stream),flush=True)
            E.writer(out/'geometry.csv',rows)

def regroup(sc,prims):
    out=[[] for g in sc.primitives]
    for p in prims:out[p.mesh_id].append(p)
    return out

def args():
    p=argparse.ArgumentParser()
    p.add_argument('--ready',type=Path,required=True)
    p.add_argument('--lib',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--assets',nargs='+',default=['Beast','Whirlwind-4K'])
    p.add_argument('--samples',type=int,default=100000)
    return p.parse_args()

if __name__=='__main__':
    a=args()
    for asset in a.assets:
        out=a.out/asset;out.mkdir(exist_ok=True,parents=True)
        src=GS.load_glb_scene(asset,a.ready/(asset+'.glb'))
        src.images.clear()
        run(src,M.library(a.lib),out,a.samples,[.25,.65])
        del src
