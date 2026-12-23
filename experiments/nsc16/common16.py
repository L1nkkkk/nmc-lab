"""NSC16 validation protocol. Run from a checkout containing experiments/nsc12..16."""
from pathlib import Path
import os, sys, json, hashlib
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
for i in (12,13,14,15):
    sys.path.insert(0,str(HERE.parent/('nsc'+str(i))))
import numpy as np
import surface15 as S
from surface15 import M, C, E, GS
import trial15 as T
import joint15 as J
import torch

ASSETS=('SWAT','WarriorGirl','Beast','FireDragon','Whirlwind-4K')
def require(value,message):
    if not value:raise ValueError(message)
def save(path,obj):
    tmp=path.with_name(path.name+'.partial')
    tmp.write_bytes(C.js(obj))
    tmp.replace(path)
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def check_source(ready,name):
    expected=read(HERE.parent/'nsc13/assets/checked-binary.json')[name+'.glb']['sha256']
    p=ready/(name+'.glb')
    require(S.sha(p)==expected,'source hash mismatch: '+name)
    return p
def hexhash(b):return hashlib.sha256(b).hexdigest()
def digest_arrays(**items):
    h=hashlib.sha256()
    for key,arr in sorted(items.items()):
        a=np.ascontiguousarray(arr)
        h.update(C.js([key,str(a.dtype),a.shape]));h.update(a)
    return h.hexdigest()
def oct_encode(n):
    def fold(x):return (1-abs(x[:,::-1]))*np.where(x>=0,1.,-1.)
    v=n/np.maximum(np.abs(n).sum(1,keepdims=True),1e-12)
    return np.rint(127*np.where(v[:,2:]<0,fold(v[:,:2]),v[:,:2])).astype('i1')
def oct_decode(q):
    x=q.astype('f4')/127
    z=1-np.abs(x).sum(1,keepdims=True)
    f=(1-abs(x[:,::-1]))*np.where(x>=0,1.,-1.)
    return M.normalize(np.c_[np.where(z<0,f,x),z].astype('f4'))
def with_frames(sc,segment):
    data=C.thaw(segment);parts=M.parts(sc);out=[]
    require(len(data)==len(parts),'wrong frame count')
    for i,p in enumerate(parts):
        q=data[str(i)]
        require(q.shape==(len(p.pos),2) and q.dtype==np.int8,'bad oct8 frame shape')
        n=oct_decode(q)
        out.append(S.replace(p,normals=n,tangents=GS._compute_fallback_tangents(p.pos,n,p.uv0,p.faces)))
    return S.regroup(sc,out)

def decode_surface(path,mo,device='cpu'):
    """A deterministic guard against the planar carrier after BOTH curvature and displacement.
    Uses decoded rest positions and decoded skin/animation only. No source, masks or GT errors.
    Probe poses are part of the decoder. Validation additionally checks other poses.
    """
    sc,flat,net,meta,stats=T.decode(path,mo,device)
    exp=meta['experiment']
    require(meta['format']=='NSC16.1' and exp['guard']=='planar5-v1','wrong surface version')
    if exp['variant']=='flat':
        require(exp['style']=='flat','wrong flat mode')
        stats.update(planar_damped=0)
        return sc,flat,net,meta,stats
    parts=M.parts(sc)
    offsets={};idx=0;tris=[]
    for p in parts:
        k=(p.mesh_id,p.prim_id)
        require(k not in offsets,'duplicate pose key')
        offsets[k]=np.arange(idx,idx+len(p.pos))
        tris.append(p.faces.astype('i8')+idx);idx+=len(p.pos)
    v0=np.vstack([p.pos for p in M.parts(flat)])
    v1=np.vstack([p.pos for p in parts])
    delta=v1-v0;gain=np.ones(idx,'f4')
    # With fixed skin weights, posed position is affine in each rest position.
    def damp(a,b,f,ix):
        ref=E.area_vector((a,f));area=(ref*ref).sum(1)
        active=area>0
        for _ in range(16):
            v=a+(b-a)*gain[ix,None]
            dot=(ref*E.area_vector((v,f))).sum(1)
            risk=active&(dot<.2*area)
            if not risk.any():break
            nodes=ix[np.unique(f[risk])]
            gain[nodes]=np.where(gain[nodes]>.015625,gain[nodes]*.5,0.)
    samples=[(v0.astype('f8'),v1.astype('f8'),np.vstack(tris),np.arange(idx))]
    for t in (0.,.25,.50,.75,1.) if sc.anim_samplers else (.25,):
        posed=GS.evaluate_posed_primitives(sc,t)
        a,f=E.triangles(GS.evaluate_posed_primitives(flat,t))
        b,g=E.triangles(posed)
        require(np.array_equal(f,g),'unequal guard connectivity')
        ix=np.concatenate([offsets[p['key']] for p in posed])
        samples.append((a,b,f,ix))
    for _ in range(12):
        before=gain.copy()
        for row in samples:damp(*row)
        if np.array_equal(before,gain):break
    else:raise ValueError('pose guard did not converge')
    moved=np.where((gain==1)[:,None],v1,v0+delta*gain[:,None])
    rec=S.regroup(sc,M.deform(parts,moved))
    stats.update(planar_damped=int((gain<1).sum()),position_sha=hashlib.sha256(moved.tobytes()).hexdigest(),
                 moved=int(np.any(moved!=v0,axis=1).sum()))
    return rec,flat,net,meta,stats
