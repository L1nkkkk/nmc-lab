"""Matched, native-resolution normal rebaking and physical BC5 readback. NSC15 traditional control."""
import argparse, ctypes as ct, hashlib, sys, os, time, gc, csv
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import ispc_texcomp as ispc
import texture2ddecoder as td
import zstandard as zstd
import mesh14 as M
from mesh14 import GS
import codec14 as C

MODES=['flat','nearest','uv']
def charts(src,base,ids,offset,depth):
    f=src.faces.astype('i8')
    i=f.ravel(); j=np.roll(f,1,axis=1).ravel()
    count,lab=connected_components(coo_matrix((np.ones(len(i)),(i,j)),shape=(len(src.pos),)*2),directed=False)
    assert np.allclose(base.pos,src.pos[ids],atol=max(1e-7,float(np.ptp(src.pos,axis=0).max()/65000)))
    parent=lab[ids[base.faces]]
    low=np.where(np.ptp(parent,axis=1)==0,parent[:,0]+offset,-1)
    return count,lab[f[:,0]]+offset,np.repeat(low,4**depth)

def vtx(p):
    return np.hstack([p.normals,p.tangents])

def getbuffers(src,base,variants,group,ids,depths):
    offset=0; verts=[[],[]];uvs=[[],[]];faces=[[],[]];off=[0,0]
    for i in group:
        a=src[i];b=variants[0][i]
        count,high,low=charts(a,base[i],ids[i],offset,depths[i])
        offset+=count
        for k,p,l in ((0,a,high),(1,b,low)):
            uvs[k].append(p.uv0)
            faces[k].append(np.column_stack([p.faces+off[k],l]))
            off[k]+=len(p.pos)
        verts[0].append(vtx(a))
        verts[1].append(np.hstack([vtx(v[i]) for v in variants]))
    args=[]
    for k in (0,1):
        u,f,v=[np.ascontiguousarray(np.vstack(q[k]),dt) for q,dt in [(uvs,'f4'),(faces,'i4'),(verts,'f4')]]
        assert f.shape[1]==4 and v.shape[1]==(7 if k==0 else 21)
        assert f[:,:3].min()>=0 and f[:,:3].max()<len(u)==len(v)
        assert u[:,1].min()>=0 and u[:,1].max()<=1
        args.extend([u,f,len(f),v])
    return args

def project(src,buf):
    dll=ct.CDLL(os.environ['NSC15_PROJECT'])
    I,P=ct.c_int,ct.c_void_p
    fn=dll.bake;fn.argtypes=[I,I,I,P,P,P,I,P,P,P,I,P,P,P,I,P,P];fn.restype=I
    lo=int(np.floor(buf[0][:,0].min()));hi=int(np.ceil(buf[0][:,0].max()))
    s=src.shape[0]
    assert src.shape==(s,s,2) and src.flags.c_contiguous and s<=4096
    out=np.empty((3,s,s,2),np.uint8);mask=np.zeros((s,s),np.uint8)
    samples=np.empty(((s*s//32+512)*(hi-lo),10),'f4')
    stats=np.zeros(8,'i8')
    args=[s,lo,hi,src,*buf,out,mask,len(samples),samples,stats]
    n=fn(*[i.ctypes.data if isinstance(i,np.ndarray) else i for i in args])
    if n<0: raise ValueError("Too many samples")
    assert stats[0]==sum(stats[1:5]) and stats[4]==mask.sum() and n>0
    return out,mask,samples[:n].copy(),stats

def make(sc,base,ids,depths,rec,folder):
    import subprocess,shutil
    src=M.parts(sc)
    tool=Path(__file__).with_name('project.cpp')
    dll=folder/('project.dll' if os.name=='nt' else 'project.so')
    if os.name=='nt' and shutil.which('cl'):
        cmd=['cl','/nologo','/O2','/EHsc','/std:c++17','/LD',str(tool),'/Fe:'+str(dll)]
    else:
        cmd=[os.environ.get('CXX','g++'),'-O3','-fPIC','-std=c++17','-shared',str(tool),'-o',str(dll)]
    subprocess.run(cmd,cwd=folder,check=True)
    os.environ['NSC15_PROJECT']=str(dll)
    def apply(im,xy):
        g=[i for i,p in enumerate(src) if sc.materials[p.material_id].normal_img==im]
        if not g or any(sc.materials[src[i].material_id].normal_scale!=1 for i in g):
            raise ValueError('reprojection expects used maps with unit normalScale')
        out,mask,_,stats=project(xy,getbuffers(src,base,[rec]*3,g,ids,depths))
        print('rebake',im,'occupied',stats[0],'matched',stats[4],'texels',int((mask>0).sum()),flush=True)
        return out[0].copy()
    return apply
