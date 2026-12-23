"""Rebuild identical geometry and target banks, then freeze the actual address set."""
from common16 import *
import match16 as U
import argparse, time, csv

def config(name,ratio,points):
    require(ratio in (.0625,.25),'unsupported base ratio')
    return dict(asset=name,ratio=ratio,level=2 if ratio==.0625 else 1,protect=True,permissive=False,
                teacher='uv',style='crease',resolution=128,kind='dn',weight=.1,points=points)

def encode(sc,folder,base_data,depths,cfg,bank,variant,net=None,spec=None,geom=None):
    folder.mkdir(parents=True,exist_ok=True)
    meta,rig=S.metadata(sc)
    meta.update(format='NSC16.1',experiment=dict(cfg,variant=variant,depths=depths,guard='planar5-v1',
                groups=max(S.weights(sc))+1),spec=spec,bank=bank)
    sections={'base':base_data,'rig':rig}
    if geom is not None:sections['geom']=geom
    if net is not None:sections['net']=net
    path=folder/'surface.n15'
    C.pack(path,meta,sections)
    return path

def protected(sc,mo,ratio,level):
    # Partition by source connectivity before refinement. Preserve dropped components
    # verbatim in the paid Q16 carrier. Consecutive primitive IDs avoid pose key collisions.
    inputs=[];outputs=[];ids=[];depth=[];rows=[];next_id={}
    for i,p in enumerate(M.parts(sc)):
        labels=S.components(p,True)
        keep=len(p.faces)<=1600
        f=M.simplify(p,mo,1 if keep else ratio,False)
        missing=np.setdiff1d(labels[p.faces[:,0]],labels[f].ravel())
        mask=np.isin(labels[p.faces[:,0]],missing)
        if mask.mean()>.35 or (level>0 and len(f)>len(p.faces)*.45):
            keep=True;mask[:]=False;f=p.faces
        for src,carrier,lvl,held in [(p.faces[~mask],f,0 if keep else level,keep),
                                     (p.faces[mask],p.faces[mask],0,True)]:
            if not len(src):continue
            number=next_id.get(p.mesh_id,0);next_id[p.mesh_id]=number+1
            inputs.append(S.replace(p,faces=src,prim_id=number))
            outputs.append(S.replace(p,faces=carrier,prim_id=number))
            ids.append(np.unique(carrier));depth.append(lvl)
            lost=np.setdiff1d(labels[src[:,0]],labels[carrier].ravel())
            require(len(lost)==0,'component dropped')
            rows.append(dict(prim=len(rows),original=i,name=sc.materials[p.material_id].name,
                   source_F=len(src),base_F=len(carrier),draw_F=len(carrier)*4**lvl,
                   level=lvl,protected=held,lost=len(lost),rescued=len(missing) if held else 0))
    require(sum(len(p.faces) for p in inputs)==sum(len(p.faces) for p in M.parts(sc)),'partition')
    d=C.freeze(M.encode_base(S.regroup(sc,outputs),mo,1))
    return S.regroup(sc,inputs),d,ids,depth,rows

def geometry(sc,mo,cfg):
    sc,d,ids,depth,components=protected(sc,mo,cfg['ratio'],cfg['level'])
    base=M.decode_base(C.thaw(d),mo)
    ps,x=S.carrier(base,depth,cfg['style'])
    tgt,rows=S.teacher(sc,base,ps,ids,x,mo,'uv')
    return d,ids,depth,components,base,ps,x,tgt,rows,sc

def stage(root,ready,mo,cfg):
    start=time.perf_counter()
    name=cfg['asset'];out=root/name;out.mkdir(parents=True,exist_ok=True)
    sc=GS.load_glb_scene(name,check_source(ready,name))
    d,ids,depth,components,base,ps,x,tgt,teacher,split=geometry(sc,mo,cfg)
    E.writer(out/'components.csv',components);E.writer(out/'teacher.csv',teacher)
    path=out/'source.textures'
    bank=S.texture_bank(sc,path)
    geom=C.qdisp(base,ps,tgt)
    stream=encode(sc,out/'disp8',d,depth,cfg,bank,'disp8',geom=geom)
    rec,_,_,_,stats=decode_surface(stream,mo)
    fn=U.compile_matcher(root/'native')
    buf,rebake,rows,prims=U.collect(split,base,ids,depth,M.parts(rec),path,out,cfg['points'],fn)
    U.validate(buf,rows,prims)
    other=encode(sc,out/'rebake',d,depth,cfg,rebake,'rebake',geom=geom)
    require(decode_surface(other,mo)[4]['position_sha']==stats['position_sha'],'baseline geometry differs')
    raw,keep,levels,_=S.simplify(sc,mo,1.,0,False,False)
    full=encode(sc,out/'full',raw,levels,dict(cfg,ratio=1.,level=0,style='flat'),bank,'flat')
    scene=decode_surface(full,mo)[0]
    normals={}
    for i,(a,b,k) in enumerate(zip(M.parts(sc),M.parts(scene),keep)):
        require(np.array_equal(np.sort(k[b.faces],1),np.sort(a.faces,1)),'topology mismatch')
        normals[str(i)]=oct_encode(a.normals[k])
    (out/'full'/'oct8.seg').write_bytes(C.freeze(normals))
    np.savez(out/'matched.npz',**buf)
    paths=['source.textures','rebake.textures','coverage.csv','parts.csv','matched.npz','components.csv',
           'disp8/surface.n15','rebake/surface.n15','full/surface.n15','full/oct8.seg']
    receipt=dict(cfg=cfg,input=sc.file_sha256,hashes={f:S.sha(out/f) for f in paths},
        groups=len(rows),train=int((~buf['holdout']).sum()),valid=int(buf['holdout'].sum()),
        bindings=len(buf['addr']),base_F=sum(r['base_F'] for r in components),draw_F=sum(r['draw_F'] for r in components),
        elapsed_s=time.perf_counter()-start)
    save(out/'stage.json',receipt)
    print(name,receipt['groups'],'groups',receipt['train'],'train',receipt['valid'],'validation',flush=True)

def restore(folder):
    meta=read(folder/'stage.json')
    require(set(meta['hashes'])=={'source.textures','rebake.textures','coverage.csv','parts.csv',
              'matched.npz','components.csv','disp8/surface.n15','rebake/surface.n15',
              'full/surface.n15','full/oct8.seg'},'missing receipt entries')
    for path,h in meta['hashes'].items():require(S.sha(folder/path)==h,'stage changed '+path)
    with np.load(folder/'matched.npz',allow_pickle=False) as z:buf=dict(z)
    def rows(n):
        with (folder/n).open(encoding='utf8') as f:return list(csv.DictReader(f))
    U.validate(buf,rows('coverage.csv'),rows('parts.csv'))
    return meta,buf

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('lib','ready','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--asset',choices=ASSETS,required=True)
    p.add_argument('--ratio',type=float,default=.0625);p.add_argument('--points',type=int,default=65536)
    a=p.parse_args()
    stage(a.out.resolve(),a.ready,M.library(a.lib),config(a.asset,a.ratio,a.points))
