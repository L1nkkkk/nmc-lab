"""Train from a verified stage, then evaluate only the independently unpacked network."""
from common16 import *
import stage16 as P
import csv

MODES=('S','J','A','B','C','Cw','stop')
def fit(stage,folder,ready,mo,device,mode,steps,seed,batch,resolution):
    require(mode in MODES and steps>=2 and batch>0 and resolution>=4,'invalid training parameters')
    receipt,buf=P.restore(stage)
    cfg=dict(receipt['cfg'],variant=mode,steps=steps,seed=seed,groups=receipt['groups'],
             resolution=resolution,stage_hash=S.sha(stage/'stage.json'))
    name=cfg['asset']
    sc=GS.load_glb_scene(name,check_source(ready,name))
    d,ids,depth,components,base,ps,x,tgt,_,_=P.geometry(sc,mo,cfg)
    meta,raw=C.unpack(stage/'disp8'/'surface.n15')
    require(digest_arrays(**C.thaw(d))==digest_arrays(**raw['base']) and
            digest_arrays(**C.thaw(C.qdisp(base,ps,tgt)))==digest_arrays(**raw['geom']) and
            depth==meta['experiment']['depths'],'carrier or teacher changed')
    require(buf['face'].max()<len(x['pos']) and buf['face'].min()>=0,'binding out of range')
    folder.mkdir(exist_ok=True,parents=True)
    spec,blob,times=J.train(cfg,x,tgt,buf,folder,device,batch)
    path=P.encode(sc,folder,d,depth,cfg,meta['bank'],mode,blob,spec)
    rec,_,model,_,stats=decode_surface(path,mo,device)
    observed=T.eval_samples(rec,buf,model,mode,device,folder)
    require(observed['valid_texels']==receipt['valid'] and observed['valid_uses']==int(buf['cnt'][buf['holdout']].sum()),'changed heldout set')
    with (folder/'gradients.csv').open(encoding='utf8') as f:log=list(csv.DictReader(f))
    require(int(log[-1]['step'])==steps,'short job')
    peaks={}
    for key in ('geo_grad','appearance_to_mat','appearance_to_geo','conflict_to_geo'):
        vals=np.array([float(row[key]) for row in log])
        require(np.isfinite(vals).all(),'nonfinite '+key)
        peaks[key]=float(vals.max())
    require(peaks['geo_grad']>0 and peaks['appearance_to_mat']>0,'missing head gradient')
    require((peaks['appearance_to_geo']==0)==(mode in ('S','stop')),'wrong gradient path')
    require(stats['moved']>0,'no geometry movement')
    save(folder/'fit.json',dict(cfg=cfg,stream=S.sha(path),net_bytes=len(blob),grad=peaks,times=times,
        guard=stats,observed=observed,device=device))
    return path
