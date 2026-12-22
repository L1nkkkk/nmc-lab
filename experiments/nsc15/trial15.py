"""Create an independently readable .n15 + texture bank, decode, and measure."""
from surface15 import *
import argparse,time,os,gc
import joint15 as J
import samples15 as P

ANALYTIC=('flat','disp8','dn','rebake')
COND=('B','C','Cw','shuffle','stop')

def decode(path,mo,device='cpu',off=False):
    meta,raw=C.unpack(path)
    cfg=meta['experiment'];d=cfg['depths']
    base=M.decode_base(raw['base'],mo)
    ps,x=carrier(base,d,cfg['style'])
    model=None;mode=cfg['variant']
    if mode=='flat':delta=np.zeros_like(x['pos'])
    elif mode=='dn':delta=x['feat'][:,3:6]*(raw['geom']['dn'].astype('f4')/127)
    elif mode in ('disp8','rebake'):delta=C.explicit(base,ps,raw['geom'])
    else:
        model=J.Surface.restore(meta['spec'],raw['net'],device)
        with torch.no_grad():
            delta=model.geom(torch.as_tensor(x['feat'],device=device)).cpu().numpy()
    v=x['pos'];new=v if off else v+delta*x['rad']
    moved,rev,damped=M.limit_motion(v,new,x['faces'])
    actual=M.deform(ps,moved)
    sc=C.restore_scene(meta,actual,raw['rig'],{})
    plane=regroup(sc,M.deform(ps,v))
    # Measure against a planar version with identical connectivity, even for curved carriers.
    if cfg['style']!='flat':
        parts=[M.refine(p,n)[0] for p,n in zip(base,d)]
        plane=regroup(sc,M.deform(parts,np.vstack([p.pos for p in parts])))
    stats=dict(raw_reversals=rev,damped=damped,moved=int((abs(moved-v).max(1)>0).sum()),
               position_sha=hashlib.sha256(moved.tobytes()).hexdigest())
    return sc,plane,model,meta,stats

def split_bound(basis,w,goal,n,link,size):
    """Fixed TBN, equal-use weights and one unit output per address. Chord errors per use."""
    q=J.unit((basis*goal[:,None,:]).sum(-1)).double()
    count=torch.bincount(link,minlength=size)
    def energy(index,groups):
        v=q.new_zeros(groups,3).index_add(0,index,q)
        cnt=torch.bincount(index,minlength=groups)
        norm=torch.linalg.vector_norm(v,dim=1)
        half=torch.linalg.vector_norm(torch.cat((v[:,:2],v[:,2:].clamp_min(0)),1),dim=1)
        return (cnt-norm.square()/cnt.clamp_min(1)).clamp_min(0),2*(cnt-norm).clamp_min(0),2*(cnt-half).clamp_min(0)
    var,unit,hem=energy(link,size)
    s=2*link+(w[:,0]>0).long()
    _,signed,half_signed=energy(s,2*size)
    mixed=(torch.bincount(s,minlength=2*size).reshape(-1,2)>0).all(1)
    result={}
    for name,mask in [('single',count==1),('multi',count>1)]:
        k=mask[link]
        d=torch.linalg.vector_norm(n[k]-goal[k],dim=1)
        vals=dict(uses=int(k.sum()),groups=int(mask.sum()),mixed=int(mixed[mask].sum()),
                  neg_z=int((q[k,2]<0).sum()),dispersion=float(var[mask].sum()),unit=float(unit[mask].sum()),
                  hemisphere=float(hem[mask].sum()),unit_w=float(signed.view(-1,2)[mask].sum()),
                  hemisphere_w=float(half_signed.view(-1,2)[mask].sum()),
                  degrees=float(torch.rad2deg(2*torch.asin((.5*d).clamp(0,1))).sum()))
        result[name]=vals
    return result

def eval_samples(sc,buf,model,mode,dev,folder):
    if model is None:return {}
    d=J.Batches(buf,dev)
    actual=torch.as_tensor(np.vstack([np.c_[p.normals,p.tangents] for p in M.parts(sc)]),device=dev)
    rng=torch.Generator(device=dev).manual_seed(713)
    errors=[];conf_total=0;count=0
    from collections import Counter
    parts={'single':Counter(),'multi':Counter()}
    # Held-out geometry is the actual guarded, quantized reconstruction.
    with torch.no_grad():
        for start in range(0,len(d.test),8192):
            subset=d.test[start:start+8192];q,link=d.pick(subset)
            frm=J.Frame.__new__(J.Frame)
            _,cf,n,_,_=J.objective(model,frm,actual,q,link,len(subset),'B' if mode=='shuffle' else mode,rng)
            err=2*torch.asin((torch.linalg.vector_norm(n-q['goal'],dim=1)*.5).clamp(0,1))
            errors.append(torch.rad2deg(err).cpu().numpy())
            basis,w=frm.interpolate(actual,q)
            obs=split_bound(basis,w,q['goal'],n,link,len(subset))
            for k,v in obs.items():parts[k].update(v)
            conf_total+=float(cf)*len(err);count+=len(err)
    a=np.concatenate(errors)
    rows=[]
    for label,c in parts.items():
        row=dict(bucket=label,uses=c['uses'],groups=c['groups'],mixed=c['mixed'],neg_z=c['neg_z'])
        for k in ('dispersion','unit','hemisphere','unit_w','hemisphere_w','degrees'):
            row[k+'_per_use']=c[k]/c['uses'] if c['uses'] else None
        rows.append(row)
    E.writer(folder/'conflict.csv',rows)
    return dict(valid_uses=count,valid_texels=len(d.test),valid_deg=float(a.mean()),
                valid_p95_deg=float(np.percentile(a,95)),valid_conflict=conf_total/count)

def run(job,folder,ready,mo,dev,batch):
    start=time.perf_counter()
    src=ready/(job['asset']+'.glb')
    sc=GS.load_glb_scene(job['asset'],src)
    data,ids,depths,rows=simplify(sc,mo,job['ratio'],job['level'],job['protect'],job['permissive'])
    E.writer(folder/'components.csv',rows)
    base=M.decode_base(C.thaw(data),mo)
    ps,x=carrier(base,depths,job['style'])
    tgt,report=teacher(sc,base,ps,ids,x,mo,job['teacher'])
    E.writer(folder/'teacher.csv',report)
    cfg=dict(job,depths=depths,groups=max(weights(sc),default=-1)+1)
    mode=cfg['variant'];spec=None;times={};buf=None
    root=folder.parent.parent
    bank=root/'textures'/(sc.name+'-'+sc.file_sha256[:12]+'.textures')
    meta,rig=metadata(sc)
    sections={'rig':rig,'base':data}
    if mode in ANALYTIC:
        delta,q=analytic(base,ps,x,tgt,mode)
        if q:sections['geom']=C.freeze(q)
        if mode=='rebake':
            from rebake15 import make
            moved=M.limit_motion(x['pos'],x['pos']+x['rad']*delta,x['faces'])[0]
            bank=folder/'rebaked.textures'
            info=texture_bank(sc,bank,make(sc,base,ids,depths,M.deform(ps,moved),folder))
        else:info=texture_bank(sc,bank)
    else:
        info=texture_bank(sc,bank)
        if cfg['groups']<=0:raise ValueError('Missing normal map')
        key=hashlib.sha256(data+C.js([sc.file_sha256,depths,info['texture_sha'],cfg['points'],2])).hexdigest()[:20]
        cache=root/'samples'/key
        cache.mkdir(parents=True,exist_ok=True)
        payload=cache/'matched.npz'
        if not payload.exists():
            buf,coverage=P.prepare(sc,base,ids,ps,depths,bank,cfg['points'])
            E.writer(cache/'coverage.csv',coverage)
            tmp=cache/'tmp.npz';np.savez(tmp,**buf);tmp.replace(payload)
        else:
            with np.load(payload,allow_pickle=False) as archive:buf=dict(archive)
        (folder/'coverage.csv').write_bytes((cache/'coverage.csv').read_bytes())
        spec,sections['net'],times=J.train(dict(cfg,input=sc.file_sha256,samples_key=key),x,tgt,buf,folder,dev,batch)
    meta.update(experiment=cfg,spec=spec,format='NSC15.1',bank=info)
    path=folder/'surface.n15'
    sizes=C.pack(path,meta,sections)
    (folder/'bank.txt').write_text(os.path.relpath(bank,folder),encoding='utf8')
    rec,baseline,model,meta,stats=decode(path,mo,dev)
    if buf is not None:stats.update(eval_samples(rec,buf,model,mode,dev,folder))
    geom=pose_metrics(sc,rec,baseline,cfg['poses'],cfg['samples'])
    E.writer(folder/'geometry.csv',geom)
    result=dict(asset=sc.name,variant=mode,seed=cfg['seed'],style=cfg['style'],level=cfg['level'],
                source_F=sum(q['source_F'] for q in rows),base_F=sum(q['base_F'] for q in rows),
                lost=sum(q['lost'] for q in rows),draw_F=geom[0]['draw_F'],
                p99=max(q['p99'] for q in geom),angle=max(q['angle'] for q in geom),
                flips=max(q['reversed'] for q in geom),degenerate=max(q['degenerate'] for q in geom),
                stream_B=sum(sizes.values()),total_B=path.stat().st_size+info['texture_B'],
                **{'B_'+k:v for k,v in sizes.items()},**info,**times,**stats,runtime_s=time.perf_counter()-start)
    result['actual_base_ratio']=result['base_F']/result['source_F']
    result['geometry_precheck']=bool(result['p99']<=1000 and result['angle']<=5 and result['flips']==0 and result['degenerate']==0)
    (folder/'result.json').write_bytes(C.js(result))
    print(result,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--job',type=Path);p.add_argument('--ready',type=Path);p.add_argument('--lib',type=Path)
    p.add_argument('--device',default='cuda');p.add_argument('--batch',type=int,default=2048)
    p.add_argument('--decode',type=Path);p.add_argument('--bank',type=Path)
    a=p.parse_args();mo=M.library(a.lib)
    if a.decode:
        sc,_,net,meta,st=decode(a.decode,mo,a.device)
        with attach(sc,a.bank,meta['bank']) as z:
            if z.testzip():raise ValueError('Corrupt texture archive')
            for k in range(len(sc.images)):
                sc.decode_image_rgba(k);sc._img_cache.clear()
        print(json.dumps(st));return
    run(json.loads(a.job.read_text(encoding='utf8')),a.job.resolve().parent,a.ready,mo,a.device,a.batch)
if __name__=='__main__':main()
