"""Paid geometry controls. Selection has no access to validation or posed scores."""
from common16 import *
import stage16 as P
import csv

def schedule(components,rows,budget,policy):
    require(policy in ('uniform','conflict','signed'),'unknown allocator')
    importance={}
    for r in rows:
        part=int(r['part'])
        require(part not in importance,'duplicate part')
        require(components[part]['name']==r['name'],'wrong primitive map')
        if components[part]['protected']:continue
        require(int(r['train_uses'])>0,'no train observations')
        score=float(r['train_signed_conflict' if policy=='signed' else 'train_conflict'])
        require(0<=score<=4,'conflict outside chord range')
        importance[part]=score
    active=[i for i,c in enumerate(components) if not c['protected']]
    require(active and set(active)==set(importance),'missing train conflict')
    size=sum(c['base_F'] for c in components)
    require(size<=budget,'carrier alone exceeds draw budget')
    level=[0]*len(components)
    # Same primitive granularity and fixed Q16 base for all strategies. No claim of
    # global optimality. Exact added draw count for each independent primitive.
    while True:
        choices=[]
        for i in active:
            d=level[i];k=components[i]['base_F']
            cost=3*k*4**d
            if d<2 and size+cost<=budget:
                weight=1 if policy=='uniform' else importance[i]
                if weight>0:choices.append((weight*components[i]['source_F']/((4**d)*cost),-i,cost))
        if not choices:break
        _,minus_i,cost=max(choices);level[-minus_i]+=1;size+=cost
    require(size==sum(c['base_F']*4**d for c,d in zip(components,level))<=budget,'cost mismatch')
    return level,size,importance

def control(stage,ready,folder,mo,policy):
    receipt,_=P.restore(stage);cfg=receipt['cfg']
    name=cfg['asset'];src=GS.load_glb_scene(name,check_source(ready,name))
    bank=C.unpack(stage/'disp8'/'surface.n15')[0]['bank']
    if policy=='direct25':
        cfg=dict(cfg,level=0,ratio=.25,style='flat',allocator=policy)
        _,d,_,level,components=P.protected(src,mo,.25,0)
        path=P.encode(src,folder,d,level,cfg,bank,'flat')
    else:
        split,d,ids,_,components=P.protected(src,mo,cfg['ratio'],cfg['level'])
        with (stage/'parts.csv').open(encoding='utf8') as f:rows=list(csv.DictReader(f))
        _,_,_,_,ref=P.protected(src,mo,.25,0)
        cap=sum(c['base_F'] for c in ref)
        level,size,score=schedule(components,rows,cap,policy)
        require(policy=='uniform' or any(score.values()),'no measurable conflict; skip this policy')
        cfg=dict(cfg,allocator=policy,budget_F=cap)
        base=M.decode_base(C.thaw(d),mo);ps,x=S.carrier(base,level,cfg['style'])
        tgt,_=S.teacher(split,base,ps,ids,x,mo,'uv')
        path=P.encode(src,folder,d,level,cfg,bank,'disp8',geom=C.qdisp(base,ps,tgt))
        E.writer(folder/'allocation.csv',[dict(part=i,level=l,draw_F=c['base_F']*4**l,
                  train_score=score.get(i),protected=c['protected']) for i,(c,l) in enumerate(zip(components,level))])
    rec=decode_surface(path,mo)[0]
    require(sum(len(p.faces) for p in M.parts(rec))==sum(c['base_F']*4**l for c,l in zip(components,level)),'decoded triangle count')
    return path
