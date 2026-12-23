"""Read-only checks on paired results. Incomplete jobs never enter the paired CSV."""
from common16 import *
from run16 import queue,seal,CONTROLS,EXTRA
import argparse

def summarize(root):
    gate=read(root/'gate.json')
    require(gate['status'] in ('GPU_PASS','CPU_ONLY') and gate['proof']==seal(root),'unverified preflight')
    for q in gate['rows']:
        folder=root/'checked'/q['asset']
        require(q['stage']==S.sha(folder/'stage.json'),'changed stage')
        for name,expected in read(folder/'stage.json')['hashes'].items():
            require(S.sha(folder/name)==expected,'changed '+name)
    rows=[];pairs=[];pending=[];trained={}
    def measure(d,asset,mode,seed,role):
        r=read(d/'verified.json')
        formal=gate['status']=='GPU_PASS'
        require(r['asset']==asset and r['formal']==formal and not r['hybrid'],'wrong evaluation kind')
        rec=dict(asset=asset,method=mode,seed=seed,role=role,archive_B=r['archive_B'],
                 base_ratio=r['base_ratio'],draw_F=r['poses'][0]['draw_F'],lost=r['lost'],
                 p99=max(q['p99'] for q in r['poses']),reversed=max(q['reversed'] for q in r['poses']),
                 degenerate=max(q['degenerate'] for q in r['poses']),angle=max(q['angle'] for q in r['poses']),
                 mean_db=float(np.mean([q['psnr_db'] for q in r['views']])),
                 worst_roi_db=min(q['roi_db'] for q in r['views']),
                 min_iou=min(q['iou'] for q in r['views']),min_edge=min(q['edge_corr'] for q in r['views']),
                 max_mae=max(q['albedo_mae_u8'] for q in r['views']),frame_B=r['frames_B'],grid_B=r['grid_B'],
                 p50_ms=r['warm_draw']['p50_ms'] if formal else None,
                 p95_ms=r['warm_draw']['p95_ms'] if formal else None,
                 strict_le10=r['gate']['strict_le10'] if formal else None,
                 strict_any_base=r['gate']['strict_any_base'] if formal else None)
        rows.append(rec)
        return rec
    for a in ASSETS:
        measure(root/'guardfit'/a/'C',a,'C',17,'smoke_3_steps')
        if gate['status']=='GPU_PASS':
            for v in CONTROLS+(EXTRA if a=='Whirlwind-4K' else ()):
                measure(root/'guardfit'/a/v,a,v,None,'control')
    for a,v,s in queue():
        folder=root/'jobs'/a/str(s)/v
        if not (folder/'done.json').exists():
            pending.append([a,v,s]);continue
        ticket=read(folder/'done.json')
        for key,path in [('result',folder/'verified.json'),('fit',folder/'fit.json'),('stream',folder/'surface.n15'),
                         ('preflight',root/'gate.json')]:
            require(ticket[key]==S.sha(path),'changed '+key)
        cfg=read(folder/'fit.json')['cfg']
        require((cfg['asset'],cfg['variant'],cfg['seed'],cfg['steps'],cfg['resolution'])==(a,v,s,2400,128)
                and cfg['stage_hash']==S.sha(root/'checked'/a/'stage.json'),'not a paired job')
        trained[a,s,v]=measure(folder,a,v,s,'trained')
    for (a,s,v),r in trained.items():
        for before,after in [('S','J'),('J','A'),('J','B'),('B','C'),('B','Cw'),('C','Cw'),('stop','B')]:
            if v!=after or (a,s,before) not in trained:continue
            b=trained[a,s,before]
            require(r['draw_F']==b['draw_F'] and r['base_ratio']==b['base_ratio'],'unmatched geometry budgets')
            pairs.append(dict(asset=a,seed=s,before=before,after=after,
                delta_bytes=r['archive_B']-b['archive_B'],delta_db=r['mean_db']-b['mean_db'],
                delta_roi_db=r['worst_roi_db']-b['worst_roi_db'],delta_p99_ppm=r['p99']-b['p99'],
                both_strict_10=r['strict_le10'] and b['strict_le10']))
    E.writer(root/'metrics.csv',rows)
    E.writer(root/'pairs.csv',pairs)
    state='CPU_ONLY' if gate['status']=='CPU_ONLY' else ('PARTIAL' if pending else 'COMPLETE')
    print(state,'trained',len(trained),'pending',len(pending),'pairs',len(pairs))
    save(root/'summary.json',dict(status=state,completed=len(trained),pending=pending,pairs=len(pairs)))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    summarize(p.parse_args().out)
