"""Regenerate from actual completed stages. Leaves all missing observations blank."""
from pathlib import Path
import csv, json, statistics
from collections import defaultdict,Counter

def read(p):return json.loads(p.read_text(encoding='utf8'))
def table(p,rows):
    columns=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        if columns:
            w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)

PAGE="""<!doctype html><meta charset=utf-8><title>NSC 15 · 局部检查</title>
<style>body{background:#13191f;color:#dbe8f0;font:16px system-ui;margin:20px}select,button{background:#233442;color:#f0f7ff;font:inherit;padding:7px;margin:4px 0;border:1px solid #445263;border-radius:5px}button:hover{background:#38526b} a{color:#6bd5de}#canvas{overflow:auto;height:72vh;background:#282a30;margin-top:12px} #pic{display:block;image-rendering:pixelated}small{color:#adbecb}</style>
<h2>NSC 15　近景逐像素检查</h2>
<select id="case"></select> <select id="angle"></select> <select id="mode"></select>
<button id="swap">切换参考 / 重建 (空格)</button> <button id="diff">PBR 误差 ×4</button> <button id="zoom">1:1 / 2×</button>
<p id="info"></p><small>裁切范围取自参考图。误差图固定取主 PBR。下列链接打开完整主 PBR 帧。</small>
<a id="ref">原图</a>　<a id="rec">重建</a>　<a href="summary.csv">总表</a>　<a href="pairs.csv">配对</a>
<div id="canvas"><img id="pic"></div><script>
const rows=DATA,el=id=>document.getElementById(id),field=id=>el(id).value;
let group=[],current=[],state=0,scale=1;
function choices(key,data){let a=el(key),old=a.value;a.replaceChildren(...[...new Set(data)].map(x=>new Option(x,x)));if(data.includes(old))a.value=old}
function show(){let r=current.find(x=>x.variant===field('mode'));if(!r)return;
let b=r.root+'/'+r.view+'-',c=r.variant;
let tag=state===2?'err4':(state===1?'ref'+(['clay','color'].includes(c)?'-'+c:''):c)+'-roi';
el('info').textContent=[['重建','参考','PBR 绝对误差 ×4'][state], r.width+' × '+r.height, '窗口 '+r.x+', '+r.y, 'ROI PSNR '+Number(r.roi_psnr_db).toFixed(2)+' dB','边缘 '+Number(r.roi_edge_corr).toFixed(3),'锐度比 '+Number(r.roi_sharp_ratio).toFixed(3)].join('　');
el('ref').href=b+'ref.png';el('rec').href=b+'pbr.png';el('pic').src=b+tag+'.png'}
function mode(){state=0;show()}
function angle(){current=group.filter(x=>x.view===field('angle'));choices('mode',current.map(x=>x.variant));mode()}
function choose(){group=rows.filter(x=>x.case===field('case'));choices('angle',group.map(x=>x.view));angle()}
el('case').onchange=choose;el('angle').onchange=angle;el('mode').onchange=mode;
el('swap').onclick=()=>{state=state===1?0:1;show()};el('diff').onclick=()=>{state=2;show()};
document.onkeydown=e=>{if(e.code==='Space'){e.preventDefault();if(!e.repeat)el('swap').click()}};
el('pic').onload=()=>{el('pic').width=el('pic').naturalWidth*scale};
el('zoom').onclick=()=>{scale=3-scale;el('pic').onload()};
choices('case',rows.map(x=>x.case));if(rows.length)choose();else el('info').textContent='暂未完成配对渲染。'
</script>"""

def summarize(out):
    files=[*sorted((out/'cases').glob('*/screen/render.json')),*sorted((out/'audit').glob('*/screen/render.json'))]
    views=[];byname=defaultdict(list)
    for j in files:
        p=j.parent/'views.csv'
        if not p.exists():continue
        name=p.parent.parent.name
        with p.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                frame=dict(case=name,root=p.parent.relative_to(out).as_posix(),**r)
                views.append(frame);byname[name].append(r)
    rows=[];pairs=[]
    for p in sorted((out/'cases').glob('*/result.json')):
        d=p.parent;name=d.name
        r=dict(case=name,replayed=(d/'verified.json').exists(),**read(p))
        img=[x for x in byname[name] if x['variant']=='pbr']
        r['views']=len(img)
        if img:
            r['mean_roi_db']=statistics.mean(float(x['roi_psnr_db']) for x in img)
            r['worst_roi_db']=min(float(x['roi_psnr_db']) for x in img)
            r['min_edge']=min(float(x['roi_edge_corr']) for x in img)
            r['min_iou']=min(float(x['iou']) for x in img)
            r['mean_db']=statistics.mean(float(x['psnr_db']) for x in img)
            r['pbr_screen']=bool(r['replayed'] and r['geometry_precheck'] and not r['lost'] and
                r['mean_db']>=32 and r['min_iou']>=.99 and r['min_edge']>=.9 and r['worst_roi_db']>=28 and
                len(img)>=4 and all(int(x['width'])==3840 and int(x['height'])==2160 and
                x['roi_valid']=='True' and .9<=float(x['roi_sharp_ratio'])<=1.1 and float(x['psnr_db'])>=28 for x in img))
        rows.append(r)
    dic={r['case']:r for r in rows}
    for a in rows:
        if not a['replayed']:continue
        prefix,variant,seed=a['case'].rsplit('-',2)
        for v,w in [('S','J'),('J','A'),('J','B'),('A','C'),('B','C'),('J','C'),('C','Cw'),('disp8','rebake'),('rebake','C')]:
            if v!=variant:continue
            b=dic.get(prefix+'-'+w+'-'+seed)
            if not b or not b['replayed'] or b['input']!=a['input']:continue
            aa,bb=[read(out/'cases'/r['case']/'job.json') for r in (a,b)]
            if any(aa[k]!=bb[k] for k in aa if k!='variant'):continue
            rr=dict(left=a['case'],right=b['case'],same_texture=a['texture_sha']==b['texture_sha'],
                    pair_1pct=abs(b['total_B']/a['total_B']-1)<=.01 and abs(b['draw_F']/a['draw_F']-1)<=.01)
            for k in ('total_B','draw_F','p99','angle','flips','valid_deg','valid_p95_deg','mean_roi_db','worst_roi_db','min_edge','mean_db','bc5_zstd_B'):
                if k in a and k in b:rr['delta_'+k]=b[k]-a[k]
            pairs.append(rr)
    for tag in ('conflict','gradients','coverage','teacher','geometry','components','warm_draw'):
        records=[]
        for kind in ('cases','audit'):
            for f in sorted((out/kind).glob('*/screen/warm_draw.csv' if tag=='warm_draw' else '*/'+tag+'.csv')):
                with f.open(encoding='utf-8-sig') as fp:
                    for x in csv.DictReader(fp):
                        records.append(dict(case=f.relative_to(out/kind).parts[0],**x))
        if records:table(out/(tag+'.csv'),records)
    plan=read(out/'plan.json') if (out/'plan.json').exists() else []
    events=[]
    if (out/'events.jsonl').exists():
        for line in (out/'events.jsonl').read_text(encoding='utf8').splitlines():
            try:events.append(json.loads(line))
            except ValueError:pass
    last={e['task']:e['status'] for e in events}
    status=[]
    for i in plan:
        n=i['name'];r=dic.get(n)
        stage=('rendered' if r.get('views') and r['replayed'] else 'decoded' if r['replayed'] else 'encoded') if r else (
               'checkpoint' if (out/'cases'/n/'checkpoint.pt').exists() else 'started' if (out/'cases'/n).exists() else 'pending')
        status.append(dict(case=n,stage=stage,last_event=last.get(n,'')))
    table(out/'status.csv',status);table(out/'summary.csv',rows);table(out/'views.csv',views)
    table(out/'pairs.csv',pairs);table(out/'failed_attempts.csv',[e for e in events if e['status']=='failed'])
    (out/'index.html').write_text(PAGE.replace('DATA',json.dumps(views).replace('<','\\u003c')),encoding='utf8')
    title=read(out/'lock.json')['profile'] if (out/'lock.json').exists() else 'untracked'
    lines=[f'# NSC 15 · {title} 阶段汇总','',
           '本次队列状态 '+str(dict(Counter(i['stage'] for i in status)))+'。汇总表包含本输出目录中的所有历史组。',
           '', '[原像素检查](index.html) · [全部观测](views.csv) · [右减左](pairs.csv) · [异常](failed_attempts.csv)',
           '', '以下只列独立回读后的结果。P99 取姿势与双方向中最坏值。角度为最坏方向的平均面法线角。'
           'PBR 初筛缺少跨 LOD、颜色、裂缝、真机耗时等完整验收。不得据此宣称整包压缩胜出。',
           '', '|案例|基模面|绘制面|整包 B|P99 ppm|角度 °|翻面|最差 ROI dB|最小边缘相关|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if not r['replayed']:continue
        def fmt(k):return str(round(r[k],3)) if k in r else '—'
        lines.append('|'+'|'.join([r['case']]+[fmt(k) for k in ('base_F','draw_F','total_B','p99','angle','flips','worst_roi_db','min_edge')])+'|')
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
