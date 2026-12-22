"""Validate rows and select on development views only. Preserves all held-view outcomes."""
from pathlib import Path
import hashlib,gzip
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
if len(list(out.glob('*runs_*.csv')))==32:
    for frag,fn in [('runs','all'),('views','views')]:
        z=sorted(out.glob('*'+frag+'_*.csv'))
        assert len(z)==32
        with (out/(fn+'.csv')).open('wb') as w:
            for i,path in enumerate(z):
                with path.open('rb') as inp:
                    if i:next(inp)
                    w.write(inp.read())
r=pd.read_csv(out/'all.csv')
v=pd.read_csv(out/'views.csv')
k=['asset','seed','method']; uid=k+['g','m']
assert len(r)==960 and len(r.groupby(k))==48 and r.groupby(k).size().eq(20).all() and len(v)==9600
assert not r.duplicated(uid).any() and not v.duplicated(uid+['view']).any()
assert (v.split==np.where(v.view<6,'dev','held')).all() and set(v.view)==set(range(10))
t=r.set_index(uid).sort_index()
geom=(t.p99<=100)&(t.angle<=2)&(t.nonman<=t.src_nonman)&(t.border==t.src_border)&(t[['flips','newdeg','splits','new_pairs']]==0).all(axis=1)
assert (geom==t.geom_ok).all()
for phase in ['dev','held']:
    views=v[v.split==phase].groupby(uid)
    for sub,a in [('db',views.db.mean()),('iou',views.iou.min()),('worst',views.db.min()),('tile',views.worst_tile.min())]:
        assert np.allclose(t[phase+'_'+sub],a,atol=1e-7,rtol=1e-8)
    gate=geom&(t.n_p95<=12)&(t[phase+'_db']>=32)&(t[phase+'_worst']>=28)&(t[phase+'_iou']>=.99)
    assert (gate==t[phase+'_ok']).all()
assert ((r.dev_ok&r.held_ok)==r.ok).all()
passed=r[r.dev_ok].sort_values(['gzip','g','m'])
chosen=passed.drop_duplicates(k).sort_values(k)
chosen.to_csv(out/'minimum.csv',index=False)
print('Minimum rate selection',len(chosen),'held passes',sum(chosen.held_ok))
print('num assets with two passing seeds by method',chosen.loc[chosen.held_ok].groupby('method').asset.nunique().to_dict())
common=chosen.groupby('asset').held_ok.sum()
s=chosen[chosen.asset.isin(common[common==6].index)]
print('common',s.asset.unique(),s.groupby('method')[['gzip','raw']].sum()/2)
s.groupby(['asset','method'])[['gzip','raw','p99','n_p95','dev_db','held_db']].mean().to_csv(out/'common.csv')
budget=passed[(passed.asset=='rock')&(passed.p99<=10)&(passed.gzip<=240000)].sort_values(['dev_db','gzip'],ascending=[False,True]).drop_duplicates(k).sort_values(k)
budget.to_csv(out/'rock_budget.csv',index=False)
print('Budget',budget.groupby('method')[['gzip','raw','p99','held_db']].mean())
for i in budget.itertuples():
    f=out/'streams'/('rock-%s-%d.s10.gz'%(i.method,i.seed))
    if not f.is_file(): continue
    b=gzip.decompress(f.read_bytes())
    print(f.name, 'matches stored example', len(b)==i.raw and f.stat().st_size==i.gzip and hashlib.sha256(b).hexdigest()==i.sha256)
if (out/'cpu.csv').exists():
    c=pd.read_csv(out/'cpu.csv')
    print(c.groupby('method').ms.quantile([.5,.95]))
