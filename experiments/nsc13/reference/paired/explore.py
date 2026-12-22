from pathlib import Path
import json,pandas as pd
root=Path(__file__).resolve().parent
a=pd.read_csv(root/'all.csv')
m=pd.read_csv(root/'minimum.csv')
table=''
for k,label in zip(['rock','plate','leather','wall','wave','foil','BoomBox','Corset'],['岩石','金属板','皮革','砖墙','合成波面','合成薄片','BoomBox','Corset']):
    table+='<tr><td>'+label+'</td>'
    for kind in 'NID':
        b=m[(m.asset==k)&(m.method==kind)&m.held_ok]
        val=f'{b.gzip.mean():,.1f} B  /  {b.held_db.mean():.2f}' if len(b)==2 else '未通过'
        table+='<td>'+val+'</td>'
    table+='</tr>'
data=a['asset seed method g m gzip p99 dev_db held_db dev_ok held_ok n_p95'.split()].to_json(orient='values',double_precision=9)
(root/'NSC-vs-NTC.html').write_text((root/'explorer.template').read_text(encoding='utf-8').replace('__ROWS__',data).replace('__TABLE__',table),encoding='utf-8')
