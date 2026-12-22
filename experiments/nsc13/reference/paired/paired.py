"""Run from the NSC10 audit kit's repro directory, using its original encoders and decoder."""
import csv, gzip, hashlib, sys, time
from pathlib import Path
import learn as L
import eval10 as E
from format10 import parse, decode, stream, anchor, base, merge
from common import np, sheet, dataset, astc, rgbaxyz, atlas
from draw import Draw, cams, metrics, matmetrics
from functools import lru_cache
from rewrap import split

out = Path(__file__).resolve().parent
def encode_i(data, p, b, net):
    v,gs,m,em=data
    parts=base(v,gs,p,b,'I')
    if em is not None:
        parts[0]["glow"]=astc(rgbaxyz(em),6)
    if p:
        L.explicitenc(v,parts,b,True)
    parts[0].update(net)
    return stream(parts,'I',p)

def encode_d(data, p, orig, gb, mb):
    # The original fit is independent of the two residual bit widths.
    # Re-quantize closed loop with the ORIGINAL learned predictor, means and scales.
    v,gs,m,em=data
    a=1 if p else 3
    _,_,d,_=parse(orig)
    parts=split(orig)
    head=parts[0]
    vb,_=anchor(d,p)
    mc=(L.sample(m.astype('f')/255,vb[:,10:12]) if not p else m.reshape(-1,8).astype('f')/255)
    tar=np.c_[v[:,3-a:3]-vb[:,3-a:3],mc]
    y=L.standard(tar,head['scale'])
    ids=L.groups(d,p)
    head['depth']=np.array([gb,mb],'u1')
    vals=np.zeros_like(y)
    for i,idx in enumerate(ids):
        pred=L.predD(vals,np.concatenate(ids[:i]) if i else [],idx,vb,p,head,True)
        delta=y[idx]-pred
        sf=[]
        for k,key,sl in ((gb,"geom",slice(None,a)),(mb,"mat",slice(a,None))):
            top=2**(k-1)-1
            r=delta[:,sl]
            step=np.maximum(np.abs(r).max(0),1e-7)/top
            q=np.rint(r/step).clip(-top,top)
            vals[idx,sl]=pred[:,sl]+q*step
            parts[i][key]=L.bits((q+top).astype('u2'),k)
            sf.extend(step)
        parts[i]['sf']=np.array(sf,'f')
    return stream(parts,'D',p)

def sim(name,dr,seed,third=False):
    data=dataset(name)
    v,gs,m,e=data
    p=sheet(name)
    f=gs[-1]
    dr.frame(v)
    cam=cams(name)+E.extra(name)
    refs=E.draw(dr,(v,f,m,e),cam)
    mask=(np.ones(m.shape[:2],bool) if p else atlas(v,f,np.ones((len(v),8),'f'),128)[1]>0)
    ref=E.intersect(v,E.ctri(f))
    bb,nn=E.edges(v,f)
    geom={}
    rows=[]; detail=[]
    def call(method,gq,tq,b):
        packed=gzip.compress(b,6,mtime=0)
        model=(decode_n if method=='N' else decode)(gzip.decompress(packed))
        w,g,tex,em=model
        key=hashlib.sha256(w.tobytes()+g.tobytes()).digest()
        if key not in geom: geom[key]=E.geometry(v,f,w,g,ref)
        d=dict(asset=name,method=method,seed=seed,g=gq,m=tq,raw=len(b),gzip=len(packed),sha256=hashlib.sha256(b).hexdigest())
        d.update(geom[key])
        d.update(matmetrics(m,tex,mask))
        views=[metrics(x,y) for x,y in zip(refs,E.draw(dr,model,cam))]
        for i,x in enumerate(views):
            detail.append(dict(asset=name,method=method,seed=seed,g=gq,m=tq,view=i,split="dev" if i<6 else "held",**x))
        gate=bool(d['p99']<=100 and d['angle']<=2 and d['nonman']<=nn and d['border']==bb and all(d[k]==0 for k in ['flips','new_pairs','newdeg','splits']))
        d.update(geom_ok=gate,src_nonman=nn,src_border=bb,src_pairs=len(ref))
        for k,z in [('dev',views[:6]),('held',views[6:])]:
            d[k+'_db']=np.mean([x['db'] for x in z])
            d[k+'_worst']=min(x['db'] for x in z)
            d[k+'_iou']=min(x['iou'] for x in z)
            d[k+'_tile']=min(x['worst_tile'] for x in z)
            d[k+'_ok']=bool(gate and d['n_p95']<=12 and d[k+'_iou']>=.99 and d[k+'_worst']>=28 and d[k+'_db']>=32)
        d['ok']=d['dev_ok'] and d['held_ok']
        rows.append(d)
    if third:
        from feature_ntc import make_materials,encode_n,decode_n
        for k,net in make_materials(name,m,seed):
            for g in (range(8,13) if p else range(12,17)):
                b=encode_n(data,p,g,net)
                call('N',g,k,b)
    else:
        for k in [4,8,12,16]:
            L.t.manual_seed(seed)
            np.random.seed(seed)
            net=L.I(m,350,k)
            for g in (range(8,13) if p else range(12,17)):
                b=encode_i(data,p,g,net)
                if (g,k)==((10 if p else 12),8):
                    assert b==L.compress(data,p,'I',1,seed)
                call('I',g,k,b)
        orig=L.compress(data,p,'D',1,seed)
        for gb in range(5,10):
            for mb in [3,4,5,6]:
                b=encode_d(data,p,orig,gb,mb)
                for r,pr in enumerate([(5,3),(7,4),(9,6)]):
                    if (gb,mb)==pr:
                        assert b==L.compress(data,p,'D',r,seed)
                call('D',gb,mb,b)
    for tag,z in [('runs',rows),('views',detail)]:
        if third: tag='feature'+tag
        with (out/f'{tag}_{name}_{seed}.csv').open('w',newline='') as fp:
            w=csv.DictWriter(fp,list(z[0]))
            w.writeheader()
            w.writerows(z)
    for method in (['N'] if third else ['I','D']):
        a=[r for r in rows if r['ok'] and r['method']==method]
        print(name,seed,method,len(a),min([(r['gzip'],r['g'],r['m'],round(r['p99'],2),round(r['held_db'],2)) for r in a],default='fail'),flush=True)
if __name__=='__main__':
    third="--ntc" in sys.argv
    if third: sys.argv.remove("--ntc")
    dr=Draw(192)
    print(dr.ctx.info['GL_RENDERER'],flush=True)
    for name in (sys.argv[2:] or ['rock','plate','wall','leather','wave','foil','BoomBox','Corset']):
        sim(name,dr,int(sys.argv[1]),third)
