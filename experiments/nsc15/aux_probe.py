"""Check BC4 row layout, alpha preservation and top mip zstd totals for local Whirlwind."""
from pathlib import Path
import argparse,io,struct,json,csv,hashlib,gc
from PIL import Image
import numpy as np
import ispc_texcomp as bc,texture2ddecoder as td,zstandard as zstd
def pipe(x,fmt):
    h,w=x.shape[:2]
    assert x.flags.c_contiguous and x.dtype==np.uint8 and w%4==h%4==0
    src=bc.RGBASurface(x.tobytes(),w,h,x.strides[0])
    if fmt=='bc4':
        enc=bc.compress_blocks_bc4(src)
        rec=np.frombuffer(td.decode_bc4(enc,w,h),'u1').reshape(h,w,4)[:,:,2].copy()
    else:
        enc=bc.compress_blocks_bc7(src,bc.BC7EncSettings.from_profile(fmt))
        rec=np.frombuffer(td.decode_bc7(enc,w,h),'u1').reshape(h,w,4)[:,:,[2,1,0,3]]
    return len(zstd.ZstdCompressor(level=9).compress(enc)),rec
def toy():
    x=np.full((4,8),23,'u1'); x[:,4:]=200
    rgba=np.dstack([x,x,x,np.full_like(x,255)])
    a=pipe(rgba,'bc4')[1];b=pipe(x,'bc4')[1]
    print('two-block ramp GT',x[0],'RGBA input',a[0],'R8 input',b[0],flush=True)
    assert np.array_equal(x,b) and not np.array_equal(x,a)
def read(glb):
    items={}
    with glb.open('rb') as f:
        f.seek(12);n,t=struct.unpack('<II',f.read(8));j=json.loads(f.read(n))
        start=f.tell()+8
        for mat in j['materials']:
            w=[('emissive',mat.get('emissiveTexture')),('clearcoat',mat.get('extensions',{}).get('KHR_materials_clearcoat',{}).get('clearcoatTexture'))]
            if mat['name']=='Hologram':w+=[('base_Hologram',mat['pbrMetallicRoughness']['baseColorTexture'])]
            for usage,tex in w:
                if tex is None:continue
                idx=j['textures'][tex['index']]['source']
                v=j['bufferViews'][j['images'][idx]['bufferView']]
                f.seek(start+v.get('byteOffset',0))
                items['img'+str(idx)]=(usage,f.read(v['byteLength']))
    return items
def evaluate(k,usage,raw):
    src=Image.open(io.BytesIO(raw));x=np.asarray(src.convert('RGBA'))
    gray=src.mode=='L'
    has_alpha=np.min(x[:,:,3])<255
    old,rec=pipe(x,'bc4' if gray else 'veryfast')
    if gray:
        ref=np.asarray(src);new,rec2=pipe(ref,'bc4');ch='luminance'
    elif has_alpha:
        ref=x[:,:,3];new,rec2=pipe(x,'alpha_veryfast');ch='alpha'
        rec=rec[:,:,3];rec2=rec2[:,:,3]
    else:
        ref=x[:,:,:3];ch='rgb';new=old;rec=rec[:,:,:3];rec2=rec
    def mae(y):
        return sum(int(np.abs(ref[i:i+64].astype('i2')-y[i:i+64]).sum()) for i in range(0,len(ref),64))/ref.size
    row=dict(image=k,usage=usage,mode=src.mode,channel=ch,png_B=len(raw),original_script_B=old,corrected_B=new,
             old_MAE_u8=mae(rec),new_MAE_u8=mae(rec2))
    print(row,flush=True)
    return row
def main(path):
    toy()
    items=read(path)
    f=io.BytesIO()
    np.savez(f,**{k:np.frombuffer(v,'u1') for k,(u,v) in items.items()})
    print('aux npz zstd7 bytes',len(zstd.ZstdCompressor(level=7).compress(f.getvalue())),flush=True)
    rows=[]
    for k,(u,v) in items.items():
        rows.append(evaluate(k,u,v));gc.collect()
    with open('aux.csv','w',newline='',encoding='utf8') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('all',[(k,sum(r[k] for r in rows)) for k in ('png_B','original_script_B','corrected_B')])
    print('gray MAE',*[np.mean([r[k] for r in rows if r['mode']=='L']) for k in ('old_MAE_u8','new_MAE_u8')])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--glb',type=Path,required=True)
    main(p.parse_args().glb)
