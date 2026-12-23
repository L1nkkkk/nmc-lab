"""Produce one complete file. Decode needs the archive, libraries and code only."""
from common16 import *
import shutil, tempfile, zipfile
from contextlib import contextmanager
import container13 as K

def pack(out,surface,bank=None,oct8=None,hybrid=None):
    meta,chunks=C.unpack(surface)
    exp=meta['experiment']
    full=exp['variant']=='flat' and exp['ratio']==1
    require((oct8 is not None)==full,'full topology requires its paid frame segment')
    require((hybrid is None)!=(bank is None),'supply exactly one material backend')
    items={}
    if bank is not None:
        require(S.sha(bank)==meta['bank']['texture_sha'],'wrong texture archive')
        items.update({'surface.n15':surface,'maps.zip':bank})
    else:
        require(K.decode_ns13_container(hybrid)['geom_blob']==surface.read_bytes(),'wrong inner surface')
        items['combined.ns13']=hybrid
    if full:items['oct8.seg']=oct8
    manifest=dict(version=1,source=meta['bank']['input'],mode=exp['variant'],asset=meta['name'],
                  net='net' in chunks,oct8=full,hybrid=hybrid is not None,
                  hashes={k:hexhash(v) if isinstance(v,bytes) else S.sha(v) for k,v in items.items()})
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix('.partial')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_STORED) as z:
        z.writestr('manifest.json',C.js(manifest))
        for key,v in items.items():
            if isinstance(v,bytes):z.writestr(key,v)
            else:z.write(v,key)
    tmp.replace(out)
    return out

def hybrid_bytes(sc,surface,slots,aux,holo,res):
    # The NS13 geometry blob is the original complete n15 stream, including rig and metadata.
    b=surface.read_bytes()
    info=dict(variant='N16',q_bits=16,pos_idx_bytes=len(b),invariant_bytes=0,repair_bytes=0,
              total_geom_pkg_bytes=len(b),pkg_bytes=b)
    return K.pack_ns13_container(sc,'N16',info,slots,aux,holo,res)

def hybrid_check(sc,dec):
    m=dec['manifest']
    require(m['scene']==sc.name and m['geom_variant']=='N16','wrong hybrid source')
    require([v['name'] for v in m['mat_meta']]==[v.name for v in sc.materials],'wrong material table')
    require(set(dec['slot_to_uid'])=={m.slot_id for m in sc.materials if m.is_pbr_8ch},'incomplete slot map')
    for m in sc.materials:
        s=m.slot_id;aux=dec['aux_decoded'][s]
        for present,k in ((m.emissive_img is not None,'em_mips_bc7'),(m.clearcoat_img is not None,'cc_mips_bc4'),
                          (not m.is_pbr_8ch and m.base_img is not None,'ho_mips_bc7')):
            require(present==bool(aux[k]),'aux mismatch '+k)
        if m.is_pbr_8ch:
            t=dec['unique_tex'][dec['slot_to_uid'][s]]
            require(t['kind'] in ('route_a','fntc_b'),'unsupported or unverified material mode')
            if t['kind']=='fntc_b':
                require(t['W_fp16'].shape==(9,8) and np.isfinite(t['W_fp16']).all(),'bad head')
                require(len(t['mips_f0'][0])==t['r0']**2 and len(t['mips_f1'][0])==t['r1']**2,'bad BC7 dimensions')

def tiny_hybrid(ready,surface,mo,device):
    """Transport test only. One shared, genuinely BC7-compressed Beast material."""
    from tex_codecs import encode_fntc_b0_slot
    sc=GS.load_glb_scene('Beast',check_source(ready,'Beast'))
    keys={(m.base_img,m.normal_img,m.mr_img,m.occ_img,m.metallic_factor>0) for m in sc.materials}
    require(len(keys)==1 and all(m.is_pbr_8ch for m in sc.materials),'not a shared PBR material')
    target=GS.downsample_8ch_target(sc.build_slot_8ch_u8(0),128)
    b=encode_fntc_b0_slot(target,r0_scale=2,steps=3,batch_size=2048,device=device)
    b.update(dedup_key=0,kind='fntc_b',w=128,h=128)
    rec=decode_surface(surface,mo)[0]
    return hybrid_bytes(rec,surface,{m.slot_id:b for m in sc.materials},{},{},128)

def extract(path,root):
    with zipfile.ZipFile(path) as z:
        files=z.namelist()
        require(len(set(files))==len(files) and all(i.compress_type==zipfile.ZIP_STORED for i in z.infolist()),'invalid directory')
        m=json.loads(z.read('manifest.json'))
        fields={'combined.ns13'} if m['hybrid'] else {'surface.n15','maps.zip'}
        if m['oct8']:fields.add('oct8.seg')
        require(m['version']==1 and set(m['hashes'])==fields and set(files)==fields|{'manifest.json'},'missing or unexpected members')
        for k in fields:
            with z.open(k) as f,(root/k).open('wb') as out:shutil.copyfileobj(f,out,1<<20)
            require(S.sha(root/k)==m['hashes'][k],'corrupt member '+k)
    return m

@contextmanager
def decode(path,mo,device):
    with tempfile.TemporaryDirectory(dir=path.parent) as td:
        root=Path(td);m=extract(path,root)
        surface=root/'surface.n15';dec=None
        if m['hybrid']:
            dec=K.load_ns13(root/'combined.ns13')
            surface.write_bytes(dec['geom_blob'])
        sc,flat,net,meta,stats=decode_surface(surface,mo,device)
        exp=meta['experiment']
        require(meta['format']=='NSC16.1' and meta['name']==m['asset'] and meta['bank']['input']==m['source']
                and exp['variant']==m['mode'] and m['net']==(net is not None)
                and m['oct8']==(m['mode']=='flat' and exp['ratio']==1.),'manifest differs from payload')
        require(meta['mapping']==S.weights(sc),'bad layer mapping')
        original=None
        if m['oct8']:
            original=sc
            sc=with_frames(sc,(root/'oct8.seg').read_bytes())
        bank=None
        if dec is None:bank=S.attach(sc,root/'maps.zip',meta['bank'])
        else:hybrid_check(sc,dec)
        try:
            info=dict(meta=meta,stats=stats,carrier_sha=digest_arrays(**C.unpack(surface)[1]['base']),stream_sha=S.sha(surface),archive_B=path.stat().st_size,
                      archive_sha=S.sha(path),frames_B=(root/'oct8.seg').stat().st_size if m['oct8'] else 0)
            yield sc,flat,net,original,dec,info
        finally:
            if bank:bank.close()
