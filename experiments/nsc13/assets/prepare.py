"""NSC input preparation. Run 'python prepare.py hero' for Whirlwind 4K."""
import argparse, copy, hashlib, io, json, os, shutil, struct, subprocess, sys, tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[2] / "data" / "nsc13"
def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def ok(p, rec):
    return p.is_file() and p.stat().st_size==rec['bytes'] and digest(p)==rec['sha256']

def fetch(dst, rec):
    name = rec['file']
    p = (dst / name).resolve()
    if dst not in p.parents: raise ValueError(name)
    p.parent.mkdir(parents=True,exist_ok=True)
    if ok(p,rec): print('Verified',p.name,flush=True); return p
    if p.exists(): raise FileExistsError('Unexpected contents. Choose a clean --out directory: '+str(p))
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as tf: tmp=Path(tf.name)
    try:
        for url in [rec['url'],*rec.get('mirrors',[])]:
            print('Fetching',p.name,flush=True)
            try:
                if url.startswith('https://dl.polyhaven.org/') and shutil.which('curl'):
                    subprocess.run(['curl','-fLsS','--max-time','400','--retry','2','-o',str(tmp),url],check=True)
                else:
                    with urlopen(url,timeout=180) as r, tmp.open('wb') as w: shutil.copyfileobj(r,w,1<<20)
                if not ok(tmp,rec): raise ValueError('Size or SHA-256 mismatch')
                tmp.rename(p)
                return p
            except Exception as exc: print(p.name,exc,file=sys.stderr)
        raise OSError('No validated copy of '+name)
    finally: tmp.unlink(missing_ok=True)

def parse(p):
    with p.open('rb') as f:
        tag,v,L,n,k=struct.unpack('<4sIIII',f.read(20))
        if not(tag==b'glTF' and v==2 and L==p.stat().st_size and k==0x4E4F534A): raise ValueError(p)
        j=json.loads(f.read(n));B,t=struct.unpack('<II',f.read(8))
        if t!=0x004E4942 or f.tell()+B!=L:raise ValueError('GLB length')
        return j,f.tell()
def view_data(b,view):
    s=view.get('byteOffset',0)
    return b[s:s+view['byteLength']]
def write_glb(path,doc,binfile):
    doc['buffers']=[{'byteLength':binfile.tell()}]
    while binfile.tell()%4: binfile.write(b'\0')
    N=binfile.tell();binfile.seek(0)
    j=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode()
    j+=b' '*(-len(j)%4)
    with path.open('wb') as f:
        f.write(struct.pack('<4sIIII',b'glTF',2,28+len(j)+N,len(j),0x4E4F534A))
        f.write(j);f.write(struct.pack('<II',N,0x004E4942));shutil.copyfileobj(binfile,f,1<<20)
def add_view(out,view,data):
    while out.tell()%4: out.write(b'\0')
    view.update(byteOffset=out.tell(),byteLength=len(data))
    out.write(data)

def clean_anim(d):
    ids={a[k] for x in d.get('animations',[]) for a in x['samplers'] for k in ['input','output']}
    views={d['accessors'][i]['bufferView'] for i in ids if 'byteStride' in d['bufferViews'][d['accessors'][i]['bufferView']]}
    for i,a in enumerate(d['accessors']):
        if a.get('bufferView') not in views:continue
        v=d['bufferViews'][a['bufferView']]
        if i not in ids or a['componentType']!=5126 or v['byteStride']!={'VEC3':12,'VEC4':16}.get(a['type']):
            raise ValueError('Only tightly packed animation views may be normalized')
    for view_id in views:del d['bufferViews'][view_id]['byteStride']
    return bool(views)

def cleaned(src,ready):
    d,off=parse(src)
    if not clean_anim(d):return src
    ready.mkdir(exist_ok=True)
    target=ready/src.name
    d['asset'].setdefault('extras',{})['nsc_input']='Removed redundant animation byteStride from tightly packed bufferViews. Original BIN payload preserved.'
    with src.open('rb') as f:
        f.seek(off);raw=f.read()
    j=json.dumps(d,separators=(',',':'),ensure_ascii=False).encode()
    j+=b' '*(-len(j)%4)
    with tempfile.NamedTemporaryFile(dir=ready,delete=False) as fp:
        tmp=Path(fp.name)
        fp.write(struct.pack('<4sIIII',b'glTF',2,28+len(j)+len(raw),len(j),0x4E4F534A))
        fp.write(j);fp.write(struct.pack('<II',len(raw),0x004E4942));fp.write(raw)
    try:
        if target.exists() and digest(tmp)!=digest(target):raise FileExistsError(target)
        if not target.exists():tmp.rename(target)
    finally:tmp.unlink(missing_ok=True)
    return target

def build_high(src,archive,target):
    from PIL import Image,ImageOps
    old,offset=parse(src)
    orig=src.read_bytes()[offset:]
    doc=copy.deepcopy(old)
    clean_anim(doc)
    roles={}
    def bind(slot,entry,which):
        index=doc['textures'][entry['index']]['source']
        v=doc['images'][index]['bufferView']
        assert v not in roles
        roles[v]=(slot,which)
    for m in doc['materials']:
        slot=m['name']
        if slot=='Hologram':continue  # archive has different base color, preserve GLB parameters
        p=m['pbrMetallicRoughness']
        bind(slot,p['baseColorTexture'],'Base_Color')
        assert p['metallicRoughnessTexture']['index']==m['occlusionTexture']['index']
        bind(slot,p['metallicRoughnessTexture'],'ORM')
        bind(slot,m['normalTexture'],'Normal_DirectX')
        if 'emissiveTexture' in m: bind(slot,m['emissiveTexture'],'Emissive')
        cc=m.get('extensions',{}).get('KHR_materials_clearcoat',{})
        if 'clearcoatTexture' in cc:bind(slot,cc['clearcoatTexture'],'Clearcoat_Mask' if slot=='M_Robot_Arms' else 'Clearcoat')
    assert len(roles)==40 and len(doc['images'])==41
    assert all(i['mimeType']=='image/png' for i in doc['images'])
    assert all(a.get('bufferView') not in roles for a in doc['accessors'])
    doc['asset']['extras']['nsc_input']='TooManyDemons / Reap the Whirlwind. CC BY 4.0. Matched original 4K maps, adjusted vertical addressing, converted DX normals, packed ORM. Original hologram retained. Removed redundant animation byteStride.'
    with ZipFile(archive) as z, tempfile.TemporaryFile(dir=target.parent) as out:
        def channel(key):
            with z.open('4k Maps/'+name+'_'+key+'.png') as fd:
                a=Image.open(fd)
                assert a.size==(4096,4096)
                return a.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        for i,view in enumerate(doc['bufferViews']):
            if i not in roles:
                add_view(out,view,view_data(orig,old['bufferViews'][i]));continue
            name,key=roles[i]
            if key=='ORM':
                im=Image.merge('RGB',tuple(channel(k).getchannel(0) for k in ['Mixed_AO','Roughness','Metallic']))
            elif key=='Normal_DirectX':
                r,g,b=channel(key).split()
                im=Image.merge('RGB',(r,ImageOps.invert(g),b))
            else: im=channel(key)
            png=io.BytesIO(); im.save(png,format='PNG',compress_level=3)
            add_view(out,view,png.getvalue())
            del im,png
            print('4K',name,key,flush=True)
        with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as fp: tmp=Path(fp.name)
        try:
            write_glb(tmp,doc,out)
            dst,offset=parse(tmp)
            for k in ['nodes','skins','meshes','accessors','materials','animations','textures','images']:
                assert dst[k]==old[k]
            with tmp.open('rb') as test:
                for i,v in enumerate(dst['bufferViews']):
                    test.seek(offset+v.get('byteOffset',0)); data=test.read(v['byteLength'])
                    if i not in roles: assert data==view_data(orig,old['bufferViews'][i])
                    else:
                        pic=Image.open(io.BytesIO(data)); assert pic.size==(4096,4096); pic.verify()
            if target.exists() and digest(target)!=digest(tmp):raise FileExistsError(target)
            if not target.exists():tmp.rename(target)
        finally:tmp.unlink(missing_ok=True)
    print('Verified',target,target.stat().st_size,digest(target))
def main():
    doc=json.loads((ROOT/'sources.json').read_text(encoding='utf-8'))
    ap=argparse.ArgumentParser(description='Fetch verified research inputs. hero builds 4K, all adds all control assets.')
    ap.add_argument('ids',nargs='*')
    ap.add_argument('--out',type=Path,default=DATA)
    args=ap.parse_args()
    if not args.ids or args.ids==['list']:
        print('hero, all, '+', '.join(doc));return
    if not __debug__:
        ap.error('Run without -O so all geometry and texture checks remain enabled.')
    dst=args.out.resolve()
    dst.mkdir(exist_ok=True,parents=True)
    ids=list(doc) if 'all' in args.ids else [v for v in args.ids if v!='hero']
    hero='hero' in args.ids or 'all' in args.ids
    if hero:
        try:
            from PIL import Image
        except ImportError:
            ap.error('Install Pillow >= 10 first. See experiments/nsc13/README.md.')
        ids=['Whirlwind','Whirlwind4k',*ids]
    for key in dict.fromkeys(ids):
        if key not in doc:ap.error('Unknown asset '+key)
        for file in doc[key]['files']:
            p=fetch(dst,file)
            if p.suffix=='.glb': print('Use',cleaned(p,dst/'ready'))
    if hero:
        build_high(dst/'Whirlwind.glb',dst/'Whirlwind4k.zip',dst/'ready'/'Whirlwind-4K.glb')
if __name__=='__main__':main()
