"""Trace glTF indices, UV coverage by triangle count, material references, skinning and animations."""
from pathlib import Path
from prepare import parse,view_data,ROOT,DATA
import sys,io,json,struct,csv,collections,math
import numpy as np
from PIL import Image
base=Path(sys.argv[1]) if len(sys.argv)>1 else DATA
def check(name,path):
    if path.suffix=='.gltf':
        d=json.loads(path.read_text(encoding='utf-8'))
        b=(path.parent/d['buffers'][0]['uri']).read_bytes()
    else:
        d,k=parse(path)
        with path.open('rb') as f:f.seek(k); b=f.read()
    assert len(b)-d['buffers'][0]['byteLength'] in range(4)
    def data(i):
        v=d['bufferViews'][i]
        a=view_data(b,v);assert len(a)==v['byteLength']
        return a
    def get(i):
        a=d['accessors'][i]
        v=d['bufferViews'][a['bufferView']]
        c={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
        t=np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4',5122:'<i2',5120:'i1'}[a['componentType']])
        return np.ndarray((a['count'],c),dtype=t,buffer=b,offset=v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',c*t.itemsize),t.itemsize))
    dims=[]
    for image in d['images']:
        with Image.open(path.parent/image['uri'] if 'uri'in image else io.BytesIO(data(image['bufferView']))) as pic:
            dims.append(pic.size);pic.load()
    def tindex(tex):
        if tex is None:return None
        t=d['textures'][tex['index']]
        return t['source'] if 'source'in t else t['extensions']['EXT_texture_webp']['source']
    refs=[]
    for m in d['materials']:
        p=m.get('pbrMetallicRoughness',{})
        refs.append(tuple(tindex(x) for x in [p.get('baseColorTexture'),m.get('normalTexture'),p.get('metallicRoughnessTexture'),m.get('occlusionTexture')]))
    indices=set();posindices=set();tris=0;triangles=collections.Counter();skinned=0;degen=0;verts=0;prims=0;meshuses=collections.Counter();errs=[]
    scene=d['scenes'][d.get('scene',0)]
    def visit(n):
        node=d['nodes'][n]
        if 'mesh'in node:meshuses[node['mesh']]+=1
        for k in node.get('children',[]):visit(k)
    for n in scene['nodes']:visit(n)
    for i,mesh in enumerate(d['meshes']):
        for p in mesh['primitives']:
            assert p.get('mode',4)==4
            prims+=1
            a=p['attributes']
            if 'KHR_draco_mesh_compression' in p.get('extensions',{}):
                import DracoPy
                q=DracoPy.decode(data(p['extensions']['KHR_draco_mesh_compression']['bufferView']))
                xyz=q.points;faces=q.faces
            else:
                xyz=get(a['POSITION'])
                faces=(get(p['indices']) if 'indices' in p else np.arange(len(xyz))).reshape(-1,3)
                for attr,index in a.items():
                    if attr.startswith('TEXCOORD_'):assert np.isfinite(get(index)).all()
            assert np.isfinite(xyz).all() and faces.max()<len(xyz) and faces.min()>=0
            assert d['accessors'][a['POSITION']]['count']==len(xyz)
            if 'indices'in p:assert d['accessors'][p['indices']]['count']==faces.size
            if a['POSITION'] not in posindices:
                verts+=len(xyz);posindices.add(a['POSITION'])
            tris+=len(faces);indices.add((p.get('indices'),a['POSITION']))
            triangles[p['material']]+=len(faces)
            if 'JOINTS_0'in a:
                skinned+=len(faces)
                weights=get(a['WEIGHTS_0'])
                assert len(weights)==len(xyz) and np.isfinite(weights).all()
                joints=get(a['JOINTS_0'])
                for node in d['nodes']:
                    if node.get('mesh')==i and 'skin'in node:
                        assert joints.max()<len(d['skins'][node['skin']]['joints'])
            for chunk in range(0,len(faces),100000):
                v=xyz[faces[chunk:chunk+100000]].astype('d')
                cr=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])
                degen+=int((np.sum(cr*cr,1)==0).sum())
    jointset={i for s in d.get('skins',[]) for i in s['joints']}
    animated=set()
    for a in d.get('animations',[]):
        for c in a['channels']:
            node=c['target'].get('node')
            if node in jointset:
                keys=get(a['samplers'][c['sampler']]['output'])
                if np.max(np.ptp(keys,axis=0))>1e-5:animated.add(node)
    pbr=[m for m in triangles if None not in refs[m][:3]]
    slots4k=sum(1 for m in pbr if all(min(dims[i])>=4096 for i in refs[m][:3]))
    rows=[dict(asset=name,slot=i,name=d['materials'][i].get('name',''),triangles=triangles[i],color=ref[0],normal=ref[1],metalrough=ref[2],ao=ref[3],metal_factor=d['materials'][i].get('pbrMetallicRoughness',{}).get('metallicFactor',1),opacity=d['materials'][i].get('alphaMode','OPAQUE'),resolution=' / '.join('x'.join(map(str,dims[k])) if k!=None else '-' for k in ref)) for i,ref in enumerate(refs)]
    return dict(id=name,vertices=verts,triangles=tris,primitives=prims,mesh_instances=sum(meshuses.values()),materials=len(refs),pbr_slots=len(pbr),pbr_triplets=len(set(refs[m][:3]for m in pbr)),pbr_tri_pct=round(100*sum(triangles[m] for m in pbr)/tris,3),slots_4k=slots4k,images=len(dims),max_side=max(max(x) for x in dims),joints=len(jointset),animated_joint_nodes=len(animated),anim_clips=len(d.get('animations',[])),skin_tri_pct=round(skinned*100/tris,2),source_zero_area_faces=degen),rows
def save(name,rows):
    with (base/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
if __name__=='__main__':
    stats=[];mat=[]
    for item in json.loads((ROOT/'sources.json').read_text(encoding='utf-8')):
        name='Whirlwind-4K' if item=='Whirlwind4k' else item
        p=base/'ready'/(name+'.glb')
        if not p.exists():p=base/(name+'.glb')
        if not p.exists():p=base/name/(name+'_4k.gltf')
        if not p.exists():continue
        a,b=check(name,p)
        print(name,a['vertices'],a['triangles'],a['pbr_slots'],a['pbr_triplets'],a['pbr_tri_pct'],a['slots_4k'],a['animated_joint_nodes'],a['skin_tri_pct'],a['source_zero_area_faces'],flush=True)
        stats.append(a);mat.extend(b)
    if stats:save('checked.csv',stats);save('slots.csv',mat)
