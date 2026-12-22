"""Use ntc_learning's A_affine FNTC with NSC10's 8-channel materials and standard geometry."""
import numpy as np
from common import astc, unastc, rgbaxyz, u8
from format10 import parse, anchor, explicit, emit, base, stream
from learn import explicitenc
from ntc_lab.exp006_decoders import FlexibleDecoderFNTCModel
from ntc_lab.models.fntc import make_texel_center_uvs,feature_to_uint8_np,uint8_to_feature_np
from ntc_lab.codecs.astc_aware import train_fntc_regularized, solve_affine_decoder_lstsq
from ntc_lab.fntc_jacobian import sample_latent_from_grids
from ntc_lab.fntc_train import FNTCTrainSpec
from ntc_lab.data.pbr import MaterialSet, MapSpec

def read_grids(payload,n):
    block=int(payload[0])
    a,tail=unastc(payload[1:],block,n)
    b,tail=unastc(tail,block,n//2)
    assert not tail
    return uint8_to_feature_np(a),uint8_to_feature_np(b)

def make_materials(name,m,seed):
    n=len(m)
    specs=[MapSpec(x,x,j,k,'sRGB' if j==0 else 'Linear') for x,j,k in [
        ('albedo',0,3),('ao',3,1),('normalXY',4,2),('roughness',6,1),('metallic',7,1)]]
    mat=MaterialSet(name,'NSC10','NSC10',name,'see source','',m.astype('f')/255,
                    specs,['R','G','B','AO','NX','NY','Rough','Metal'])
    model=FlexibleDecoderFNTCModel(n,n,8,variant='A_affine',preset='performance',seed=seed)
    model.wrap_strength=0. # don't tie seam texels on non-periodic atlas inputs
    spec=FNTCTrainSpec(steps=800,samples_per_step=4096,loss_scheme='uniform_channel',device='cpu')
    out=train_fntc_regularized(model,mat,spec,reg_type='endpoint_fit',reg_weight=.05,reg_block='6x6',seed=seed)
    arrs=[feature_to_uint8_np(g.detach().numpy()) for g in model.grids]
    print(name,seed,'train_s',round(out.seconds,1),'loss',out.history['train_loss'][-1],flush=True)
    for b in [4,5,6,8]:
        payload=bytes([b])+b''.join(astc(a,b) for a in arrs)
        a0,a1=read_grids(payload,n)
        dec=solve_affine_decoder_lstsq(a0,a1,mat)
        W=dec.linear.weight.detach().numpy()
        bias=dec.linear.bias.detach().numpy()
        theta=np.c_[W,bias].astype('<f2')
        assert theta.nbytes==144
        yield b,dict(latent=payload,affine=theta)

def encode_n(data,p,b,net):
    v,gs,_,em=data
    parts=base(v,gs,p,b,'I')
    if p: explicitenc(v,parts,b,True)
    if em is not None: parts[0]['glow']=astc(rgbaxyz(em),6)
    parts[0].update(net)
    return stream(parts,'N',p)

def decode_n(b):
    tag,p,d,ends=parse(b)
    assert tag=='N' and len(ends)==3 and ends[-1]==len(b)
    v,gs=anchor(d,p)
    if p: v[:,2]=explicit(d,p)
    n=64 if p else 128
    a0,a1=read_grids(d['latent'].tobytes(),n)
    x=sample_latent_from_grids(a0,a1,make_texel_center_uvs(n,n)).numpy()
    theta=d['affine'].astype('f')
    y=u8(x @ theta[:,:8].T + theta[:,8]).reshape(n,n,8)
    return v,gs[-1],y,emit(d)
