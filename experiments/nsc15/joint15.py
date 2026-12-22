"""Paired geometry / appearance optimization. No high-resolution positions in the decoder."""
import time,math
from surface15 import *
from torch import nn
import torch.nn.functional as F
from network14 import quant,lookup

def net_spec(x,num_groups,cfg):
    return dict(n=len(x['pos']),ng=num_groups,r=cfg['resolution'],kind=cfg['kind'])

class Surface(nn.Module):
    def __init__(self,n,ng,r,kind):
        super().__init__()
        self.kind=kind
        self.latent=nn.Parameter(torch.randn(n,2)*.02)
        self.geo=nn.Sequential(nn.Linear(15,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),
                               nn.Linear(32,1 if kind=='dn' else 3))
        self.grid=nn.Parameter(torch.randn(ng,r,r,4)*.015)
        # Linear projection can be baked at grid resolution before interpolation.
        self.mat=nn.Linear(4,4)
        nn.init.zeros_(self.mat.bias)
        nn.init.zeros_(self.geo[-1].bias)
    def geom(self,feat):
        d=torch.tanh(self.geo(torch.cat([feat,quant(self.latent)],1)))
        if self.kind=='dn':return d*feat[:,3:6]
        return d
    def correction(self,uv,groups,sign):
        x=self.mat(lookup(self.grid,uv,groups))
        return .45*torch.tanh(x[:,:2]+sign*x[:,2:])
    def pack(self):
        out={}
        for k,v in self.state_dict().items():
            y=v.detach().cpu().numpy()
            out[k]=np.rint(y.clip(-1,1)*127).astype('i1') if k in ('latent','grid') else y.astype('f2')
        return C.freeze(out)
    @staticmethod
    def restore(spec,state,dev):
        net=Surface(**spec)
        net.load_state_dict({k:torch.from_numpy(v.astype('f4')/(127 if v.dtype==np.int8 else 1)) for k,v in state.items()})
        return net.eval().to(dev)

def unit(x):
    return F.normalize(x,dim=-1,eps=1e-12)
def dot(a,b):
    return (a*b).sum(-1,keepdim=True)
def cross(a,b):
    return torch.linalg.cross(a,b,dim=-1)
def area(pos,f):
    a,b,c=pos[f].unbind(1)
    return cross(b-a,c-a)

class Frame:
    def __init__(self,x,dev):
        self.f=torch.as_tensor(x['faces'],device=dev)
        self.rest=torch.as_tensor(x['pos'],device=dev)
        self.rad=torch.as_tensor(x['rad'],device=dev)
        self.feat=torch.as_tensor(x['feat'],device=dev)
        self.orig=area(self.rest,self.f)
        self.size2=dot(self.orig,self.orig)
        self.safe=self.size2>1e-25
        a,b,c=torch.as_tensor(x['uv'],device=dev)[self.f].unbind(1)
        ab=b-a;ac=c-a;det=ab[:,0]*ac[:,1]-ab[:,1]*ac[:,0]
        inv=torch.where(abs(det)>1e-12,1/det,0)[:,None]
        self.du=ab*inv;self.dv=ac*inv
    def basis(self,pos):
        a,b,c=pos[self.f].unbind(1);e=b-a;g=c-a
        face=cross(e,g)
        def gather(v):
            out=torch.zeros_like(pos)
            for k in self.f.T:out=out.index_add(0,k,v)
            return out
        n=unit(gather(face))
        tangent=gather(e*self.dv[:,1:]-g*self.du[:,1:])
        tangent=unit(tangent-n*dot(n,tangent))
        b0=gather(g*self.du[:,:1]-e*self.dv[:,:1])
        hand=torch.where(dot(cross(n,tangent),b0)<0,-1.,1.)
        n0=dot(face,self.orig)/self.size2.clamp_min(1e-25)
        fold=(F.relu(.25-n0)*self.safe).mean()
        return torch.cat([n,tangent,hand],1),fold
    def interpolate(self,frames,d):
        f=frames[d['face']]
        v=(f*d['bary'][:,:,None]).sum(1)
        n=unit(v[:,:3]);t=unit(v[:,3:6]-n*dot(n,v[:,3:6]))
        w=torch.where(v[:,6:7]<0,-1.,1.)
        return torch.stack([t,w*cross(n,t),n],1),w

def conflict(q,link,size):
    """Sum min squared chord error, normalized per use. Magnitudes are not angles."""
    sums=q.new_zeros(size,3).index_add(0,link,q)
    n=torch.bincount(link,minlength=size).to(q.dtype)
    return (2*(n-torch.linalg.vector_norm(sums,dim=1)).clamp_min(0)*(n>1)).sum()/max(len(q),1)

def light(n,m,L,V):
    # One direct-light GGX/Smith/Schlick sample, no visibility or clearcoat.
    H=unit(V+L)
    nl=dot(n,L).clamp(0,1);nv=dot(n,V).clamp(.001,1)
    nh=dot(n,H).clamp(0,1);vh=dot(V,H).clamp(0,1)
    r=m[:,3:4].clamp(.08,1);metal=m[:,4:5].clamp(0,1)
    a2=r**4
    D=a2/(math.pi*(nh**2*(a2-1)+1).square().clamp_min(1e-8))
    k=(r+1).square()/8
    f0=.04*(1-metal)+metal*m[:,:3]
    fres=f0+(1-f0)*(1-vh)**5
    G=(nl/(nl*(1-k)+k))*(nv/(nv*(1-k)+k))
    spec=D*G*fres/(4*nl*nv).clamp_min(1e-5)
    diff=m[:,:3]*(1-metal)*(1-fres)/math.pi
    return torch.log1p(nl*(diff+spec))

class Batches:
    def __init__(self,buf,dev):
        self.dev=dev
        self.data={k:torch.as_tensor(v,device=dev) for k,v in buf.items() if k not in ('link','cnt','addr','holdout')}
        c=buf['cnt'];self.cnt=c
        self.starts=c.cumsum()-c
        self.train=np.flatnonzero(~buf['holdout']);self.test=np.flatnonzero(buf['holdout'])
        assert not np.intersect1d(self.train,self.test).size
    def pick(self,ids):
        # Whole groups, no substitution of one surface instance for another.
        c=self.cnt[ids]
        link=np.repeat(np.arange(len(ids)),c)
        offsets=np.arange(len(link))-np.repeat(c.cumsum()-c,c)
        i=torch.as_tensor(self.starts[ids][link]+offsets,dtype=torch.long,device=self.dev)
        return {k:v[i] for k,v in self.data.items()},torch.as_tensor(link,dtype=torch.long,device=self.dev)

def objective(net,frm,frames,d,link,n_groups,variant,rng,detach=False):
    basis,w=frm.interpolate(frames,d)
    gt=d['goal']
    q=(basis*gt[:,None,:]).sum(-1)
    conditional=variant in ('B','C','Cw','shuffle','stop')
    if variant=='shuffle':sign=w[torch.randperm(len(w),generator=rng,device=w.device)]
    else:sign=w if conditional else torch.ones_like(w)
    r=net.correction(d['uv'],d['group'],sign)
    xy=(d['xy']*d['scale']+r).clamp(-1,1)
    local=unit(torch.cat([xy,torch.sqrt((1-dot(xy,xy)).clamp_min(1e-9))],1))
    shading=(local[:,:,None]*(basis.detach() if detach else basis)).sum(1)
    ang=(1-dot(shading,gt)).mean()
    if variant=='Cw':
        link=2*link+(w[:,0]>0).long();n_groups*=2
    cf=conflict(unit(q),link,n_groups)
    def rand_dir():
        return unit(torch.randn(gt.shape,generator=rng,device=gt.device,dtype=gt.dtype))
    V=rand_dir();L=rand_dir()
    V=torch.where(dot(V,gt)<0,-V,V);L=torch.where(dot(L,gt)<0,-L,L)
    phot=(light(shading,d['material'],L,V)-light(gt,d['material'],L,V)).abs().mean()
    return ang+.15*phot,cf,shading,ang,phot

def probe(lg,app,cf,net):
    p=net.geo[-1].weight
    def grad(loss):
        g=torch.autograd.grad(loss,p,retain_graph=True,allow_unused=True)[0]
        return torch.zeros_like(p).flatten() if g is None else g.flatten()
    a,b,c=map(grad,(lg,app,cf))
    m=torch.autograd.grad(app,net.mat.weight,retain_graph=True)[0]
    return dict(geo_grad=float(a.norm()),appearance_to_geo=float(b.norm()),conflict_to_geo=float(c.norm()),
                appearance_to_mat=float(m.norm()),dot=float(a@b),
                cosine=float(F.cosine_similarity(a,b,dim=0)) if a.norm()*b.norm()>0 else None)

def train(cfg,x,tgt,buf,folder,dev,batch):
    seed=cfg['seed'];torch.manual_seed(seed)
    spec=net_spec(x,cfg['groups'],cfg)
    net=Surface(**spec).to(dev)
    frm=Frame(x,dev);samples=Batches(buf,dev)
    valid=frm.rad[:,0]>0
    if not valid.any():raise ValueError('No movable vertices')
    target=torch.as_tensor(tgt,device=dev)
    variant=cfg['variant']
    steps=cfg['steps']
    opt=torch.optim.Adam([{'params':[net.latent,net.grid],'lr':.015},
          {'params':list(net.geo.parameters())+list(net.mat.parameters()),'lr':.003}])
    decay=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=2e-4)
    rng=np.random.default_rng(seed+88)
    gen=torch.Generator(device=dev).manual_seed(seed+89)
    log=[];start=0;file=folder/'checkpoint.pt'
    if file.exists():
        state=torch.load(file,map_location='cpu',weights_only=True)
        if state['config']!=cfg or state['batch']!=batch:raise ValueError('checkpoint differs from job')
        net.load_state_dict(state['model']);opt.load_state_dict(state['opt']);decay.load_state_dict(state['schedule'])
        rng.bit_generator.state=state['rng'];gen.set_state(state['generator'])
        log=state['log'];start=state['step']
    if dev=='cuda':torch.cuda.reset_peak_memory_stats()
    then=time.perf_counter()
    if variant=='S':
        if not start:
            # Match the geometry optimizer and number of updates of J. Freeze for stage two.
            warm=torch.optim.Adam([{'params':[net.latent],'lr':.015},{'params':list(net.geo.parameters()),'lr':.003}])
            cool=torch.optim.lr_scheduler.CosineAnnealingLR(warm,steps,eta_min=2e-4)
            for _ in range(steps):
                delta=net.geom(frm.feat)
                _,fold=frm.basis(frm.rest+frm.rad*delta)
                lg=F.smooth_l1_loss(delta[valid],target[valid],beta=.08)+2*fold
                warm.zero_grad(set_to_none=True);lg.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
                warm.step();cool.step()
    for i in range(start,steps):
        sub=rng.choice(samples.train,min(batch,len(samples.train)),replace=False)
        d,link=samples.pick(sub)
        delta=net.geom(frm.feat)
        pos=frm.rest+frm.rad*delta
        basis,fold=frm.basis(pos)
        lg=F.smooth_l1_loss(delta[valid],target[valid],beta=.08)+2*fold
        # S and stop have completely independent optimizers' parameter sets in a single Adam step.
        app,cf,_,an,photo=objective(net,frm,basis,d,link,len(sub),variant,gen,variant in ('S','stop'))
        lam=cfg['weight'] if variant in ('A','C','Cw') else 0.
        loss=app if variant=="S" else lg+app+lam*cf
        if i in (0,steps-1) or (i+1)%min(100,max(1,steps//4))==0:
            row=dict(step=i+1,loss=float(loss.detach()),geom=float(lg.detach()),angle_loss=float(an.detach()),
                     light=float(photo.detach()),conflict=float(cf.detach()),fold=float(fold.detach()),
                     **probe(lg,app,cf,net))
            if not math.isfinite(row['loss']):raise FloatingPointError('nonfinite loss')
            log.append(row);E.writer(folder/'gradients.csv',log)
            print(variant,row,flush=True)
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
        opt.step();decay.step()
        if (i+1)%250==0 or i+1==steps:
            tmp=file.with_suffix('.tmp')
            torch.save(dict(config=cfg,model=net.state_dict(),opt=opt.state_dict(),schedule=decay.state_dict(),
                       step=i+1,batch=batch,rng=rng.bit_generator.state,generator=gen.get_state(),log=log),tmp)
            tmp.replace(file)
    times=dict(start_step=start,steps=steps,session_s=time.perf_counter()-then,
               peak_torch_B=torch.cuda.max_memory_allocated() if dev=='cuda' else None)
    return spec,net.pack(),times
