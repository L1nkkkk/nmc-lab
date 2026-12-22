"""Small, asset-independent regressions for NSC15."""
import unittest
from types import SimpleNamespace
import torch
import numpy as np
import trial15 as T
import run15 as Q
from samples15 import hits

class SurfaceTests(unittest.TestCase):
    def test_opposed_mirror(self):
        norm=torch.tensor([[1.,0,0],[-1.,0,0],[0,0,-1.]])
        b=torch.eye(3)[None].repeat(3,1,1)
        w=torch.tensor([[1.],[-1.],[1.]])
        x=T.split_bound(b,w,norm,norm,torch.tensor([0,0,1]),2)
        self.assertAlmostEqual(x['multi']['unit'],4.)
        self.assertAlmostEqual(x['multi']['unit_w'],0.)
        self.assertEqual(x['multi']['mixed'],1)
        self.assertEqual(x['single']['neg_z'],1)
        self.assertAlmostEqual(x['single']['hemisphere'],2.)
        self.assertEqual(x['single']['unit'],0.)
    def test_conflict_gradient(self):
        q=torch.tensor([[1.,0,0],[.5,.866,0],[0,0,1]],requires_grad=True)
        v=T.J.conflict(T.J.unit(q),torch.tensor([0,0,1]),2)
        v.backward()
        self.assertGreater(float(q.grad[:2].norm()),0.)
        self.assertEqual(float(q.grad[2].norm()),0.)
    def test_only_cross_tile_matching(self):
        uv=np.array([[0,0],[1,0],[0,1],[0,0],[1,0],[0,1]],'f4')
        f=np.arange(6).reshape(-1,3)
        p=np.array([[.25,.25],[.89,.91]])
        h,w=hits(f,uv,p)
        self.assertEqual(list(h),[-2,-1])
        h,w=hits(f[:1],uv,p)
        np.testing.assert_allclose(w[0],[.5,.25,.25])
        self.assertEqual(list(h),[0,-1])
    def test_grid_filter_commutation(self):
        torch.manual_seed(1)
        net=T.J.Surface(n=4,ng=1,r=8,kind='dn')
        net=T.J.Surface.restore(dict(n=4,ng=1,r=8,kind='dn'),T.C.thaw(net.pack()),'cpu')
        uv=torch.rand(17,2)*4-1
        s=torch.sign(torch.randn(17,1))
        y=net.correction(uv,torch.zeros(17,dtype=torch.long),s)
        tex=net.mat(net.grid)[0].permute(2,0,1).unsqueeze(0)
        tex=torch.nn.functional.pad(tex,(1,1,1,1),mode='circular')
        g=2*((uv.remainder(1)*8+1)/10)-1
        r=torch.nn.functional.grid_sample(tex,g.view(1,1,-1,2),align_corners=False)[0,:,0].T
        torch.testing.assert_close(y,.45*torch.tanh(r[:,:2]+s*r[:,2:]),atol=1e-6,rtol=1e-5)
    def test_seed_pair_configs(self):
        args=SimpleNamespace(profile='night',assets=Q.MAIN+Q.BLIND,points=65536,steps=2400,resolution=128)
        a={item['name']:item['job'] for item in Q.plan(args)}
        for s in Q.MAIN:
            for seed in (17,43):
                items=[a[f'{s}-primary-{k}-{seed}'].copy() for k in Q.PAIRS]
                for i in items:i.pop('variant')
                self.assertTrue(all(i==items[0] for i in items))

if __name__=='__main__':unittest.main()
