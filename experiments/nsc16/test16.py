"""Fast local contracts, including deliberately broken inputs. No asset downloads."""
from common16 import *
import unittest, tempfile, zipfile
import match16 as U
import bundle16 as B
from verify16 import quality,albedo
from allocate16 import schedule

def planes(copies):
    vs=[];fs=[]
    for j,(u,v,z,s) in enumerate(copies):
        for x,y in [(0,0),(1,0),(1,1),(0,1)]:
            vs.append([x,y,z,0,0,1,1,0,0,s,u+x,v+y])
        for a,b,c in [(0,1,2),(0,2,3)]:
            fs.append([j*4+a,j*4+b,j*4+c,0,0])
    return np.array(vs,'f4'),np.array(fs,'i4')

class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.fn=U.compile_matcher(Path(cls.tmp.name))
    @classmethod
    def tearDownClass(cls):
        # A loaded DLL remains locked on Windows until this worker exits.
        cls.tmp.cleanup()
    def run_match(self,a,b):
        p,f=planes(a);q,g=planes(b)
        img=np.full((8,12,2),[128,190],'u1')
        return U.match(self.fn,[p,q],[f,g],img,[1.],np.ones((8,12),'u1'))
    def test_repeat_overlap_and_hand(self):
        copies=[(-2,1,0,1),(-2,1,2,1),(0,-1,0,1)]
        out,_,s,t=self.run_match(copies,[(x,y,z,-1) for x,y,z,_ in reversed(copies)])
        self.assertEqual(t['occupied_texels'],96)
        self.assertEqual(s[0,5],288)
        self.assertEqual(t['multi_matched_texels'],96)
        self.assertTrue(np.all(out[...,1]==65))
    def test_ties_rejected(self):
        q=[(0,0,0,1)]*2
        _,_,s,_=self.run_match(q,q)
        self.assertEqual(s[0,3],192)
        self.assertEqual(s[0,5],0)
    def test_chart_tile(self):
        _,_,s,_=self.run_match([(0,0,0,1)],[(0,1,0,1)])
        self.assertEqual(s[0,2],96)
    def test_physical_split(self):
        x=np.repeat(np.arange(1,2048),3)
        train=set(x[~U.address_test(x)]);test=set(x[U.address_test(x)])
        self.assertTrue(train and test and train.isdisjoint(test))
    def test_sign_condition(self):
        frames=np.array([[0,0,1,1,0,0,1],[0,0,1,1,0,0,-1]],'f4')
        a,b=U.compute_conflict(frames,np.array([[0,1,0]]*2),np.zeros(2,'i8'))
        self.assertAlmostEqual(a.mean(),2.)
        self.assertAlmostEqual(b.mean(),0.)
    def test_oct(self):
        v=M.normalize(np.random.default_rng(13).normal(size=(4000,3)))
        self.assertLess(np.max(np.linalg.norm(v-oct_decode(oct_encode(v)),axis=1)),.02)
    def test_allocator(self):
        cs=[dict(name=str(i),base_F=1,source_F=12,protected=False) for i in range(2)]
        rs=[dict(name=str(i),part=i,train_uses=42,train_conflict=float(i),valid_conflict=1-i) for i in range(2)]
        self.assertEqual(schedule(cs,rs,5,'conflict')[0],[0,1])
        rs[0]['train_conflict'],rs[1]['train_conflict']=1,0
        self.assertEqual(schedule(cs,rs,5,'conflict')[0],[1,0])
        del rs[1]['train_conflict']
        with self.assertRaises(KeyError):schedule(cs,rs,5,'conflict')
        with self.assertRaises(ValueError):schedule(cs,rs[:1],5,'conflict')
    def test_quality_closed(self):
        row=dict(valid=True,roi_valid=True,psnr_db=40.,roi_db=36.,edge_corr=.99,sharp_ratio=1.,iou=1.)
        p=[dict(reversed=0,degenerate=0,p99=350,angle=2.)]
        with self.assertRaises(KeyError):quality([row],p,0,.0625)
        row['albedo_mae_u8']=.2
        self.assertTrue(quality([row],p,0,.0625)['strict_le10'])
        self.assertFalse(quality([row],p,0,.25)['strict_le10'])
        self.assertFalse(quality([row],p,1,.0625)['precheck'])
        with self.assertRaises(ValueError):quality([dict(row,iou=np.nan)],p,0,.0625)
        a=np.full((2,1,4),128,'u1');b=a.copy();b[0,:,:3]+=10;b[1,:,:3]-=10
        self.assertEqual(albedo(a,b),10.)
    def test_missing_frames_and_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            parts={'oct8.seg':b'abc','surface.n15':b'def','maps.zip':b'ghi'}
            m=dict(version=1,hybrid=False,oct8=True,hashes={k:hexhash(v) for k,v in parts.items()})
            for case in ('missing','corrupt'):
                with zipfile.ZipFile(d/'sample.n16','w') as z:
                    z.writestr('manifest.json',C.js(m))
                    for k,v in parts.items():
                        if k=='oct8.seg' and case=='missing':continue
                        z.writestr(k,b'bad' if k=='surface.n15' else v)
                with self.assertRaises(ValueError):B.extract(d/'sample.n16',d)
if __name__=='__main__':unittest.main()
