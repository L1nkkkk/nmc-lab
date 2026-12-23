"""Fast local contracts, including deliberately broken inputs. No asset downloads."""
from common16 import *
import unittest, tempfile, zipfile
import match16 as U
import bundle16 as B
from verify16 import quality,albedo,inspect as verify_archive
import views16 as views
import render14 as R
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
    def test_warrior_rig_is_fixed_and_complete(self):
        keys=('front_full','face_armor','sting_glove','leg_armor','cover','back_3q')
        self.assertEqual(views.keys('WarriorGirl'),keys)
        plan=views.plan('WarriorGirl',[])
        self.assertEqual(tuple(plan),keys)
        self.assertEqual(plan['leg_armor'][1],'grazing_rim')
        # World-space landmarks from the checked GLB at pose .25. The cover is
        # spatially detached and must not determine any of the body cameras.
        targets={'front_full':[(-38,452,0),(36,8,54)],
                 'back_3q':[(-38,452,0),(36,8,54)],
                 'face_armor':[(-30,417,23)],'leg_armor':[(28,217,3)],
                 'sting_glove':[(-98,288,5)],'cover':[(128,1940,25)]}
        for key,((eye,center,fov),_) in plan.items():
            mv=R.PR._look_at(eye,center,np.array([0,1,0],'f4'))
            projection=R.PR._perspective(fov,16/9,.1,10000)
            for p in targets[key]:
                point=projection @ mv @ np.array([*p,1])
                self.assertGreater(point[3],0)
                self.assertLess(max(abs(point[:2]))/point[3],.99,key)
        self.assertEqual(sum(len(views.keys(k)) for k in ASSETS),24)
    def test_cannot_omit_or_duplicate_a_camera(self):
        rows=[dict(view=k,valid=True,roi_valid=True,albedo_mae_u8=0.) for k in views.keys('WarriorGirl')]
        views.check_rows(rows,'WarriorGirl')
        for broken in (rows[:-1],rows[:3]+[rows[0]]+rows[4:]):
            with self.assertRaises(ValueError):views.check_rows(broken,'WarriorGirl')
    def test_valid_roi_cannot_excuse_blank_frame(self):
        # A detailed 16x16 fragment is only 0.39% of the image.
        a=np.zeros((256,256,4),'u1')
        a[-16:,:16,3]=255
        a[-16:,:16:2,:3]=255
        sel=a[-32:,:32]
        r=dict(view='old_leg',roi_valid=R.metrics(sel,sel)['valid'],albedo_mae_u8=0.,
               **views.counts(a,a),**R.metrics(a,a))
        self.assertTrue(r['roi_valid'])
        self.assertFalse(r['valid'])
        with self.assertRaisesRegex(ValueError,'old_leg.*shared_px=256'):
            quality([r],[dict(reversed=0,degenerate=0,p99=0,angle=0)],0,.1)
        with self.assertRaises(ValueError):views.check_rows([dict(r,valid=True,roi_valid=False)])
    def test_cpu_camera_audit_is_not_a_gpu_gate(self):
        for opts in (dict(device='cpu',formal=True,reps=32),
                     dict(device='cpu',camera_audit=True,cap=512),
                     dict(device='cuda',camera_audit=True,formal=True,reps=32)):
            with self.assertRaises(ValueError):verify_archive(None,None,out=None,ready=Path('.'),**opts)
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
