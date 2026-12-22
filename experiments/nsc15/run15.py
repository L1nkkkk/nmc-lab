"""Serial, restartable NSC15 overnight queue. Runs without activating a new shell."""
import sys, json, os, hashlib, shutil, argparse, time, subprocess, traceback, platform
from pathlib import Path
from datetime import datetime,timezone
from report15 import summarize
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
MAIN=('Whirlwind-4K','Beast')
BLIND=('FireDragon','SWAT','WarriorGirl')
PAIRS=('S','J','A','B','C')
OLD=HERE.parent/'nsc14'
BASE_HASH={'Whirlwind-4K':'93e929d48e3274e5d4fd1450fd5399efb3be2c2260f293c42e53f46396c616c7',
           'Beast':'fcc629bc498b73548e8f9291028b05bccd4f06d65d7dd41e73964a4200957407'}

def plan(a):
    sm=a.profile=='smoke'
    jobs=[]
    def add(asset,var,label='',**options):
        c=dict(asset=asset,ratio=.0625,level=2,protect=True,permissive=False,teacher='uv',
               style='crease',seed=17,resolution=32 if sm else a.resolution,points=2048 if sm else a.points,
               steps=3 if sm else a.steps,weight=.1,poses=[.25] if sm else [.25,.65,.85],
               samples=1200 if sm else 100000,kind='dn',variant=var)
        c.update(options)
        name=f"{asset}-{label or 'primary'}-{var}-{c['seed']}"
        jobs.append(dict(name=name,job=c))
    if sm:
        for var in ('disp8','C'):add('Beast',var)
        return jobs
    assets=[s for s in MAIN if s in a.assets]
    for var in ('flat','disp8','dn','rebake'):
        for s in assets:add(s,var)
    for v in PAIRS:
        for s in assets:add(s,v)
    for label,kw in [
        ('flat-base',dict(style='flat')),('nearest',dict(teacher='nearest')),
        ('pn',dict(style='pn')),('unprotected',dict(protect=False)),
        ('quarter',dict(ratio=.25,level=1)),('half-draw',dict(ratio=.125,level=1)),
        ('quarter-draw',dict(ratio=.0625,level=1)),('low-draw',dict(ratio=.043,level=1))]:
        for s in assets:add(s,'disp8',label,**kw)
    for v in PAIRS:
        for s in assets:add(s,v,seed=43)
    for v in ('Cw','stop','shuffle'):
        for s in assets:add(s,v)
    for w in (.03,.3):
        for v in ('A','C'):
            for s in assets:add(s,v,'weight'+str(w),weight=w)
    for s in assets:
        for ratio in (1.,.50,.25,.173,.0625):
            add(s,'flat','direct'+str(ratio),ratio=ratio,level=0,style='flat')
        add(s,'disp8','linear-nearest',style='flat',teacher='nearest')
    for s in BLIND:
        if s in a.assets:
            for v in ('disp8','rebake','S','J','C'):add(s,v,'blind')
    for label,kw in [('xyz',dict(kind='xyz')),('quarter',dict(ratio=.25,level=1)),
                     ('low-draw',dict(ratio=.043,level=1)),('grid64',dict(resolution=64)),
                     ('grid256',dict(resolution=256))]:
        for v in ('S','J','C'):
            for s in assets:add(s,v,label,**kw)
    assert len(set(i['name'] for i in jobs))==len(jobs)
    return jobs

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,x):
    temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(x,indent=2,ensure_ascii=False,default=str),encoding='utf8')
    temp.replace(p)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def now():return datetime.now(timezone.utc).isoformat()

class Halt(Exception):pass
class Queue:
    def __init__(self,a):
        self.a=a;self.out=a.out;self.sm=a.profile=='smoke'
        self.until=time.monotonic()+a.hours*3600
        self.free=a.min_free_gb if a.min_free_gb is not None else (0 if self.sm else 8)
        self.env=dict(os.environ,PYTHONUNBUFFERED='1',PYTHONUTF8='1')
        self.env['PYTHONPATH']=os.pathsep.join([str(HERE.parent/f'nsc{i}') for i in (15,14,13,12)]+[self.env.get('PYTHONPATH','')])
        self.hashes={}
    def check(self):
        if (self.out/'STOP').exists():raise Halt('STOP')
        if time.monotonic()>=self.until:raise Halt('deadline')
        if shutil.disk_usage(self.out).free<self.free*1e9:raise Halt('free disk floor')
    def log(self,task,status,**extra):
        event=dict(utc=now(),task=task,status=status,**extra)
        print(event,flush=True)
        with (self.out/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(event,default=str)+'\n')
    def run(self,name,folder,script,*args):
        self.check();folder.mkdir(parents=True,exist_ok=True)
        cmd=[sys.executable,'-u',str(HERE/script),*map(str,args)]
        log=folder/(name+'.log')
        t=time.monotonic()
        self.log(str(log.relative_to(self.out)),'start',cmd=cmd,cwd=str(folder))
        with log.open('ab') as f:
            f.write(('\n'+now()+'\n').encode())
            f.flush()
            try:
                subprocess.run(cmd,cwd=folder,stdout=f,stderr=subprocess.STDOUT,env=self.env,
                               check=True,timeout=max(.1,self.until-t))
            except subprocess.TimeoutExpired:raise Halt('deadline during '+str(log))
        self.log(str(log.relative_to(self.out)),'returned',seconds=round(time.monotonic()-t,3))
        return log
    def attempt(self,label,fn):
        self.check()
        try:fn()
        except Halt:raise
        except Exception as exc:
            self.log(label,'failed',error=str(exc))
            with (self.out/'errors.log').open('a',encoding='utf8') as f:
                f.write(now()+' '+label+'\n');traceback.print_exc(file=f)
    def source(self,s):
        p=self.a.ready/(s+'.glb')
        if s not in self.hashes:
            actual=digest(p)
            if s in BASE_HASH and BASE_HASH[s]!=actual and not self.a.allow_alternate_glb:
                raise ValueError('Different GLB for '+s+'; see --allow-alternate-glb')
            self.hashes[s]=actual
        return p
    def render(self,s,path,d,iso):
        screen=d/'screen'
        glb=self.source(s)
        tag=screen/'render.json'
        if tag.is_file():
            m=read(tag)
            if (m['source']==self.hashes[s] and m['archive_sha']==digest(path)
                and (screen/'views.csv').is_file() and all((screen/(k+'-pbr-roi.png')).is_file()
                    for k in m['windows'])):return
        args=['--width',640,'--height',360,'--views','hide'] if self.sm else []
        if iso:args+=['--isolate']
        if not self.sm and self.a.reps:args+=['--reps',self.a.reps]
        self.run('render',d,'view15.py','--archive',path,'--glb',glb,'--out',screen,
                 '--lib',self.a.lib,'--device',self.a.device,*args)
    def legacy(self):
        a=self.a;out=self.out/'audit'
        def once(key,script,*args):
            d=out/key
            def go():
                if (d/'ok.json').exists():return
                self.run('audit',d,script,*args);save(d/'ok.json',dict(utc=now()))
            self.attempt(key,go)
        once('unit14',OLD/'test14.py')
        once('unit15',HERE/'test15.py')
        if 'Whirlwind-4K' in a.assets:
            g=a.ready/'Whirlwind-4K.glb'
            if g.exists():
                once('aux','aux_probe.py','--glb',g)
                once('frame','frame_probe.py','--glb',g,'--lib',a.lib)
                once('normal','normal_probe.py','--glb',g,'--lib',a.lib,'--limit',1000000)
        found=[]
        for root in a.runs14:
            for j in sorted(root.rglob('run.json')):
                try:
                    m=read(j);p=m['args'];s=Path(p['input']).stem
                    if s not in a.assets or s not in MAIN:continue
                    if p['res']!={'Beast':1024,'Whirlwind-4K':4096}[s]:continue
                    if p['steps']<{'Beast':6000,'Whirlwind-4K':24000}[s]:continue
                    self.source(s)
                    if m['input_sha256']!=self.hashes[s]:continue
                    for v in ('full','sep','joint','coupled','disp8'):
                        path=j.parent/(v+'.n14')
                        if path.exists():found.append((s,path))
                except (KeyError,TypeError,ValueError,OSError) as e:self.log(str(j),'skip',error=str(e))
        for x in a.ns13:
            s,path=x.split('=',1)
            found.append((s,Path(path).resolve()))
        save(out/'archives.json',found)
        if not found:self.log('formal NSC13/14','missing')
        for s,path in found:
            if s not in a.assets:continue
            k=s+'-'+path.stem+'-'+hashlib.sha256(str(path).encode()).hexdigest()[:8]
            if path.name=='sep.n14':
                once(k+'-check','shader_check.py','--archive',path,'--lib',a.lib)
                once(k+'-timing',OLD/'shader14.py','--archives',path,'--lib',a.lib,'--out',out/(k+'-timing')/'shader.csv')
            self.attempt(k,lambda:self.render(s,path,out/k,True))
            summarize(self.out)
    def case(self,item):
        name,c=item['name'],item['job'];s=c['asset'];a=self.a
        d=self.out/'cases'/name;d.mkdir(exist_ok=True,parents=True)
        job=d/'job.json';result=d/'result.json';stream=d/'surface.n15'
        if job.exists() and read(job)!=c:raise RuntimeError('job changed, choose a new --out')
        save(job,c)
        self.source(s)
        if not result.is_file():
            self.run('train',d,'trial15.py','--job',job,'--lib',a.lib,'--ready',a.ready,
                     '--device',a.device,'--batch',a.batch)
        row=read(result)
        bank=(d/(d/'bank.txt').read_text(encoding='utf8')).resolve()
        if row['input']!=self.hashes[s] or digest(bank)!=row['texture_sha']:raise ValueError('input/bank changed')
        replay=d/'verified.json'
        if not replay.exists() or read(replay)['stream']!=digest(stream):
            log=self.run('replay',d,'trial15.py','--decode',stream,'--bank',bank,'--lib',a.lib,'--device',a.device)
            dec=json.loads(log.read_text(encoding='utf8',errors='replace').strip().splitlines()[-1])
            if dec['position_sha']!=row['position_sha']:raise ValueError('position replay mismatch')
            save(replay,dict(stream=digest(stream),position=dec['position_sha'],bank=row['texture_sha']))
        if not a.no_render:
            iso=self.sm or ('-primary-' in name and c['seed']==17)
            self.render(s,stream,d,iso)
        self.log(name,'decoded' if a.no_render else 'rendered')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True);p.add_argument('--ready',type=Path,default=ROOT/'data/nsc13/ready')
    p.add_argument('--reuse',nargs='+',type=Path,default=[],help='old repo roots containing runs/ and data/ (read only)')
    p.add_argument('--profile',choices=['night','smoke'],default='night')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--lib',type=Path);p.add_argument('--hours',type=float,default=7.25)
    p.add_argument('--assets',nargs='+',choices=MAIN+BLIND,default=MAIN+BLIND)
    p.add_argument('--runs14',nargs='+',type=Path,default=[])
    p.add_argument('--ns13',nargs='+',default=[],help='Asset=path.ns13 pairs from the same source')
    for k,v in [('steps',2400),('batch',2048),('resolution',128),('points',65536)]:
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--reps',type=int,default=32)
    p.add_argument('--min-free-gb',type=float)
    for k in ('plan-only','no-render','skip-audit','report-only','allow-alternate-glb'):
        p.add_argument('--'+k,action='store_true')
    p.add_argument('--only',nargs='+',help='case names from plan.json')
    a=p.parse_args()
    a.out=a.out.resolve();a.ready=a.ready.resolve()
    a.runs14=[r.resolve() for r in a.runs14]
    if a.report_only:return summarize(a.out)
    if min(a.hours,a.steps,a.batch,a.points,a.resolution)<=0:p.error('positive values required')
    jobs=plan(a)
    if a.only:
        jobs=[i for i in jobs if i['name'] in a.only]
        if len(jobs)!=len(set(a.only)):p.error('unknown --only case')
    a.out.mkdir(exist_ok=True,parents=True)
    if a.plan_only:
        save(a.out/'preview.json',jobs);print(len(jobs),'planned cases');return
    roots=[p.resolve() for p in a.reuse]
    a.runs14=list(dict.fromkeys(a.runs14+[p/'runs' for p in roots if (p/'runs').is_dir()]))
    if not (a.ready/'Beast.glb').exists() and a.ready==(ROOT/'data/nsc13/ready').resolve():
        choices=[p/'data/nsc13/ready' for p in roots if (p/'data/nsc13/ready/Beast.glb').exists()]
        if choices:a.ready=max(choices,key=lambda p:sum((p/(s+'.glb')).exists() for s in a.assets))
    if not a.lib:
        kind='meshoptimizer.dll' if os.name=='nt' else 'libmeshoptimizer.so'
        choices=[f for d in a.runs14+[ROOT/'runs'] for sub in ('build','bin')
                 for f in d.glob('nsc*/'+sub+'/'+kind) if f.is_file()]
        if choices:a.lib=max(choices,key=lambda f:f.stat().st_mtime)
    if not a.lib or not a.lib.is_file():p.error('specify --lib meshoptimizer.dll')
    if not any((a.ready/(r['job']['asset']+'.glb')).is_file() for r in jobs):
        p.error('no requested source GLBs in --ready')
    a.lib=a.lib.resolve()
    q=Queue(a)
    fingerprint={p.name:digest(p) for p in sorted(HERE.glob('*.py')) if p.name not in ('run15.py','report15.py')}
    fingerprint.update({'project.cpp':digest(HERE/'project.cpp'),'lib':digest(a.lib)})
    for src in sorted(OLD.glob('*.py')):fingerprint['nsc14/'+src.name]=digest(src)
    lock=dict(profile=a.profile,batch=a.batch,device=a.device,sources=fingerprint)
    if (a.out/'lock.json').exists() and read(a.out/'lock.json')!=lock:p.error('config/source mismatch: use a new --out')
    save(a.out/'lock.json',lock)
    save(a.out/'plan.json',jobs)
    info=dict(host=platform.platform(),python=sys.version,interpreter=sys.executable,options=vars(a))
    try:info['git']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=HERE,stderr=subprocess.DEVNULL,text=True).strip()
    except Exception:pass
    if a.device=='cuda':
        import torch
        info.update(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
                    test=float(torch.ones(64,device='cuda').sum()))
    save(a.out/'machine.json',info)
    reason='queue exhausted'
    try:
        if not q.sm and not a.skip_audit:q.attempt('NSC14 audit',q.legacy)
        for item in jobs:
            q.attempt(item['name'],lambda:q.case(item));summarize(a.out)
    except Halt as e:reason=str(e)
    finally:
        q.log('session',reason);summarize(a.out)
if __name__=='__main__':main()
