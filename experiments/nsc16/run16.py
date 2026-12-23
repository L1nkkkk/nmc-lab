"""Two-phase launcher. No long optimization without a matching real-device receipt."""
from common16 import *
import argparse, subprocess, csv, time, shutil, platform, traceback, gc
from importlib import metadata
import stage16 as P
import fit16 as F
import allocate16 as A
import bundle16 as B
from verify16 import renderer
import views16 as views

MAIN=('Whirlwind-4K','Beast')
CONTROLS=('full','direct25','disp8','rebake')
EXTRA=('uniform','conflict','signed')
BATCH=2048
def fingerprint(a):
    require(not sys.flags.optimize,'python -O disables dependency checks')
    sources={str(p.relative_to(ROOT)).replace('\\','/'):S.sha(p)
        for i in range(12,17) for p in (HERE.parent/('nsc'+str(i))).iterdir()
        if p.suffix in ('.cpp','.py')}
    versions={k:metadata.version(k) for k in ('numpy','scipy','libigl','Pillow','moderngl','ispc_texcomp','texture2ddecoder','zstandard','torch')}
    assets={s:S.sha(check_source(a.ready,s)) for s in ASSETS}
    info=dict(code=hexhash(C.js(sorted(sources.items()))),device=a.device,torch_cuda=torch.version.cuda,
              library=S.sha(a.lib),versions=versions,python=sys.version,platform=platform.platform(),inputs=assets)
    if a.device=='cuda':
        require(torch.cuda.is_available(),'CUDA unavailable')
        gpu=torch.cuda.get_device_properties(0)
        require('5060 ti' in gpu.name.lower() and gpu.total_memory>=14*2**30,'expected RTX 5060 Ti 16 GB')
        info.update(cuda_gpu=gpu.name,vram=gpu.total_memory)
        v=torch.ones(128,128,device='cuda');require(float((v@v)[0,0])==128,'CUDA smoke failed')
    ren=renderer(128,128,a.device)
    info['opengl']=ren.ctx.info['GL_RENDERER']
    ren.ctx.release()
    return info

def worker(a,log,*args):
    log.parent.mkdir(exist_ok=True,parents=True)
    cmd=[sys.executable,'-u',str(HERE/args[0]),*map(str,args[1:])]
    with log.open('w',encoding='utf8') as f:
        proc=subprocess.run(cmd,cwd=log.parent,stdout=f,stderr=subprocess.STDOUT)
    if proc.returncode:
        print(log.read_text(encoding='utf8',errors='replace')[-2500:])
        raise RuntimeError('failed subprocess '+str(log))

def run_verify(a,archive,out,reference,formal):
    args=['verify16.py','--file',archive,'--lib',a.lib,'--out',out,'--device',a.device]
    if reference:args+=['--ready',a.ready]
    if a.device=='cpu':args+=['--cap','512']
    if formal:args+=['--formal','--reps','32']
    worker(a,out/'decode.log',*args)
    obs=read(out/'verified.json')
    require(obs['archive_sha']==S.sha(archive) and obs['archive_B']==archive.stat().st_size,'archive identity')
    require(obs['formal']==formal and obs['device']==a.device and not obs['camera_audit']
            and obs['protocol']==views.PROTOCOL,'wrong mode or camera protocol')
    if reference:
        require(obs['lost']==0 and obs['poses'] and obs['views'],'unusable reference')
        views.check_rows(obs['views'], obs['asset'])
        if formal:
            require(tuple(obs['size'])==views.SIZE and len(obs['poses'])==3 and obs['preview_cap']==0
                    and obs['warm_draw']['reps']==32 and obs['gate'] is not None,'incomplete 4K measurements')
    return obs

def prepare(a,name):
    stage=a.out/'checked'/name
    if not (stage/'stage.json').is_file():
        worker(a,stage/'stage.log','stage16.py','--asset',name,'--lib',a.lib,'--out',stage.parent,'--ready',a.ready)
    rec,buf=P.restore(stage)
    require(rec['cfg']==P.config(name,.0625,65536) and rec['input']==S.sha(check_source(a.ready,name)),'wrong stage')
    require(C.unpack(stage/'disp8/surface.n15')[0]['experiment']['guard']=='planar5-v1','old guard')
    require(len(buf['addr'])==rec['bindings'] and int(buf['holdout'].sum())==rec['valid'] and
            int((~buf['holdout']).sum())==rec['train'],'bad stage totals')
    with (stage/'parts.csv').open(encoding='utf8') as f:parts=list(csv.DictReader(f))
    with (stage/'components.csv').open(encoding='utf8') as f:components=list(csv.DictReader(f))
    require(sum(int(r['lost']) for r in components)==0,'component loss')
    row=dict(asset=name,groups=rec['groups'],train=rec['train'],valid=rec['valid'],uses=rec['bindings'],
             base_F=rec['base_F'],draw_F=rec['draw_F'],source_F=sum(int(c['source_F']) for c in components),
             min_coverage=min(int(q['matched'])/int(q['occupied_uses']) for q in parts if int(q['occupied_uses'])),
             addressless=sum(int(q['occupied_uses'])==0 for q in parts),stage=S.sha(stage/'stage.json'))
    return row

def materialize(a,name,mode,seed,folder,short):
    stage=a.out/'checked'/name
    mo=M.library(a.lib)
    if mode in ('full','disp8','rebake'):return stage/mode/'surface.n15'
    if mode in EXTRA+('direct25',):return A.control(stage,a.ready,folder,mo,mode)
    return F.fit(stage,folder,a.ready,mo,a.device,mode,3 if short else 2400,seed,BATCH,32 if short else 128)

def evaluate(a,name,mode,folder,surface,formal,cold=False):
    stage=a.out/'checked'/name
    bank=stage/('rebake.textures' if mode=='rebake' else 'source.textures')
    archive=B.pack(a.out/'rolling.n16',surface,bank=bank,oct8=stage/'full/oct8.seg' if mode=='full' else None)
    independent=run_verify(a,archive,folder/'standalone',False,False) if cold else None
    obs=run_verify(a,archive,folder,True,formal)
    require(obs['asset']==name and obs['stream_sha']==S.sha(surface),'measured wrong surface')
    if independent:
        require(independent['stats']['position_sha']==obs['stats']['position_sha'],'non-replayable geometry')
    if mode in F.MODES:
        fit=read(folder/'fit.json')
        require(fit['stream']==obs['stream_sha'] and fit['guard']['position_sha']==obs['stats']['position_sha']
                and obs['grid_B']>0 and obs['changed_pixels']>0,'network transport mismatch')
    if mode=='full':require(obs['frames_B']>0 and obs['changed_pixels']>0,'no deployed frames')
    return obs

def audit(a):
    worker(a,a.out/'contracts.log','test16.py','-v')
    rows=[]
    for name in ASSETS:
        print('native stage',name,flush=True)
        rows.append(prepare(a,name))
    require(sum(q['groups'] for q in rows)==38,'unexpected normal map count')
    E.writer(a.out/'coverage.csv',rows)
    formal=a.device=='cuda'
    for name in ASSETS:
        print('audit',name,flush=True)
        for mode in (('C','rebake','disp8','full','direct25') if formal else ('C',)):
            folder=a.out/'guardfit'/name/mode
            surface=materialize(a,name,mode,17,folder,True)
            gc.collect()
            obs=evaluate(a,name,mode,folder,surface,formal,cold=formal and mode=='C')
            if mode=='C' and name in ('SWAT','WarriorGirl','Whirlwind-4K'):
                require(read(folder/'fit.json')['grad']['conflict_to_geo']>0,'no shared normal gradient '+name)
            if mode=='disp8':
                other=read(folder.parent/'rebake'/'verified.json')
                require(obs['stats']['position_sha']==other['stats']['position_sha'],'rebake geometry changed')
    for mode in ('full','C'):
        folder=a.out/'hybrid'/mode
        source=a.out/('checked' if mode=='full' else 'guardfit')/'Beast'/mode
        surface=source/'surface.n15'
        b=B.tiny_hybrid(a.ready,surface,M.library(a.lib),a.device)
        archive=B.pack(folder/'transport.n16',surface,hybrid=b,oct8=source/'oct8.seg' if mode=='full' else None)
        obs=run_verify(a,archive,folder,False,False)
        require(obs['hybrid'] and obs['changed_pixels']>0 and obs['stream_sha']==S.sha(surface),'hybrid not exercised')
    for mode in ('S','J','A','B','Cw','stop'):
        print('gradient probe',mode,flush=True)
        folder=a.out/'guardfit'/'SWAT'/mode
        path=materialize(a,'SWAT',mode,17,folder,True)
        if formal:run_verify(a,B.pack(a.out/'rolling.n16',path,bank=a.out/'checked/SWAT/source.textures'),folder/'standalone',False,False)
    for mode in EXTRA:
        folder=a.out/'guardfit'/'Whirlwind-4K'/mode
        surface=materialize(a,'Whirlwind-4K',mode,17,folder,True)
        if formal:evaluate(a,'Whirlwind-4K',mode,folder,surface,True)
    return rows

def seal(root):
    files=[root/'coverage.csv',root/'contracts.log']
    for sub in ('guardfit','hybrid'):
        files.extend(p for p in (root/sub).rglob('*') if p.suffix in ('.json','.csv','.n15','.n16'))
    return {str(p.relative_to(root)):S.sha(p) for p in sorted(files)}

def queue():
    # Paired within asset and seed. Identical inputs and physical train/holdout split.
    for seed in (17,43):
        for name in MAIN+('SWAT','WarriorGirl','FireDragon'):
            for mode in (('S','J','B','C','A','Cw','stop') if name in ('Whirlwind-4K','SWAT','WarriorGirl') else ('S','J','B')):
                yield name,mode,seed

def train(a,fp,start):
    gate=read(a.out/'gate.json')
    require(a.device=='cuda' and gate['status']=='GPU_PASS' and gate['environment']==fp,'fresh GPU audit required')
    require(gate['proof']==seal(a.out) and gate['rows']==[prepare(a,k) for k in ASSETS],'preflight evidence changed')
    todo=list(queue())
    save(a.out/'plan.json',dict(steps=2400,batch=BATCH,resolution=128,jobs=todo))
    done=[]
    for index,(name,mode,seed) in enumerate(todo):
        folder=a.out/'jobs'/name/str(seed)/mode
        if (folder/'done.json').exists():
            ticket=read(folder/'done.json')
            require(ticket['stream']==S.sha(folder/'surface.n15') and ticket['result']==S.sha(folder/'verified.json')
                    and ticket['fit']==S.sha(folder/'fit.json') and ticket['preflight']==S.sha(a.out/'gate.json'),'job changed')
            done.append(ticket)
            continue
        if time.monotonic()-start>=a.hours*3600:
            save(a.out/'progress.json',dict(status='PARTIAL',completed=len(done),remaining=todo[index:]))
            print('Time budget reached. PARTIAL, rerun train to resume.');return
        print('job',index+1,'of',len(todo),name,mode,seed,flush=True)
        surface=materialize(a,name,mode,seed,folder,False)
        gc.collect()
        obs=evaluate(a,name,mode,folder,surface,True)
        ticket=dict(asset=name,mode=mode,seed=seed,stream=S.sha(surface),result=S.sha(folder/'verified.json'),
                    fit=S.sha(folder/'fit.json'),preflight=S.sha(a.out/'gate.json'),quality=obs['gate'])
        save(folder/'done.json',ticket);done.append(ticket)
        save(a.out/'progress.json',dict(status='PARTIAL',completed=len(done),remaining=todo[index+1:]))
    save(a.out/'progress.json',dict(status='COMPLETE',completed=len(done),remaining=[]))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=('check','train'))
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--reuse',type=Path,default=ROOT,help='existing repository with data and runs')
    p.add_argument('--ready',type=Path);p.add_argument('--lib',type=Path);p.add_argument('--hours',type=float,default=7.25)
    a=p.parse_args()
    a.out=a.out.resolve();a.out.mkdir(exist_ok=True,parents=True)
    a.ready=(a.ready or a.reuse/'data/nsc13/ready').resolve()
    if not a.lib:
        filename='meshoptimizer.dll' if os.name=='nt' else 'libmeshoptimizer.so'
        candidates=[f for k in ('bin','build') for f in (a.reuse/'runs').glob('nsc*/'+k+'/'+filename) if f.is_file()]
        require(candidates,'supply --lib path to meshoptimizer')
        a.lib=max(candidates,key=lambda f:f.stat().st_mtime)
    a.lib=a.lib.resolve()
    start=time.monotonic()
    require(a.hours>0 and np.isfinite(a.hours),'hours must be positive')
    if a.phase=='train':require(a.device=='cuda','training requires the verified GPU path')
    else:
        require(not (a.out/'jobs').exists(),'use a new directory for a new gate after training')
        save(a.out/'gate.json',dict(status='CHECKING'))
    try:
        fp=fingerprint(a)
        lock=a.out/'environment.json'
        if lock.exists():require(read(lock)==fp,'changed environment or source; use a fresh output directory')
        else:
            require(a.phase=='check','run check first')
            save(lock,fp)
        if a.device=='cuda':require(shutil.disk_usage(a.out).free>=15*2**30,'require 15 GiB free for outputs')
        if a.phase=='train':
            train(a,fp,start);return
        rows=audit(a)
        status='GPU_PASS' if a.device=='cuda' else 'CPU_ONLY'
        save(a.out/'gate.json',dict(status=status,environment=fp,rows=rows,proof=seal(a.out)))
        print(status,flush=True)
    except Exception as e:
        save(a.out/('gate.json' if a.phase=='check' else 'progress.json'),dict(status='BLOCKED',cause=str(e)))
        raise
if __name__=='__main__':main()
