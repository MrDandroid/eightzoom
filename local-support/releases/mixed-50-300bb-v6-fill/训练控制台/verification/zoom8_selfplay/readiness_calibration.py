"""One frozen bounded resource calibration; no playing-strength promotion.

Run as module: freeze, run, summarize. Set ZOOM8_READINESS_ROOT to a NEW E-drive
directory for an independent reproduction. Existing evidence is never overwritten.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil
from .jobs import ProcessTree

GIB=1024**3
REPO=Path(__file__).resolve().parents[2]
ROOT=Path(os.environ.get('ZOOM8_READINESS_ROOT','E:/eightzoom/outputs/zoom8-training-readiness-v1'))
BUILD=Path('E:/eightzoom/build/training-readiness-v1')
EXE=BUILD/'release/zoom8_scale_v1.exe'
BUCKETS=Path('E:/eightzoom/data/eightzoom-real-v1-20261124/buckets-200')
CAP=3600  # 60min campaign, leaving <=60min of overall120min for builds/diagnostics.
BUDGET_ROOT=Path('E:/eightzoom/outputs/zoom8-training-readiness-v1')

def write_new(path,value):
    with path.open('x',encoding='utf-8') as out:
        json.dump(value,out,indent=2,allow_nan=False);out.flush();os.fsync(out.fileno())

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()

def unique_bytes(root):
    seen=set();total=0
    for base,dirs,files in os.walk(root,followlinks=False):
        dirs[:]=[d for d in dirs if not (Path(base)/d).is_junction() and not (Path(base)/d).is_symlink()]
        for name in files:
            p=Path(base)/name
            try:s=p.stat()
            except FileNotFoundError:continue
            key=(s.st_dev,s.st_ino)
            if key not in seen:seen.add(key);total+=s.st_size
    return total

def guard_reason(*,available,free,added,rss,elapsed,limit,stop):
    if stop:return 'STOP requested'
    if available<4*GIB:return 'ram below4GiB'
    if free<80*GIB:return 'disk below80GiB'
    if added>20*GIB:return 'added files above20GiB'
    if rss>14*GIB:return 'rss above14GiB'
    if elapsed>limit:return 'time limit'

def spent(logs):
    total=0.
    for start in logs.glob('*.started.json'):
        result=logs/(start.name.replace('.started.json','.result.json'))
        if not result.exists():raise RuntimeError('unfinished job has no final time receipt: '+start.name)
        total+=json.loads(result.read_bytes())['wall_seconds']
    return total

def payload_compatible(payload,stage,frozen):
    return (isinstance(payload,dict) and payload.get('status')=='completed'
            and payload.get('requested_target')==stage['target']
            and payload.get('latest_checkpoint')==stage['target']
            and payload.get('bucket_sha256')==frozen['buckets'])

def matrix():
    return [dict(seed=s,workers=w,slots=1<<24,name=f'seed{s}-workers{w}-slots24')
            for s in [11,22,33] for w in [1,2,4,8]]

def command(row,target,seconds,resume=False):
    values=[str(EXE),'--seed',str(row['seed']),'--threads',str(row['workers']),
            '--slots',str(row['slots']),'--checkpoints','1000,10000','--target',str(target),
            '--seconds',str(seconds),'--buckets',str(BUCKETS),'--out-dir',str(ROOT/'runs'/row['name'])]
    return values+(['--resume'] if resume else [])

def source_hashes():
    paths=[]
    for folder in ['learning/zoom8_average_v2/src','learning/zoom8_mccfr/src']:
        paths+=list((REPO/folder).glob('*.rs'))
    paths += [REPO/'configs/zoom8-selfplay-current.json',Path(__file__).resolve(),
              REPO/'candidate/src/engine.rs',REPO/'candidate/src/cards.rs']
    return {str(p.relative_to(REPO)):sha(p) for p in sorted(paths)}

def freeze():
    ROOT.mkdir(parents=True,exist_ok=True)
    if ROOT.resolve().drive.upper()!='E:':raise ValueError('candidate artifacts must be on E')
    budget_path=BUDGET_ROOT/'budget-start.json'
    if not budget_path.exists():
        stat=BUDGET_ROOT.stat()
        write_new(budget_path,dict(started_epoch=getattr(stat,'st_birthtime',stat.st_ctime),
                                  limit_seconds=7200,scope='This milestone, including build/diagnostic wall time; changing output roots does not reset deadline.'))
    budget=json.loads(budget_path.read_bytes())
    rows=matrix()
    geometry=[dict(seed=s,workers=1,slots=1<<22,name=f'seed{s}-workers1-slots22') for s in [11,22,33]]
    stages=[dict(name=r['name']+'-1000',row=r,target=1000,seconds=150,resume=False) for r in rows+geometry]
    stages += [dict(name=r['name']+'-reload1000',row=r,target=1000,seconds=60,resume=True) for r in rows]
    stages += [dict(name=r['name']+'-10000',row=r,target=10000,seconds=600,resume=True) for r in rows if r['workers']==1]
    stages += [dict(name=r['name']+'-reload10000',row=r,target=10000,seconds=120,resume=True) for r in rows if r['workers']==1]
    (ROOT/'jobs').mkdir(exist_ok=True);(ROOT/'runs').mkdir(exist_ok=True)
    write_new(ROOT/'freeze.json',dict(format='zoom8-training-readiness-freeze-v1',created_epoch=time.time(),
        exe=str(EXE),exe_sha256=sha(EXE),sources=source_hashes(),
        buckets={p:sha(BUCKETS/p) for p in ['meta.txt','flop.u16','turn.u16','river.u16']},
        profile=json.loads((REPO/'configs/zoom8-selfplay-current.json').read_bytes()),
        budget=dict(campaign_seconds=CAP,total_compute_upper_seconds=7200,build_diagnostic_reserve_seconds=3600,
                    overall_started_epoch=budget['started_epoch'],
                    available_ram_floor=4*GIB,rss_max=14*GIB,disk_floor=80*GIB,new_unique_bytes_max=20*GIB),
        host=dict(logical_cpus=psutil.cpu_count(),physical_cpus=psutil.cpu_count(logical=False),
                  total_ram=psutil.virtual_memory().total,available_ram=psutil.virtual_memory().available),
        build_bytes_at_freeze=unique_bytes(BUILD),stages=stages,
        rules='Fixed10BB profile; same native schedule/menu/real buckets; CAS per-cell regret updates; PLSA2 u64 snapshots; zero snapshots explicitly uniform, not trained support.',
        interpretation='Throughput experiment, no return selection, no opponent/strength promotion. Parallel average convergence is not certified.',
        stop='Stopcampaign on time/storage/RAM/RSS/STOP. Individual algorithm/store/deadline failure stays recorded; do not enlarge it automatically. Growth requires corresponding1000 checkpoint success.'))
    print(json.dumps(dict(status='frozen',jobs=len(stages),root=str(ROOT))),flush=True)

def run_job(stage,frozen):
    logs=ROOT/'jobs';name=stage['name']
    overall_remaining=7200-(time.time()-frozen['budget']['overall_started_epoch'])
    remaining=min(CAP-spent(logs),overall_remaining)
    if remaining<10:raise RuntimeError('campaign time exhausted')
    seconds=min(stage['seconds'],int(remaining)-2)
    cmd=command(stage['row'],stage['target'],seconds,stage['resume'])
    out=logs/(name+'.stdout.log');err=logs/(name+'.stderr.log')
    if sha(EXE)!=frozen['exe_sha256'] or source_hashes()!=frozen['sources']:raise RuntimeError('frozen program/source changed')
    # Native binary also checks two Store allocations +4GiB before allocating.
    reason=guard_reason(available=psutil.virtual_memory().available,free=shutil.disk_usage(ROOT).free,
        added=unique_bytes(ROOT)+unique_bytes(BUILD),rss=0,elapsed=0,limit=seconds,stop=(ROOT/'STOP').exists())
    if reason:raise RuntimeError(reason)
    started=time.monotonic();process=None;monitor=None;peak=cpu=0;min_ram=2**64;stop=None
    write_new(logs/(name+'.started.json'),dict(command=cmd,epoch=time.time(),seconds=seconds))
    try:
        with out.open('xb') as stdout,err.open('xb') as stderr,(logs/(name+'.resources.jsonl')).open('x') as metrics:
            process=subprocess.Popen(cmd,cwd=REPO,stdout=stdout,stderr=stderr,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            monitor=ProcessTree(process)
            while process.poll() is None:
                measured=monitor.sample();vm=psutil.virtual_memory()
                peak=max(peak,measured['rss']);cpu=measured['cpu_seconds'];min_ram=min(min_ram,vm.available)
                sample=dict(elapsed=time.monotonic()-started,available_ram=vm.available,free_disk=shutil.disk_usage(ROOT).free,**measured)
                metrics.write(json.dumps(sample)+'\n');metrics.flush()
                stop=guard_reason(available=vm.available,free=sample['free_disk'],added=unique_bytes(ROOT)+frozen['build_bytes_at_freeze'],
                    rss=measured['rss'],elapsed=sample['elapsed'],limit=seconds+2,stop=(ROOT/'STOP').exists())
                if time.time()-frozen['budget']['overall_started_epoch']>7200:stop='overall time limit'
                if stop:monitor.stop();break
                time.sleep(.25)
            code=process.wait();last=monitor.sample();peak=max(peak,last['rss']);cpu=last['cpu_seconds']
            stop=stop or guard_reason(available=psutil.virtual_memory().available,free=shutil.disk_usage(ROOT).free,
                added=unique_bytes(ROOT)+unique_bytes(BUILD),rss=last['rss'],elapsed=time.monotonic()-started,
                limit=seconds+2,stop=(ROOT/'STOP').exists())
            if time.time()-frozen['budget']['overall_started_epoch']>7200:stop='overall time limit'
    except BaseException:
        if monitor is not None and process.poll() is None:monitor.stop();process.wait(timeout=10)
        raise
    finally:
        wall=time.monotonic()-started
        if process is not None:
            payload=None
            try:payload=json.loads(out.read_text('utf-8').strip())
            except (OSError,ValueError):pass
            phases=[]
            for line in err.read_text('utf-8',errors='replace').splitlines() if err.exists() else []:
                try:value=json.loads(line)
                except ValueError:continue
                if isinstance(value,dict):phases.append(value)
            result=dict(stage=stage,command=cmd,exit_code=process.poll(),stop_reason=stop,wall_seconds=wall,
                sampled_peak_rss=peak,sampled_cpu_seconds=cpu,minimum_sampled_available_ram=min_ram,
                mean_sampled_cpu_cores=cpu/wall,payload=payload,phases=phases,
                successful=process.poll()==0 and stop is None and payload_compatible(payload,stage,frozen))
            write_new(logs/(name+'.result.json'),result)
            print(json.dumps(dict(job=name,successful=result['successful'],seconds=round(wall,3),peak_gib=round(peak/GIB,3),stop=stop,
                                  latest_checkpoint=payload.get('latest_checkpoint') if payload else None)),flush=True)
    return result

def run():
    frozen=json.loads((ROOT/'freeze.json').read_bytes())
    if {p:sha(BUCKETS/p) for p in frozen['buckets']}!=frozen['buckets']:raise RuntimeError('frozen bucket files changed')
    for stage in frozen['stages']:
        path=ROOT/'jobs'/(stage['name']+'.result.json')
        if path.exists():continue
        if stage['resume']:
            parent_target=10000 if stage['name'].endswith('reload10000') else 1000
            parent_result=ROOT/'jobs'/(stage['row']['name']+f'-{parent_target}.result.json')
            if not parent_result.exists() or not json.loads(parent_result.read_bytes())['successful']:
                print(json.dumps(dict(job=stage['name'],skipped='successfulparentjobabsent')),flush=True);continue
            required=ROOT/'runs'/stage['row']['name']/f'checkpoint-{1000 if stage["target"]==1000 or "reload" not in stage["name"] else 10000}'/'complete.json'
            if not required.exists():
                print(json.dumps(dict(job=stage['name'],skipped='requiredcheckpointabsent')),flush=True);continue
        result=run_job(stage,frozen)
        if result['payload'] is not None and result['payload'].get('bucket_sha256')!=frozen['buckets']:
            raise RuntimeError('job used different bucket tables; stop nonpaired matrix')
        if result['stop_reason']:break
        if stage['resume'] and not result['successful']:
            raise RuntimeError('checkpoint restore/growth failed; stop and inspect immutable evidence')
    summarize()

def summarize():
    rows=[json.loads(p.read_bytes()) for p in sorted((ROOT/'jobs').glob('*.result.json'))]
    compact=[]
    for r in rows:
        p=r['payload'] or {};n=p.get('requested_target',0)-p.get('resume_from',0)
        compact.append(dict(job=r['stage']['name'],seed=r['stage']['row']['seed'],workers=r['stage']['row']['workers'],
            slots=r['stage']['row']['slots'],successful=r['successful'],wall_seconds=r['wall_seconds'],iterations=n,
            iterations_per_second=n/r['wall_seconds'] if n>0 and r['successful'] else None,
            peak_rss_gib=r['sampled_peak_rss']/GIB,minimum_available_gib=r['minimum_sampled_available_ram']/GIB,
            sampled_cpu_cores=r['mean_sampled_cpu_cores'],infosets=p.get('native_infosets'),used_slots=p.get('native_used_slots'),
            corrected_rows=p.get('corrected_rows'),snapshots=p.get('postflop_snapshots'),reason=r['stop_reason'] or p.get('reason')))
    target=ROOT/'summary.json'
    # Summary is a derived view; immutable raw logs/results above are never changed.
    budget_path=BUDGET_ROOT/'budget-start.json'
    overall=time.time()-json.loads(budget_path.read_bytes())['started_epoch'] if budget_path.exists() else None
    temp=ROOT/'summary.tmp';temp.write_text(json.dumps(dict(rows=compact,campaign_seconds=spent(ROOT/'jobs'),overall_wall_seconds=overall,
        artifact_unique_bytes=unique_bytes(ROOT),build_bytes=unique_bytes(BUILD)),indent=2),encoding='utf-8');os.replace(temp,target)
    print(json.dumps(dict(status='summarized',jobs=len(rows),successful=sum(r['successful'] for r in rows),
                         campaign_seconds=round(spent(ROOT/'jobs'),3))),flush=True)

if __name__=='__main__':
    {'freeze':freeze,'run':run,'summarize':summarize}[sys.argv[1]]()
