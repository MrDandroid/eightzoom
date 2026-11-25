"""Bounded single-seed campaign. `freeze` then `run`; never overwrites evidence."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import psutil
from .jobs import ProcessTree
from .readiness_calibration import sha, unique_bytes, write_new
from .score import FIELDS, interval, tails

GIB=1024**3
REPO=Path(__file__).resolve().parents[2]
ROOT=Path(os.environ.get('ZOOM8_GROWTH_ROOT','E:/eightzoom/outputs/zoom8-50k-growth-v1'))
BUILD=Path('E:/eightzoom/build/training-readiness-v1')
EXE=Path('E:/eightzoom/outputs/zoom8-training-readiness-v1/release/zoom8_scale_v1.exe')
EVAL=BUILD/'release/evaluate.exe'
BUCKETS=Path('E:/eightzoom/data/eightzoom-real-v1-20261124/buckets-200')
RUN=ROOT/'run'

def guard(*,available,free,added,rss,elapsed):
    if available<4*GIB:return 'available RAM below4GiB'
    if free<80*GIB:return 'disk below80GiB'
    if added>10*GIB:return 'new logical output above10GiB'
    if rss>14*GIB:return 'process tree RSS above14GiB'
    if elapsed>=1800:return 'campaign30min deadline'

def contrast(left,right):
    return interval((left-right).mean(axis=(0,2)))

def verify_files(expected):
    for path,digest in expected.items():
        if sha(path)!=digest:raise RuntimeError('frozen file changed: '+str(path))

def verify_protocol(protocol,frozen,config,models):
    if (protocol.get('type')!='protocol' or protocol.get('configuration')!=config
        or protocol.get('clusters_per_field')!=frozen['eval_clusters']
        or protocol.get('deck_seed')!=frozen['eval_deck_seed']
        or protocol.get('unknown_policy')!=frozen['eval_unknown']
        or protocol.get('models')!=models):raise ValueError('evaluation protocol differs from freeze')

def collect(rows,n,arms):
    arrays={a:np.full((3,n,8),np.nan) for a in arms};seen=set()
    for row in rows:
        if row.get('type')!='cluster':continue
        key=(row['arm'],FIELDS.index(row['field']),row['cluster'])
        if key in seen:raise ValueError('duplicate cluster')
        seen.add(key)
        if row['illegal_count'] or row['conservation_failures']:raise ValueError('invalid game')
        arrays[key[0]][key[1],key[2],:]=row['returns_original_bb']
    if any(not np.isfinite(a).all() for a in arrays.values()):raise ValueError('incomplete clusters')
    return arrays

def sources():
    paths=list((REPO/'verification/zoom8_selfplay').glob('*.py'))
    for folder in ['learning/zoom8_average_v2','learning/zoom8_mccfr','experiments/generated/sharingan-runtime-v1/upstream']:
        for pattern in ['*.rs','Cargo.toml','Cargo.lock']:paths+=list((REPO/folder).rglob(pattern))
    paths+=[REPO/'candidate/src/engine.rs',REPO/'candidate/src/cards.rs',Path(__file__).resolve()]
    return {str(p.relative_to(REPO)):sha(p) for p in sorted(set(paths))}

def freeze():
    if ROOT.resolve().drive.upper()!='E:':raise ValueError('E drive required')
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/'jobs').mkdir(exist_ok=True)
    old=json.loads(Path('E:/eightzoom/outputs/zoom8-training-readiness-v1/runs/seed11-workers1-slots24/config.json').read_bytes())
    write_new(ROOT/'evaluation-config.json',{k:old[k] for k in ['game','sizing']})
    fingerprints=sources()
    for name,digest in fingerprints.items():
        dest=ROOT/'frozen-sources'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('xb') as out:out.write((REPO/name).read_bytes())
        verify_files({str(dest):digest})
    write_new(ROOT/'freeze.json',dict(started_epoch=time.time(),deadline_seconds=1800,
        seed=11,workers=1,slots=1<<26,checkpoints=[10000,50000],
        eval_clusters=1024,eval_deck_seed=202611260501,eval_unknown='uniform',
        exe=str(EXE),exe_sha256=sha(EXE),sources=fingerprints,
        buckets={n:sha(BUCKETS/n) for n in ['meta.txt','flop.u16','turn.u16','river.u16']},
        evaluation_config_sha256=sha(ROOT/'evaluation-config.json'),build_baseline_bytes=unique_bytes(BUILD),
        guard=dict(available_ram_min=4*GIB,rss_max=14*GIB,disk_min=80*GIB,new_logical_bytes_max=10*GIB),
        scope='Single-seed developmental pilot, no strength promotion or human calibration. No selection/repeated evaluation based on outcomes.'))
    print('frozen',ROOT,flush=True)

def execute(name,cmd,frozen,max_seconds=900):
    if sources()!=frozen['sources'] or sha(EXE)!=frozen['exe_sha256']:raise RuntimeError('frozen code changed')
    verify_files({str(BUCKETS/n):digest for n,digest in frozen['buckets'].items()})
    verify_files({str(ROOT/'evaluation-config.json'):frozen['evaluation_config_sha256']})
    prefix=ROOT/'jobs'/name
    started=time.monotonic();stop=None;peak=0;min_ram=2**64;monitor=None;proc=None
    def check(rss=0):
        vm=psutil.virtual_memory()
        return guard(available=vm.available,free=shutil.disk_usage(ROOT).free,
            added=unique_bytes(ROOT)+max(0,unique_bytes(BUILD)-frozen['build_baseline_bytes']),
            rss=rss,elapsed=time.time()-frozen['started_epoch']) or ('STOP requested' if (ROOT/'STOP').exists() else None)
    if check():raise RuntimeError(check())
    write_new(Path(str(prefix)+'.started.json'),dict(command=list(map(str,cmd)),epoch=time.time()))
    try:
        with Path(str(prefix)+'.stdout.log').open('xb') as out,Path(str(prefix)+'.stderr.log').open('xb') as err,Path(str(prefix)+'.resources.jsonl').open('x') as metrics:
            environment={k:v for k,v in os.environ.items() if not k.startswith('ZOOM8_TRACE_')}
            environment['ZOOM8_UNKNOWN_POLICY']='uniform'
            proc=subprocess.Popen(list(map(str,cmd)),cwd=REPO,stdout=out,stderr=err,
                env=environment,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            monitor=ProcessTree(proc)
            while proc.poll() is None:
                sample=monitor.sample();vm=psutil.virtual_memory();peak=max(peak,sample['rss']);min_ram=min(min_ram,vm.available)
                metrics.write(json.dumps(dict(elapsed=time.monotonic()-started,available_ram=vm.available,**sample))+'\n');metrics.flush()
                stop=check(sample['rss'])
                if time.monotonic()-started>max_seconds:stop=stop or 'job deadline'
                if stop:monitor.stop();break
                time.sleep(.25)
            code=proc.wait();stop=stop or check()
    except BaseException:
        if monitor:monitor.stop()
        raise
    finally:
        write_new(Path(str(prefix)+'.result.json'),dict(exit_code=proc.returncode if proc else None,
            wall_seconds=time.monotonic()-started,peak_tree_rss=peak,min_available_ram=min_ram,stop=stop))
    if code or stop:raise RuntimeError(f'{name} stopped: exit={code}, reason={stop}')
    print(name,'completed',round(time.monotonic()-started,2),'s',flush=True)

def train_command(target,resume=False):
    values=[EXE,'--seed','11','--threads','1','--slots',str(1<<26),'--checkpoints','10000,50000',
        '--target',str(target),'--seconds','850','--buckets',BUCKETS,'--out-dir',RUN]
    return values+(['--resume'] if resume else [])

def run():
    frozen=json.loads((ROOT/'freeze.json').read_bytes())
    try:
        execute('build-evaluator',['cargo','build','--release','--offline','--locked','--manifest-path',REPO/'learning/zoom8_mccfr/Cargo.toml','--bin','evaluate','--target-dir',BUILD,'-j','2'],frozen,300)
        write_new(ROOT/'evaluator.json',dict(path=str(EVAL),sha256=sha(EVAL)))
        for target in [10000,50000]:
            execute('train-'+str(target),train_command(target,target>10000),frozen)
            payload=json.loads((ROOT/'jobs'/f'train-{target}.stdout.log').read_bytes())
            if payload.get('status')!='completed' or payload.get('latest_checkpoint')!=target:raise RuntimeError('training did not attain target')
            if payload.get('bucket_sha256')!=frozen['buckets']:raise RuntimeError('training bucket mismatch')
        execute('restore-50000',train_command(50000,True),frozen,180)
        restored=json.loads((ROOT/'jobs/restore-50000.stdout.log').read_bytes())
        if restored.get('status')!='completed' or restored.get('resume_from')!=50000 or restored.get('latest_checkpoint')!=50000 or restored.get('bucket_sha256')!=frozen['buckets']:
            raise RuntimeError('restore did not validate final checkpoint')
        models=[RUN/f'average-{n}.bin' for n in [10000,50000]]
        verify_files({str(EVAL):json.loads((ROOT/'evaluator.json').read_bytes())['sha256']})
        execute('evaluate',[EVAL,ROOT/'evaluation-config.json',BUCKETS,str(frozen['eval_clusters']),str(frozen['eval_deck_seed']),ROOT/'evaluation.jsonl',*models],frozen,300)
        summarize(frozen,models)
        write_new(ROOT/'campaign-result.json',dict(status='completed',wall_seconds=time.time()-frozen['started_epoch'],output_bytes=unique_bytes(ROOT)))
    except BaseException as e:
        write_new(ROOT/'campaign-result.json',dict(status='stopped',reason=str(e),wall_seconds=time.time()-frozen['started_epoch'],output_bytes=unique_bytes(ROOT)))
        raise

def summarize(frozen,models):
    rows=[json.loads(s) for s in (ROOT/'evaluation.jsonl').read_text().splitlines()]
    verify_protocol(rows[0],frozen,json.loads((ROOT/'evaluation-config.json').read_bytes()),list(map(str,models)))
    labels=[str(m) for m in models]+['uniform','fold_free_check']
    arrays=collect(rows,frozen['eval_clusters'],labels)
    policies={a:dict(overall=interval(v.mean(axis=(0,2))),tails=tails(v),
        by_field={f:interval(v[i].mean(axis=1)) for i,f in enumerate(FIELDS)},
        by_position={str(i):interval(v[:,:,i].mean(axis=0)) for i in range(8)}) for a,v in arrays.items()}
    pairs={f'{left} minus {right}':dict(overall=contrast(arrays[left],arrays[right]),
        by_field={f:interval((arrays[left]-arrays[right])[i].mean(axis=1)) for i,f in enumerate(FIELDS)})
        for left,right in [(labels[1],labels[0]),(labels[1],'fold_free_check'),(labels[1],'uniform')]}
    write_new(ROOT/'scores.json',dict(policies=policies,pairs=pairs,
        runtime=[r for r in rows if r.get('type') in ['summary','model_integrity']],
        method='Normal95% paired CI over full independent deck clusters, fields/seats share cluster. Diagnostic, no promotion; three synthetic mechanisms and one training seed only. Per-street counters are query coverage, not causal street EV.'))

if __name__=='__main__':
    {'freeze':freeze,'run':run}[sys.argv[1]]()
