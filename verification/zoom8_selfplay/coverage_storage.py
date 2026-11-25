"""Guarded opt-in storage/public-state pilot. Frozen historical outputs remain read-only."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import psutil
from .jobs import ProcessTree
from .readiness_calibration import sha, unique_bytes, write_new
from .growth50k import sources, collect, contrast
from .score import FIELDS, interval, tails

GIB=1024**3
REPO=Path(__file__).resolve().parents[2]
ROOT=Path(os.environ.get('ZOOM8_COVERAGE_STORAGE_ROOT','E:/eightzoom/outputs/zoom8-coverage-storage-v1'))
BUCKETS=Path('E:/eightzoom/data/eightzoom-real-v1-20261124/buckets-200')
BUILDS=[Path('E:/eightzoom/build')/s for s in ['zoom8-storage-agent','zoom8-public-agent','zoom8-coverage-storage-build']]
BUILD=BUILDS[-1]
OLD=Path('E:/eightzoom/outputs/zoom8-50k-growth-v1/run')
OLD_EVAL=Path('E:/eightzoom/build/training-readiness-v1/release/evaluate.exe')
PY=Path(sys.executable)

def guard(*,elapsed,rss,available,free,added):
    if elapsed>=7200:return '120min whole-milestone deadline'
    if rss>14*GIB:return '14GiB process-tree RSS'
    if available<4*GIB:return 'available RAM below4GiB'
    if free<80*GIB:return 'disk below80GiB'
    if added>20*GIB:return 'new unique logical files above20GiB'

def check_complete(array):
    if not np.isfinite(array).all():raise ValueError('incomplete/nonfinite outcomes')

def admit_next(current,observed_seed_bytes):
    return current+max(observed_seed_bytes,default=0)+256*1024**2<=20*GIB

def initialize():
    if ROOT.resolve().drive.upper()!='E:':raise ValueError('E-drive project outputs required')
    ROOT.mkdir(parents=True,exist_ok=False)
    write_new(ROOT/'budget.json',dict(started_epoch=time.time(),limit_seconds=7200,scope='whole milestone',
        rss_max=14*GIB,available_min=4*GIB,disk_min=80*GIB,new_unique_bytes_max=20*GIB))

def verify_eval_protocol(protocol,frozen,config,models):
    if (protocol.get('type')!='protocol' or protocol.get('configuration')!=config
        or protocol.get('deck_seed')!=frozen['evaluation']['deck_seed']
        or protocol.get('clusters_per_field')!=frozen['evaluation']['clusters']
        or protocol.get('models')!=models or protocol.get('unknown_policy')!='uniform'):
        raise ValueError('final evaluation protocol differs from freeze')

def verify_model_receipt(hashes,protocol,models):
    if protocol.get('model_sha256')!={p:hashes[p] for p in models}:raise ValueError('final model hashes differ from freeze')

def budget():return json.loads((ROOT/'budget.json').read_bytes())

def added_bytes():return unique_bytes(ROOT)+sum(unique_bytes(p) for p in BUILDS if p.exists())

def check(rss=0):
    reason=guard(elapsed=time.time()-budget()['started_epoch'],rss=rss,
        available=psutil.virtual_memory().available,free=shutil.disk_usage(ROOT).free,added=added_bytes())
    return reason or ('STOP requested' if (ROOT/'STOP').exists() else None)

def execute(name,cmd,seconds=900,env=None,frozen=None):
    if check():raise RuntimeError(check())
    if frozen:
        if sources()!=frozen['sources']:raise RuntimeError('frozen implementation changed')
        for p,h in frozen['files'].items():
            if sha(p)!=h:raise RuntimeError('frozen input changed: '+p)
        final=ROOT/'final-model-freeze.json'
        if final.exists():
            for p,h in json.loads(final.read_bytes()).items():
                if sha(p)!=h:raise RuntimeError('final arm changed: '+p)
    logs=ROOT/'jobs';logs.mkdir(exist_ok=True)
    prefix=logs/name;start=time.monotonic();proc=None;tree=None;peak=0;low=2**64;reason=None
    write_new(Path(str(prefix)+'.started.json'),dict(epoch=time.time(),command=list(map(str,cmd)),max_seconds=seconds,environment=env or {}))
    try:
        with Path(str(prefix)+'.stdout.log').open('xb') as out,Path(str(prefix)+'.stderr.log').open('xb') as err,Path(str(prefix)+'.resources.jsonl').open('x') as metrics:
            environment={k:v for k,v in os.environ.items() if not k.startswith('ZOOM8_')}
            environment.update({'ZOOM8_UNKNOWN_POLICY':'uniform'});environment.update(env or {})
            proc=subprocess.Popen(list(map(str,cmd)),cwd=REPO,stdout=out,stderr=err,env=environment,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            tree=ProcessTree(proc)
            while proc.poll() is None:
                sample=tree.sample();ram=psutil.virtual_memory().available;peak=max(peak,sample['rss']);low=min(low,ram)
                metrics.write(json.dumps(dict(elapsed=time.monotonic()-start,available_ram=ram,free_disk=shutil.disk_usage(ROOT).free,**sample))+'\n');metrics.flush()
                reason=check(sample['rss'])
                if time.monotonic()-start>seconds:reason=reason or 'job deadline'
                if reason:tree.stop();break
                time.sleep(.5)
            code=proc.wait();reason=reason or check()
    except BaseException:
        if tree:tree.stop()
        raise
    finally:
        write_new(Path(str(prefix)+'.result.json'),dict(exit_code=proc.returncode if proc else None,wall_seconds=time.monotonic()-start,peak_tree_rss=peak,min_available_ram=low,stop=reason))
    if code or reason:raise RuntimeError(f'{name}: exit{code}, {reason}')
    print(name,'completed',round(time.monotonic()-start,2),'s',flush=True)

def probes():
    config=json.loads((OLD/'config.json').read_bytes());config={k:config[k] for k in ['game','sizing']}
    write_new(ROOT/'legacy-config.json',config)
    write_new(ROOT/'public-config.json',config|{'information_mode':'public_state_v1'})
    write_new(ROOT/'probe-freeze.json',dict(deck_seed=202611260701,clusters=128,
        old_evaluator=str(OLD_EVAL),sha256=sha(OLD_EVAL),config_sha256=sha(ROOT/'legacy-config.json'),
        scope='Exogenous uniform/fold policy traces, all sources/seats; before candidate training or tuning; old native binary. No hidden card serialization.'))
    execute('generate-common-probes',[OLD_EVAL,ROOT/'legacy-config.json',BUCKETS,'128','202611260701',ROOT/'probe-games.jsonl'],120,
        {'ZOOM8_TRACE_CLUSTERS':'128','ZOOM8_TRACE_OUTPUT':str(ROOT/'probe-traces.jsonl')})

def train_cmd(exe,seed,out,target,resume=False):
    return [exe,'--seed',str(seed),'--threads','1','--slots',str(1<<26),'--checkpoints','10000,50000','--target',str(target),
        '--seconds','850','--buckets',BUCKETS,'--out-dir',out]+(['--resume'] if resume else [])

def train(name,exe,seed,frozen):
    out=ROOT/name
    for target in [10000,50000]:
        execute(f'{name}-{target}',train_cmd(exe,seed,out,target,target>10000),900,frozen=frozen)
        r=json.loads((ROOT/'jobs'/f'{name}-{target}.stdout.log').read_bytes())
        if r['status']!='completed' or r['latest_checkpoint']!=target or r['bucket_sha256']!=frozen['buckets']:raise RuntimeError('incomplete or mismatched training')
    execute(name+'-restore',train_cmd(exe,seed,out,50000,True),180,frozen=frozen)
    return out

def freeze():
    release=ROOT/'release'
    paths=[release/'storage.exe',release/'public.exe',release/'evaluate.exe',release/'coverage_probe.exe',ROOT/'legacy-config.json',ROOT/'public-config.json',ROOT/'probe-traces.jsonl']
    paths += [BUCKETS/n for n in ['meta.txt','flop.u16','turn.u16','river.u16']]
    paths += [OLD/f'average-{n}.bin' for n in [10000,50000]]
    paths += [OLD/f'average-{n}.bin.meta.json' for n in [10000,50000]]
    paths += [OLD/f'checkpoint-{n}'/name for n in [10000,50000] for name in ['raw.bin','snapshots.sum']]
    paths += [REPO/'configs/zoom8-selfplay-current.json']
    frozen=dict(epoch=time.time(),sources=sources(),files={str(p):sha(p) for p in paths},
        buckets={n:sha(BUCKETS/n) for n in ['meta.txt','flop.u16','turn.u16','river.u16']},
        seeds=[11,22,33],iterations=[10000,50000],slots=1<<26,workers=1,
        evaluation=dict(deck_seed=202611260702,clusters=2048,mode='one execution per arm; paired full deal clusters across sources/seats/seeds'),
        gates=dict(storage='exact raw/average SHA match frozen legacy11 at10k and50k; restored successfully',
            learning='positive support improves on identical probes; at least two seeds improve late-minus-early with pooled95% lower>0',
            quality='late seed mixture vs legacy50k lower95%>0; not reliably worse than fold/free-check; tails no worse than legacy; no source with unexplained significant reversal',
            limitations='Pilot not human validation. Imperfect recall, no convergence/bounded abstraction loss theorem. Fail any quality gate=no promotion.'))
    write_new(ROOT/'freeze.json',frozen)
    for name,h in frozen['sources'].items():
        p=ROOT/'frozen-sources'/name;p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as f:f.write((REPO/name).read_bytes())
        if sha(p)!=h:raise RuntimeError('source archive mismatch')
    print('frozen',flush=True)

def run():
    frozen=json.loads((ROOT/'freeze.json').read_bytes());release=ROOT/'release'
    try:
        out=train('storage11',release/'storage.exe',11,frozen)
        equal={}
        for target in [10000,50000]:
            equal[str(target)]={n:sha(out/f'checkpoint-{target}'/n)==frozen['files'][str(OLD/f'average-{target}.bin' if n=='average.bin' else OLD/f'checkpoint-{target}'/n)] for n in ['raw.bin','average.bin','snapshots.sum']}
        write_new(ROOT/'storage-equivalence.json',equal)
        if not all(all(v.values()) for v in equal.values()):raise RuntimeError('storage changed training/strategy bytes; stop before candidate')
        completed=[];observed=[]
        for seed in frozen['seeds']:
            if len(completed)>=2 and not admit_next(added_bytes(),observed):
                write_new(ROOT/'resource-admission.json',dict(requested_seeds=frozen['seeds'],admitted_seeds=completed,
                    actual_new_bytes=added_bytes(),projected_next_bytes=max(observed),evaluation_reserve=256*1024**2,
                    reason='Prospective disk admission before final returns; original gates unchanged'))
                break
            location=train(f'public{seed}',release/'public.exe',seed,frozen)
            completed.append(seed);observed.append(unique_bytes(location))
        if completed!=frozen['seeds']:
            write_new(ROOT/'final-evaluation-resource-amendment.json',dict(requested_seeds=frozen['seeds'],effective_seeds=completed,
                reason='Resource admission only, before final return evaluation',gates=frozen['gates'],evaluation=frozen['evaluation']))
            frozen=frozen|{'seeds':completed}
        model_list=[dict(model=str(OLD/f'average-{n}.bin'),information_mode='legacy') for n in [10000,50000]]
        model_list += [dict(model=str(ROOT/f'public{s}'/f'average-{n}.bin'),information_mode='public_state_v1') for s in frozen['seeds'] for n in [10000,50000]]
        write_new(ROOT/'probe-models.json',model_list)
        # Bind models and their semantic sidecars before either common queries or final returns.
        write_new(ROOT/'final-model-freeze.json',{p:sha(p) for r in model_list for p in [r['model'],r['model']+'.meta.json']})
        execute('common-probe-query',[release/'coverage_probe.exe',ROOT/'legacy-config.json',BUCKETS,ROOT/'probe-traces.jsonl',ROOT/'probe-models.json',ROOT/'common-query.jsonl'],300,frozen=frozen)
        # Final arm bytes are frozen before a single final return is read.
        for mode in ['legacy','public_state_v1']:
            models=[r['model'] for r in model_list if r['information_mode']==mode]
            config=ROOT/('legacy-config.json' if mode=='legacy' else 'public-config.json')
            execute('final-'+mode,[release/'evaluate.exe',config,BUCKETS,str(frozen['evaluation']['clusters']),str(frozen['evaluation']['deck_seed']),ROOT/f'final-{mode}.jsonl',*models],300,frozen=frozen)
        summarize(frozen,model_list)
        write_new(ROOT/'campaign-result.json',dict(status='completed',wall_seconds=time.time()-budget()['started_epoch'],new_unique_logical_bytes=added_bytes()))
    except BaseException as error:
        write_new(ROOT/'campaign-result.json',dict(status='stopped',reason=str(error),wall_seconds=time.time()-budget()['started_epoch'],new_unique_logical_bytes=added_bytes()))
        raise

def summarize(frozen,models):
    values={};runtime=[]
    for mode in ['legacy','public_state_v1']:
        rows=[json.loads(s) for s in (ROOT/f'final-{mode}.jsonl').read_text().splitlines()]
        p=rows[0];expected=[r['model'] for r in models if r['information_mode']==mode]
        config=json.loads((ROOT/('legacy-config.json' if mode=='legacy' else 'public-config.json')).read_bytes())
        verify_eval_protocol(p,frozen,config,expected)
        final_hashes=json.loads((ROOT/'final-model-freeze.json').read_bytes())
        verify_model_receipt(final_hashes,p,expected)
        integrity={r['arm']:r for r in rows if r.get('type')=='model_integrity'}
        if set(integrity)!=set(expected) or not all(r['unchanged_after_evaluation'] for r in integrity.values()):raise ValueError('missing model integrity receipt')
        batch=collect(rows,frozen['evaluation']['clusters'],expected+['uniform','fold_free_check'])
        for name,a in batch.items():
            check_complete(a)
            if name in values and not np.array_equal(values[name],a):raise ValueError('shared controls are not identical')
            values[name]=a
        runtime += [r for r in rows if r['type'] in ['summary','model_integrity']]
    early=[str(ROOT/f'public{s}'/'average-10000.bin') for s in frozen['seeds']]
    late=[str(ROOT/f'public{s}'/'average-50000.bin') for s in frozen['seeds']]
    values['public_early_equal_seed_expectation']=np.mean([values[n] for n in early],axis=0)
    values['public_late_equal_seed_expectation']=np.mean([values[n] for n in late],axis=0)
    reports={n:dict(overall=interval(a.mean(axis=(0,2))),by_source={f:interval(a[i].mean(axis=1)) for i,f in enumerate(FIELDS)},
        by_position={str(i):interval(a[:,:,i].mean(axis=0)) for i in range(8)},
        tails=tails(np.concatenate([values[k].ravel() for k in (early if n=='public_early_equal_seed_expectation' else late)])) if n.startswith('public_') else tails(a)) for n,a in values.items()}
    pairs=[('public_late_equal_seed_expectation','public_early_equal_seed_expectation'),('public_late_equal_seed_expectation',str(OLD/'average-50000.bin')),('public_late_equal_seed_expectation','fold_free_check')]+list(zip(late,early))
    write_new(ROOT/'scores.json',dict(policies=reports,pairs=[dict(left=l,right=r,overall=contrast(values[l],values[r]),by_source={f:interval((values[l]-values[r])[i].mean(axis=1)) for i,f in enumerate(FIELDS)}) for l,r in pairs],runtime=runtime,
        method='Nominal normal95% CIs on independent deck clusters, shared across all fields/seats/seeds. Equal-seed expectation averages returns, while tails concatenate actual seed hand outcomes; never average away tails. No multiple-comparison adjustment or human claim.'))

if __name__=='__main__':{'init':initialize,'probes':probes,'freeze':freeze,'run':run}[sys.argv[1]]()
