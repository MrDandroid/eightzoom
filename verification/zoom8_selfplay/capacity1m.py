"""Read-only 2^29 capacity pilot, no training admission or new profit test."""
import json,os,shutil,subprocess,sys,time
from pathlib import Path
from types import SimpleNamespace
import psutil
from . import corrected_growth as jobs, growth_watchdog as watch
from .growth500k import DEADLINE,watchdog_health
from .growth_disk import allocated_tree,mark_inheritable
from .readiness_calibration import write_new,sha

ROOT=Path(os.environ.get('ZOOM8_CORRECTED_GROWTH_ROOT','E:/eightzoom/outputs/zoom8-capacity1m-v1'))
SOURCE=Path('E:/eightzoom/outputs/zoom8-growth500k-v1-r3')
PRIOR=[Path('E:/eightzoom/outputs')/n for n in ['zoom8-growth300k-v1','zoom8-growth300k-v1-r2','zoom8-growth500k-v1','zoom8-growth500k-v1-r2','zoom8-growth500k-v1-r3']]
BASE_GUARD=jobs.guard
_prior=None
def checkpoint_records(m):return [m['raw_proofs']['500000'],m['post_model'],m['post_sums'],m['storage_archive']]
def validate_records(m):
    for r in checkpoint_records(m):
        if sha(Path(r['path']))!=r['sha256']:raise ValueError('checkpoint differs from frozen manifest: '+r['path'])
def confirmed_outcome(outcome,receipts,now):
    if len(receipts)!=2 or any(r is None or r.get('stop') for r in receipts)or now>=DEADLINE:
        return dict(conclusion='INCONCLUSIVE',reason='monitor receipt missing/stopped or authorized deadline reached',no_training=True)
    return outcome
def added():
    global _prior
    if _prior is None:
        earlier_capacity=[p for p in ROOT.parent.glob('zoom8-capacity1m-v1*')if p.is_dir()and p!=ROOT]
        _prior=sum(allocated_tree(p) for p in [*PRIOR,*earlier_capacity])
    baseline=json.loads((PRIOR[0]/'budget.json').read_bytes())['build_baseline']
    return _prior+allocated_tree(ROOT)+max(0,allocated_tree(jobs.BUILD)-baseline)
def guard(**kw):return BASE_GUARD(**kw,deadline=DEADLINE)
def setup():jobs.ROOT=ROOT;jobs.guard=guard;jobs.added=added
def child(mode):
    with (ROOT/(mode+'.stdout.log')).open('xb')as out,(ROOT/(mode+'.stderr.log')).open('xb')as err:
        return subprocess.Popen([sys.executable,'-X','utf8','-u','-m',__spec__.name,mode,str(os.getpid()),repr(psutil.Process().create_time())],
            cwd=jobs.REPO,env=jobs.job_environment(),stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
def supervise(mode,pid,created):
    setup();watch.ROOT=ROOT;watch.added=added;watch.guard=guard
    if mode=='sentinel':
        watch.added=lambda:0
        watch.guard=lambda **kw:watchdog_health(SimpleNamespace(poll=lambda:None),ROOT/'parent-watchdog.jsonl')or guard(**kw)
    watch.run(pid,created,phase='sentinel' if mode=='sentinel' else None)
def run():
    setup()
    if time.time()>=DEADLINE:raise RuntimeError('authorized deadline reached')
    if ROOT.parent!=Path('E:/eightzoom/outputs')or not ROOT.name.startswith('zoom8-capacity1m-v1'):raise ValueError('canonical E capacity output root required')
    ROOT.mkdir(exist_ok=False);(ROOT/'jobs').mkdir();(ROOT/'release').mkdir();mark_inheritable(ROOT)
    write_new(ROOT/'budget.json',dict(started=time.time(),deadline=DEADLINE,prior_roots=list(map(str,PRIOR)),prior_allocated_bytes=added(),
        rss_max=14*jobs.GIB,available_min=4*jobs.GIB,disk_min=80*jobs.GIB,new_bytes_max=20*jobs.GIB,no_training=True))
    watcher=child('watchdog');start=time.monotonic();log=ROOT/'parent-watchdog.jsonl'
    while not log.exists()or not log.stat().st_size:
        if watcher.poll()is not None or time.monotonic()-start>10:raise RuntimeError('watchdog startup failed')
        time.sleep(.05)
    jobs.PARENT_CHECK=lambda:watchdog_health(watcher,log)
    sentinel=child('sentinel')
    outcome=dict(conclusion='INCONCLUSIVE',reason='pilot incomplete',no_training=True)
    try:
        manifest=SOURCE/'seed-33/manifest-500000.json';m=json.loads(manifest.read_bytes())
        validate_records(m)
        files=[manifest,SOURCE/'common-probes.jsonl',*[Path(r['path'])for r in checkpoint_records(m)]]
        inputs={str(p):sha(p)for p in files};write_new(ROOT/'inputs-freeze.json',inputs)
        jobs.execute('build',['cargo','build','--release','--offline','--locked','--manifest-path',jobs.REPO/'learning/zoom8_average_v2/Cargo.toml','--bin','capacity_verify','--target-dir',jobs.BUILD,'-j','2'],600)
        exe=ROOT/'release/capacity_verify.exe';shutil.copy2(jobs.BUILD/'release/capacity_verify.exe',exe)
        write_new(ROOT/'binary.json',dict(path=str(exe),sha256=sha(exe)))
        remaining=lambda:max(1,min(1200,int(DEADLINE-time.time()-30)))
        for mode in ['raw','mean']:
            source=m['raw_proofs']['500000']['path']if mode=='raw'else m['post_model']['path']
            target=ROOT/'raw-2pow29.bin'if mode=='raw'else '-'
            jobs.execute(mode,[exe,mode,source,str(1<<29),target,SOURCE/'common-probes.jsonl',m['post_model']['path'],ROOT/(mode+'.json')],remaining())
        jobs.execute('live',[exe,'live',manifest,str(1<<29),jobs.BUCKETS,'-','-',ROOT/'live.json'],remaining())
        unchanged={p:sha(Path(p))==h for p,h in inputs.items()};write_new(ROOT/'source-integrity.json',unchanged)
        if not all(unchanged.values()):raise RuntimeError('source changed')
        outcome=dict(conclusion='PASS',scope='largest500k seed33 read-only capacity;not1M trained or strategy strength',
            no_training=True,traversals=0,source_unchanged=True,charged_allocated_bytes=added())
    except BaseException as e:
        outcome=dict(conclusion='INCONCLUSIVE',reason=str(e),no_training=True)
        raise
    finally:
        write_new(ROOT/'completion.next',dict(epoch=time.time()))
        (ROOT/'completion.next').rename(ROOT/'completion.json')
        receipts=[];failure=None
        try:
            watcher.wait(timeout=15);sentinel.wait(timeout=15)
            receipts=[json.loads((ROOT/p).read_bytes())for p in ['parent-watchdog-result.json','sentinel-watchdog-result.json']]
        except BaseException as e:failure=e
        final=confirmed_outcome(outcome,receipts,time.time())
        write_new(ROOT/'result.json',final)
        if failure:raise failure
        if final['conclusion']!=outcome['conclusion']:raise RuntimeError(final['reason'])
if __name__=='__main__':
    if sys.argv[1]=='run':run()
    else:supervise(sys.argv[1],int(sys.argv[2]),float(sys.argv[3]))
