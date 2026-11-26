"""Frozen500k→1M continuation; disk40GiB approved, deadline separately explicit."""
from datetime import datetime,timezone
import json,math,os,shutil,subprocess,sys,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import psutil
from . import corrected_growth as jobs,growth_watchdog as watch
from .growth500k import DEADLINE as OLD_DEADLINE,watchdog_health,contrast
from .growth300k import projected_seconds
from .capacity1m import checkpoint_records
from .growth50k import sources,collect
from .growth_disk import allocated_tree,allocation_bytes,mark_inheritable
from .readiness_calibration import write_new,sha
from .finalize_growth import load_arm
from .growth_adjudication import audit_formal_arm
from .score import interval,tails,FIELDS

ROOT=Path(os.environ.get('ZOOM8_CORRECTED_GROWTH_ROOT','E:/eightzoom/outputs/zoom8-growth1m-v1'))
SOURCE=Path('E:/eightzoom/outputs/zoom8-growth500k-v1-r3')
FIRST=Path('E:/eightzoom/outputs/zoom8-growth300k-v1')
AUTH=ROOT/'authorization.json'
AUTHORIZATION=json.loads(AUTH.read_bytes())if AUTH.exists()else None
DEADLINE=AUTHORIZATION['deadline']if AUTHORIZATION else OLD_DEADLINE
BASE_GUARD=jobs.guard
SEEDS=(11,22,33);STAGES=(500000,1000000);TARGET=1000000;DEV=202611262201;FINAL=202611262202
BUILD=jobs.BUILD;BUCKETS=jobs.BUCKETS
_prior=None
def campaign_guard(**kw):
    amount=kw.pop('added')
    return BASE_GUARD(**kw,added=0,deadline=DEADLINE)or('40GiB cumulative physical artifacts'if amount>40*jobs.GIB else None)
def prior_roots():
    names=['zoom8-growth300k-v1','zoom8-growth300k-v1-r2','zoom8-growth500k-v1','zoom8-growth500k-v1-r2','zoom8-growth500k-v1-r3']
    return [*(ROOT.parent/n for n in names),*(p for pattern in ['zoom8-capacity1m-v1*','zoom8-growth1m-v1*']for p in ROOT.parent.glob(pattern)if p.is_dir()and p!=ROOT)]
def added():
    global _prior
    if _prior is None:_prior=sum(allocated_tree(p)for p in prior_roots())
    baseline=json.loads((FIRST/'budget.json').read_bytes())['build_baseline']
    return _prior+allocated_tree(ROOT)+max(0,allocated_tree(BUILD)-baseline)
def admit_time(remaining,observed,left):return remaining>max(observed,default=6600)*left+1200
def training_budget(remaining):
    if remaining<=45:raise ValueError('insufficient authorized checkpoint window')
    parent=min(36000,int(remaining-15))
    return parent,parent-30
def admit_disk(current,left,bundle):return current+left*bundle*1.2+2*jobs.GIB<=40*jobs.GIB
def required_clusters(n):
    if n>65536:raise ValueError('required statistical power exceeds65536cluster cap')
    return max(8192,math.ceil(n/1024)*1024)
def setup():jobs.ROOT=ROOT;jobs.guard=campaign_guard;jobs.added=added
def manifest(seed,stage):return ROOT/f'seed-{seed}/manifest-{stage}.json'
def atomic(name,value):
    p=ROOT/(name+'.next');write_new(p,value);p.rename(ROOT/name)
def child(mode):
    with(ROOT/(mode+'.stdout.log')).open('xb')as out,(ROOT/(mode+'.stderr.log')).open('xb')as err:
        return subprocess.Popen([sys.executable,'-X','utf8','-u','-m',__spec__.name,mode,str(os.getpid()),repr(psutil.Process().create_time())],
            cwd=jobs.REPO,env=jobs.job_environment(),stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
def supervise(mode,pid,created):
    setup();watch.ROOT=ROOT;watch.guard=campaign_guard;watch.added=added
    audit=mode.startswith('audit-')
    if mode in ['sentinel','audit-sentinel']:
        watch.added=lambda:0
        watch.guard=lambda **kw:watchdog_health(SimpleNamespace(poll=lambda:None),ROOT/('audit-watchdog.jsonl'if audit else 'parent-watchdog.jsonl'))or campaign_guard(**kw)
    phase={'sentinel':'sentinel','audit-sentinel':'audit-sentinel','audit-watchdog':'audit'}.get(mode)
    watch.run(pid,created,phase=phase)
def audit_supervised(reservation=False):
    setup();watcher=child('audit-watchdog');start=time.monotonic();log=ROOT/'audit-watchdog.jsonl'
    while not log.exists()or not log.stat().st_size:
        if watcher.poll()is not None or time.monotonic()-start>10:raise RuntimeError('audit monitor startup failed')
        time.sleep(.05)
    jobs.PARENT_CHECK=lambda:watchdog_health(watcher,log);sentinel=child('audit-sentinel')
    try:
        if reservation:
            jobs.execute('reservation-build',['cargo','build','--release','--offline','--locked','--manifest-path',jobs.REPO/'learning/zoom8_average_v2/Cargo.toml','--bin','capacity_verify','--target-dir',BUILD,'-j','2'],600)
            jobs.execute('reservation-live',[BUILD/'release/capacity_verify.exe','live',SOURCE/'seed-33/manifest-500000.json',1<<29,BUCKETS,'-','-',ROOT/'reservation-live.json'],600)
        else:jobs.execute('independent-result-audit',[sys.executable,'-X','utf8','-m','verification.zoom8_selfplay.audit_growth1m'],max(1,int(DEADLINE-time.time()-30)))
    finally:
        atomic('audit-completion.json',dict(epoch=time.time()));watcher.wait(timeout=15);sentinel.wait(timeout=15)
    for p in ['audit-watchdog-result.json','audit-sentinel-watchdog-result.json']:
        if json.loads((ROOT/p).read_bytes())['stop']:raise RuntimeError('audit resource stop')
def verify_lineage(old,new,seed):
    if old['seed']!=seed or new['seed']!=seed or old['completed_boundary']!=500000 or new['completed_boundary']!=TARGET:raise ValueError('seed/boundary lineage')
    if any(old[k]!=new[k]for k in ['profile','game','sizing','bucket_sha256','native_config_sha256']):raise ValueError('frozen profile changed')
    if len(new['snapshots'])!=1000 or new['snapshots'][:500]!=old['snapshots']:raise ValueError('first500snapshot metadata changed')
    if any(new['raw_proofs'].get(k)!=v for k,v in old['raw_proofs'].items()):raise ValueError('raw lineage changed')
    if new['last_session']!=dict(resume_from=500000,additional_iterations=500000,allocation_slots=1<<29,temporal=True):raise ValueError('resume schedule changed')
    if new['runtime_allocation_slots']!=1<<29 or new['storage_archive']['verified_snapshots']!=1000:raise ValueError('geometry/archive changed')
def prepare():
    jobs.execute('build',['cargo','build','--release','--offline','--locked','--manifest-path',jobs.REPO/'learning/zoom8_average_v2/Cargo.toml','--bin','train_growth','--bin','evaluate_growth','--target-dir',BUILD,'-j','2'],600)
    for name in ['train_growth','evaluate_growth']:shutil.copy2(BUILD/f'release/{name}.exe',ROOT/f'release/{name}.exe')
    for name in ['coverage_probe','evaluate']:shutil.copy2(SOURCE/f'release/{name}.exe',ROOT/f'release/{name}.exe')
    frozen={str(p):sha(p)for p in(ROOT/'release').iterdir()}
    for seed in SEEDS:
        d=ROOT/f'seed-{seed}';d.mkdir();mark_inheritable(d);shutil.copy2(SOURCE/f'seed-{seed}/config.json',d/'config.json')
        p=SOURCE/f'seed-{seed}/manifest-500000.json';m=json.loads(p.read_bytes())
        if sha(d/'config.json')!=m['native_config_sha256']or m['completed_boundary']!=500000 or m['seed']!=seed:raise ValueError('source manifest identity')
        for r in checkpoint_records(m):
            if sha(Path(r['path']))!=r['sha256']:raise ValueError('frozen source checksum')
            frozen[r['path']]=r['sha256']
        write_new(d/'manifest.json',m);write_new(manifest(seed,500000),m);frozen[str(p)]=sha(p);frozen[str(d/'config.json')]=sha(d/'config.json')
    for p in BUCKETS.iterdir():
        if p.is_file():frozen[str(p)]=sha(p)
    write_new(ROOT/'inputs-freeze.json',frozen)
    src=sources();write_new(ROOT/'source-freeze.json',src)
    for name,digest in src.items():
        p=ROOT/'frozen-sources'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(jobs.REPO/name,p)
        if sha(p)!=digest:raise ValueError('source changed during freeze')
def train(seed,left,observed):
    remaining=DEADLINE-time.time()
    if not admit_time(remaining,observed,left):raise RuntimeError('remaining whole campaign cannot fit authorized deadline')
    if not admit_disk(added(),1,5255653566):raise RuntimeError('cannot reserve next seed checkpoint within40GiB')
    # Admission estimates all remaining work, but a completed trainer must not
    # lose its averages to an arbitrary equal slice during checkpoint IO.
    # Native+parent stay bounded by the independently monitored user deadline.
    seconds,native_seconds=training_budget(remaining)
    jobs.execute(f'train-{seed}-1000000',[ROOT/'release/train_growth.exe','--seed',seed,'--target',TARGET,'--buckets',BUCKETS,'--out-dir',ROOT/f'seed-{seed}',
        '--resume','--temporal','--allocation-slots',1<<29,'--seconds',native_seconds],seconds)
    old=json.loads(manifest(seed,500000).read_bytes());new=json.loads(manifest(seed,TARGET).read_bytes());verify_lineage(old,new,seed)
    records=[new['raw_proofs'][str(TARGET)],new['post_model'],new['post_sums'],new['storage_archive']]
    for r in records:
        if sha(Path(r['path']))!=r['sha256']:raise ValueError('new checkpoint checksum')
    side=json.loads(Path(new['post_model']['path']+'.meta.json').read_bytes())
    if side['snapshot_count']!=100:raise ValueError('postflop snapshot count')
    write_new(ROOT/f'lineage-{seed}.json',dict(passed=True,seed=seed,from_stage=500000,to_stage=TARGET,added_iterations=500000,added_player_traversals=4000000,
        postflop_snapshots=100,preflop_snapshots=1000,first500metadata_unchanged=True,files=[dict(**r,logical=Path(r['path']).stat().st_size,allocated=allocation_bytes(Path(r['path'])))for r in records]))
    return json.loads((ROOT/f'jobs/train-{seed}-1000000.result.json').read_bytes())['wall_seconds']
def evaluate(name,seed,stage,n,deck,formal=False):
    arm=manifest(seed,stage);path=ROOT/(name+'.jsonl')
    jobs.execute(name,[ROOT/'release/evaluate_growth.exe',arm,BUCKETS,n,deck,path],max(1,int(min(1800,DEADLINE-time.time()-30))))
    v,p,r=load_arm(path,n);m=json.loads(arm.read_bytes());digest=sha(arm)
    expected=json.loads((ROOT/'final-freeze.json').read_bytes())['model_hashes'][str(arm)]if formal else digest
    audit_formal_arm(m,p,seed=seed,stage=stage,digest=digest,frozen_digest=expected,clusters=n,deck=deck)
    return v,r
def assess():
    base=json.loads(manifest(11,500000).read_bytes());write_new(ROOT/'eval-config.json',{k:base[k]for k in ['game','sizing']})
    models=[dict(model=json.loads(manifest(s,k).read_bytes())['post_model']['path'],information_mode='legacy')for s in SEEDS for k in STAGES];write_new(ROOT/'probe-models.json',models)
    probe=Path('E:/eightzoom/outputs/zoom8-coverage-storage-v1/probe-traces.jsonl')
    jobs.execute('common-probes',[ROOT/'release/coverage_probe.exe',ROOT/'eval-config.json',BUCKETS,probe,ROOT/'probe-models.json',ROOT/'common-probes.jsonl'],600)
    development={k:np.stack([evaluate(f'dev-{s}-{k}',s,k,256,DEV)[0]for s in SEEDS])for k in STAGES}
    sd=float((development[TARGET]-development[500000]).mean(axis=(0,1,3)).std(ddof=1))*100
    need=math.ceil(((1.95996398454+.84162123357)*sd/25)**2);n=required_clusters(need);cost=[]
    for s in SEEDS:
        for k in STAGES:
            summary=next(r for r in map(json.loads,(ROOT/f'dev-{s}-{k}.jsonl').read_text().splitlines())if r.get('type')=='summary')
            cost.append(dict(wall=json.loads((ROOT/f'jobs/dev-{s}-{k}.result.json').read_bytes())['wall_seconds'],loop=summary['seconds']))
    projected=projected_seconds(cost,256,n)
    freeze=dict(stages=STAGES,seeds=SEEDS,clusters=n,final_deck_seed=FINAL,required_clusters_for80pct_zero_test_true25=need,projected_seconds=projected,
        model_hashes={str(manifest(s,k)):sha(manifest(s,k))for s in SEEDS for k in STAGES},
        method='normal95%paired full-dealclusterCI;conditional fixed3trainingseeds;source/seat/seed averagedwithincluster;not80%PASSattrue25')
    write_new(ROOT/'final-freeze.json',freeze)
    if projected>DEADLINE-time.time()-180:raise RuntimeError('frozen final cannot fit authorized deadline;no formal returns run')
    arrays={k:np.stack([evaluate(f'final-{s}-{k}',s,k,n,FINAL,True)[0]for s in SEEDS])for k in STAGES}
    jobs.execute('controls',[ROOT/'release/evaluate.exe',ROOT/'eval-config.json',BUCKETS,n,FINAL,ROOT/'controls.jsonl'],600)
    with(ROOT/'controls.jsonl').open()as f:
        p=json.loads(next(f));config=json.loads((ROOT/'eval-config.json').read_bytes())
        if p.get('configuration')!=config or p.get('deck_seed')!=FINAL or p.get('clusters_per_field')!=n or p.get('models')!=[]or p.get('unknown_policy')!='uniform':raise ValueError('control protocol mismatch')
        controls=collect(map(json.loads,f),n,['uniform','fold_free_check'])
    score=contrast(arrays[500000],arrays[TARGET],controls['fold_free_check'],25,'delta_1m_minus500k')
    policies={str(k):dict(overall=interval(v.mean(axis=(0,1,3))),by_source={f:interval(v[:,i].mean(axis=(0,2)))for i,f in enumerate(FIELDS)},tails=tails(v))for k,v in arrays.items()}
    write_new(ROOT/'scores.json',dict(result=score,policies=policies,freeze=freeze))
    return score|dict(scope='synthetic three-seed research continuation;not human strength',new_iterations=1500000,player_traversals_added=12000000)
def run():
    setup()
    if not AUTHORIZATION or AUTHORIZATION.get('disk_gib')!=40 or not AUTHORIZATION.get('explicit_time_approval')or DEADLINE<=OLD_DEADLINE:raise RuntimeError('explicit extended deadline approval required before training')
    if time.time()>=DEADLINE:raise RuntimeError('authorized deadline reached')
    if ROOT.parent!=Path('E:/eightzoom/outputs')or not ROOT.name.startswith('zoom8-growth1m-v1'):raise ValueError('canonical output root required')
    write_new(ROOT/'run-started.json',dict(pid=os.getpid(),created=psutil.Process().create_time(),epoch=time.time()))
    (ROOT/'jobs').mkdir();(ROOT/'release').mkdir();mark_inheritable(ROOT)
    write_new(ROOT/'budget.json',dict(started=time.time(),deadline=DEADLINE,authorization=AUTHORIZATION,prior_roots=list(map(str,prior_roots())),prior_allocated_bytes=added(),rss_max=14*jobs.GIB,available_min=4*jobs.GIB,disk_min=80*jobs.GIB,new_bytes_max=40*jobs.GIB))
    write_new(ROOT/'protocol-initial.json',dict(seeds=SEEDS,stages=STAGES,target_stage=TARGET,allocation_slots=1<<29,concurrent_seeds=1,development_deck=DEV,final_deck=FINAL,
        practical_delta_bb100=25,paired_ci_lower_above=0,positive_seeds_at_least=2,source_gate='no paired95%upper<0 adverse source',fold_gate='cannot reliablybelowfold/freecheck',
        tail_gate='existing paired lower-tail influence; adverse point precludesPASS;95%upper<0 significant regression',final_once_per_arm=True))
    watcher=child('watchdog');start=time.monotonic();log=ROOT/'parent-watchdog.jsonl'
    while not log.exists()or not log.stat().st_size:
        if watcher.poll()is not None or time.monotonic()-start>10:raise RuntimeError('watchdog startup failed')
        time.sleep(.05)
    jobs.PARENT_CHECK=lambda:watchdog_health(watcher,log);sentinel=child('sentinel');observed=[];completed=[]
    outcome=dict(conclusion='INCONCLUSIVE',reason='campaign incomplete')
    try:
        prepare()
        for i,s in enumerate(SEEDS):observed.append(train(s,3-i,observed));completed.append(s)
        write_new(ROOT/'training-complete.json',dict(seeds=completed,new_iterations_per_seed=500000,wall_seconds=observed))
        outcome=assess()
        expected=json.loads((ROOT/'inputs-freeze.json').read_bytes())
        if any(sha(Path(p))!=h for p,h in expected.items()):raise ValueError('frozen input changed during campaign')
        write_new(ROOT/'source-integrity.json',dict(all_frozen_inputs_unchanged=True))
    except BaseException as e:outcome=dict(conclusion='INCONCLUSIVE',reason=str(e),completed1mseeds=completed);raise
    finally:
        atomic('completion.json',dict(epoch=time.time()));receipts=[];failure=None
        try:
            watcher.wait(timeout=15);sentinel.wait(timeout=15)
            receipts=[json.loads((ROOT/p).read_bytes())for p in ['parent-watchdog-result.json','sentinel-watchdog-result.json']]
        except BaseException as e:failure=e
        if len(receipts)!=2 or any(r['stop']for r in receipts)or time.time()>=DEADLINE:outcome=dict(conclusion='INCONCLUSIVE',reason='monitor stop/missing receipt/deadline',completed1mseeds=completed)
        write_new(ROOT/'result.json',outcome)
        if failure:raise failure
if __name__=='__main__':
    if sys.argv[1]=='run':run()
    elif sys.argv[1]=='audit':audit_supervised()
    elif sys.argv[1]=='reserve-check':audit_supervised(reservation=True)
    else:supervise(sys.argv[1],int(sys.argv[2]),float(sys.argv[3]))
