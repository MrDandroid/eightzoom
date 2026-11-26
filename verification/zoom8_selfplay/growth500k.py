"""Explicitly authorized17:00 continuation; byte-identical NTFS storage only."""
from datetime import datetime,timezone
import json,math,os,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
import psutil
from . import corrected_growth as jobs
from .growth300k import claim_run,watchdog_problem,projected_seconds
from .growth50k import sources,collect
from .growth_adjudication import audit_formal_arm,tail_contrast,tail_decision
from .finalize_growth import load_arm
from .score import interval,tails,FIELDS
from .readiness_calibration import write_new,sha,unique_bytes
from .growth_disk import allocated_tree,allocation_bytes,mark_inheritable

ROOT=Path(os.environ.get('ZOOM8_CORRECTED_GROWTH_ROOT','E:/eightzoom/outputs/zoom8-growth500k-v1'))
OLD=Path('E:/eightzoom/outputs/zoom8-growth300k-v1-r2')
ANCHOR=Path('E:/eightzoom/outputs/zoom8-growth200k-v1')
PRIOR=(Path('E:/eightzoom/outputs/zoom8-growth300k-v1'),OLD)
ATTEMPT1=Path('E:/eightzoom/outputs/zoom8-growth500k-v1')
ATTEMPT2=Path('E:/eightzoom/outputs/zoom8-growth500k-v1-r2')
ADOPTION_SOURCE=ATTEMPT1 if ROOT.name=='zoom8-growth500k-v1-r2' else ATTEMPT2 if ROOT.name=='zoom8-growth500k-v1-r3' else None
if ADOPTION_SOURCE is not None:PRIOR=(*PRIOR,ATTEMPT1)
if ADOPTION_SOURCE==ATTEMPT2:PRIOR=(*PRIOR,ATTEMPT2)
BUILD=jobs.BUILD;BUCKETS=jobs.BUCKETS
PROBES=Path('E:/eightzoom/outputs/zoom8-coverage-storage-v1')
DEADLINE=datetime(2026,11,26,9,tzinfo=timezone.utc).timestamp()
AUTHORIZATION='explicit-user-reply:2026-11-26:17:00-China:time-only'
SEEDS=(11,22,33);REFERENCE=200000;RESUME=300000;TARGET=500000
STAGES=(REFERENCE,RESUME,TARGET);DEV=202611261801;FINAL=202611261802
BASE_GUARD=jobs.guard
_PRIOR_ALLOCATED=None

def charge(*,prior,current,build,build_baseline):return prior+current+max(0,build-build_baseline)
def added():
    global _PRIOR_ALLOCATED
    if _PRIOR_ALLOCATED is None:_PRIOR_ALLOCATED=sum(allocated_tree(p) for p in PRIOR)
    baseline=json.loads((PRIOR[0]/'budget.json').read_bytes())['build_baseline']
    return charge(prior=_PRIOR_ALLOCATED,current=allocated_tree(ROOT),build=allocated_tree(BUILD),build_baseline=baseline)
def campaign_guard(**kwargs):return BASE_GUARD(**kwargs,deadline=DEADLINE)
def setup():
    jobs.ROOT=ROOT;jobs.guard=campaign_guard;jobs.added=added
def heartbeat_problem(last,now):return 'aggregate watchdog heartbeat stale' if now-last['epoch']>3 else None
def watchdog_health(watcher,log):
    problem=watchdog_problem(watcher)
    if problem:return problem
    try:
        with log.open('rb')as stream:
            stream.seek(max(0,log.stat().st_size-4096));lines=stream.read().splitlines()
        for line in reversed(lines):
            try:return heartbeat_problem(json.loads(line),time.time())
            except json.JSONDecodeError:continue
    except FileNotFoundError:pass
    return 'aggregate watchdog heartbeat missing'
def atomic_completion(name,value):
    temp=ROOT/(name+'.next');write_new(temp,value);temp.rename(ROOT/name)
def start_sentinel(pid,created,audit=False):
    mode='audit-sentinel' if audit else 'sentinel'
    with (ROOT/(mode+'.stdout.log')).open('xb')as out,(ROOT/(mode+'.stderr.log')).open('xb')as err:
        child=subprocess.Popen([sys.executable,'-X','utf8','-u','-m','verification.zoom8_selfplay.growth500k',mode,str(pid),repr(created)],
            cwd=jobs.REPO,env=jobs.job_environment(),stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    return child
def manifest(seed,stage):return ROOT/f'seed-{seed}/manifest-{stage}.json'
def source_manifest(seed,stage):return (ANCHOR if stage==REFERENCE else OLD)/f'seed-{seed}/manifest-{stage}.json'
def admit_time(remaining,observed,jobs_left):return remaining>max(observed,default=1500)*1.5*jobs_left+1200
def admit_disk(current,next_bundle):return current+next_bundle*1.2+jobs.GIB<=20*jobs.GIB
def validate_adoption(*,planned,prior_conclusion,formal_started,owner_alive):
    if not planned or prior_conclusion!='INCONCLUSIVE' or formal_started or owner_alive:raise ValueError('only planned,stopped,pre-final checkpoint recovery admitted')

def initialize():
    if time.time()>=DEADLINE:raise RuntimeError('approved17:00 deadline already reached')
    if ROOT.resolve().drive.upper()!='E:':raise ValueError('canonical E drive required')
    ROOT.mkdir(exist_ok=False);(ROOT/'jobs').mkdir();(ROOT/'release').mkdir()
    first=json.loads((PRIOR[0]/'budget.json').read_bytes())
    # Carry all earlier300k outputs and earlier build growth; do not reset quota.
    build_alloc=allocated_tree(BUILD)
    prior=sum(allocated_tree(p) for p in PRIOR)+max(0,build_alloc-first['build_baseline'])
    write_new(ROOT/'budget.json',dict(started=time.time(),deadline=DEADLINE,deadline_china='2026-11-26T17:00:00+08:00',authorization=AUTHORIZATION,
        prior_allocated_bytes=prior,prior_roots=list(map(str,PRIOR)),build_allocated_baseline=build_alloc,
        rss_max=14*jobs.GIB,available_min=4*jobs.GIB,disk_min=80*jobs.GIB,new_bytes_max=20*jobs.GIB,
        disk_accounting='ordinary FileStandardInfo allocation;compressed GetCompressedFileSizeW;all earlier attempts included;logical reported separately'))
    if ADOPTION_SOURCE is not None:
        owner=json.loads((ADOPTION_SOURCE/'run-started.json').read_bytes())
        try:
            p=psutil.Process(owner['pid']);alive=p.is_running() and p.create_time()==owner['created']
        except psutil.NoSuchProcess:alive=False
        result_path=ADOPTION_SOURCE/'result.json'
        if not result_path.exists():result_path=ADOPTION_SOURCE/'sentinel-guard-stop.json'
        result=json.loads(result_path.read_bytes())
        validate_adoption(planned=(ADOPTION_SOURCE/'planned-restart.json').exists(),prior_conclusion=result.get('conclusion'),
            formal_started=(ADOPTION_SOURCE/'final-freeze.json').exists() or bool(list((ADOPTION_SOURCE/'jobs').glob('final-*.started.json'))),owner_alive=alive)
        write_new(ROOT/'adoption-source.json',dict(root=str(ADOPTION_SOURCE),prior_run_started_sha256=sha(ADOPTION_SOURCE/'run-started.json'),
            prior_result_path=str(result_path),prior_result_sha256=sha(result_path),same_fixed_decks=True,no_final_returns_discarded=True))
    write_new(ROOT/'protocol-initial.json',dict(seeds=SEEDS,reference_stage=REFERENCE,resume_stage=RESUME,target_stage=TARGET,
        evaluation_stages=STAGES,allocation_slots=1<<28,workers_per_seed=1,concurrent_seeds_max=1,
        preflop_snapshot_interval=1000,postflop_snapshot_interval=10000,development_deck=DEV,final_deck=FINAL,dev_clusters=256,
        min_final_clusters=8192,max_final_clusters=65536,primary='500k-minus200k practical+25,95%lower>0,>=2positive seeds',
        marginal='500k-minus300k lower>0,>=2positive seeds; no additional+25 point threshold; regression cannot be hidden by primary',
        common_gates='no source95%upper<0;cannot reliablybelowfold/freecheck;no observed tailregression',
        power='max primary/marginal ceil(((1.95996398454+.84162123357)*dev_sd/25)^2),roundup1024,8192..65536;zero-test80%attrue25,not80%PASSattrue25',
        final_once_per_arm=True,no_retraining_after_final=True,scope='fixed3seed synthetic pilot;no humanstrength claim',
        storage='NTFS transparent compression only on newly created files;full SHA unchanged'))

def compress_files(name,files):
    expected={str(p):sha(p) for p in files}
    before={str(p):dict(logical=p.stat().st_size,allocated=allocation_bytes(p)) for p in files}
    jobs.execute(name,['compact.exe','/C','/I','/Q',*[str(p).removeprefix('\\\\?\\') for p in files]],600)
    after={str(p):dict(logical=p.stat().st_size,allocated=allocation_bytes(p)) for p in files}
    if any(sha(p)!=expected[str(p)] for p in files):raise ValueError('NTFS compression changed source bytes')
    result=dict(before=before,after=after,full_sha256=expected,content_identical=True)
    write_new(ROOT/f'{name}.json',result);return result

def prepare():
    setup()
    budget=json.loads((ROOT/'budget.json').read_bytes())
    if budget['deadline']!=DEADLINE or budget['authorization']!=AUTHORIZATION:raise ValueError('unapproved deadline')
    with (ROOT/'watchdog.stdout.log').open('xb')as out,(ROOT/'watchdog.stderr.log').open('xb')as err:
        watcher=subprocess.Popen([sys.executable,'-X','utf8','-u','-m','verification.zoom8_selfplay.growth500k','watchdog',str(os.getpid()),str(psutil.Process().create_time())],
            cwd=jobs.REPO,env=jobs.job_environment(),stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    start=time.monotonic()
    while not (ROOT/'parent-watchdog.jsonl').exists() or not (ROOT/'parent-watchdog.jsonl').stat().st_size:
        if watchdog_problem(watcher) or time.monotonic()-start>10:raise RuntimeError('aggregate watchdog startup failed')
        time.sleep(.05)
    jobs.PARENT_CHECK=lambda:watchdog_health(watcher,ROOT/'parent-watchdog.jsonl')
    start_sentinel(os.getpid(),psutil.Process().create_time())
    # A small file containing real, evenly spaced checkpoint bytes checks the
    # filesystem operation. It is a storage probe, never a policy/query fixture.
    source=json.loads(source_manifest(11,RESUME).read_bytes())['raw_proofs'][str(RESUME)]['path']
    pilot=ROOT/'compression-probe.bin';size=Path(source).stat().st_size
    with open(source,'rb')as src,pilot.open('xb')as dst:
        for i in range(16):src.seek((size-(1<<20))*i//15);dst.write(src.read(1<<20))
    result=compress_files('compression-probe',[pilot])
    if result['after'][str(pilot)]['allocated']>=result['before'][str(pilot)]['allocated']:raise RuntimeError('NTFS compression not effective; cannot admit disk growth')
    jobs.execute('build',['cargo','build','--release','--offline','--locked','--manifest-path',jobs.REPO/'learning/zoom8_average_v2/Cargo.toml',
        '--bin','train_growth','--bin','evaluate_growth','--target-dir',BUILD,'-j','2'],600)
    for name in ['train_growth','evaluate_growth','coverage_probe','evaluate']:shutil.copy2(BUILD/f'release/{name}.exe',ROOT/f'release/{name}.exe')
    inputs={str(p):sha(p) for p in (ROOT/'release').iterdir()}
    inputs[str(PROBES/'probe-traces.jsonl')]=sha(PROBES/'probe-traces.jsonl')
    for seed in SEEDS:
        out=ROOT/f'seed-{seed}';out.mkdir();mark_inheritable(out);shutil.copy2(OLD/f'seed-{seed}/config.json',out/'config.json')
        inputs[str(out/'config.json')]=sha(out/'config.json')
        for stage in [REFERENCE,RESUME]:
            original=source_manifest(seed,stage);m=json.loads(original.read_bytes())
            if m['seed']!=seed or m['completed_boundary']!=stage or sha(out/'config.json')!=m['native_config_sha256']:raise ValueError('initial identity mismatch')
            write_new(manifest(seed,stage),m);inputs[str(manifest(seed,stage))]=sha(manifest(seed,stage));inputs[str(original)]=sha(original)
            for record in [m['storage_archive'],m['raw_proofs'][str(stage)],m['post_sums'],m['post_model']]:
                if sha(record['path'])!=record['sha256']:raise ValueError('initial file changed')
                inputs[record['path']]=record['sha256']
        ready=ADOPTION_SOURCE/f'seed-{seed}/manifest-{TARGET}.json' if ADOPTION_SOURCE is not None else None
        if ready is not None and ready.exists():
            completed=json.loads(ready.read_bytes());verify_continuation(json.loads(manifest(seed,RESUME).read_bytes()),completed,seed)
            for record in [completed['raw_proofs'][str(TARGET)],completed['post_sums'],completed['post_model'],completed['storage_archive']]:
                if sha(record['path'])!=record['sha256']:raise ValueError('adopted checkpoint changed')
                inputs[record['path']]=record['sha256']
            inputs[str(ready)]=sha(ready);write_new(manifest(seed,TARGET),completed);write_new(out/'manifest.json',completed)
            shutil.copy2(ADOPTION_SOURCE/f'compress-{seed}-500000.json',ROOT/f'compress-{seed}-500000.json')
            write_new(ROOT/f'lineage-{seed}.json',dict(passed=True,adopted_from=str(ready),source_sha256=sha(ready),
                resume_stage=RESUME,target_stage=TARGET,new_iterations=200000,player_traversals_added=1600000))
        else:write_new(out/'manifest.json',json.loads(manifest(seed,RESUME).read_bytes()))
    write_new(ROOT/'inputs-freeze.json',inputs)
    src=sources();write_new(ROOT/'source-freeze.json',src)
    for name,digest in src.items():
        out=ROOT/'frozen-sources'/name;out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(jobs.REPO/name,out)
        if sha(out)!=digest:raise ValueError('source changed during freeze')

def verify_continuation(old,new,seed):
    if old['seed']!=seed or old['completed_boundary']!=RESUME or new['seed']!=seed or new['completed_boundary']!=TARGET:raise ValueError('seed/boundary lineage')
    if any(old[k]!=new[k] for k in ['profile','game','sizing']):raise ValueError('rules/profile lineage')
    if len(new['snapshots'])!=500 or new['snapshots'][:300]!=old['snapshots']:raise ValueError('snapshot lineage')
    if any(new['raw_proofs'].get(k)!=v for k,v in old['raw_proofs'].items()):raise ValueError('raw proof lineage')
    if new['last_session']['resume_from']!=RESUME or new['last_session']['additional_iterations']!=200000:raise ValueError('resume iteration lineage')
    if new['runtime_allocation_slots']!=1<<28 or new['storage_archive']['verified_snapshots']!=500:raise ValueError('geometry/archive lineage')

def train(seed,left,observed,last_bundle):
    remaining=DEADLINE-time.time()
    if not admit_time(remaining,observed,left):raise RuntimeError('cannot fit remaining seeds and judge before17:00')
    if not admit_disk(added(),last_bundle):raise RuntimeError('cannot admit next uncompressed checkpoint within cumulative20GiB')
    seconds=int(min(3600,(remaining-1200)/left))
    jobs.execute(f'train-{seed}-500000',[ROOT/'release/train_growth.exe','--seed',str(seed),'--target',str(TARGET),'--buckets',BUCKETS,
        '--out-dir',ROOT/f'seed-{seed}','--resume','--temporal','--allocation-slots',str(1<<28),'--seconds',str(seconds-30)],seconds)
    m=json.loads(manifest(seed,TARGET).read_bytes());b=json.loads(manifest(seed,RESUME).read_bytes());verify_continuation(b,m,seed)
    side=json.loads(Path(str(m['post_model']['path'])+'.meta.json').read_bytes())
    if side['snapshot_count']!=50:raise ValueError('post snapshot count')
    files=[]
    for record in [m['raw_proofs'][str(TARGET)],m['post_sums'],m['post_model'],m['storage_archive']]:
        p=Path(record['path'])
        if sha(p)!=record['sha256']:raise ValueError('new model hash')
        files.append(p)
    bundle=sum(p.stat().st_size for p in files);compress_files(f'compress-{seed}-500000',files)
    write_new(ROOT/f'lineage-{seed}.json',dict(passed=True,reference_stage=RESUME,target_stage=TARGET,new_iterations=200000,player_traversals_added=1600000,
        first300_snapshot_metadata_unchanged=True,postflop_snapshots=50,preflop_snapshots=500,uncompressed_bundle_bytes=bundle))
    result=json.loads((ROOT/f'jobs/train-{seed}-500000.result.json').read_bytes())
    return result['wall_seconds'],sum(allocation_bytes(p) for p in files)

def contrast(early,late,fold,practical,label):
    delta=jobs.pooled_contrast(late,early);fold_diff=jobs.pooled_contrast(late,np.stack([fold]*3))
    by_source={f:interval((late-early)[:,i].mean(axis=(0,2))) for i,f in enumerate(FIELDS)}
    by_seed={str(s):interval((late-early)[i].mean(axis=(0,2))) for i,s in enumerate(SEEDS)}
    risk=tail_contrast(late,early);risk_state=tail_decision(risk);positive=sum((late-early)[i].mean()>0 for i in range(3))
    growth=delta['net_bb100']>=practical and delta['ci95'][0]>0 and positive>=2
    adverse=any(r['ci95'][1]<0 for r in by_source.values())
    passed=growth and not adverse and fold_diff['ci95'][1]>=0 and risk_state=='NO_OBSERVED_REGRESSION'
    conclusion='PASS' if passed else 'FAIL' if delta['ci95'][1]<practical or adverse or fold_diff['ci95'][1]<0 or risk_state=='SIGNIFICANT_REGRESSION' else 'INCONCLUSIVE'
    return dict(conclusion=conclusion,growth_evidence_pass=bool(growth),quality_promotion_pass=bool(passed),**{label:delta},
        late_minus_fold=fold_diff,positive_seeds=int(positive),by_source=by_source,by_seed=by_seed,tail_difference=risk,tail_decision=risk_state,adverse_source=adverse)
def score_versions(arrays,fold):
    p=contrast(arrays[REFERENCE],arrays[TARGET],fold,25,'delta_500k_minus200k')
    m=contrast(arrays[RESUME],arrays[TARGET],fold,0,'delta_500k_minus300k')
    conclusion='FAIL' if 'FAIL' in [p['conclusion'],m['conclusion']] else 'PASS' if p['conclusion']==m['conclusion']=='PASS' else 'INCONCLUSIVE'
    return dict(conclusion=conclusion,primary=p,marginal=m)

def evaluate(name,seed,stage,n,deck,final=False):
    arm=manifest(seed,stage);out=ROOT/f'{name}.jsonl';seconds=max(1,int(min(1800,DEADLINE-time.time()-30)))
    jobs.execute(name,[ROOT/'release/evaluate_growth.exe',arm,BUCKETS,str(n),str(deck),out],seconds)
    v,p,r=load_arm(out,n);m=json.loads(arm.read_bytes());digest=sha(arm)
    expected=json.loads((ROOT/'final-freeze.json').read_bytes())['model_hashes'][str(arm)] if final else digest
    audit_formal_arm(m,p,seed=seed,stage=stage,digest=digest,frozen_digest=expected,clusters=n,deck=deck)
    return v,r

def assess():
    m=json.loads(manifest(11,REFERENCE).read_bytes());write_new(ROOT/'eval-config.json',{k:m[k] for k in ['game','sizing']})
    models=[dict(model=json.loads(manifest(s,k).read_bytes())['post_model']['path'],information_mode='legacy') for s in SEEDS for k in STAGES]
    write_new(ROOT/'probe-models.json',models)
    jobs.execute('common-probes',[ROOT/'release/coverage_probe.exe',ROOT/'eval-config.json',BUCKETS,PROBES/'probe-traces.jsonl',ROOT/'probe-models.json',ROOT/'common-probes.jsonl'],600)
    development={k:np.stack([evaluate(f'dev-{s}-{k}',s,k,256,DEV)[0] for s in SEEDS]) for k in STAGES}
    needs={str(k):math.ceil(((1.95996398454+.84162123357)*float((development[TARGET]-development[k]).mean(axis=(0,1,3)).std(ddof=1)*100)/25)**2) for k in [REFERENCE,RESUME]}
    n=min(65536,max(8192,math.ceil(max(needs.values())/1024)*1024));cost=[]
    for s in SEEDS:
        for k in STAGES:
            summary=next(r for r in map(json.loads,(ROOT/f'dev-{s}-{k}.jsonl').read_text().splitlines()) if r.get('type')=='summary')
            cost.append(dict(wall=json.loads((ROOT/f'jobs/dev-{s}-{k}.result.json').read_bytes())['wall_seconds'],loop=summary['seconds']))
    projected=projected_seconds(cost,256,n)
    frozen=dict(reference_stage=REFERENCE,resume_stage=RESUME,highest=TARGET,stages=STAGES,seeds=SEEDS,clusters=n,final_deck_seed=FINAL,
        required_clusters_for80pct_zero_test_true25=needs,projected_seconds=projected,remaining_seconds=DEADLINE-time.time(),
        model_hashes={str(manifest(s,k)):sha(manifest(s,k)) for s in SEEDS for k in STAGES},
        method='normal95%paired full-dealclusterCI;conditional fixed3trainingseeds;source/seat/seed averagedwithincluster')
    write_new(ROOT/'final-freeze.json',frozen)
    if projected>DEADLINE-time.time():raise RuntimeError('frozen final cannot fit17:00;no finalreturns run')
    arrays={};runtime={}
    for k in STAGES:
        members=[]
        for s in SEEDS:
            v,r=evaluate(f'final-{s}-{k}',s,k,n,FINAL,True);members.append(v);runtime[f'{s}-{k}']=r
        arrays[k]=np.stack(members)
    jobs.execute('controls',[ROOT/'release/evaluate.exe',ROOT/'eval-config.json',BUCKETS,str(n),str(FINAL),ROOT/'controls.jsonl'],600)
    with (ROOT/'controls.jsonl').open()as f:
        p=json.loads(next(f));config=json.loads((ROOT/'eval-config.json').read_bytes())
        if p.get('configuration')!=config or p.get('deck_seed')!=FINAL or p.get('clusters_per_field')!=n or p.get('models')!=[] or p.get('unknown_policy')!='uniform':raise ValueError('control protocol')
        controls=collect((json.loads(line) for line in f),n,['uniform','fold_free_check'])
    result=score_versions(arrays,controls['fold_free_check'])
    policies={str(k):dict(overall=interval(v.mean(axis=(0,1,3))),by_source={f:interval(v[:,i].mean(axis=(0,2))) for i,f in enumerate(FIELDS)},
        tails=tails(v),fullbuyin_loss_frequency=float((v==-200).mean())) for k,v in arrays.items()}
    if jobs.check():raise RuntimeError(jobs.check())
    write_new(ROOT/'scores.json',dict(result=result,policies=policies,runtime=runtime,controls={k:dict(overall=interval(v.mean(axis=(0,2))),tails=tails(v)) for k,v in controls.items()},freeze=frozen))
    write_new(ROOT/'result.json',result|dict(scope='research continuation only;not humanprofitability',actual_new_iterations_total=600000,added_player_traversals=4800000,final_once_per_arm=True))

def run():
    setup();claim_run(ROOT);completed=[];observed=[];bundle=6*jobs.GIB
    try:
        prepare()
        for i,s in enumerate(SEEDS):
            if manifest(s,TARGET).exists():
                m=json.loads(manifest(s,TARGET).read_bytes())
                bundle=sum(allocation_bytes(Path(v['path'])) for v in [m['raw_proofs'][str(TARGET)],m['post_sums'],m['post_model'],m['storage_archive']])
                timing=ADOPTION_SOURCE/f'jobs/train-{s}-500000.result.json'
                if not timing.exists():timing=ATTEMPT1/f'jobs/train-{s}-500000.result.json'
                observed.append(json.loads(timing.read_bytes())['wall_seconds']);completed.append(s);continue
            left=sum(not manifest(k,TARGET).exists() for k in SEEDS)
            wall,bundle=train(s,left,observed,bundle);observed.append(wall);completed.append(s)
        write_new(ROOT/'training-complete.json',dict(seeds=completed,from_stage=RESUME,to_stage=TARGET,added_iterations_per_seed=200000,
            added_player_traversals_total=4800000,wall_seconds=observed))
        assess()
    except BaseException as e:
        if not (ROOT/'result.json').exists():write_new(ROOT/'result.json',dict(conclusion='INCONCLUSIVE',reason=str(e),completed500kseeds=completed))
        raise
    finally:
        finished=time.time();atomic_completion('completion.json',dict(epoch=finished,elapsed_seconds=finished-json.loads((ROOT/'budget.json').read_bytes())['started'],
            charged_allocated_bytes=added(),logical_root_bytes=unique_bytes(ROOT)))

def watchdog(pid,created,phase=None):
    setup()
    from . import growth_watchdog as w
    w.ROOT=ROOT;w.guard=campaign_guard;w.added=added
    w.run(pid,created,phase=phase)

def sentinel(pid,created,audit=False):
    setup()
    from types import SimpleNamespace
    from . import growth_watchdog as w
    w.ROOT=ROOT;w.added=lambda:0
    log=ROOT/('audit-watchdog.jsonl' if audit else 'parent-watchdog.jsonl')
    w.guard=lambda **kw:watchdog_health(SimpleNamespace(poll=lambda:None),log) or campaign_guard(**kw)
    w.run(pid,created,phase='audit-sentinel' if audit else 'sentinel')

def audit_supervised():
    setup()
    with (ROOT/'audit-watchdog.stdout.log').open('xb')as out,(ROOT/'audit-watchdog.stderr.log').open('xb')as err:
        watcher=subprocess.Popen([sys.executable,'-X','utf8','-u','-m','verification.zoom8_selfplay.growth500k','audit-watchdog',str(os.getpid()),str(psutil.Process().create_time())],
            cwd=jobs.REPO,env=jobs.job_environment(),stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    start=time.monotonic();log=ROOT/'audit-watchdog.jsonl'
    while not log.exists() or not log.stat().st_size:
        if watchdog_problem(watcher) or time.monotonic()-start>10:raise RuntimeError('audit monitor failed startup')
        time.sleep(.05)
    jobs.PARENT_CHECK=lambda:watchdog_health(watcher,log)
    sentinel_process=start_sentinel(os.getpid(),psutil.Process().create_time(),audit=True)
    try:
        jobs.execute('independent-audit',[sys.executable,'-X','utf8','-m','verification.zoom8_selfplay.audit_growth500k'],max(1,int(DEADLINE-time.time()-15)))
    finally:atomic_completion('audit-completion.json',dict(epoch=time.time()))
    watcher.wait(timeout=10)
    sentinel_process.wait(timeout=10)
    receipt=json.loads((ROOT/'audit-watchdog-result.json').read_bytes())
    if receipt['stop'] or time.time()>=DEADLINE:raise RuntimeError('independent audit exceeded approved budget')

if __name__=='__main__':
    mode=sys.argv[1]
    if mode in ['watchdog','safety-watchdog','audit-watchdog']:watchdog(int(sys.argv[2]),float(sys.argv[3]),phase={'watchdog':None,'safety-watchdog':'safety','audit-watchdog':'audit'}[mode])
    elif mode in ['sentinel','audit-sentinel']:sentinel(int(sys.argv[2]),float(sys.argv[3]),audit=mode=='audit-sentinel')
    else:{'initialize':initialize,'run':run,'audit':audit_supervised}[mode]()
