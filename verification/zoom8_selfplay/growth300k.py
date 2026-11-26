"""Frozen three-seed temporal MCCFR200k→300k continuation and independent assessment."""
import json,math,os,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
import psutil
from concurrent.futures import ThreadPoolExecutor
from . import corrected_growth as jobs
from .readiness_calibration import write_new,sha,unique_bytes
from .growth50k import sources,collect
from .growth_adjudication import audit_formal_arm,tail_contrast,tail_decision
from .finalize_growth import load_arm
from .score import interval,tails,FIELDS

DEADLINE=jobs.DEADLINE
ROOT=Path(os.environ.get('ZOOM8_CORRECTED_GROWTH_ROOT','E:/eightzoom/outputs/zoom8-growth300k-v1-r2'))
OLD=Path('E:/eightzoom/outputs/zoom8-growth200k-v1')
PROBES=Path('E:/eightzoom/outputs/zoom8-coverage-storage-v1')
BUILD=jobs.BUILD
BUCKETS=jobs.BUCKETS
SEEDS=(11,22,33)
REFERENCE=200000
TARGET=300000
DEV=202611261701
FINAL=202611261702

def watchdog_problem(process):
    return 'aggregate watchdog unavailable' if process is None or process.poll() is not None else None

def admit_time(remaining,observed,remaining_jobs):
    estimate=max(observed,default=600)*1.5*math.ceil(remaining_jobs/2)+900
    return remaining>estimate

def projected_seconds(samples,dev_clusters,final_clusters):
    if not samples or dev_clusters<=0 or final_clusters<dev_clusters:raise ValueError('invalid projection sample')
    if any(not 0<=s['loop']<=s['wall'] or not math.isfinite(s['wall']) for s in samples):raise ValueError('inconsistent evaluator timer')
    return sum(s['wall']-s['loop']+s['loop']*final_clusters/dev_clusters for s in samples)*1.3+180

def setup():jobs.ROOT=ROOT

def claim_run(root,owner=None):
    write_new(root/'run-started.json',owner or dict(pid=os.getpid(),created=psutil.Process().create_time(),epoch=time.time()))

def manifest(seed,stage):return ROOT/f'seed-{seed}/manifest-{stage}.json'

def initialize():
    if time.time()>=DEADLINE:raise RuntimeError('13:00deadline already reached')
    if ROOT.resolve().drive.upper()!='E:':raise ValueError('canonicalEdrive required')
    ROOT.mkdir(exist_ok=False);(ROOT/'jobs').mkdir();(ROOT/'release').mkdir()
    write_new(ROOT/'budget.json',dict(started=time.time(),deadline=DEADLINE,deadline_china='2026-11-26T13:00:00+08:00',build_baseline=unique_bytes(BUILD),
        rss_max=14*jobs.GIB,available_min=4*jobs.GIB,disk_min=80*jobs.GIB,new_bytes_max=20*jobs.GIB))
    prior=Path('E:/eightzoom/outputs/zoom8-growth300k-v1')
    if prior.exists() and prior.resolve()!=ROOT.resolve():
        prior_budget=json.loads((prior/'budget.json').read_bytes())
        write_new(ROOT/'prior-charge.json',dict(bytes=unique_bytes(prior)+max(0,unique_bytes(BUILD)-prior_budget['build_baseline']),path=str(prior)))
    write_new(ROOT/'protocol-initial.json',dict(seeds=SEEDS,reference_stage=REFERENCE,target_stage=TARGET,allocation_slots=1<<28,workers_per_seed=1,concurrent_seeds_max=2,
        preflop_snapshot_interval=1000,postflop_snapshot_interval=10000,development_deck=DEV,final_deck=FINAL,
        dev_clusters=256,min_final_clusters=8192,max_final_clusters=65536,
        power_rule='ceil(((1.95996398454+.84162123357)*dev_paired_sd_BB100/25)^2),roundup1024,cap8192..65536; zero-test80pctattrue25,not80pctPASSattrue25',
        gates=dict(practical_gain_bb100=25,paired_ci_lower_above=0,positive_seeds_at_least=2,
            source='no paired95%upper<0 adverse source',tail='paired lower-tail influence95%upper<0 is significantregression; adverse point notresolved precludesPASS',
            fold='cannot reliablybelowfold/freecheck'),
        final_once_per_arm=True,no_retraining_after_final=True,
        scope='synthetic fixed3seed pilot;learning and quality separated;not humanstrengthverification'))

def prepare():
    setup()
    with (ROOT/'watchdog.stdout.log').open('xb')as out,(ROOT/'watchdog.stderr.log').open('xb')as err:
        watcher=subprocess.Popen([sys.executable,'-m','verification.zoom8_selfplay.growth_watchdog',str(os.getpid()),str(psutil.Process().create_time())],
            cwd=jobs.REPO,env=jobs.job_environment(),stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    start=time.monotonic()
    while not (ROOT/'parent-watchdog.jsonl').exists() or not (ROOT/'parent-watchdog.jsonl').stat().st_size:
        if watchdog_problem(watcher) or time.monotonic()-start>10:raise RuntimeError('aggregate watchdog failed startup')
        time.sleep(.05)
    jobs.PARENT_CHECK=lambda:watchdog_problem(watcher)
    jobs.execute('build',['cargo','build','--release','--offline','--locked','--manifest-path',jobs.REPO/'learning/zoom8_average_v2/Cargo.toml',
        '--bin','train_growth','--bin','evaluate_growth','--target-dir',BUILD,'-j','2'],600)
    for n in ['train_growth','evaluate_growth','coverage_probe','evaluate']:
        shutil.copy2(BUILD/f'release/{n}.exe',ROOT/f'release/{n}.exe')
    for seed in SEEDS:
        out=ROOT/f'seed-{seed}';out.mkdir();shutil.copy2(OLD/f'seed-{seed}/config.json',out/'config.json')
        m=json.loads((OLD/f'seed-{seed}/manifest-{REFERENCE}.json').read_bytes())
        if m['seed']!=seed or m['completed_boundary']!=REFERENCE:raise ValueError('wrong initial seed/stage')
        if sha(out/'config.json')!=m['native_config_sha256']:raise ValueError('native config identity')
        write_new(out/'manifest.json',m);write_new(manifest(seed,REFERENCE),m)
    src=sources()
    write_new(ROOT/'source-freeze.json',src)
    for name,digest in src.items():
        path=ROOT/'frozen-sources'/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(jobs.REPO/name,path)
        if sha(path)!=digest:raise ValueError('source snapshot changed')
    inputs={str(manifest(s,REFERENCE)):sha(manifest(s,REFERENCE)) for s in SEEDS}
    inputs.update({str(ROOT/f'seed-{s}/config.json'):sha(ROOT/f'seed-{s}/config.json') for s in SEEDS})
    inputs.update({str(p):sha(p) for p in (ROOT/'release').iterdir()})
    inputs.update({str(PROBES/'probe-traces.jsonl'):sha(PROBES/'probe-traces.jsonl')})
    for s in SEEDS:
        m=json.loads(manifest(s,REFERENCE).read_bytes())
        for r in [m['storage_archive'],m['raw_proofs'][str(REFERENCE)],m['post_sums'],m['post_model']]:
            if sha(r['path'])!=r['sha256']:raise ValueError('inputstate mismatch')
            inputs[r['path']]=r['sha256']
    write_new(ROOT/'inputs-freeze.json',inputs)

def train(seed,remaining_jobs,observed):
    remaining=DEADLINE-time.time()
    if not admit_time(remaining,observed,remaining_jobs):raise RuntimeError('cannot fit remainingseeds+evaluation before13:00')
    seconds=int(min(2400,(remaining-900)/math.ceil(remaining_jobs/2)))
    jobs.execute(f'train-{seed}-300000',[ROOT/'release/train_growth.exe','--seed',str(seed),'--target',str(TARGET),
        '--buckets',BUCKETS,'--out-dir',ROOT/f'seed-{seed}','--resume','--temporal','--allocation-slots',str(1<<28),'--seconds',str(max(1,seconds-30))],seconds)
    m=json.loads(manifest(seed,TARGET).read_bytes());b=json.loads(manifest(seed,REFERENCE).read_bytes())
    if (m['seed']!=seed or m['completed_boundary']!=TARGET or m['last_session']['resume_from']!=REFERENCE
        or m['last_session']['additional_iterations']!=100000 or m['runtime_allocation_slots']!=1<<28
        or m['profile']!=b['profile'] or m['game']!=b['game'] or m['sizing']!=b['sizing']
        or len(m['snapshots'])!=300 or m['snapshots'][:200]!=b['snapshots']):raise ValueError('training lineage/iterationcount changed')
    side=json.loads(Path(str(m['post_model']['path'])+'.meta.json').read_bytes())
    if side['snapshot_count']!=30 or m['storage_archive']['verified_snapshots']!=300:raise ValueError('wrong snapshot count')
    for r in [m['storage_archive'],m['raw_proofs'][str(TARGET)],m['post_sums'],m['post_model']]:
        if sha(r['path'])!=r['sha256']:raise ValueError('newstate hash mismatch')
    result=json.loads((ROOT/'jobs'/f'train-{seed}-300000.result.json').read_bytes())
    write_new(ROOT/f'lineage-{seed}.json',dict(passed=True,reference_stage=REFERENCE,target_stage=TARGET,new_iterations=100000,player_traversals_added=800000,
        source_profile_unchanged=True,first200frozen_snapshot_metadata_equal=True,postflop_snapshots=30,preflop_snapshots=300))
    return result['wall_seconds']

def probes():
    m=json.loads(manifest(11,REFERENCE).read_bytes());write_new(ROOT/'eval-config.json',{k:m[k] for k in ['game','sizing']})
    models=[dict(model=json.loads(manifest(s,n).read_bytes())['post_model']['path'],information_mode='legacy') for s in SEEDS for n in [REFERENCE,TARGET]]
    write_new(ROOT/'probe-models.json',models)
    jobs.execute('common-probes',[ROOT/'release/coverage_probe.exe',ROOT/'eval-config.json',BUCKETS,PROBES/'probe-traces.jsonl',ROOT/'probe-models.json',ROOT/'common-probes.jsonl'],600)
    rows=[r for r in map(json.loads,(ROOT/'common-probes.jsonl').read_text().splitlines()) if r.get('type')=='summary']
    write_new(ROOT/'common-coverage.json',dict(scope='same visible probes;postflopnativeaverageonly;preflopnotcorrectedandnotreported',summaries=rows))

def evaluate(name,seed,stage,n,deck,final=False):
    arm=manifest(seed,stage);out=ROOT/f'{name}.jsonl'
    seconds=max(1,int(min(1800,DEADLINE-time.time()-30)))
    jobs.execute(name,[ROOT/'release/evaluate_growth.exe',arm,BUCKETS,str(n),str(deck),out],seconds)
    v,p,r=load_arm(out,n);m=json.loads(arm.read_bytes())
    digest=sha(arm);expected=json.loads((ROOT/'final-freeze.json').read_bytes())['model_hashes'][str(arm)] if final else digest
    audit_formal_arm(m,p,seed=seed,stage=stage,digest=digest,frozen_digest=expected,clusters=n,deck=deck)
    return v,r

def compute_scores(early,late,fold):
    delta=jobs.pooled_contrast(late,early);fold_diff=jobs.pooled_contrast(late,np.stack([fold]*3))
    by_source={f:interval((late-early)[:,i].mean(axis=(0,2))) for i,f in enumerate(FIELDS)}
    by_seed={str(s):interval((late-early)[i].mean(axis=(0,2))) for i,s in enumerate(SEEDS)}
    risk=tail_contrast(late,early);risk_state=tail_decision(risk)
    positive=sum((late-early)[i].mean()>0 for i in range(3))
    growth=delta['net_bb100']>=25 and delta['ci95'][0]>0 and positive>=2
    adverse=any(r['ci95'][1]<0 for r in by_source.values())
    passed=growth and not adverse and fold_diff['ci95'][1]>=0 and risk_state=='NO_OBSERVED_REGRESSION'
    conclusion='PASS' if passed else 'FAIL' if delta['ci95'][1]<25 or adverse or fold_diff['ci95'][1]<0 or risk_state=='SIGNIFICANT_REGRESSION' else 'INCONCLUSIVE'
    return dict(conclusion=conclusion,growth_evidence_pass=bool(growth),quality_promotion_pass=bool(passed),
        delta_300k_minus200k=delta,late_minus_fold=fold_diff,positive_seeds=int(positive),by_source=by_source,by_seed=by_seed,
        tail_difference=risk,tail_decision=risk_state,adverse_source=adverse)

def run():
    setup();claim_run(ROOT);completed=[];observed=[]
    try:
        prepare()
        # Independent RNGs/stores; each native process retains one Rayon worker.
        # Parent watchdog enforces the aggregate RSS cap over both seed trees.
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures={s:pool.submit(train,s,3,[]) for s in SEEDS[:2]}
            for s,f in futures.items():observed.append(f.result());completed.append(s)
        observed.append(train(SEEDS[2],1,observed));completed.append(SEEDS[2])
        write_new(ROOT/'training-complete.json',dict(seeds=completed,from_stage=REFERENCE,to_stage=TARGET,added_iterations_per_seed=100000,added_player_traversals_total=2400000,wall_seconds=observed))
        probes()
        development={n:np.stack([evaluate(f'dev-{s}-{n}',s,n,256,DEV)[0] for s in SEEDS]) for n in [REFERENCE,TARGET]}
        paired=(development[TARGET]-development[REFERENCE]).mean(axis=(0,1,3));sd=float(paired.std(ddof=1)*100)
        need=math.ceil(((1.95996398454+.84162123357)*sd/25)**2);n=min(65536,max(8192,math.ceil(need/1024)*1024))
        cost=[]
        for s in SEEDS:
            for k in [REFERENCE,TARGET]:
                summary=next(r for r in map(json.loads,(ROOT/f'dev-{s}-{k}.jsonl').read_text().splitlines()) if r.get('type')=='summary')
                wall=json.loads((ROOT/'jobs'/f'dev-{s}-{k}.result.json').read_bytes())['wall_seconds']
                cost.append(dict(wall=wall,loop=summary['seconds']))
        projected=projected_seconds(cost,256,n)
        frozen=dict(reference_stage=REFERENCE,highest=TARGET,stages=[REFERENCE,TARGET],seeds=SEEDS,clusters=n,final_deck_seed=FINAL,
            required_clusters_for80pct_zero_test_true25=need,dev_sd_bb100=sd,projected_seconds=projected,remaining_seconds=DEADLINE-time.time(),
            model_hashes={str(manifest(s,k)):sha(manifest(s,k)) for s in SEEDS for k in [REFERENCE,TARGET]},
            method='normal95%paired full-dealclusterCI conditional on fixed3trainingseeds;source/seat/seed averagedwithincluster')
        write_new(ROOT/'final-freeze.json',frozen)
        if projected>DEADLINE-time.time():raise RuntimeError('frozen finalassessment cannot fit13:00; no finalreturns run')
        arrays={};runtime={}
        for stage in [REFERENCE,TARGET]:
            members=[]
            for s in SEEDS:
                v,r=evaluate(f'final-{s}-{stage}',s,stage,n,FINAL,True);members.append(v);runtime[f'{s}-{stage}']=r
            arrays[stage]=np.stack(members)
        jobs.execute('controls',[ROOT/'release/evaluate.exe',ROOT/'eval-config.json',BUCKETS,str(n),str(FINAL),ROOT/'controls.jsonl'],600)
        with (ROOT/'controls.jsonl').open()as f:
            p=json.loads(next(f));config=json.loads((ROOT/'eval-config.json').read_bytes())
            if p.get('configuration')!=config or p.get('deck_seed')!=FINAL or p.get('clusters_per_field')!=n or p.get('models')!=[] or p.get('unknown_policy')!='uniform':raise ValueError('control protocol mismatch')
            controls=collect((json.loads(line) for line in f),n,['uniform','fold_free_check'])
        result=compute_scores(arrays[REFERENCE],arrays[TARGET],controls['fold_free_check'])
        policies={str(k):dict(overall=interval(v.mean(axis=(0,1,3))),by_seed={str(s):interval(v[i].mean(axis=(0,2))) for i,s in enumerate(SEEDS)},
            by_source={f:interval(v[:,i].mean(axis=(0,2))) for i,f in enumerate(FIELDS)},tails=tails(v),fullbuyin_loss_frequency=float((v==-200).mean())) for k,v in arrays.items()}
        problem=jobs.check()
        if problem:raise RuntimeError(problem)
        write_new(ROOT/'scores.json',dict(result=result,policies=policies,runtime=runtime,controls={k:dict(overall=interval(v.mean(axis=(0,2))),tails=tails(v)) for k,v in controls.items()},freeze=frozen))
        write_new(ROOT/'result.json',result|dict(scope='bounded continuation only;not a verdict on allMCCFR or humanprofitability',actual_new_iterations_total=300000,final_once_per_arm=True))
    except BaseException as e:
        if not (ROOT/'result.json').exists():write_new(ROOT/'result.json',dict(conclusion='INCONCLUSIVE',reason=str(e),completed300kseeds=completed))
        raise
    finally:
        finished=time.time()
        write_new(ROOT/'completion.json',dict(epoch=finished,elapsed_seconds=finished-json.loads((ROOT/'budget.json').read_bytes())['started'],added_bytes=jobs.added()))

if __name__=='__main__':{'initialize':initialize,'run':run}[sys.argv[1]]()
