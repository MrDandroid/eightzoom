"""Frozen three-seed temporal MCCFR100k→200k continuation and independent assessment."""
import json,math,os,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
import psutil
from . import corrected_growth as jobs
from .readiness_calibration import write_new,sha,unique_bytes
from .growth50k import sources,collect
from .growth_adjudication import audit_formal_arm,tail_contrast,tail_decision
from .finalize_growth import load_arm
from .score import interval,tails,FIELDS

DEADLINE=jobs.DEADLINE
ROOT=Path(os.environ.get('ZOOM8_CORRECTED_GROWTH_ROOT','E:/eightzoom/outputs/zoom8-growth200k-v1'))
OLD=Path('E:/eightzoom/outputs/zoom8-corrected-growth-v1')
PACKED=Path('E:/eightzoom/outputs/zoom8-temporal-storage-v1')
PROBES=Path('E:/eightzoom/outputs/zoom8-coverage-storage-v1')
BUILD=jobs.BUILD
BUCKETS=jobs.BUCKETS
SEEDS=(11,22,33)
REFERENCE=100000
TARGET=200000
DEV=202611261601
FINAL=202611261602

def admit_time(remaining,observed,remaining_jobs):
    estimate=max(observed,default=900)*1.5*remaining_jobs+900
    return remaining>estimate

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
    write_new(ROOT/'protocol-initial.json',dict(seeds=SEEDS,reference_stage=REFERENCE,target_stage=TARGET,allocation_slots=1<<27,workers_per_seed=1,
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
        subprocess.Popen([sys.executable,'-m','verification.zoom8_selfplay.growth_watchdog',str(os.getpid()),str(psutil.Process().create_time())],
            cwd=jobs.REPO,env=jobs.job_environment(),stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    jobs.execute('build',['cargo','build','--release','--offline','--locked','--manifest-path',jobs.REPO/'learning/zoom8_average_v2/Cargo.toml',
        '--bin','train_growth','--bin','evaluate_growth','--target-dir',BUILD,'-j','2'],600)
    for n in ['train_growth','evaluate_growth','coverage_probe','evaluate']:
        shutil.copy2(BUILD/f'release/{n}.exe',ROOT/f'release/{n}.exe')
    for seed in SEEDS:
        out=ROOT/f'seed-{seed}';out.mkdir();shutil.copy2(OLD/f'seed-{seed}/config.json',out/'config.json')
        m=json.loads((PACKED/f'manifest-{seed}.json').read_bytes())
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
    seconds=int(min(2400,(remaining-900)/remaining_jobs))
    jobs.execute(f'train-{seed}-200000',[ROOT/'release/train_growth.exe','--seed',str(seed),'--target',str(TARGET),
        '--buckets',BUCKETS,'--out-dir',ROOT/f'seed-{seed}','--resume','--temporal','--allocation-slots',str(1<<27),'--seconds',str(max(1,seconds-30))],seconds)
    m=json.loads(manifest(seed,TARGET).read_bytes());b=json.loads(manifest(seed,REFERENCE).read_bytes())
    if (m['seed']!=seed or m['completed_boundary']!=TARGET or m['last_session']['resume_from']!=REFERENCE
        or m['last_session']['additional_iterations']!=100000 or m['runtime_allocation_slots']!=1<<27
        or m['profile']!=b['profile'] or m['game']!=b['game'] or m['sizing']!=b['sizing']
        or len(m['snapshots'])!=200 or m['snapshots'][:100]!=b['snapshots']):raise ValueError('training lineage/iterationcount changed')
    side=json.loads(Path(str(m['post_model']['path'])+'.meta.json').read_bytes())
    if side['snapshot_count']!=20 or m['storage_archive']['verified_snapshots']!=200:raise ValueError('wrong snapshot count')
    for r in [m['storage_archive'],m['raw_proofs'][str(TARGET)],m['post_sums'],m['post_model']]:
        if sha(r['path'])!=r['sha256']:raise ValueError('newstate hash mismatch')
    result=json.loads((ROOT/'jobs'/f'train-{seed}-200000.result.json').read_bytes())
    write_new(ROOT/f'lineage-{seed}.json',dict(passed=True,reference_stage=REFERENCE,target_stage=TARGET,new_iterations=100000,player_traversals_added=800000,
        source_profile_unchanged=True,first100frozen_snapshot_metadata_equal=True,postflop_snapshots=20,preflop_snapshots=200))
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
        delta_200k_minus100k=delta,late_minus_fold=fold_diff,positive_seeds=int(positive),by_source=by_source,by_seed=by_seed,
        tail_difference=risk,tail_decision=risk_state,adverse_source=adverse)

def run():
    setup();claim_run(ROOT);completed=[];observed=[]
    try:
        prepare()
        for i,seed in enumerate(SEEDS):observed.append(train(seed,3-i,observed));completed.append(seed)
        write_new(ROOT/'training-complete.json',dict(seeds=completed,from_stage=REFERENCE,to_stage=TARGET,added_iterations_per_seed=100000,added_player_traversals_total=2400000,wall_seconds=observed))
        probes()
        development={n:np.stack([evaluate(f'dev-{s}-{n}',s,n,256,DEV)[0] for s in SEEDS]) for n in [REFERENCE,TARGET]}
        paired=(development[TARGET]-development[REFERENCE]).mean(axis=(0,1,3));sd=float(paired.std(ddof=1)*100)
        need=math.ceil(((1.95996398454+.84162123357)*sd/25)**2);n=min(65536,max(8192,math.ceil(need/1024)*1024))
        runtime=sum(json.loads((ROOT/'jobs'/f'dev-{s}-{k}.result.json').read_bytes())['wall_seconds'] for s in SEEDS for k in [REFERENCE,TARGET])
        projected=runtime/(6*256)*n*6*1.3+180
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
        write_new(ROOT/'scores.json',dict(result=result,policies=policies,runtime=runtime,controls={k:dict(overall=interval(v.mean(axis=(0,2))),tails=tails(v)) for k,v in controls.items()},freeze=frozen))
        write_new(ROOT/'result.json',result|dict(scope='bounded continuation only;not a verdict on allMCCFR or humanprofitability',actual_new_iterations_total=300000,final_once_per_arm=True))
    except BaseException as e:
        if not (ROOT/'result.json').exists():write_new(ROOT/'result.json',dict(conclusion='INCONCLUSIVE',reason=str(e),completed200kseeds=completed))
        raise
    finally:
        write_new(ROOT/'completion.json',dict(epoch=time.time(),elapsed_seconds=time.time()-json.loads((ROOT/'budget.json').read_bytes())['started'],added_bytes=jobs.added()))

if __name__=='__main__':{'initialize':initialize,'run':run}[sys.argv[1]]()
