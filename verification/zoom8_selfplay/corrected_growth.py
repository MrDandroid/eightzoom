"""Time-bounded native MCCFR growth experiment. No formal strategy replacement."""
from datetime import datetime,timezone
import json,math,os,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
import psutil
from .jobs import ProcessTree
from .readiness_calibration import sha,unique_bytes,write_new
from .growth50k import collect,sources
from .score import interval,tails,FIELDS

GIB=1024**3
DEADLINE=datetime(2026,11,26,5,tzinfo=timezone.utc).timestamp()
REPO=Path(__file__).resolve().parents[2]
ROOT=Path(os.environ.get('ZOOM8_CORRECTED_GROWTH_ROOT','E:/eightzoom/outputs/zoom8-corrected-growth-v1'))
BUILD=Path('E:/eightzoom/build/zoom8-coverage-storage-build')
BUCKETS=Path('E:/eightzoom/data/eightzoom-real-v1-20261124/buckets-200')
OLD=Path('E:/eightzoom/outputs/zoom8-coverage-storage-v1')
SEEDS=(11,22,33)
STAGES=(10000,50000,100000,200000)
PARENT_CHECK=None

def guard(*,now,rss,available,free,added,deadline=None):
    endpoint=DEADLINE if deadline is None else deadline
    if now>=endpoint:return 'absolute authorized deadline'
    if rss>14*GIB:return '14GiB process-tree RSS'
    if available<4*GIB:return '4GiB availableRAM'
    if free<80*GIB:return '80GiB free disk'
    if added>20*GIB:return '20GiB new artifacts'

def common_stage(completed):
    if set(completed)!=set(SEEDS):raise ValueError('all3seeds required')
    shared=set.intersection(*(set(x) for x in completed.values()))
    if not shared:raise ValueError('no common checkpoint')
    return max(shared)

def pooled_contrast(left,right):
    v=np.asarray(left)-np.asarray(right)
    if v.ndim!=4 or v.shape[0:2]!=(3,3) or v.shape[3]!=8:raise ValueError('seed/source/cluster/seat shape')
    r=interval(v.mean(axis=(0,1,3)))
    return r|{'clusters':r['independent_deal_clusters'],'bb_per_100':r['net_bb100']}

def admit(current,per_seed_next,reserve):
    return current+3*per_seed_next+reserve<=20*GIB

def added():
    prior=json.loads((ROOT/'prior-charge.json').read_bytes())['bytes'] if (ROOT/'prior-charge.json').exists() else 0
    return prior+unique_bytes(ROOT)+max(0,unique_bytes(BUILD)-json.loads((ROOT/'budget.json').read_bytes())['build_baseline'])

def check(rss=0):
    if PARENT_CHECK:
        problem=PARENT_CHECK()
        if problem:return problem
    return guard(now=time.time(),rss=rss,available=psutil.virtual_memory().available,
        free=shutil.disk_usage(ROOT).free,added=added()) or ('userSTOP' if (ROOT/'STOP').exists() else None)

def job_environment():
    env={k:v for k,v in os.environ.items() if not k.startswith('ZOOM8_')}
    env['ZOOM8_UNKNOWN_POLICY']='uniform'
    env['ZOOM8_CORRECTED_GROWTH_ROOT']=str(ROOT)
    return env

def execute(name,cmd,seconds=3600):
    reason=check()
    if reason:raise RuntimeError(reason)
    prefix=ROOT/'jobs'/name;start=time.monotonic();peak=0;low=2**64;proc=None;tree=None;stop=None
    write_new(Path(str(prefix)+'.started.json'),dict(epoch=time.time(),command=list(map(str,cmd)),max_seconds=seconds))
    try:
        with Path(str(prefix)+'.stdout.log').open('xb') as out,Path(str(prefix)+'.stderr.log').open('xb') as err,Path(str(prefix)+'.resources.jsonl').open('x') as metrics:
            env=job_environment()
            proc=subprocess.Popen(list(map(str,cmd)),cwd=REPO,stdout=out,stderr=err,env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            tree=ProcessTree(proc)
            while proc.poll() is None:
                sample=tree.sample();ram=psutil.virtual_memory().available;peak=max(peak,sample['rss']);low=min(low,ram)
                metrics.write(json.dumps(dict(elapsed=time.monotonic()-start,available_ram=ram,**sample))+'\n');metrics.flush()
                stop=check(sample['rss'])
                if time.monotonic()-start>=seconds:stop=stop or 'jobdeadline'
                if stop:tree.stop();break
                time.sleep(.5)
            code=proc.wait()
    except BaseException:
        if tree:tree.stop()
        raise
    finally:
        write_new(Path(str(prefix)+'.result.json'),dict(exit_code=proc.returncode if proc else None,wall_seconds=time.monotonic()-start,peak_tree_rss=peak,min_available_ram=low,stop=stop))
    print(name,'exit',code,'seconds',round(time.monotonic()-start,2),flush=True)
    if code or stop:raise RuntimeError(f'{name}: exit{code} {stop}')

def train(seed,target,resume):
    execute(f'train-{seed}-{target}',[ROOT/'release/train_growth.exe','--seed',str(seed),'--target',str(target),'--buckets',BUCKETS,'--out-dir',ROOT/f'seed-{seed}','--seconds','3500']+(['--resume'] if resume else []))

def arm(seed,stage):return ROOT/f'seed-{seed}/manifest-{stage}.json'

def evaluation(name,manifest,n,deck):
    out=ROOT/f'{name}.jsonl';execute(name,[ROOT/'release/evaluate_growth.exe',manifest,BUCKETS,str(n),str(deck),out],seconds=max(600,min(18000,int(DEADLINE-time.time()-300))))
    meta={}
    with out.open() as stream:
        p=json.loads(next(stream))
        if p.get('deck_seed')!=deck or p.get('clusters_per_field')!=n or p.get('arm')!=str(manifest):raise ValueError('evaluation freeze mismatch')
        if name.startswith('final-'):
            from .growth_adjudication import audit_formal_arm
            f=json.loads((ROOT/'final-freeze.json').read_bytes())
            audit_formal_arm(json.loads(manifest.read_bytes()),p,seed=int(manifest.parent.name.removeprefix('seed-')),
                stage=int(manifest.stem.removeprefix('manifest-')),digest=sha(manifest),frozen_digest=f['model_hashes'][str(manifest)],clusters=n,deck=deck)
        def rows():
            for line in stream:
                r=json.loads(line)
                if r.get('type') in ['summary','model_integrity']:meta[r['type']]=r
                yield r
        values=collect(rows(),n,[str(manifest)])[str(manifest)]
    if not meta.get('model_integrity',{}).get('unchanged_after_evaluation'):raise ValueError('integrity missing')
    return values,meta['summary']

def initialize():
    if ROOT.resolve().drive.upper()!='E:':raise ValueError('E-drive outputs required')
    ROOT.mkdir(exist_ok=False);(ROOT/'jobs').mkdir();(ROOT/'release').mkdir()
    write_new(ROOT/'budget.json',dict(started=time.time(),deadline=DEADLINE,deadline_china='2026-11-26T13:00:00+08:00',build_baseline=unique_bytes(BUILD),rss_max=14*GIB,available_min=4*GIB,disk_min=80*GIB,new_bytes_max=20*GIB))
    write_new(ROOT/'protocol-initial.json',dict(seeds=SEEDS,stages=STAGES,workers=1,slots=1<<26,
        preflop_snapshot_interval=1000,postflop_snapshot_interval=10000,information='unchanged legacy',
        dev_deck=202611261300,final_deck=202611261301,dev_clusters=256,final_min_clusters=8192,final_max_clusters=65536,
        practical_delta_bb100=25,alpha=.05,power_reference=.8,
        power_note='two-sided test zero at true25BB/100; additional point>=25gate has not80%pass probability at true25',
        final_once=True,scope='synthetic conditional3seed experiment;not human verification',
        decision='continue only >=2positive training seeds,pooledlate-minus50k>=25 and95lower>0,no significant adverse source/tail or reliable weakness tofold'))

def prep():
    execute('build',['cargo','build','--release','--offline','--locked','--manifest-path',REPO/'learning/zoom8_average_v2/Cargo.toml','--bin','train_growth','--bin','evaluate_growth','--target-dir',BUILD,'-j','2'],600)
    for name in ['train_growth','evaluate_growth']:
        shutil.copy2(BUILD/f'release/{name}.exe',ROOT/f'release/{name}.exe')
    src=sources();write_new(ROOT/'sources.json',src)
    for name in src:
        p=ROOT/'frozen-sources'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(REPO/name,p)
    write_new(ROOT/'inputs.json',dict(buckets={str(p):sha(p) for p in BUCKETS.iterdir() if p.is_file()},executables={str(p):sha(p) for p in (ROOT/'release').iterdir()}))

def regression():
    old=json.loads((OLD/'lazy11/manifest-50000.json').read_bytes());new=json.loads(arm(11,50000).read_bytes())
    raw=new['raw_proofs']['50000'];same=raw['sha256']==old['raw_proofs']['50000']['sha256']
    snapshots=all(a['source_fingerprint']==b['source_fingerprint'] and a['sha256']==b['sha256'] for a,b in zip(old['snapshots'],new['snapshots'])) and len(new['snapshots'])==50
    write_new(ROOT/'native-regression.json',dict(raw_same=same,all50snapshots_same=snapshots))
    if not same or not snapshots:raise RuntimeError('new harness changed native training/snapshot probability')
    evaluation('development-new-regression',arm(11,50000),16,202611261300)
    execute('development-old-regression',[OLD/'release/evaluate_lazy.exe',OLD/'lazy11/manifest-50000.json',BUCKETS,'16','202611261300',ROOT/'development-old-regression.jsonl'],600)
    def outcomes(p):return [(r['field'],r['cluster'],r['returns_ticks'],r['rake_ticks']) for r in map(json.loads,p.read_text().splitlines()) if r.get('type')=='cluster']
    equal=outcomes(ROOT/'development-new-regression.jsonl')==outcomes(ROOT/'development-old-regression.jsonl')
    write_new(ROOT/'inference-regression.json',dict(equal_outcomes_and_rake=equal,clusters=16,hands=384))
    if not equal:raise RuntimeError('new inferred average differs from frozen corrected policy')

def common_probes(stages):
    models=[dict(model=json.loads(arm(s,n).read_bytes())['post_model']['path'],information_mode='legacy') for s in SEEDS for n in stages]
    write_new(ROOT/'probe-models.json',models)
    execute('common-probes',[BUILD/'release/coverage_probe.exe',OLD/'legacy-config.json',BUCKETS,OLD/'probe-traces.jsonl',ROOT/'probe-models.json',ROOT/'common-probes.jsonl'],1800)
    sums=[r for r in map(json.loads,(ROOT/'common-probes.jsonl').read_text().splitlines()) if r.get('type')=='summary']
    write_new(ROOT/'common-coverage.json',dict(scope='identical frozen visible states;postflopnativeaverageonly;prefloprowsnotcorrectedandnotused',summaries=sums))

def run():
    completed={s:[] for s in SEEDS};stopped=None
    try:
        # A fresh, root-owned monitor also covers parent-side parsing/statistics.
        with (ROOT/'watchdog.stdout.log').open('xb') as out,(ROOT/'watchdog.stderr.log').open('xb') as err:
            subprocess.Popen([sys.executable,'-m','verification.zoom8_selfplay.growth_watchdog',str(os.getpid()),str(psutil.Process().create_time())],
                cwd=REPO,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        prep()
        for target in STAGES:
            if target>50000:
                # Conservative quadratic preflop-snapshot growth and linear checkpoint growth.
                last=target//2
                forecast=max(unique_bytes(ROOT/f'seed-{s}') for s in SEEDS)*((target/last)**2-1)
                if not admit(added(),forecast,2*GIB):
                    stopped='prospective20GiB admission';break
            for seed in SEEDS:
                try:train(seed,target,bool(completed[seed]))
                except RuntimeError as e:stopped=str(e);break
                completed[seed].append(target)
                if seed==11 and target==50000:regression()
            if stopped:break
        highest=common_stage(completed)
        stages=[n for n in STAGES if n<=highest]
        write_new(ROOT/'training-stop.json',dict(completed=completed,common_highest=highest,stop=stopped,added=added()))
        if highest<100000:
            write_new(ROOT/'result.json',dict(conclusion='INCONCLUSIVE',reason='could not reach common100k; do not infer algorithm failure',completed=completed,stop=stopped));return
        common_probes(stages)
        development={}
        for n in [50000,highest]:
            development[n]=np.stack([evaluation(f'dev-{s}-{n}',arm(s,n),256,202611261300)[0] for s in SEEDS])
        paired=(development[highest]-development[50000]).mean(axis=(0,1,3))
        sd=float(paired.std(ddof=1)*100)
        need=math.ceil(((1.95996398454+.84162123357)*sd/25)**2)
        count=min(65536,max(8192,math.ceil(need/1024)*1024))
        # A measured development throughput bounds whether all arms fit before deadline.
        runtime=sum(json.loads((ROOT/'jobs'/f'dev-{s}-{n}.result.json').read_bytes())['wall_seconds'] for s in SEEDS for n in [50000,highest])
        projected=runtime/(6*256)*count*(3*len(stages))*1.3+300
        available=DEADLINE-time.time()
        freeze=dict(highest=highest,stages=stages,clusters=count,required_clusters_for80pct_zero_test_true25=need,dev_sd_bb100=sd,
            projected_seconds=projected,remaining_seconds=available,model_hashes={str(arm(s,n)):sha(arm(s,n)) for s in SEEDS for n in stages},
            final_deck_seed=202611261301,method='normal95%paired independentdeckclusters; source/seat/seed averaged withincluster;conditional on3fixedtrainingseeds')
        write_new(ROOT/'final-freeze.json',freeze)
        if projected>available:
            write_new(ROOT/'result.json',dict(conclusion='INCONCLUSIVE',reason='projected frozen independent assessment exceeds13:00 deadline',freeze=freeze));return
        values={};summary={}
        for n in stages:
            arms=[]
            for seed in SEEDS:
                v,r=evaluation(f'final-{seed}-{n}',arm(seed,n),count,202611261301);arms.append(v);summary[f'{seed}-{n}']=r
            values[n]=np.stack(arms)
        # Independent old evaluator supplies exact same paired fold/free-check and uniform controls.
        execute('controls',[BUILD/'release/evaluate.exe',OLD/'legacy-config.json',BUCKETS,str(count),'202611261301',ROOT/'controls.jsonl'],1800)
        with (ROOT/'controls.jsonl').open() as stream:
            controls=collect((json.loads(l) for l in stream),count,['uniform','fold_free_check'])
        policies={str(n):dict(overall=interval(v.mean(axis=(0,1,3))),by_seed={str(s):interval(v[i].mean(axis=(0,2))) for i,s in enumerate(SEEDS)},
            by_source={f:interval(v[:,i].mean(axis=(0,2))) for i,f in enumerate(FIELDS)},tails=tails(v),per_seed_tails={str(s):tails(v[i]) for i,s in enumerate(SEEDS)}) for n,v in values.items()}
        pairs={}
        for n in stages:
            if n==50000:continue
            a=values[n];b=values[50000]
            pairs[str(n)+'-50000']=dict(overall=pooled_contrast(a,b),by_seed={str(s):interval((a-b)[i].mean(axis=(0,2))) for i,s in enumerate(SEEDS)},
                by_source={f:interval((a-b)[:,i].mean(axis=(0,2))) for i,f in enumerate(FIELDS)})
        late=values[highest];early=values[50000];delta=pooled_contrast(late,early)
        fold=pooled_contrast(late,np.stack([controls['fold_free_check']]*3))
        source_diffs=[interval((late-early)[:,i].mean(axis=(0,2))) for i in range(3)]
        positive=sum(float((late-early)[i].mean())>0 for i in range(3))
        adverse=any(r['ci95'][1]<0 for r in source_diffs)
        from .growth_adjudication import tail_contrast,tail_decision
        risk=tail_contrast(late,early);risk_state=tail_decision(risk)
        tail_bad=risk_state=='SIGNIFICANT_REGRESSION'
        passed=delta['net_bb100']>=25 and delta['ci95'][0]>0 and positive>=2 and fold['ci95'][1]>=0 and not adverse and risk_state=='NO_OBSERVED_REGRESSION'
        conclusion='PASS' if passed else 'FAIL' if delta['ci95'][1]<25 or fold['ci95'][1]<0 or adverse or tail_bad else 'INCONCLUSIVE'
        write_new(ROOT/'scores.json',dict(policies=policies,pairs=pairs,late_minus_fold=fold,controls={k:dict(overall=interval(v.mean(axis=(0,2))),tails=tails(v)) for k,v in controls.items()},runtime=summary,freeze=freeze))
        write_new(ROOT/'result.json',dict(conclusion=conclusion,highest=highest,late_minus50k=delta,late_minus_fold=fold,positive_seeds=positive,adverse_source=adverse,tail_regression=tail_bad,
            interpretation='bounded growth candidate only; not a universal algorithm verdict; synthetic evidence is not human profitability',resource_stop=stopped,added=added()))
        execute('independent-adjudication',[sys.executable,'-m','verification.zoom8_selfplay.finalize_growth'],600)
    except BaseException as error:
        if not (ROOT/'result.json').exists():write_new(ROOT/'result.json',dict(conclusion='INCONCLUSIVE',reason=str(error),completed=completed,added=added()))
        raise
    finally:
        write_new(ROOT/'completion.json',dict(epoch=time.time(),elapsed_seconds=time.time()-json.loads((ROOT/'budget.json').read_bytes())['started'],added=added(),free_disk=shutil.disk_usage(ROOT).free))

if __name__=='__main__':
    {'initialize':initialize,'run':run}[sys.argv[1]]()
