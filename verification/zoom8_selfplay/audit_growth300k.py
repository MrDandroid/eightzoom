"""External final audit: strict row shape/raw Chip ticks and stopping verdict.

Reads the original frozen executions only, never generates another final deal.
"""
import json,math,hashlib
from pathlib import Path
import numpy as np
from .growth300k import ROOT,OLD,BUILD,DEADLINE,SEEDS,REFERENCE,TARGET,FINAL
from .growth_adjudication import audit_formal_arm,tail_contrast,tail_decision
from .growth_watchdog import stop_verdict
from .readiness_calibration import sha,write_new,unique_bytes
from .score import FIELDS

def tick_row(r,n,expected_arm=None):
    c=r.get('cluster')
    if type(c)is not int or not 0<=c<n:raise ValueError('cluster outside frozen range')
    if expected_arm is not None and r.get('arm')!=expected_arm:raise ValueError('row arm mismatch')
    if r.get('field') not in FIELDS:raise ValueError('unknown field')
    if r.get('complete_hands')!=8 or r.get('illegal_count')!=0 or r.get('conservation_failures')!=0:raise ValueError('hand accounting invalid')
    ticks=r.get('returns_ticks');bb=r.get('returns_original_bb');rakes=r.get('rake_ticks')
    if not isinstance(ticks,list) or len(ticks)!=8 or any(type(v)is not int for v in ticks):raise ValueError('exact8integerreturns required')
    if not isinstance(bb,list) or len(bb)!=8 or any(type(v)not in [int,float] or not math.isfinite(v) for v in bb):raise ValueError('exact8finiteBBreturns required')
    if not isinstance(rakes,list) or len(rakes)!=8 or any(type(v)is not int or v<0 for v in rakes):raise ValueError('rake shape')
    if any(float(v)/200!=float(b) for v,b in zip(ticks,bb)):raise ValueError('original BB must be200ticks')
    return FIELDS.index(r['field']),c,np.array(ticks,dtype=np.int64)

def learned(path,arm,n):
    a=np.zeros((3,n,8),dtype=np.int64);seen=set();summary=None;integrity=None
    with path.open()as stream:
        p=json.loads(next(stream))
        if p.get('type')!='protocol' or p.get('fields')!=3 or p.get('hero_rotations')!=8 or p.get('passthrough')is not False:raise ValueError('learned protocol shape/mode')
        for line in stream:
            r=json.loads(line);kind=r.get('type')
            if kind=='cluster':
                f,c,t=tick_row(r,n,arm);key=(f,c)
                if key in seen:raise ValueError('duplicate deckcluster')
                seen.add(key);a[f,c]=t
            elif kind=='summary':
                if summary is not None:raise ValueError('duplicate summary')
                summary=r
            elif kind=='model_integrity':integrity=r
            else:raise ValueError('unexpected learned output type')
    if len(seen)!=3*n or summary is None or summary.get('complete_hands')!=24*n or summary.get('illegal_count')!=0 or summary.get('conservation_failures')!=0:raise ValueError('incomplete learned arm')
    counts=np.asarray(summary.get('counts'))
    if counts.shape!=(4,4) or (counts<0).any() or not np.array_equal(counts[:,0],counts[:,1:].sum(axis=1)):raise ValueError('query counters not partitioned')
    if integrity is None or integrity.get('unchanged_after_evaluation')is not True or integrity.get('consumed_sha256')!=p.get('consumed_sha256'):raise ValueError('model integrity incomplete')
    return a,p

def paired_ci(raw):
    # Independently reduce integer-tick payoffs to one observation per full deal.
    values=(raw.astype(float)/200).mean(axis=(0,1,3))*100
    point=float(np.mean(values));se=float(np.std(values,ddof=1)/math.sqrt(len(values)))
    return dict(net_bb100=point,ci95=[point-1.96*se,point+1.96*se],independent_deal_clusters=len(values))

def incomplete_result(provisional):
    if provisional.get('conclusion')!='INCONCLUSIVE':raise ValueError('missing final data cannot support promotion')
    return dict(conclusion='INCONCLUSIVE',reason=provisional.get('reason','incomplete execution'),full_formal_data_validated=False,final_profit_reruns=0)

def verify_completion(budget,completion):
    if completion['epoch']>=budget['deadline']:raise ValueError('completion reached the hard deadline')

def verify_reference(copied,original,copied_digest,trusted_original_digest):
    if hashlib.sha256(copied).hexdigest()!=copied_digest or hashlib.sha256(original).hexdigest()!=trusted_original_digest:raise ValueError('reference hash binding differs')
    if json.loads(copied)!=json.loads(original):raise ValueError('reference content differs from original 200k')

def verify_resources(budget,completion,watchdog,samples,charged):
    if not samples or watchdog['finished_epoch']<completion['epoch']:raise ValueError('watchdog did not cover completion')
    if samples[-1]['epoch']<completion['epoch']-3:raise ValueError('watchdog missing before completion')
    if any(b['epoch']-a['epoch']>3 for a,b in zip(samples,samples[1:])):raise ValueError('watchdog coverage gap')
    if any(s.get('stop') or s['tree_rss_including_controller']>budget['rss_max'] or s['available_ram']<budget['available_min'] for s in samples):raise ValueError('resource guard breached')
    if charged>budget['new_bytes_max']:raise ValueError('total campaign artifacts exceed quota')
    return dict(charged_bytes=charged,peak_tree_rss=max(s['tree_rss_including_controller'] for s in samples),
        min_available_ram=min(s['available_ram'] for s in samples),watchdog_samples=len(samples),max_allowed_monitor_gap_seconds=3)

def verify_lineage(old,new,seed):
    if old['seed']!=seed or old['completed_boundary']!=REFERENCE or new['seed']!=seed or new['completed_boundary']!=TARGET:raise ValueError('seed/stage lineage')
    if any(old[k]!=new[k] for k in ['profile','game','sizing']):raise ValueError('rules/profile lineage')
    if len(old['snapshots'])!=200 or len(new['snapshots'])!=300 or new['snapshots'][:200]!=old['snapshots']:raise ValueError('snapshot prefix lineage')
    if any(new['raw_proofs'].get(k)!=v for k,v in old['raw_proofs'].items()):raise ValueError('raw proof lineage')
    if new['last_session']['resume_from']!=REFERENCE or new['last_session']['additional_iterations']!=TARGET-REFERENCE:raise ValueError('resume lineage')
    if new['runtime_allocation_slots']!=1<<28 or new['storage_archive']['verified_snapshots']!=300:raise ValueError('allocator/archive lineage')

def verify_verdict(early,late,fold,reported):
    difference=late-early;pooled=paired_ci(difference)
    source={}
    for i,f in enumerate(FIELDS):
        values=difference[:,i].mean(axis=(0,2))/2
        se=float(values.std(ddof=1)/math.sqrt(len(values)));point=float(values.mean())
        source[f]=dict(net_bb100=point,ci95=[point-1.96*se,point+1.96*se])
    fold_diff=paired_ci(late-np.stack([fold]*3))
    positive=sum(float(difference[i].mean())>0 for i in range(3))
    growth=pooled['net_bb100']>=25 and pooled['ci95'][0]>0 and positive>=2
    adverse=any(v['ci95'][1]<0 for v in source.values())
    risk=tail_decision(tail_contrast(late.astype(float)/200,early.astype(float)/200))
    passed=growth and not adverse and fold_diff['ci95'][1]>=0 and risk=='NO_OBSERVED_REGRESSION'
    conclusion='PASS' if passed else 'FAIL' if pooled['ci95'][1]<25 or adverse or fold_diff['ci95'][1]<0 or risk=='SIGNIFICANT_REGRESSION' else 'INCONCLUSIVE'
    expected=dict(conclusion=conclusion,growth_evidence_pass=bool(growth),quality_promotion_pass=bool(passed))
    if any(reported.get(k)!=v for k,v in expected.items()):raise ValueError('provisional verdict differs from independent raw-tick gates')
    return expected|dict(by_source=source,late_minus_fold=fold_diff,tail_decision=risk,positive_seeds=positive)

def run():
    watchdog=json.loads((ROOT/'parent-watchdog-result.json').read_bytes())
    provisional=json.loads((ROOT/'result.json').read_bytes()) if (ROOT/'result.json').exists() else {}
    if watchdog.get('stop') or (ROOT/'guard-stop.json').exists():
        done=[s for s in SEEDS if (ROOT/f'lineage-{s}.json').exists()]
        write_new(ROOT/'independent-result.json',stop_verdict(watchdog.get('stop','guard-stop'),done,provisional,stage=TARGET));return
    budget=json.loads((ROOT/'budget.json').read_bytes());completion=json.loads((ROOT/'completion.json').read_bytes())
    if budget['deadline']!=DEADLINE:raise ValueError('budget differs from original 13:00 deadline')
    try:verify_completion(budget,completion)
    except ValueError as e:
        write_new(ROOT/'independent-result.json',stop_verdict(str(e),[],provisional,stage=TARGET));return
    if 'delta_300k_minus200k' not in provisional:
        write_new(ROOT/'independent-result.json',incomplete_result(provisional));return
    prior=Path('E:/eightzoom/outputs/zoom8-growth300k-v1')
    initial=json.loads((prior/'budget.json').read_bytes()) if prior.exists() else budget
    charged=unique_bytes(ROOT)+(unique_bytes(prior) if prior.exists() and prior.resolve()!=ROOT.resolve() else 0)+max(0,unique_bytes(BUILD)-initial['build_baseline'])
    resources=verify_resources(budget,completion,watchdog,list(map(json.loads,(ROOT/'parent-watchdog.jsonl').read_text().splitlines())),charged)
    frozen=json.loads((ROOT/'final-freeze.json').read_bytes());n=frozen['clusters'];arms={}
    inputs=json.loads((ROOT/'inputs-freeze.json').read_bytes())
    trusted_originals=json.loads((OLD/'final-freeze.json').read_bytes())['model_hashes']
    for seed in SEEDS:
        base=ROOT/f'seed-{seed}/manifest-{REFERENCE}.json';original=OLD/f'seed-{seed}/manifest-{REFERENCE}.json'
        verify_reference(base.read_bytes(),original.read_bytes(),inputs[str(base)],trusted_originals[str(original)])
        verify_lineage(json.loads(base.read_bytes()),json.loads((ROOT/f'seed-{seed}/manifest-{TARGET}.json').read_bytes()),seed)
    for stage in [REFERENCE,TARGET]:
        members=[]
        for seed in SEEDS:
            manifest=ROOT/f'seed-{seed}/manifest-{stage}.json';m=json.loads(manifest.read_bytes())
            a,p=learned(ROOT/f'final-{seed}-{stage}.jsonl',str(manifest),n)
            audit_formal_arm(m,p,seed=seed,stage=stage,digest=sha(manifest),frozen_digest=frozen['model_hashes'][str(manifest)],clusters=n,deck=FINAL)
            members.append(a)
        arms[stage]=np.stack(members)
    diff=paired_ci(arms[TARGET]-arms[REFERENCE]);reported=provisional['delta_300k_minus200k']
    if abs(diff['net_bb100']-reported['net_bb100'])>1e-9 or any(abs(a-b)>1e-9 for a,b in zip(diff['ci95'],reported['ci95'])):raise ValueError('independent raw-tick CI differs')
    config=json.loads((ROOT/'eval-config.json').read_bytes());seen=set();summaries={}
    controls={name:np.zeros((3,n,8),dtype=np.int64) for name in ['uniform','fold_free_check']}
    with (ROOT/'controls.jsonl').open()as stream:
        p=json.loads(next(stream))
        if p.get('configuration')!=config or p.get('deck_seed')!=FINAL or p.get('clusters_per_field')!=n or p.get('models')!=[] or p.get('original_bb_ticks')!=200:raise ValueError('control protocol')
        for line in stream:
            r=json.loads(line)
            if r.get('type')=='cluster':
                f,c,ticks=tick_row(r,n);key=(r['arm'],f,c)
                if r['arm'] not in ['uniform','fold_free_check'] or key in seen:raise ValueError('invalid control row')
                controls[r['arm']][f,c]=ticks
                seen.add(key)
            elif r.get('type')=='summary':summaries[r['arm']]=r
    if len(seen)!=6*n or set(summaries)!= {'uniform','fold_free_check'} or any(r['complete_hands']!=24*n or r['illegal_count'] or r['conservation_failures'] for r in summaries.values()):raise ValueError('incomplete controls')
    verdict=verify_verdict(arms[REFERENCE],arms[TARGET],controls['fold_free_check'],provisional)
    write_new(ROOT/'independent-result.json',dict(**verdict,
        all6learnedarms_and2controls_strictly_validated=True,independent_rawtick_delta_ci=diff,watchdog_stop=None,
        final_profit_reruns=0,resources=resources,full_formal_data_validated=True,
        freeze_sha256=sha(ROOT/'final-freeze.json'),scope='independent data/units/clustering/guard audit of original frozen executions'))

if __name__=='__main__':run()
