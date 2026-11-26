"""External final audit: strict row shape/raw Chip ticks and stopping verdict.

Reads the original frozen executions only, never generates another final deal.
"""
import json,math
from pathlib import Path
import numpy as np
from .growth200k import ROOT,SEEDS,REFERENCE,TARGET,FINAL
from .growth_adjudication import audit_formal_arm
from .growth_watchdog import stop_verdict
from .readiness_calibration import sha,write_new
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

def run():
    watchdog=json.loads((ROOT/'parent-watchdog-result.json').read_bytes())
    provisional=json.loads((ROOT/'result.json').read_bytes()) if (ROOT/'result.json').exists() else {}
    if watchdog.get('stop') or (ROOT/'guard-stop.json').exists():
        done=[s for s in SEEDS if (ROOT/f'lineage-{s}.json').exists()]
        write_new(ROOT/'independent-result.json',stop_verdict(watchdog.get('stop','guard-stop'),done,provisional));return
    frozen=json.loads((ROOT/'final-freeze.json').read_bytes());n=frozen['clusters'];arms={}
    for stage in [REFERENCE,TARGET]:
        members=[]
        for seed in SEEDS:
            manifest=ROOT/f'seed-{seed}/manifest-{stage}.json';m=json.loads(manifest.read_bytes())
            a,p=learned(ROOT/f'final-{seed}-{stage}.jsonl',str(manifest),n)
            audit_formal_arm(m,p,seed=seed,stage=stage,digest=sha(manifest),frozen_digest=frozen['model_hashes'][str(manifest)],clusters=n,deck=FINAL)
            members.append(a)
        arms[stage]=np.stack(members)
    diff=paired_ci(arms[TARGET]-arms[REFERENCE]);reported=provisional['delta_200k_minus100k']
    if abs(diff['net_bb100']-reported['net_bb100'])>1e-9 or any(abs(a-b)>1e-9 for a,b in zip(diff['ci95'],reported['ci95'])):raise ValueError('independent raw-tick CI differs')
    config=json.loads((ROOT/'eval-config.json').read_bytes());seen=set();summaries={}
    with (ROOT/'controls.jsonl').open()as stream:
        p=json.loads(next(stream))
        if p.get('configuration')!=config or p.get('deck_seed')!=FINAL or p.get('clusters_per_field')!=n or p.get('models')!=[] or p.get('original_bb_ticks')!=200:raise ValueError('control protocol')
        for line in stream:
            r=json.loads(line)
            if r.get('type')=='cluster':
                f,c,_=tick_row(r,n);key=(r['arm'],f,c)
                if r['arm'] not in ['uniform','fold_free_check'] or key in seen:raise ValueError('invalid control row')
                seen.add(key)
            elif r.get('type')=='summary':summaries[r['arm']]=r
    if len(seen)!=6*n or set(summaries)!= {'uniform','fold_free_check'} or any(r['complete_hands']!=24*n or r['illegal_count'] or r['conservation_failures'] for r in summaries.values()):raise ValueError('incomplete controls')
    write_new(ROOT/'independent-result.json',dict(conclusion=provisional['conclusion'],growth_evidence_pass=provisional['growth_evidence_pass'],quality_promotion_pass=provisional['quality_promotion_pass'],
        all6learnedarms_and2controls_strictly_validated=True,independent_rawtick_delta_ci=diff,watchdog_stop=None,
        final_profit_reruns=0,freeze_sha256=sha(ROOT/'final-freeze.json'),scope='independent data/units/clustering/guard audit of original frozen executions'))

if __name__=='__main__':run()
