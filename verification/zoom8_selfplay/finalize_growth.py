"""Independent, streamed verification of the frozen final campaign outputs."""
import json
import numpy as np
from .corrected_growth import ROOT,SEEDS,pooled_contrast
from .readiness_calibration import sha,write_new
from .score import FIELDS,interval,tails
from .growth_adjudication import audit_formal_arm,tail_contrast,tail_decision

def load_arm(path,n):
    values=np.full((3,n,8),np.nan);protocol=None;summary=None;integrity=None;seen=set()
    with path.open() as stream:
        for line in stream:
            r=json.loads(line);kind=r.get('type')
            if kind=='protocol':
                if protocol is not None:raise ValueError('duplicate protocol')
                protocol=r
            elif kind=='cluster':
                i=FIELDS.index(r['field']);c=r['cluster'];key=(i,c)
                if key in seen or not 0<=c<n or r['illegal_count'] or r['conservation_failures']:raise ValueError('invalid/duplicate cluster')
                seen.add(key);values[i,c]=r['returns_original_bb']
            elif kind=='summary':summary=r
            elif kind=='model_integrity':integrity=r
    if not np.isfinite(values).all() or integrity is None or not integrity.get('unchanged_after_evaluation'):raise ValueError('incomplete final arm')
    return values,protocol,summary

def run():
    freeze=json.loads((ROOT/'final-freeze.json').read_bytes());n=freeze['clusters'];highest=freeze['highest']
    values={};audits=[]
    for stage in freeze['stages']:
        arms=[]
        for seed in SEEDS:
            manifest=ROOT/f'seed-{seed}/manifest-{stage}.json';m=json.loads(manifest.read_bytes())
            v,p,r=load_arm(ROOT/f'final-{seed}-{stage}.jsonl',n)
            audit_formal_arm(m,p,seed=seed,stage=stage,digest=sha(manifest),frozen_digest=freeze['model_hashes'][str(manifest)],clusters=n,deck=freeze['final_deck_seed'])
            audits.append(dict(seed=seed,stage=stage,manifest_sha256=sha(manifest),runtime_protocol_valid=True))
            arms.append(v)
        values[stage]=np.stack(arms)
    controls={k:np.full((3,n,8),np.nan) for k in ['uniform','fold_free_check']};seen=set();protocol=None
    with (ROOT/'controls.jsonl').open() as stream:
        for line in stream:
            r=json.loads(line)
            if r.get('type')=='protocol':protocol=r
            if r.get('type')!='cluster':continue
            key=(r['arm'],FIELDS.index(r['field']),r['cluster'])
            if key in seen or not 0<=key[2]<n or r['illegal_count'] or r['conservation_failures']:raise ValueError('invalid control')
            seen.add(key);controls[key[0]][key[1],key[2]]=r['returns_original_bb']
    expected=json.loads((ROOT/'seed-11/config.json').read_bytes())
    if (protocol is None or protocol.get('deck_seed')!=freeze['final_deck_seed'] or protocol.get('clusters_per_field')!=n
        or protocol.get('configuration')!={k:expected[k] for k in ['game','sizing']} or protocol.get('unknown_policy')!='uniform'
        or protocol.get('models')!=[]):raise ValueError('controls protocol differs')
    if any(not np.isfinite(v).all() for v in controls.values()):raise ValueError('incomplete controls')
    late,early=values[highest],values[50000]
    delta=pooled_contrast(late,early);fold=pooled_contrast(late,np.stack([controls['fold_free_check']]*3))
    source=[interval((late-early)[:,i].mean(axis=(0,2))) for i in range(3)]
    positive=sum((late-early)[i].mean()>0 for i in range(3))
    risk=tail_contrast(late,early);risk_state=tail_decision(risk)
    growth_pass=delta['net_bb100']>=25 and delta['ci95'][0]>0 and positive>=2
    source_bad=any(r['ci95'][1]<0 for r in source)
    quality_pass=growth_pass and fold['ci95'][1]>=0 and not source_bad and risk_state=='NO_OBSERVED_REGRESSION'
    verdict='PASS' if quality_pass else 'FAIL' if delta['ci95'][1]<25 or fold['ci95'][1]<0 or source_bad or risk_state=='SIGNIFICANT_REGRESSION' else 'INCONCLUSIVE'
    write_new(ROOT/'independent-adjudication.json',dict(conclusion=verdict,scope='bounded3seed growth/quality pilot;not allMCCFR nor human strength',
        growth_evidence_pass=bool(growth_pass),quality_promotion_pass=bool(quality_pass),late_minus50k=delta,late_minus_fold=fold,
        positive_training_seeds=int(positive),by_source={f:r for f,r in zip(FIELDS,source)},tail_paired=risk,tail_decision=risk_state,
        audits=audits,control_protocol_verified=True,
        policy_totals={str(k):dict(overall=interval(v.mean(axis=(0,1,3))),by_seed={str(s):interval(v[i].mean(axis=(0,2))) for i,s in enumerate(SEEDS)},tails=tails(v)) for k,v in values.items()},
        inherited_final_freeze=freeze,supersedes='result.json provisional point-only tail veto'))
    print(json.dumps(dict(conclusion=verdict,growth_evidence_pass=bool(growth_pass),late_minus50k=delta,late_minus_fold=fold),ensure_ascii=False))

if __name__=='__main__':run()
