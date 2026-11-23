"""Immutable experiment artifacts and independent analysis, never a learner."""
from __future__ import annotations
import argparse
import collections
import datetime as dt
import hashlib
import json
from pathlib import Path
import time

from verification.compact_pilot.paired_stats import summarize_records, plan_power


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_frozen(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:
        f.write((json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8'))


def identity(path):
    path=Path(path)
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
    return {'path':str(path),'bytes':path.stat().st_size,'sha256':digest.hexdigest()}


def mixture_coverage(document, arm, seed, endpoint):
    models=[m for m in document['models'] if m['arm']==arm and m['seed']==seed and m['completed']<=endpoint]
    if not models or len({m['completed'] for m in models})!=len(models):
        raise ValueError('Missing or duplicate snapshot identity')
    if not any(m['completed']==endpoint for m in models) or any(m['completed']<=0 for m in models):
        raise ValueError('Mixture endpoint missing or zero timestamp')
    total=sum(m['completed'] for m in models)
    fractions=[]
    for street in range(4):
        masses=[m['weighted_total_by_street'][street] for m in models]
        if max(masses)-min(masses)>1e-7:
            raise ValueError('Different probe distributions across snapshots')
        fractions.append(None if masses[0]<=0 else sum(m['completed']/total*m['weighted_found_by_street'][street]/masses[0] for m in models))
    return {'arm':arm,'seed':seed,'endpoint':endpoint,'fractions_by_street':fractions,
        'members':[{'path':m['path'],'timestamp':m['completed'],'weight':m['completed']/total} for m in models],
        'three_streets_pass':all(v is not None and v>=.8 for v in fractions[1:]),
        'definition':'common exogenous probes; cluster/street-normalized; expected snapshot mass, missing rows count zero; not union coverage'}


def coverage_summary(document):
    groups=sorted({(m['arm'],m['seed']) for m in document['models']})
    rows=[]
    for arm,seed in groups:
        for endpoint in sorted(m['completed'] for m in document['models'] if (m['arm'],m['seed'])==(arm,seed)):
            rows.append(mixture_coverage(document,arm,seed,endpoint))
    last=[r for r in rows if r['endpoint']==max(x['endpoint'] for x in rows if (x['arm'],x['seed'])==(r['arm'],r['seed']))]
    return {'mixtures':rows,'final':last,'B_all_three_seeds_three_streets_pass':len([r for r in last if r['arm']=='b'])==3 and all(r['three_streets_pass'] for r in last if r['arm']=='b')}


def evaluation_records(document, seed, endpoint, *, mixture=True):
    inputs=document['inputs'];names=inputs['arm_order'];metadata=inputs['checkpoints']
    if inputs['blueprint_profile']['bb']!=200:
        raise ValueError('Original BB must be200 ticks; never rescale to straddle')
    selected={}
    for arm in ('a','b'):
        found=[m for m in metadata if m['abstraction_arm']==arm and m['seed']==seed and m['iterations']==endpoint and bool(m['mixture_members'])==mixture]
        if len(found)!=1:raise ValueError('Exactly one matching A/B checkpoint or mixture required')
        selected[arm.upper()]=names.index(found[0]['arm'])
    selected.update(Teacher=names.index('teacher'),fold=names.index('constant_fold'))
    records=[]
    for stratum in document['paired_deck_clusters']:
        if len(stratum['cluster_indices'])!=len(stratum['terminal_outcomes']):
            raise ValueError('Cluster payload mismatch')
        street_masks=stratum.get('teacher_street_masks')
        live_masks=stratum.get('teacher_live_masks')
        for cluster_offset,(index,cases) in enumerate(zip(stratum['cluster_indices'],stratum['terminal_outcomes'])):
            cluster=f"{inputs['phase']}/{stratum['source']}/{stratum['style']}/{index}"
            for case_id,values in enumerate(cases):
                if len(values)!=len(names):raise ValueError('Raw outcome arm axis mismatch')
                for policy,axis in selected.items():
                    records.append({'seed':seed,'cluster_id':cluster,'case_id':case_id,'seat':case_id%8,
                        'source':stratum['source'],'style':stratum['style'],'street':'all',
                        'teacher_street_mask':street_masks[cluster_offset][case_id] if street_masks is not None else 0,
                        'teacher_live_mask':live_masks[cluster_offset][case_id] if live_masks is not None else 0,
                        'policy':policy,'payoff_bb':values[axis]/200})
    return records


def probe_description(document):
    counts={str(street):collections.Counter() for street in range(4)}
    dimensions={name:collections.Counter() for name in ('position','live','hand_class','board_structure','spr_bin','legal_menu','history_length')}
    clusters=collections.defaultdict(set)
    for row in document['probes']:
        context=row['context'];street=context['street'];cluster=row['cluster_id']
        counts[str(street)]['decisions']+=1;clusters[street].add(cluster)
        for name in ('position','live','hand_class'):dimensions[name][str(context[name])]+=1
        dimensions['board_structure'][str(row['key_b']['public_board'])]+=1
        dimensions['spr_bin'][str(sum(context['spr']>=cut for cut in (1,3,10,30,100)))]+=1
        dimensions['legal_menu'][','.join(str(a['id']) for a in row['menu'])]+=1
        dimensions['history_length'][str(len(row['evaluation_only']['actions']))]+=1
    return {'counts':{k:dict(v,independent_clusters=len(clusters[int(k)])) for k,v in counts.items()},
        'dimensions':{k:dict(v) for k,v in dimensions.items()},'decisions':len(document['probes']),
        'scope':'frozen nonlearned on-menu generator; not a real-player distribution'}


def verify_probe_states(document):
    """Supplemental exact public-context audit, no model values or tuning."""
    import math
    from verification.compact_pilot.aliasing import _replay
    counts=collections.Counter()
    if 'profile' in document and document['profile']['bb']!=200:
        raise ValueError('Probe original BB must equal200ticks')
    for index,row in enumerate(document['probes']):
        state,_=_replay(row);context=row['context']
        expected={'pot':sum(state.total),'to_call':state.to_call(),'stacks':state.stacks,
                  'live':len(state.live),'position':(state.actor+8-state.button)%8}
        for field,value in expected.items():
            if context[field]!=value:raise ValueError(f'Probe{index} public {field} mismatch')
        if 'spr' in context and not math.isclose(context['spr'],state.stacks[state.actor]/max(1,sum(state.total)),rel_tol=1e-12,abs_tol=1e-12):
            raise ValueError(f'Probe{index} SPR mismatch')
        if 'key_a' in row and 'key_b' in row:
            a,b=row['key_a'],row['key_b']
            if any(a[field]!=b[field] for field in ('history','geometry','actions','street','position')):
                raise ValueError('A/B changed a non-treatment key component')
            live=sum(1<<((seat+8-state.button)%8) for seat in state.live)
            allin=sum(1<<((seat+8-state.button)%8) for seat in state.live if state.stacks[seat]==0)
            if a['geometry']&65535 != live|(allin<<8):raise ValueError('Public live/allin key masks disagree')
            if a['actions']!=sum(1<<action['id'] for action in state.menu()):raise ValueError('Abstract legal mask disagrees')
        counts[state.street]+=1
    return {'exact_context_matches':sum(counts.values()),'mismatches':0,'by_street':dict(counts),
            'scope':'Independent replay matches visible cards/board,actor,street,concrete menu,pot,call,stacks,live masks,position and A/B unchanged key fields; not exhaustive proof of every state'}


def combine_evaluations(paths, *, endpoint, mixture=True):
    records=[];inputs=[]
    for path in paths:
        document=read(path)
        seeds={m['seed'] for m in document['inputs']['checkpoints']}
        if len(seeds)!=1:raise ValueError('Evaluation file must contain one paired training seed')
        records.extend(evaluation_records(document,seeds.pop(),endpoint,mixture=mixture))
        inputs.append(identity(path))
    result=summarize_records(records)
    result.update(inputs=inputs,endpoint=endpoint,mixture=mixture)
    return result


def judge(*, coverage, alias_status, statistics, formal_complete, correctness=True):
    failed=[];unknown=[]
    if not correctness:failed.append('correctness')
    if not coverage['B_all_three_seeds_three_streets_pass']:failed.append('coverage')
    if alias_status=='SERIOUS_CONDITIONAL_ALIASING':failed.append('aliasing')
    elif alias_status!='CONDITIONAL_GATE_NOT_TRIGGERED':unknown.append('aliasing_reference_support')
    if statistics is None:unknown.append('independent_returns')
    else:
        from statistics import NormalDist
        primary=statistics['pooled']['B-A']
        if primary['ci95_bb100'][1] is not None and primary['ci95_bb100'][1]<25:
            failed.append('practical_gain_excluded')
        if not statistics['statistical_gate']:unknown.append('three_seed_return_gate')
        fold=statistics['pooled'].get('B-fold')
        if fold and fold['ci95_bb100'][1] is not None and fold['ci95_bb100'][1]<0:
            failed.append('reliably_worse_than_fold')
        risks=statistics.get('per_seed_tail_metrics',{'pooled':statistics['tail_metrics']})
        for seed,values in risks.items():
            for metric,limit in [('cvar10_bb',5),('worst10_mean_bb',5),('worst_hand_bb',25)]:
                if values['B'][metric]<values['A'][metric]-limit:failed.append('tail_'+str(seed)+'_'+metric)
        z=NormalDist().inv_cdf(1-.05/6)
        for source,values in statistics['cohorts']['source'].items():
            result=values['B-A'];se=result['standard_error_bb100']
            if se is not None and result['estimate_bb100']+z*se < -25:
                failed.append('source_regression_'+source)
    if not formal_complete:unknown.append('formal_evaluation_not_complete')
    status='FAIL' if failed else 'INCONCLUSIVE' if unknown else 'PASS'
    return {'status':status,'failed_gates':failed,'unknown_gates':unknown,
            'teacher_promotion_allowed':False,'next_training_authorized':False,
            'scope':'Current frozen compact representation pilot only; no human strength or algorithm-family impossibility claim'}


def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest='operation',required=True)
    cov=sub.add_parser('coverage');cov.add_argument('--input',required=True);cov.add_argument('--output',required=True)
    alias=sub.add_parser('alias');alias.add_argument('--input',required=True);alias.add_argument('--output',required=True)
    alias.add_argument('--max-seconds',type=float,default=600);alias.add_argument('--structural-only',action='store_true')
    alias.add_argument('--max-ev-groups',type=int,default=10)
    desc=sub.add_parser('describe-probes');desc.add_argument('--input',required=True);desc.add_argument('--output',required=True)
    verify=sub.add_parser('verify-probes');verify.add_argument('--input',required=True);verify.add_argument('--output',required=True)
    summary=sub.add_parser('summarize');summary.add_argument('--inputs',nargs='+',required=True);summary.add_argument('--output',required=True)
    summary.add_argument('--endpoint',type=int,required=True);summary.add_argument('--single-snapshot',action='store_true')
    args=parser.parse_args()
    if args.operation=='coverage':value=coverage_summary(read(args.input))
    elif args.operation=='verify-probes':value=verify_probe_states(read(args.input))
    elif args.operation=='describe-probes':value=probe_description(read(args.input))
    elif args.operation=='summarize':value=combine_evaluations(args.inputs,endpoint=args.endpoint,mixture=not args.single_snapshot)
    else:
        from verification.compact_pilot.aliasing import audit_probes
        deadline=time.monotonic()+args.max_seconds
        def guard():
            if time.monotonic()>deadline:raise RuntimeError('Alias audit frozen phase deadline reached')
        value=audit_probes(read(args.input),evaluate=not args.structural_only,guard=guard,max_ev_groups=args.max_ev_groups)
    value['analysis_created_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
    write_frozen(args.output,value)
    print(json.dumps({'output':args.output,'operation':args.operation},ensure_ascii=False))


if __name__=='__main__':main()
