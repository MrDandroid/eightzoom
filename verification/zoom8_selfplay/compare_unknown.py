"""Read-only native fallback intervention: fold_free_check minus uniform.

Usage: python -m verification.zoom8_selfplay.compare_unknown UNIFORM.jsonl FOLD.jsonl OUT.json
No models, sidecars, trace files or opponent implementations are loaded.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from .score import FIELDS, interval, native_statistics

BASELINES={'uniform','fold_free_check'}
VECTORS=('hero_decisions_by_street','matched_by_street','missing_by_street',
         'shape_mismatch_by_street','empty_export_weights_by_street')
ALLOWED_PROTOCOL_DIFFERENCES={'unknown_policy','missing_policy','trace_output','trace_clusters'}
SOURCES={'MATCHED_EXPORT_WEIGHT','KEY_MISSING','EMPTY_EXPORT_WEIGHT',
         'NONPOSITIVE_NONZERO_EXPORT_WEIGHT','BASELINE_UNIFORM','BASELINE_FOLD_FREE_CHECK'}


def require(ok,message):
    if not ok:raise ValueError(message)


def vector(value,n,label):
    require(isinstance(value,list)and len(value)==n and all(type(x)is int and x>=0 for x in value),f'invalid {label}')


def read_native(path):
    """Strict native outcome loader with bounded per-line JSON scratch and dense arrays."""
    protocol=None;summaries={};integrity={};fingerprints={};arrays={};seen={};totals={};rakes=collections.Counter()
    digest=hashlib.sha256()
    with Path(path).open('rb')as stream:
        for line_no,raw in enumerate(stream,1):
            digest.update(raw);row=json.loads(raw);kind=row['type']
            if kind=='protocol':
                require(protocol is None and line_no==1,'one leading protocol required')
                protocol=row
                require(row['version']=='zoom8-independent-synthetic-v1','unsupported native version')
                require(row['fields']==3 and row['hero_rotations']==8 and row['original_bb_ticks']==200,'invalid field/rotation/BB protocol')
                n=row['clusters_per_field'];require(type(n)is int and n>1,'at least two clusters required')
                require(row.get('unknown_policy','uniform')in ('uniform','fold_free_check'),'invalid unknown policy')
                models=row['models'];hashes=row.get('model_sha256',{})
                require(models and all(isinstance(a,str)for a in models)and len(set(models))==len(models),'invalid model labels')
                require(set(models)==set(hashes)and all(re.fullmatch('[0-9a-f]{64}',s)for s in hashes.values()),'models require complete SHA binding')
                arms=set(models)|BASELINES;require(not set(models)&BASELINES,'baseline cannot be model')
                for arm in arms:
                    arrays[arm]=np.empty((3,n,8),dtype=float)
                    seen[arm]=np.zeros((3,n),dtype=bool)
                    totals[arm]=np.zeros((5,3,4),dtype=np.int64)
                    if arm in BASELINES:fingerprints[arm]=np.empty((3,n),dtype='S32')
                continue
            require(protocol is not None,'record before protocol')
            arm=row.get('arm');require(arm in arrays,'unknown arm')
            if kind=='cluster':
                require(row['field']in FIELDS,'invalid field')
                f=FIELDS.index(row['field']);c=row['cluster']
                require(type(c)is int and 0<=c<n and not seen[arm][f,c],'duplicate/invalid cluster')
                seen[arm][f,c]=True
                require(row['complete_hands']==8 and row['illegal_count']==0 and row['conservation_failures']==0,'incomplete/illegal/nonconserving cluster')
                ticks=row['returns_ticks'];require(isinstance(ticks,list)and len(ticks)==8 and all(type(x)is int for x in ticks),'invalid returns')
                vector(row['rake_ticks'],8,'rake')
                arrays[arm][f,c]=np.asarray(ticks)/200
                require(len(row['returns_original_bb'])==8 and np.allclose(arrays[arm][f,c],row['returns_original_bb'],rtol=0,atol=1e-10),'BB conversion mismatch')
                rakes[arm]+=sum(row['rake_ticks'])
                for i,key in enumerate(VECTORS):
                    vector(row[key],4,key);totals[arm][i,f]+=row[key]
                require(not any(row['shape_mismatch_by_street']),'shape mismatch is fatal')
                if arm in BASELINES:
                    payload=[ticks,row['rake_ticks'],*[row[k]for k in VECTORS],row['complete_hands'],row['illegal_count'],row['conservation_failures']]
                    fingerprints[arm][f,c]=hashlib.sha256(json.dumps(payload,separators=(',',':')).encode()).digest()
            elif kind=='summary':
                require(arm not in summaries,'duplicate summary');summaries[arm]=row
            elif kind=='model_integrity':
                require(arm in hashes and arm not in integrity,'unexpected/duplicate model integrity')
                require(row['sha256']==hashes[arm]and row['unchanged_after_evaluation']is True,'model integrity/hash mismatch')
                integrity[arm]=row
            elif kind!='source_query':raise ValueError(f'unsupported record {kind}')
    require(protocol is not None,'empty native input')
    require(set(integrity)==set(hashes),'incomplete model integrity')
    require(set(summaries)==set(arrays)and all(v.all()for v in seen.values()),'missing summary/clusters')
    action_rows={}
    for arm,summary in summaries.items():
        require(summary['complete_hands']==24*n and summary['total_rake_ticks']==rakes[arm],'summary hands/rake mismatch')
        require(summary['illegal_count']==0 and summary['conservation_failures']==0 and summary.get('accepted',True)is True,'summary integrity failure')
        for i,key in enumerate(VECTORS):require(summary[key]==totals[arm][i].sum(axis=0).tolist(),'diagnostic summary mismatch')
        require(not any(summary['shape_mismatch_by_street']),'shape summary failure')
        require(summary['unknown_policy']==protocol.get('unknown_policy','uniform')and summary['unknown_policy_applies']==(arm not in BASELINES),'runtime policy summary mismatch')
        require(summary['action_count_categories']==['fold','checkcall','raise','allin'],'invalid action categories')
        aggregate=np.zeros((3,4),dtype=np.int64);source_counts=collections.defaultdict(lambda:np.zeros((3,4),dtype=np.int64));actions={}
        for row in summary['source_actions']:
            f,s,source=row['field_id'],row['street'],row['source']
            require(type(f)is int and 0<=f<3 and type(s)is int and 0<=s<4 and row['field']==FIELDS[f]and source in SOURCES,'invalid source_actions coordinates')
            key=(f,s,source);require(key not in actions,'duplicate source_actions row')
            vector(row['actions'],4,'source actions');require(sum(row['actions'])==row['decisions'],'source_actions decisions mismatch')
            actions[key]=row['actions'];aggregate[f,s]+=row['decisions'];source_counts[source][f,s]+=row['decisions']
        require(np.array_equal(aggregate,totals[arm][0]),'source_actions incomplete decision mass')
        if arm in BASELINES:
            expected='BASELINE_UNIFORM'if arm=='uniform'else'BASELINE_FOLD_FREE_CHECK'
            require(set(source_counts)<={expected},'baseline has model source')
        else:
            require(not set(source_counts)&{'BASELINE_UNIFORM','BASELINE_FOLD_FREE_CHECK'},'model has baseline source')
            matched=sum((source_counts[k]for k in ('MATCHED_EXPORT_WEIGHT','EMPTY_EXPORT_WEIGHT','NONPOSITIVE_NONZERO_EXPORT_WEIGHT')),np.zeros((3,4),dtype=np.int64))
            require(np.array_equal(matched,totals[arm][1])and np.array_equal(source_counts['KEY_MISSING'],totals[arm][2]),'source_actions/lookup counts disagree')
            require(np.array_equal(source_counts['EMPTY_EXPORT_WEIGHT']+source_counts['NONPOSITIVE_NONZERO_EXPORT_WEIGHT'],totals[arm][4]),'empty source count mismatch')
        action_rows[arm]=actions
    return dict(protocol=protocol,arrays=arrays,summaries=summaries,baseline_fingerprints=fingerprints,
                actions=action_rows,integrity=integrity,input_sha256=digest.hexdigest(),input=str(path))


def action_report(dataset,members):
    grouped=collections.defaultdict(lambda:np.zeros(4,dtype=np.int64))
    for arm in members:
        for key,counts in dataset['actions'][arm].items():grouped[key]+=counts
    return [dict(field=FIELDS[f],street=s,source=source,actions=v.tolist(),decisions=int(v.sum()),
                 expected_actions_per_selected_seed=(v/len(members)).tolist(),
                 proportions=(v/v.sum()).tolist()if v.sum()else[0]*4)
            for (f,s,source),v in sorted(grouped.items())]


def compare_unknown(uniform_path,fold_path):
    uniform=read_native(uniform_path);fold=read_native(fold_path)
    require(uniform['protocol'].get('unknown_policy','uniform')=='uniform'and fold['protocol'].get('unknown_policy')=='fold_free_check','expected uniform input then fold_free_check input')
    core=lambda p:{k:v for k,v in p.items()if k not in ALLOWED_PROTOCOL_DIFFERENCES}
    require(core(uniform['protocol'])==core(fold['protocol']),'protocol mismatch outside allowed intervention/trace metadata')
    for arm in BASELINES:
        require(np.array_equal(uniform['baseline_fingerprints'][arm],fold['baseline_fingerprints'][arm]),f'baseline cluster mismatch: {arm}')
        require(uniform['actions'][arm]==fold['actions'][arm],f'baseline source_actions mismatch: {arm}')
    stats={name:native_statistics(data['arrays'])for name,data in (('uniform',uniform),('fold_free_check',fold))}
    differences=native_statistics({a:fold['arrays'][a]-uniform['arrays'][a]for a in uniform['arrays']})
    comparisons={}
    for arm,result in differences['policies'].items():
        if arm in BASELINES:continue
        members=stats['uniform']['seed_mixtures'].get(arm,{}).get('members',[arm])
        comparisons[arm]={k:v for k,v in result.items()if k!='tails'}
        comparisons[arm]['marginal_tails']={name:stats[name]['policies'][arm]['tails']for name in stats}
        comparisons[arm]['source_actions']={name:action_report(data,members)for name,data in (('uniform',uniform),('fold_free_check',fold))}
    return dict(format='zoom8-native-unknown-comparison-v1',direction='unknown=fold_free_check minus unknown=uniform',
        independent_deal_clusters=uniform['protocol']['clusters_per_field'],comparisons=comparisons,
        seed_mixtures=stats['uniform']['seed_mixtures'],interval_method=differences['interval_method'],
        input_sha256={'uniform':uniform['input_sha256'],'fold_free_check':fold['input_sha256']},
        protocols={name:data['protocol']for name,data in (('uniform',uniform),('fold_free_check',fold))},
        validation=dict(bound_models=len(uniform['integrity']),baseline_cluster_rows=6*uniform['protocol']['clusters_per_field'],illegal=0,conservation_failures=0,shape_mismatches=0),
        runtime_statistics=stats,
        limitations=['Only unknown-state runtime fallback is intervened on; improvement is not learned-policy improvement or promotion evidence.',
            'Source counts/actions are trajectory-dependent operational outcomes, not coverage on a common state probe or causal per-source payoff contributions.',
            'Action categories are mutually exclusive; allin includes all-in calls and raises. Mixture pooled counts describe equal seed selection; no independent seed replication is claimed.',
            'Tail reports concatenate actual member-policy hand marginals. A tail of paired differences is deliberately omitted.',
            'Recorded model hash/integrity bindings are checked, but raw models/sidecars are not opened or reaudited.'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('uniform');parser.add_argument('fold');parser.add_argument('output')
    args=parser.parse_args();result=compare_unknown(args.uniform,args.fold)
    with Path(args.output).open('x',encoding='utf-8')as stream:json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(dict(output=args.output,validation=result['validation'],comparisons={a:v['overall']for a,v in result['comparisons'].items()})))


if __name__=='__main__':main()
