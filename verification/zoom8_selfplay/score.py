"""Independent paired-cluster scoring of development outcomes and raw-policy provenance."""
import collections
import json
import math
import hashlib
import struct
import re
from pathlib import Path
import numpy as np
from .jobs import save

FIELDS = ['rank_price_tree','categorical_spend_budget','synthetic_stochastic_lag']

RECORD = np.dtype([('key','<u8'),('offset','<u8'),('n','u1'),('avg','u1')])

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def read_state(path):
    """Validate every row with bounded scratch space, independently of Rust Store."""
    path=Path(path)
    with path.open('rb') as f:magic,n,slots=struct.unpack('<8sQQ',f.read(24))
    assert magic==b'PLBP4\0\0\0' and path.stat().st_size==24+18*n+4*slots
    records=np.memmap(path,mode='r',offset=24,shape=(n,),dtype=RECORD)
    arena=np.memmap(path,mode='r',offset=24+18*n,shape=(slots,),dtype='<i4')
    total=0
    for start in range(0,n,250000):
        r=records[start:start+250000]
        assert np.all((r['n']>0)&(r['n']<=24)&(r['avg']<=1))
        width=r['n'].astype('u8')*(1+r['avg'].astype('u8'))
        assert np.all(r['offset']<=slots) and np.all(width<=slots-r['offset'])
        total+=int(width.sum(dtype='u8'))
    assert total==slots
    return records,arena

def read_snapshots(path):
    path=Path(path)
    if not path.exists():return [],None
    with path.open('rb') as f:
        magic,k=struct.unpack('<8sQ',f.read(16));assert magic==b'PLSA1\0\0\0'
        coverage=list(struct.unpack('<'+'Q'*k,f.read(k*8)));n,=struct.unpack('<Q',f.read(8))
    assert path.stat().st_size==24+8*k+2*n
    assert all(a<=b for a,b in zip(coverage,coverage[1:])) and (not coverage or coverage[-1]<=n)
    return coverage,np.memmap(path,mode='r',offset=24+8*k,shape=(n,),dtype='<u2')

def interval(values, z=1.96):
    values=np.asarray(values,dtype=float)
    mean=float(values.mean()*100)
    se=float(values.std(ddof=1)*100/math.sqrt(len(values)))
    return dict(net_bb100=mean,ci95=[mean-z*se,mean+z*se],se_bb100=se,independent_deal_clusters=len(values))

def tails(values):
    values=np.sort(np.asarray(values).ravel())
    mass=len(values)*.1
    whole=int(mass)
    amount=float(values[:whole].sum())+(mass-whole)*float(values[min(whole,len(values)-1)])
    return dict(cvar10_bb=amount/mass,worst10_mean_bb=float(values[:math.ceil(mass)].mean()),worst_hand_bb=float(values[0]))


def native_statistics(arrays):
    """Pure outcome statistics; no opponent implementation or bridge dependency."""
    grouped=collections.defaultdict(dict);by_seed=collections.defaultdict(dict)
    for arm in arrays:
        match=re.search(r'(?:^|/)seed-(\d+)/(policy|average(?:-base|-dense)?)-(\d+)\.bin$',arm.replace('\\','/'))
        if match:
            seed,mode,iteration=int(match[1]),match[2],int(match[3])
            assert seed not in grouped[(mode,iteration)]
            grouped[(mode,iteration)][seed]=arm
            by_seed[(mode,seed)][iteration]=arm
    mixtures={f'equal_seed_mixture:{mode}-{iteration}':sorted(members.values())
              for (mode,iteration),members in sorted(grouped.items()) if len(members)>1}
    values=dict(arrays)
    for name,members in mixtures.items():values[name]=np.mean([arrays[a]for a in members],axis=0)
    def report(v):
        return dict(overall=interval(v.mean(axis=(0,2))),
            by_source={field:interval(v[i].mean(axis=1))for i,field in enumerate(FIELDS)},
            by_position=[interval(v[:,:,s].mean(axis=0))for s in range(8)])
    policies={a:dict(report(v),tails=tails(np.concatenate([arrays[m].ravel()for m in mixtures[a]]) if a in mixtures else v))
              for a,v in values.items()}
    early=[(f'seed-{seed}:{mode}-{max(g)} minus {mode}-{min(g)}',g[max(g)],g[min(g)])
           for (mode,seed),g in sorted(by_seed.items()) if len(g)>1]
    adjacent=[]
    for (mode,seed),g in sorted(by_seed.items()):
        points=sorted(g)
        for first,last in zip(points,points[1:]):
            adjacent.append((f'seed-{seed}:{mode}-{last} minus {mode}-{first}',g[last],g[first]))
    for mode in sorted({mode for mode,_ in grouped}):
        points=sorted(i for (m,i),g in grouped.items()if m==mode and len(g)>1)
        if len(points)>1 and set(grouped[(mode,points[0])])==set(grouped[(mode,points[-1])]):
            early.append((f'equal_seed_mixture:{mode}-{points[-1]} minus {mode}-{points[0]}',
                          f'equal_seed_mixture:{mode}-{points[-1]}',f'equal_seed_mixture:{mode}-{points[0]}'))
        for first,last in zip(points,points[1:]):
            if set(grouped[(mode,first)])==set(grouped[(mode,last)]):
                adjacent.append((f'equal_seed_mixture:{mode}-{last} minus {mode}-{first}',
                    f'equal_seed_mixture:{mode}-{last}',f'equal_seed_mixture:{mode}-{first}'))
    density=[];unmatched=[]
    for iteration in sorted({i for mode,i in grouped if mode in ('average-base','average-dense')}):
        base=grouped.get(('average-base',iteration),{});dense=grouped.get(('average-dense',iteration),{})
        for seed in sorted(set(base)&set(dense)):
            density.append((f'seed-{seed}:average-dense-{iteration} minus average-base-{iteration}',dense[seed],base[seed]))
        if set(base)==set(dense)and len(base)>1:
            density.append((f'equal_seed_mixture:average-dense-{iteration} minus average-base-{iteration}',
                            f'equal_seed_mixture:average-dense-{iteration}',f'equal_seed_mixture:average-base-{iteration}'))
        elif set(base)!=set(dense):unmatched.append(dict(iteration=iteration,base_seeds=sorted(base),dense_seeds=sorted(dense)))
    def contrast(item):
        name,left,right=item
        return dict(name=name,left=left,right=right,**report(values[left]-values[right]),
            tails=dict(left=policies[left]['tails'],right=policies[right]['tails'],
                scope='Separate marginal tails, not the tail of a return-difference wallet.'))
    return dict(policies=policies,early_late=[contrast(x)for x in early],adjacent_learning_steps=[contrast(x)for x in adjacent],
        averaging_density_comparisons=[contrast(x)for x in density],averaging_density_unmatched_seed_groups=unmatched,
        seed_mixtures={name:dict(members=members,weights=[1/len(members)]*len(members),
            interpretation='Expected return from randomly choosing one seed policy per Hero hand; seeds share the same decks and are not independent observations.',
            tails='Concatenated actual member hand marginals, never averaged wallets.')for name,members in mixtures.items()},
        interval_method='Nominal normal 95% interval, mean +/- 1.96 cluster SE; complete deck cluster is the unit across all fields, seats and seeds. No sequential or multiplicity correction.',
        mode_scope='Filename modes only; separate sidecar/raw audit establishes export semantics.',
        reference_scope='Native outcomes only; no Teacher strategy, bridge or Teacher-based gate is required. Historical reference comparisons are not rewritten or promoted.')

def mix_keys(history,bucket):
    with np.errstate(over='ignore'):
        key=np.asarray(history,dtype='u8') ^ ((np.asarray(bucket,dtype='u8')+np.uint64(1))*np.uint64(0x9E3779B97F4A7C15))
        key=(key^(key>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
        key=(key^(key>>np.uint64(27)))*np.uint64(0x94D049BB133111EB)
        return (key^(key>>np.uint64(31)))|np.uint64(1)

def provenance(arm,queries,expected_policy_sha256=None,unknown_policy='uniform'):
    assert unknown_policy in ('uniform','fold_free_check')
    policy=Path(arm)
    if not policy.exists()or not queries:return dict(status='not_model_or_no_queries')
    sidecar=Path(str(policy)+'.export.json')
    metadata=json.loads(sidecar.read_text()) if sidecar.exists() else None
    if metadata:
        checkpoint=Path(metadata['source'])
        mode=metadata['mode']
        assert mode in ('upstream_average_or_current','average_or_uniform')
        assert metadata['policy_sha256']==digest(policy)
        if expected_policy_sha256:assert metadata['policy_sha256']==expected_policy_sha256
    else:
        iteration=int(policy.stem.split('-')[-1])
        checkpoint=policy.parent/f'checkpoint-{iteration}'
        mode='upstream_average_or_current'
        if expected_policy_sha256:assert digest(policy)==expected_policy_sha256
    committed=json.loads((checkpoint/'complete.json').read_text())
    assert digest(checkpoint/'blueprint.bin')==committed['checkpoint_sha256']
    if committed.get('snapshot_sha256'):
        assert digest(checkpoint/'snapshots.sum')==committed['snapshot_sha256']
    else:assert not (checkpoint/'snapshots.sum').exists()
    if metadata:
        assert metadata['checkpoint_sha256']==committed['checkpoint_sha256']
        assert metadata['snapshot_sha256']==committed.get('snapshot_sha256')
    records,arena=read_state(checkpoint/'blueprint.bin')
    coverage,sums=read_snapshots(checkpoint/'snapshots.sum')
    keys=mix_keys([r['history']for r in queries],[r['bucket']for r in queries])
    order=np.argsort(keys);wanted=keys[order]
    found=np.full(len(queries),-1,dtype='i8')
    for start in range(0,len(records),250000):
        block=records[start:start+250000]
        positions=np.searchsorted(wanted,block['key'])
        valid=positions<len(wanted)
        valid &= wanted[np.minimum(positions,len(wanted)-1)]==block['key']
        for row,pos in zip(np.flatnonzero(valid),positions[valid]):
            # The same key can be queried in multiple fields.
            end=int(np.searchsorted(wanted,wanted[pos],side='right'))
            found[order[pos:end]]=start+row
    by_group=collections.defaultdict(collections.Counter)
    runtime_fallback=collections.defaultdict(collections.Counter)
    for q,index in zip(queries,found):
        c=by_group[(q.get('field','pooled'),q['street'])]
        n=q['count'];c['queries']+=n
        if index<0:
            c['KEY_MISSING']+=n
            runtime_fallback[(q.get('field','pooled'),q['street'])]['KEY_MISSING']+=n
            continue
        r=records[index];off=int(r['offset']);size=int(r['n'])
        if size!=q['n_actions']:c['SHAPE_MISMATCH']+=n;continue
        if r['avg']:
            mass=int(arena[off+size:off+2*size].sum(dtype='i8'))
        else:
            mass=int(sums[off:off+size].sum(dtype='u8'))if sums is not None and off<len(sums)else 0
        if mass>0:c['AVERAGE_BLUEPRINT']+=n
        elif mode=='average_or_uniform':
            label='AVERAGE_EMPTY_FOLD_FREE_CHECK'if unknown_policy=='fold_free_check'else'AVERAGE_EMPTY_UNIFORM'
            c[label]+=n
            runtime_fallback[(q.get('field','pooled'),q['street'])]['EMPTY_EXPORT_WEIGHT']+=n
        elif np.maximum(arena[off:off+size],0).sum(dtype='i8')>0:c['AVERAGE_EMPTY_CURRENT']+=n
        else:c['AVERAGE_EMPTY_UNIFORM']+=n
    return dict(checkpoint=str(checkpoint),export_mode=mode,checkpoint_hashes_verified=True,
        evaluation_export_hash_bound=expected_policy_sha256 is not None,
        legacy_hash_limitation=None if expected_policy_sha256 else 'Older development evaluator did not record model SHA256; current raw-checkpoint integrity verified, historical query-file binding unavailable.',
        groups=[dict(field=f,street=s,counts=dict(c))for(f,s),c in by_group.items()],
        runtime_unknown_policy=unknown_policy,
        runtime_fallback_groups=[dict(field=f,street=s,counts=dict(c),decisions=sum(c.values()))for(f,s),c in runtime_fallback.items()],
        runtime_scope='KEY_MISSING uses the runtime unknown policy. Empty raw averages in average_or_uniform exports produce empty weights and use it too. Upstream average_or_current exports contain positive probabilities, including uniform; raw-average emptiness alone does not activate runtime fold fallback.',
        scope='Matched against original complete raw index; exported positive probabilities alone do not prove an average weight exists.')

def main(input_file,output,summary_only=False):
    rows=collections.defaultdict(dict);summaries={};protocol=None;integrity={}
    with Path(input_file).open(encoding='utf-8')as f:
        for line in f:
            r=json.loads(line)
            if r['type']=='protocol':protocol=r
            elif r['type']=='cluster':
                key=(r['field'],r['cluster']);assert key not in rows[r['arm']]
                rows[r['arm']][key]=r['returns_original_bb']
            elif r['type']=='summary':summaries[r['arm']]=r
            elif r['type']=='model_integrity':
                assert r['arm']not in integrity
                integrity[r['arm']]=r
    n=protocol['clusters_per_field'];arrays={}
    for arm,v in rows.items():
        assert len(v)==3*n
        arrays[arm]=np.array([[v[(field,i)]for i in range(n)]for field in FIELDS])
    result=dict(protocol=protocol,phase='development_only',policies={},comparisons={},raw_summaries=summaries,
        independent_clusters=n,unit='originalBB; BB=200ticks',human_strength_evidence=False)
    result.update(native_statistics(arrays))
    for left in arrays:
        if left in ('uniform','fold_free_check'):continue
        for right in arrays:
            if right==left:continue
            d=arrays[left]-arrays[right]
            result['comparisons'][left+' minus '+right]=dict(overall=interval(d.mean(axis=(0,2))),
                by_source={field:interval(d[i].mean(axis=1))for i,field in enumerate(FIELDS)})
    model_hashes=dict(protocol.get('model_sha256',{}))
    model_hashes.update({str(r['path']):r['sha256']for r in protocol.get('models',[])if isinstance(r,dict)})
    if summary_only:
        models={str(r['path'])if isinstance(r,dict)else r for r in protocol['models']}
        assert set(model_hashes)==models and 'model_sha256'in protocol
        assert all(re.fullmatch('[0-9a-f]{64}',v)for v in model_hashes.values())
    if protocol.get('model_sha256'):
        assert set(integrity)==set(model_hashes)
        assert all(r['unchanged_after_evaluation']and r['sha256']==model_hashes[a]for a,r in integrity.items())
    result['evaluation_model_integrity']=integrity
    if summary_only:
        result['policy_provenance']={}
        result['raw_provenance_audit']=dict(repeated=False,scope='Summary-only: native protocol/model_integrity binding validated; raw model/checkpoint/snapshot/sidecar audit not repeated and no model opened.')
        save(output,result)
        print(json.dumps(dict(scored=str(output),summary_only=True,policies={a:r['overall']for a,r in result['policies'].items()})))
        return result
    current=None;queries=[];sources={}
    with Path(input_file).open(encoding='utf-8')as f:
        for line in f:
            r=json.loads(line)
            if r['type']=='source_query':
                if current is not None and current!=r['arm']:
                    sources[current]=provenance(current,queries,model_hashes.get(current),protocol.get('unknown_policy','uniform'));queries=[]
                current=r['arm'];queries.append(r)
            elif r['type']=='summary'and current==r['arm']:
                sources[current]=provenance(current,queries,model_hashes.get(current),protocol.get('unknown_policy','uniform'));current=None;queries=[]
    if current is not None:sources[current]=provenance(current,queries,model_hashes.get(current),protocol.get('unknown_policy','uniform'))
    result['policy_provenance']=sources
    result['raw_provenance_audit']=dict(repeated=True,scope='Per-query raw provenance scanning enabled; see policy_provenance for actual audited sources.')
    save(output,result)
    print(json.dumps(dict(scored=str(output),policies={a:r['overall']for a,r in result['policies'].items()})))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_file');parser.add_argument('output')
    parser.add_argument('--summary-only',action='store_true')
    args=parser.parse_args()
    main(args.input_file,args.output,args.summary_only)
