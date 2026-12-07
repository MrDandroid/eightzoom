from pathlib import Path
import gzip, json,sys
import numpy as np
out=Path(__file__).resolve().parents[1]
proto=json.loads((out/'protocol.json').read_bytes())['frozen']
def interv(x):
    e=float(x.mean()); rad=1.959963984540054*float(x.std(ddof=1))/len(x)**.5
    return dict(value=e,ci95=[e-rad,e+rad])
for block in sys.argv[1:]:
    folder=out/'price'/block
    n=proto[block]['n']
    arms=['LL_original','LC_original','LL_actual','LC_actual']
    group=[]
    counts={}
    for s in proto['seeds']:
        p=folder/f'seed-{s}.jsonl.gz'
        tick=np.empty((4,n,3,8),dtype=np.int32)
        rake=np.empty((2,n,3,8),dtype=np.int32)
        seen=np.zeros((4,n,3),dtype=bool)
        ss={}
        with gzip.open(p,'rb') as f:
            head=json.loads(next(f))
            assert head['deck_seed']==proto[block]['deck'] and head['configuration']['seed']==s
            for line in f:
                if b'"type":"cluster"' in line:
                    r=json.loads(line)
                    a=arms.index(r['arm']); i=r['cluster']; k=proto['fields'].index(r['field'])
                    assert not seen[a,i,k] and r['conservation_failures']==r['illegal_count']==0
                    tick[a,i,k]=r['returns_ticks']
                    if a<2:rake[a,i,k]=r['rake_ticks']
                    seen[a,i,k]=True
                elif b'"type":"summary"' in line:
                    r=json.loads(line);ss[r['arm']]=r['price_counts'];assert r['accepted'] and r['complete_hands']==n*24
        assert seen.all() and set(arms)==set(ss)
        # Check both original arms' outcomes against the independent trace used for action attribution.
        with gzip.open(out/'trace'/block/f'seed-{s}.jsonl.gz','rb') as f:
            for line in f:
                if b'"type":"cluster"' not in line: continue
                row=json.loads(line);i=row['cluster'];k=proto['fields'].index(row['field'])
                assert np.array_equal(tick[0,i,k],row['ll_ticks']) and np.array_equal(tick[1,i,k],row['lc_ticks'])
                assert np.array_equal(rake[0,i,k],row['ll_rake']) and np.array_equal(rake[1,i,k],row['lc_rake'])
        delta=(tick[[0,2]]-tick[[1,3]]).mean(axis=-1)*.5
        group.append(delta);counts[s]=ss
    bank=np.stack(group)  # seeds, two opponent variants, clusters, fields
    def pack(x):
        return {'frozen':interv(x[0]),'capped_eligible':interv(x[1]),'change_in_gap':interv(x[1]-x[0])}
    mixed=bank.mean(axis=0)
    data={'block':block,'seed_metrics':{s:pack(m.mean(axis=-1)) for s,m in zip(proto['seeds'],group)},'pooled':pack(mixed.mean(axis=-1)),
          'source':{name:pack(mixed[:,:,i]) for i,name in enumerate(proto['fields'])},'counter_fields':['paid_postflop_opponent_decisions','uncapped_exceeds_stack','pot_exceeds_eligibility','choice_changes_capped_cost_only','choice_changes_capped_cost_and_eligible_pot'],
          'counts':counts,'old_payouts_rakes_verified_hand_pairs':n*24*3}
    (folder/'price-score.json').write_text(json.dumps(data,indent=2),encoding='utf8')
    print(block,data['pooled'],flush=True)
    print('LL original path counts',np.array([c['LL_original'] for c in counts.values()]).sum(axis=(0,1)),flush=True)
