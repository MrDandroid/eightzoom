"""Independent fresh-deck audit. Reads outcomes; never loads or changes models."""
import hashlib,itertools,json,math
from pathlib import Path
import numpy as np
import os
ROOT=Path(os.environ.get("ZOOM8_AUDIT_ROOT",str(Path(__file__).resolve().parent)))
FIELDS=['rank_price_tree','categorical_spend_budget','synthetic_stochastic_lag']
SEEDS=[11,22,33]
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def ci(x):
    v=np.asarray(x,dtype=float).mean(axis=(0,1,3))/200*100
    m=float(v.mean());se=float(v.std(ddof=1)/math.sqrt(len(v)))
    return dict(net_bb100=m,ci95=[m-1.96*se,m+1.96*se],independent_deal_clusters=len(v))
def report(x):
    return dict(overall=ci(x),by_source={f:ci(x[:,j:j+1]) for j,f in enumerate(FIELDS)},
        by_seed={str(s):ci(x[i:i+1]) for i,s in enumerate(SEEDS)})
def tail(x):
    a=np.sort(np.asarray(x,dtype=float).ravel()/200);mass=len(a)/10;k=int(mass)
    return dict(cvar10_bb=float((a[:k].sum()+(mass-k)*a[k])/mass),worst10_mean_bb=float(a[:math.ceil(mass)].mean()),
        worst_hand_bb=float(a[0]),full_stack_loss_fraction=float((a==-200).mean()))
def taildiff(x,y):
    def influence(x):
        a=x.astype(float)/200;sorted_a=np.sort(a.ravel());k=len(sorted_a)/10;z=int(k);q=sorted_a[z]
        point=float((sorted_a[:z].sum()+(k-z)*q)/k);clipped=np.minimum(a,q)
        return point,(clipped-clipped.mean())/.1
    xp,xi=influence(x);yp,yi=influence(y);v=(xi-yi).mean(axis=(0,1,3));half=1.96*float(v.std(ddof=1)/math.sqrt(len(v)))
    return dict(delta_cvar10_bb=xp-yp,ci95=[xp-yp-half,xp-yp+half],limitation='asymptotic influence interval; saturated loss floor is not proof of safety')
def selftest():
    x=np.ones((3,3,8,8),np.int64)*2
    assert ci(x)['net_bb100']==1 and ci(x)['ci95']==[1,1]
    assert taildiff(x,x)['ci95']==[0,0]
    assert tail(x)['cvar10_bb']==.01
    y=np.zeros_like(x);y[:,:,0]=200
    assert ci(y)['independent_deal_clusters']==8 and ci(y)['ci95'][0]<ci(y)['ci95'][1]
def main():
    selftest();freeze=json.loads((ROOT/'replication-freeze.json').read_bytes());n=freeze['clusters'];assert n==8192 and freeze['comparison_masks']==[0,6,7]
    assert freeze['deck_seed']==202611270429
    assert digest(ROOT/'release/attribute_growth.exe')==freeze['native_executable_sha256']
    for p,h in freeze['model_hashes'].items():assert digest(p)==h
    for name in ['parent-watchdog-result.json','sentinel-watchdog-result.json']:
        receipt=json.loads((ROOT/name).read_bytes());assert receipt.get('stop') is None,receipt
    assert json.loads((ROOT/'replay-result.json').read_bytes())['status']=='REPLICATION_COMPLETE'
    x=np.empty((8,3,3,n,8),np.int64);summaries={};hashes={};illegal=settlement=routing=0
    for si,seed in enumerate(SEEDS):
        seen=set();summary={};protocol=None;integrity=None
        p=ROOT/f'seed-{seed}.jsonl'
        with p.open() as f:
            for line in f:
                row=json.loads(line);kind=row['type']
                if kind=='protocol':
                    assert protocol is None;protocol=row
                    assert row['seed']==seed and row['deck_seed']==freeze['deck_seed'] and row['clusters_per_field']==n
                    assert row['original_bb_ticks']==200 and row['fields']==FIELDS
                elif kind=='cluster':
                    a,fi,c=row['arm_mask'],FIELDS.index(row['field']),row['cluster'];key=(a,fi,c)
                    assert key not in seen and 0<=a<8 and 0<=c<n and row['complete_hands']==8;seen.add(key)
                    v=row['returns_ticks'];assert len(v)==8 and all(type(t) is int for t in v)
                    assert np.allclose(np.array(v)/200,row['returns_original_bb'],rtol=0,atol=1e-10)
                    assert all(type(t) is int and 0<=t<=2000 for t in row['rake_ticks'])
                    illegal+=row['illegal_count'];settlement+=row['conservation_failures'];x[a,si,fi,c]=v
                elif kind=='summary':
                    a=row['arm_mask'];assert a not in summary;summary[a]=row
                    routing+=int(np.array(row['uninformed_routing_action_disagreements']).sum())
                elif kind=='model_integrity':integrity=row
                else:raise AssertionError(kind)
        assert len(seen)==24*n and len(summary)==8 and protocol and integrity['unchanged_after_evaluation']
        assert not illegal and not settlement
        summaries[seed]=summary;hashes[str(p)]=digest(p)
        proof=json.loads((ROOT/f'schema-verified-{seed}.json').read_bytes())
        assert proof['passed'] and proof['historical_endpoint_test'] is False and proof['every_tick_equal'] is None
    # Independent six-order permutation allocation, not production subset formula.
    effects=np.zeros((3,3,3,n,8),dtype=float)
    for order in itertools.permutations(range(3)):
        mask=0
        for bit in order:
            nxt=mask|(1<<bit);effects[bit]+=(x[nxt]-x[mask])/6;mask=nxt
    assert np.allclose(effects.sum(axis=0),x[7]-x[0],rtol=0,atol=1e-8)
    produced=json.loads((ROOT/'factorial-analysis.json').read_bytes());contributions={}
    for i,name in enumerate(['preflop_late','old_informed_post_late','old_uninformed_post_late']):
        r=report(effects[i]);contributions[name]=r
        for k,s in [('overall',r['overall']),*r['by_source'].items()]:
            p=produced['shapley'][name]['overall'] if k=='overall' else produced['shapley'][name]['by_source'][k]
            assert abs(s['net_bb100']-p['net_bb100'])<1e-9 and np.max(np.abs(np.array(s['ci95'])-p['ci95']))<1e-9
    contrasts={}
    for label,left,right in [('1m_minus500k',7,0),('rollback_minus500k',6,0),('rollback_minus1m',6,7)]:
        d=report(x[left]-x[right]);positive=sum(v['net_bb100']>0 for v in d['by_seed'].values());adverse=[s for s,v in d['by_source'].items() if v['ci95'][1]<0]
        risk=taildiff(x[left],x[right]);failed=[]
        if right==0:
            if d['overall']['ci95'][1]<25:failed.append('practical_25BB100_excluded')
            if adverse:failed.append('significant_source_regression')
            if risk['ci95'][1]<0:failed.append('significant_tail_regression')
        d.update(positive_seeds=positive,adverse_sources=adverse,tail_difference=risk,
            promotion='FAIL' if failed else 'NOT_ADJUDICATED_REQUIRES_REMAINING_GATES',failed_gates=failed,
            fold_gate='not measured; no PASS without it',interpretation='planned diagnostic contrast, not a new trained policy')
        contrasts[label]=d
    pre=contributions['preflop_late'];hypotheses=dict(overall_positive=pre['overall']['ci95'][0]>0,categorical_negative=pre['by_source'][FIELDS[1]]['ci95'][1]<0)
    resources={name:json.loads((ROOT/name).read_bytes()) for name in ['parent-watchdog-result.json','sentinel-watchdog-result.json']}
    result=dict(passed=True,deck_seed=freeze['deck_seed'],clusters=n,training_seeds=SEEDS,complete_diagnostic_hands=3*8*3*n*8,
        scope='fresh once-only synthetic mechanism replication; conditional fixed3seeds; shared deal clusters are the only independent sampling units; no multiplicity correction',
        historical_tick_equality_test=False,original_study_verdict_unchanged='FAIL',models_unchanged=True,shapley=contributions,
        mechanism_hypotheses=hypotheses,planned_contrasts=contrasts,policies={str(a):dict(**report(x[a]),tails=tail(x[a])) for a in (0,6,7)},
        illegal_actions=illegal,settlement_errors=settlement,routing_only_action_disagreements=routing,input_sha256=hashes,
        resources=resources,no_training=True,no_teacher_change=True,no_production_policy_change=True)
    out=ROOT/'independent-replication-audit.json';payload=json.dumps(result,indent=2,allow_nan=False)+'\n'
    if out.exists():assert json.loads(out.read_bytes())==result
    else:out.write_text(payload,encoding='utf-8')
    print(json.dumps(dict(passed=True,mechanism_hypotheses=hypotheses,planned_contrasts=contrasts),indent=2))
if __name__=='__main__':
    import sys
    if '--selftest' in sys.argv:selftest();print('independent audit selftests passed')
    else:main()
