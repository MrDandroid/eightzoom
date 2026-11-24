"""Observational attribution of an identical frozen replay; no causal policy substitutions."""
import collections,gzip,json,math,time
from pathlib import Path
import numpy as np
from .inventory import sha
from .run import OUT,DEADLINE,save

FIELDS=['upstream_TAG_LAG','rank_price_tree','categorical_budget']

def first_divergence(early,late):
    eh,lh=early['history'],late['history'];idx=next((i for i,(a,b)in enumerate(zip(eh,lh))if a!=b),None)
    if idx is None:
        assert eh==lh and early['return_bb']==late['return_bb']
        return 'IDENTICAL_ACTION_HISTORY',None
    assert eh[idx][0]==lh[idx][0]==early['hero']==late['hero']
    e=next(d for d in early['decisions']if d['history_index']==idx)
    l=next(d for d in late['decisions']if d['history_index']==idx)
    assert e['visible_board']==l['visible_board'] and e['actor']==l['actor'] and early['hero_hole']==late['hero_hole']
    return e['output_source']+' -> '+l['output_source'],idx

def hand_group(decisions):
    if not decisions:return 'NO_HERO_DECISION'
    fallback=any(d['output_source']=='HEURISTIC_FALLBACK'for d in decisions)
    table=any(d['output_source']!='HEURISTIC_FALLBACK'for d in decisions)
    return 'MIXED_TABLE_FALLBACK'if fallback and table else 'FALLBACK_ONLY'if fallback else 'TABLE_ONLY'

def ci(x):
    x=np.asarray(x);m=float(x.mean()*100);se=float(x.std(ddof=1)*100/math.sqrt(len(x)))
    return dict(bb100=m,ci95=[m-1.96*se,m+1.96*se])

def main():
    old=Path('experiments/generated/sharingan-training-v1/final-hands.jsonl');new=OUT/'replayed-hands.jsonl'
    assert sha(old)==sha(new)=='cc9df948dbac44a9784ed732712a0e9cc6ab4a24c426038156512c285fac74a4'
    native=json.loads((OUT/'frozen-full-replay.stdout.log').read_text());n=16384
    # Every arm, source and rotation has its exact historical terminal return checked below.
    actual=np.empty((3,12,n,6));expected=np.empty_like(actual)
    with new.open()as f:
        for line in f:
            r=json.loads(line)
            if r['arm']<12:expected[r['field'],r['arm'],r['cluster']]=r['returns_bb']
    decision=collections.defaultdict(collections.Counter);hands=collections.defaultdict(lambda:[0,0.,0,0])
    pairs=collections.defaultdict(lambda:dict(hands=0,sum_delta=0.,cluster_delta=np.zeros(n),first_changed_street_counts=collections.Counter()))
    waiting={};max_waiting=0;count=0;nd=0;primary=collections.Counter();errors=collections.Counter();examples=[]
    started=time.time()
    with gzip.open(OUT/'decisions.jsonl.gz','rt',encoding='utf-8')as f:
        for line in f:
            assert time.time()<DEADLINE
            r=json.loads(line);field,arm,cluster,hero=(r[k]for k in ('field','arm','cluster','hero'));ret=r['return_bb'];decs=r['decisions']
            actual[field,arm,cluster,hero]=ret;assert ret==expected[field,arm,cluster,hero]
            assert len(r['history'])>0
            for d in decs:
                st=d['street'];c=decision[(arm,field,st)];c['decisions']+=1;c[d['primary']]+=1;c[d['output_source']]+=1
                nd+=1;primary[d['primary']]+=1
                if d.get('BLUEPRINT_ZERO_ACTION'):c['BLUEPRINT_ZERO_ACTION']+=1
                if d['primary']=='AVERAGE_POLICY_EMPTY':
                    c['CURRENT_REGRET_UNIFORM' if max(d['raw_regrets'])<=0 else 'CURRENT_REGRET_NONUNIFORM']+=1
                assert d['actual_action']==r['history'][d['history_index']][2]
                assert d['actor']==hero
                assert len(d['visible_board'])==[0,3,4,5][st]
                assert d['probabilities'] and min(d['probabilities'])>=0 and abs(sum(d['probabilities'])-1)<1e-8
            group=hand_group(decs);h=hands[(arm,field,group)];h[0]+=1;h[1]+=ret;h[2]+=bool(any(d['primary']=='BLUEPRINT_HIT'for d in decs));h[3]+=len(decs)
            # Arm order is the frozen 16/400/4496/20000 within each seed.
            if arm%4==0:waiting[(field,cluster,arm//4,hero)]=r
            elif arm%4==3:
                e=waiting.pop((field,cluster,arm//4,hero));kind,index=first_divergence(e,r);delta=ret-e['return_bb']
                p=pairs[(arm//4,field,kind)];p['hands']+=1;p['sum_delta']+=delta;p['cluster_delta'][cluster]+=delta/18
                if index is not None:p['first_changed_street_counts'][str(next(d['street'] for d in e['decisions']if d['history_index']==index))]+=1
                if index is not None and len(examples)<60:examples.append(dict(seed=[11,22,33][arm//4],field=field,cluster=cluster,hero=hero,first_divergence_index=index,kind=kind,early_action=e['history'][index],late_action=r['history'][index],observed_return_delta=delta))
            count+=1;max_waiting=max(max_waiting,len(waiting))
            if count%500000==0:print(json.dumps(dict(hands=count,decisions=nd,seconds=time.time()-started)),flush=True)
    assert not waiting and count==3*12*n*6
    assert np.array_equal(actual,expected)
    for i,m in enumerate(native['models']):assert sum(c['decisions']for (arm,_,_),c in decision.items()if arm==i)==m['decisions']
    rows=[]
    for (arm,field,st),c in sorted(decision.items()):
        total=c['decisions'];rows.append(dict(arm=arm,seed=[11,22,33][arm//4],stage=[16,400,4496,20000][arm%4],field=FIELDS[field],street=st,
            counts=dict(c),rates={k:v/total for k,v in c.items()if k!='decisions'}))
    cohorts=[dict(arm=arm,field=FIELDS[field],group=group,hands=h[0],whole_hand_mean_bb100=h[1]/h[0]*100,has_average_hit_hands=h[2],hero_decisions=h[3])for(arm,field,group),h in sorted(hands.items())]
    pairrows=[]
    for (seed,field,kind),p in sorted(pairs.items()):
        pairrows.append(dict(seed=[11,22,33][seed],field=FIELDS[field],first_divergence=kind,hands=p['hands'],
            first_changed_street_counts=dict(p['first_changed_street_counts']),
            observed_group_mean_delta_bb100=p['sum_delta']/p['hands']*100,
            contribution_to_whole_mixture_bb100=p['sum_delta']/(3*n*6)*100,
            cluster_accounting_ci=ci(p['cluster_delta']),
            warning='Observational partition of realized paired outcomes by first changed action; not causal module EV. CI only describes this realized partition.'))
    native_rates=[]
    for m in native['models']:
        v=dict(m);v['rates']={k:m[k]/m['decisions']for k in ['record_hits','average_hits','average_empty','missing','desync_fallback','shape_errors','hits_with_zero_action']};native_rates.append(v)
    # Actual same-action histories must have exactly the same outcome. Partition sums recover the original paired delta.
    for si,seed in enumerate((11,22,33)):
        total=sum(p['sum_delta']for(k,_,_),p in pairs.items()if k==si)/(3*n*6)*100
        direct=float(np.mean(actual[:,si*4+3]-actual[:,si*4])*100);assert abs(total-direct)<1e-9
    result=dict(new_training=0,exact_original_replay=True,hand_file_sha256=sha(new),logged_hands=count,logged_hero_decisions=nd,
        policy_totals=native_rates,by_source_street=rows,hand_cohorts=cohorts,first_divergence_accounting=pairrows,
        primary_counts=dict(primary),max_pair_waiting=max_waiting,errors=dict(errors),
        classification='A true-average hit; C existing key with empty average served current regrets; D absent key; E unexpected query/shape/error; F output fallback is separate. B zero action is an orthogonal flag, never a missing key. Expected shadow desync is a separate reason, not mislabeled decoding error.',
        limitations=['No counterfactual module replacement or new payoff experiment','Cohorts and first-divergence partitions are post-treatment observations','Each hand appears once in a hand cohort; decision counts are never treated as independent payoff observations'])
    save(OUT/'attribution.json',result);save(OUT/'first-divergence-examples.json',examples)
    save(OUT/'replay-proof.json',dict(exact_same_original_bytes=True,sha256=sha(new),full_hands=3833856,logged_model_hands=count,logged_hero_decisions=nd,all_logged_returns_match_original_and_actions_match_replay_history=True,
        original_complete_action_sequences_archived=False,new_independent_decks=0))
    print(json.dumps(dict(success=True,logged_hands=count,hero_decisions=nd,primary=dict(primary),seconds=time.time()-started)))

if __name__=='__main__':main()
