"""Frozen observational analysis; no policy update. Inputs are the previous two event ledgers."""
import collections
import gzip
import json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
arch=here.parents[1]/'v6-postflop-overlap-actions/trace'
def hand_group(hole,board):
    assert len(hole)==2 and len(board)==3
    cards=hole+board
    values=[x>>2 for x in cards]
    ranks=set(values)
    straight=len(ranks)==5 and (max(ranks)-min(ranks)==4 or ranks=={12,0,1,2,3})
    flush=len({x&3 for x in cards})==1
    if straight or flush or len(ranks)<=3:return 'two_pair_or_better'
    return 'one_pair' if len(ranks)==4 else 'high_card'
def extract(block):
    rows=[]
    for seed in (11,22,33):
        before=len(rows)
        with gzip.open(arch/block/f'seed-{seed}.jsonl.gz','rb') as src:
            for line in src:
                if b'"old":"bet"' not in line or b'"new":"check"' not in line:continue
                row=json.loads(line)
                for e in row['events']:
                    if (e['street'],e['facing'],e['old'],e['new'])!=(1,'free','bet','check'):continue
                    k=(seed,row['field'],e['key'],e['bucket'],e['old_index'])
                    outcome=(e['new_cf_ticks']-e['old_cf_ticks'])/200.
                    rows.append((row['cluster'],k,e['live'],hand_group(e['hero_hole'],e['board']),outcome))
        ref=json.loads((arch/block/'score.json').read_bytes())['by_seed'][str(seed)]['marginal']['street_old_new']
        assert len(rows)-before==next(i['events'] for i in ref if i['group']==['flop','bet','check'])
    return rows
def child(mode,count,hand):
    return (count,hand) if mode=='both' else (count if mode=='live_count' else hand)
def fit(history,mode):
    tot=collections.defaultdict(lambda:[0,0.])
    sub=collections.defaultdict(lambda:[0,0.])
    for _,key,n,h,x in history:
        for row in [tot[key],sub[key,child(mode,n,h)]]:row[0]+=1;row[1]+=x
    return tot,sub
def design(history,test,mode):
    tot,sub=fit(history,mode);rows=[];kids={}
    for c,key,n,h,y in test:
        f=child(mode,n,h)
        if (key,f) not in sub:continue
        nt,yt=tot[key];ns,ys=sub[key,f]
        if min(ns,nt-ns)<12:continue
        base=yt/nt
        # Shrink the conditional cell towards its own base; no hyperparameter tuning.
        alt=(ys+12*base)/(ns+12)
        if alt==base: continue
        i=kids.setdefault(key,len(kids))
        rows.append((c,i,int(alt>base),y,int(base>0),int(alt>0),base,alt,key[0]))
    return np.asarray(rows),kids
def values(arr,kids,mult,nclusters):
    c,k,rank,y,old,new,base,alt,seed=arr.T
    w=mult[c.astype(int)];g=k.astype(int)*2+rank.astype(int)
    n=np.bincount(g,weights=w,minlength=2*len(kids)).reshape(-1,2)
    sums=np.bincount(g,weights=y*w,minlength=2*len(kids)).reshape(-1,2)
    used=n.min(axis=1)>0
    n=n[used];sums=sums[used]
    factor=(n[:,0]*n[:,1])/(n[:,0]+n[:,1])
    y0=np.sum(factor*sums[:,0]/n[:,0])/factor.sum()
    y1=np.sum(factor*sums[:,1]/n[:,1])/factor.sum()
    policy_gain=np.sum(w*(new-old)*y)*100/(nclusters*24*3)
    def mean(a):
        return np.sum(w[a]*y[a])/np.sum(w[a]) if np.sum(w[a])>0 else np.nan
    return [y1-y0,y0,y1,policy_gain,mean((old==0)&(new==1)),mean((old==1)&(new==0))]
def main():
    history=extract('replay');testing=extract('holdout')
    nc=32768;result={}
    for mode in ('both','live_count','made_hand'):
        arr,kids=design(history,testing,mode)
        v=values(arr,kids,np.ones(nc),nc);rs=np.random.default_rng(3276824601);a=[]
        for j in range(1000):
            m=np.bincount(rs.integers(0,nc,size=nc),minlength=nc)
            a.append(values(arr,kids,m,nc))
        a=np.asarray(a)
        out={}
        for j,s in enumerate(['same_key_ordering_spread_bb','conditional_low_check_minus_bet_bb','conditional_high_check_minus_bet_bb','finer_rule_minus_coarse_bb100_all_dealt','new_rule_favors_check_actual_delta_bb','new_rule_favors_bet_actual_delta_bb']):
            out[s]={'value':v[j],'ci95':np.nanpercentile(a[:,j],[2.5,97.5]).tolist()}
        c,k,r,y,b,f,*_=arr.T
        g=k.astype(int)*2+r.astype(int)
        nn=np.bincount(g,minlength=2*len(kids)).reshape(-1,2);used=nn.min(axis=1)>0
        result[mode]=dict(metrics=out,eligible_reversal_events=len(testing),historical_events=len(history),
                          support_passing_events=len(arr),within_key_contrast_events=int(nn[used].sum()),within_key_contrast_bases=int(used.sum()),
                          support_passing_decks=len(set(c)),base_bet_child_check=int(((b==0)&(f==1)).sum()),base_check_child_bet=int(((b==1)&(f==0)).sum()))
    d=dict(method='Original frozen price on both ledgers. Conditional to ordinary early bet -> late check common-hit flop events. Fixed base: seed, opponent source, public key, hand bucket, original bet slot. Classify child conditional mean check minus bet versus same base using only original deals, require ≥12 historical cases in the child and ≥12 in the complement. Fixed shrinkage 12 towards own base for action choice. Apply to distinct holdout deals. Estimate same-key conditional difference weighting both direction groups harmonically within base and stratified bootstrap 1000 all-deck resamples shared across training seeds/opponents/seat rotations. Primary grouping both exact live player count and rough visible made-hand category, other groups descriptive. One-step counterfactual comparison given LC continuation, not a re-evaluated full policy.',results=result)
    (here/'omitted-public-context.json').write_text(json.dumps(d,indent=2),encoding='utf8')
    print(json.dumps(result,indent=1))
if __name__=='__main__':main()
