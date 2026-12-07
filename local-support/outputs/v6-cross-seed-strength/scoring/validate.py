"""Independent exact-tail QA and full pooled whole-deal bootstrap (fixed RNG)."""
import argparse
import json
from pathlib import Path
import numpy as np
from score import BB, STAGES, LAYOUT_WEIGHT, keys, open_data, free_memory, Score, digest

class TailBootstrap:
    # Prices span a finite integer tick range. Sort the band around each decile exact;
    # store per-deal exact sufficient statistics below it. Every replicate must
    # independently prove its selected order statistic lands inside this band.
    def __init__(self,sc,age):
        a=sc.a; n=len(a)
        hist=sum(LAYOUT_WEIGHT[l]*sc.hist[s,l,age] for s in range(3) for l in range(8))
        self.total=hist.sum(dtype=np.int64)
        prefix=hist.cumsum()
        self.low = int(sc.tick[np.searchsorted(prefix,.096*self.total)])
        self.high=int(sc.tick[np.searchsorted(prefix,.104*self.total)])
        self.below_count=np.zeros(n,np.int64);self.below_sum=np.zeros(n,np.int64)
        weights=[];values=[];decks=[]
        for s in range(3):
            for l,w in enumerate(LAYOUT_WEIGHT):
                x=a[:,s,l,:,age,0]
                small=(x<self.low)
                self.below_count+=w*small.sum(axis=1)
                self.below_sum+=w*(x*small).sum(axis=1,dtype=np.int64)
                de,seat=np.nonzero((x>=self.low)&(x<=self.high))
                decks.append(de.astype(np.int32)); v=x[de,seat]
                weights.append(np.full(len(de),w,np.int8));values.append(v)
        order=np.argsort(np.concatenate(values),kind='stable')
        self.values=np.concatenate(values)[order]
        self.decks=np.concatenate(decks)[order]
        self.weights=np.concatenate(weights)[order]
        self.max_beyond_frozen_band=0
    def calc(self,b):
        low_c=self.below_count@b; low_s=self.below_sum@b
        cur=self.weights*b[self.decks]
        cum=cur.cumsum(dtype=np.int64)
        t=(self.total+9)//10-low_c
        if t<=0 or t>cum[-1]:
            raise ValueError(('exact verification failed: resampled quantile beyond local ordering band',t,cum[-1]))
        j=int(np.searchsorted(cum,t));q=self.values[j]
        num_below=low_c+(cum[j-1] if j>0 else 0)
        sum_below=low_s+(cur[:j]@self.values[:j])
        return (10*sum_below+(self.total-10*num_below)*np.int64(q))/(self.total*BB)
def brute_tail(v):
    a=np.sort(v.ravel().astype(np.int64))
    n=len(a);k=n//10;r=n%10
    return (10*a[:k].sum()+r*a[k])/(n*BB)
def unit():
    rng=np.random.default_rng(43327732)
    n=57
    a=rng.choice([-800,-800,-301,-200,0,0,500,500,800,6000],size=(n,3,8,8,2,2))
    a[...,1]=17
    sc=Score(a)
    for k,cells in keys():
        v=sc.group(cells)
        for age,label in enumerate(['early','late']):
            expanded=np.concatenate([np.tile(a[:,s,l,:,age,0].ravel(),LAYOUT_WEIGHT[l]) for s,l in cells])
            assert np.isclose(brute_tail(expanded),v['tail_bb_per_hand'][label]['point'],rtol=0,atol=2e-12)
            assert np.isclose(expanded.mean()*100/BB,v['net_bb100'][label]['point'],rtol=0,atol=2e-12)
    print('48 grouped direct net and fractional-tail computations verified including ties')
def real(path,n,out,reps):
    a=open_data(path,n)
    sc=Score(a)
    selected=[(s,l) for s in range(3) for l in range(8)]
    primary=sc.group(selected)
    # Independent direct fractional order-stat and resampled distributions
    # on the fixed first 512 deals. Materialized for each weighted observation.
    mini=a[:min(n,512)]
    m0=Score(mini).group(selected)
    exp=np.concatenate([np.repeat(mini[:,s,l,:,:,0],LAYOUT_WEIGHT[l],axis=1) for s,l in selected],axis=1)
    for i,k in enumerate(('early','late')):
        assert abs(brute_tail(exp[:,:,i])-m0['tail_bb_per_hand'][k]['point'])<1e-9
    rng=np.random.default_rng(5641883791)
    t=[TailBootstrap(sc,i) for i in range(2)]
    base=np.ones(n,dtype=np.int64)
    for i,k in enumerate(('early','late')):
        assert np.isclose(t[i].calc(base),primary['tail_bb_per_hand'][k]['point'],rtol=0,atol=2e-9)
    m=sum(LAYOUT_WEIGHT[l]*sc.means[:,s,l] for s,l in selected)/sum(LAYOUT_WEIGHT[l] for s,l in selected)
    m=(m[:,1]-m[:,0])*100/BB
    bnet=[];btail=[]
    for j in range(reps):
        if j%25==0: free_memory()
        weights=np.bincount(rng.integers(0,n,size=n),minlength=n)
        assert weights.sum()==n
        bnet.append((weights@m)/n)
        btail.append(t[1].calc(weights)-t[0].calc(weights))
    def facts(x):return {'ci95_percentile':np.quantile(x,[.025,.975]).tolist(),'se':float(np.std(x,ddof=1))}
    result={'ledger_sha256':digest(path),'n':n,'replicates':reps,'rng_seed':5641883791,
            'unit':'resample independent deck index; all seeds/lineups/seat/arms move together',
            'method':'exact weighted order-stat for each bootstrap; independently verify by integer ticks at tie and fixed-slice physically expanded weights',
            'mean_delta':facts(bnet),'tail_delta':facts(btail),
            'mean_delta_normal':primary['net_bb100']['late_minus_early'],
            'tail_delta_influence':primary['tail_bb_per_hand']['late_minus_early'],
            'brute_first_n':len(mini),'exact_brute_pass':True}
    out.write_text(json.dumps(result,indent=2,allow_nan=False),'utf8');print(result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--unit',action='store_true');p.add_argument('--input',type=Path)
    p.add_argument('--n',type=int);p.add_argument('--out',type=Path);p.add_argument('--reps',type=int,default=499)
    a=p.parse_args()
    if a.unit:unit()
    if a.input:real(a.input,a.n,a.out,a.reps)

