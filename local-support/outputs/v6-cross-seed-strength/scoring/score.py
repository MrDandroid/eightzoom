"""Read-only scoring of locked cross-seed league outputs. Net and rake are integer ticks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import psutil

TOP = Path(__file__).resolve().parent
SEEDS = [11, 22, 33]
STAGES = {'early': (0, 1), 'late': (2, 3), 'mixed': (4, 5, 6, 7)}
LAYOUT_WEIGHT = [2, 2, 2, 2, 1, 1, 1, 1]
BB = 200
Z = 1.959963984540054
DIMS = (3, 8, 8, 2, 2)  # seed, opponent layout, hero seat, hero age, net/rake
def free_memory():
    if psutil.virtual_memory().available < 4*2**30:
        raise MemoryError("available RAM floor reached")
def open_data(p,n=None):
    size=p.stat().st_size
    case_bytes=4*int(np.prod(DIMS))
    if size % case_bytes != 0 or (n is not None and size//case_bytes!=n):
        raise ValueError((size,n,case_bytes))
    n=size//case_bytes
    if n<2: raise ValueError("need two independent deals for a confidence interval")
    return np.memmap(p, mode='r', dtype='<i4', shape=(n,*DIMS))
def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def interval(x):
    m=x.mean(dtype=np.float64)
    half=Z*x.std(ddof=1,dtype=np.float64)/np.sqrt(len(x))
    return {'point':float(m),'ci95':[float(m-half),float(m+half)],'se':float(half/Z)}
def scores(arms):
    return {k:interval(x) for k,x in (('early',arms[:,0]),('late',arms[:,1]),('late_minus_early',arms[:,1]-arms[:,0]))}
def keys():
    rng=range
    for name,ss,ll in [('pooled',rng(3),rng(8))]+[(f'seed_{s}',[i],rng(8)) for i,s in enumerate(SEEDS)]+[(f'opponents_{k}',rng(3),v) for k,v in STAGES.items()]+[(f'seed_{s}_opponents_{k}',[i],v) for i,s in enumerate(SEEDS) for k,v in STAGES.items()]+[(f'layout_{l}',rng(3),[l]) for l in rng(8)]+[(f'seed_{s}_layout_{l}',[i],[l]) for i,s in enumerate(SEEDS) for l in rng(8)]:
        yield name,[(i,l) for i in ss for l in ll]
class Score:
    def __init__(self,a):
        self.a=a; self.n=len(a)
        self.lo=int(a[...,0].min());self.hi=int(a[...,0].max())
        self.rake_min=int(a[...,1].min());self.rake_max=int(a[...,1].max())
        if self.rake_min<0 or self.rake_max>1000 or self.lo < -60000 or self.hi>420000:
            raise ValueError(('chips outside fixed rules',self.lo,self.hi,self.rake_min,self.rake_max))
        self.tick=np.arange(self.lo,self.hi+1,dtype=np.int64)
        self.hist=np.empty((3,8,2,len(self.tick)),dtype=np.int64)
        self.means=np.empty((self.n,3,8,2),dtype=np.float64)
        for s in range(3):
            free_memory()
            for l in range(8):
                x=a[:,s,l,:,:,0]
                self.means[:,s,l,:]=x.mean(axis=1)
                for age in range(2):
                    self.hist[s,l,age]=np.bincount((x[:,:,age]-self.lo).ravel(),minlength=len(self.tick))
    def group(self,cells):
        free_memory()
        denom=sum(LAYOUT_WEIGHT[l] for s,l in cells)
        h=sum(w*self.hist[s,l] for s,l in cells for w in [LAYOUT_WEIGHT[l]])
        total=self.n*8*denom
        if not np.all(h.sum(axis=1)==total): raise AssertionError("missing or duplicated seat")
        cut=(total+9)//10 # enough observations including boundary tie
        q=np.array([self.lo+np.searchsorted(row.cumsum(),cut) for row in h])
        # Exact 10% worst weighted tail, using a fractional boundary tie if needed.
        direct=np.array([v+10*np.dot(np.minimum(self.tick-v,0),row.astype(float))/total for v,row in zip(q,h)])
        exp_means=np.array([np.dot(self.tick,row.astype(float))/total for row in h])
        means=sum(LAYOUT_WEIGHT[l]*self.means[:,s,l] for s,l in cells)/denom
        ci_tail=np.zeros((self.n,2))
        for s,l in cells:
            x=self.a[:,s,l,:,:,0]
            for age in range(2):
                ci_tail[:,age]+=LAYOUT_WEIGHT[l]*np.minimum(x[:,:,age]-q[age],0).mean(axis=1)
        ci_tail=q+10*ci_tail/denom
        if not np.allclose(ci_tail.mean(axis=0),direct,rtol=0,atol=1e-7) or not np.allclose(means.mean(axis=0),exp_means,rtol=0,atol=1e-7):raise AssertionError("independent integer hist and deal scores disagree")
        result={'physical_hands_per_arm':self.n*8*len(cells),'deck_clusters':self.n,
                'net_bb100':scores(means*(100/BB)),'tail_bb_per_hand':scores(ci_tail/BB),
                'tail_decile_cutoff_ticks':q.tolist(),
                'worst_hand_bb':[float(self.tick[np.flatnonzero(row)[0]]/BB) for row in h]}
        return result
def main():
    p=argparse.ArgumentParser()
    p.add_argument('ledger',type=Path);p.add_argument('--n',type=int,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args(); a=open_data(args.ledger,args.n)
    sc=Score(a)
    groups={k:sc.group(cells) for k,cells in keys()}
    result={'ledger':str(args.ledger),'sha256':digest(args.ledger),'deals':len(a),'units':'200 ticks / original BB. Complete eight-seat hands after rake.',
            'age':['7M','100M'],'seed_order':SEEDS,'relative_layout_weights':LAYOUT_WEIGHT,
            'tail':'lowest exact 10% weighted full-hand net; fractional boundary mass. Unit BB per hand.',
            'confidence':'normal paired cluster 95%, tail uses expected-shortfall influence at each arm quantile, averaged within the full original-deal cluster across all selected seats, lineups, fixed seeds. Absolute and paired differences separately. Per-group intervals unadjusted.',
            'rake_min_max_ticks':[sc.rake_min,sc.rake_max],'groups':groups}
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False),'utf8')
    for k in ['pooled','seed_11','seed_22','seed_33','opponents_early','opponents_late','opponents_mixed']:
        print(k,'net',groups[k]['net_bb100']['late_minus_early'],'tail',groups[k]['tail_bb_per_hand']['late_minus_early'])
if __name__=='__main__': main()

