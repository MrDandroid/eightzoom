"""Independent pooled and seed/opponent checks of a *published* whole-hand replay.

Run with native replay data plus the published analysis JSON path.
This validates the raw rows and writes a separate statistical summary for comparison.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np

Z=statistics.NormalDist().inv_cdf(.975)
SEEDS=[11,22,33]
FIELDS=['rank_price','budget','pressure','foreign_seeds']
DEN=np.array([2,2,2,1,1],dtype=np.int64)

def interval(x):
    n=len(x);u=x.mean()
    half=Z*np.linalg.norm(x-u)/np.sqrt(n*(n-1.))
    return [float(u),float(u-half),float(u+half)]

def cell(pay,w):
    # Shape [deck, seed, lineup, chair, V6/A/B].
    n,s,f,h,a=pay.shape
    wf=w.reshape(1,1,f,1)
    n_per_deck=s*h*w.sum()
    def mean_by_deck(v):
        return np.einsum('dsfh,f->d',v,w,dtype=np.int64)/n_per_deck
    net=[mean_by_deck(pay[...,i])/2 for i in range(3)]
    tails=[]
    for i in range(3):
        x=pay[...,i]
        a0,a1=int(x.min()),int(x.max())
        hist=np.zeros(a1-a0+1,dtype=np.int64)
        for j,ww in enumerate(w):
            hist+=ww*np.bincount((x[:,:,j,:]-a0).ravel(),minlength=len(hist))
        total=n*n_per_deck
        assert hist.sum()==total
        thresh=(total-1)//10
        boundary=int(np.searchsorted(np.cumsum(hist),thresh+1))
        q=a0+boundary
        below=int(hist[:boundary].sum())
        tail=(q-10*mean_by_deck(np.maximum(q-x,0)))/200
        direct=(np.dot(np.arange(a0,q),hist[:boundary])+q*(total/10-below))/(total/10)/200
        assert np.isclose(tail.mean(),direct,rtol=0,atol=1e-10)
        tails.append(tail)
    pure,coarse,hist=net
    return {'net_levels_BB100':[float(x.mean()) for x in net],
            'B-A_BB100':interval(hist-coarse),'B-pure_BB100':interval(hist-pure),
            'A-pure_BB100':interval(coarse-pure),'worst10_mean_BB':[float(x.mean()) for x in tails],
            'B-A_tail_BB':interval(tails[2]-tails[1])}

def run(data,published):
    assert published.is_file(),"waiting for published analysis; raw replay not opened"
    n=data.stat().st_size//(120*14*4)
    assert n==131072 and data.stat().st_size==n*120*14*4
    rows=np.memmap(data,mode='r',dtype='<i4',shape=(n,3,5,8,14))
    diff=np.zeros((3,5),dtype=np.int64)
    for start in range(0,n,1024):
        x=rows[start:start+1024]
        assert x[...,:3].min()>=-60000 and x[...,:3].max()<=420000
        assert x[...,3:6].min()>=0 and x[...,3:6].max()<=1000
        assert x[...,6:].min()>=0 and x[...,13].max()<=3
        never=x[...,13]==0
        assert np.all(x[...,1][never]==x[...,2][never]) and np.all(x[...,4][never]==x[...,5][never])
        assert np.all(x[...,7][never]==x[...,8][never]) and not x[...,12][never].any()
        assert np.all(x[...,9]<=x[...,7]) and np.all(x[...,10]<=x[...,8])
        assert np.all(x[...,12]<=x[...,11]) and np.all(x[...,11]<=x[...,10])
        diff+=(~never).sum(axis=(0,3))
    summary={}
    sources={'all':slice(0,5),**dict(zip(FIELDS,[slice(0,1),slice(1,2),slice(2,3),slice(3,5)]))}
    seeds={'all':slice(0,3),**{str(s):slice(i,i+1) for i,s in enumerate(SEEDS)}}
    for s,ss in seeds.items():
        for t,ff in sources.items():
            summary[f'{s}/{t}']=cell(rows[:,ss,ff,:,:3],DEN[ff])
    return {'independent_deck_count':n,'divergence_by_seed_lineup_raw':diff.tolist(),
            'active_intervention_hand_fraction':float((diff*DEN).sum())/(n*3*8*DEN.sum()),'cells':summary}

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('replay',type=Path);ap.add_argument('published_analysis',type=Path)
    opts=ap.parse_args()
    print(json.dumps(run(opts.replay,opts.published_analysis),indent=1))
