"""Independent verification of the completed V6 150M -> 300M holdout, without evaluator imports."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np

BASE = Path("E:/eightzoom/outputs/v6-150m-to-300m-local-validation")
FINAL = BASE / "evaluation/final"
FROZEN_PROTOCOL = "de95415bb94f7e22cd89643a33e4a7d1d7c2c874b85cc3a06c92af26def7b0e4"
SEEDS = [11,22,33]
Z = statistics.NormalDist().inv_cdf(.975)
def load(path):
    return json.loads(path.read_bytes())

def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def estimate(values):
    mean=float(np.mean(values))
    dx=values-mean
    se=float(np.sqrt(np.dot(dx,dx)/((len(values)-1)*len(values))))
    return [mean, mean-Z*se, mean+Z*se]

def statistics_group(x):
    # Each complete independent deck remains together through all three arms.
    x=x.reshape(len(x),-1,3)
    whole=x.mean(axis=1)/2
    tails=[]; cutoffs=[]
    for arm in range(3):
        v=x[:,:,arm]
        flat=v.ravel().copy()
        t=(flat.size-1)//10
        flat.partition(t)
        q=int(flat[t])
        expected=(int(flat[:t].sum(dtype=np.int64))+(flat.size/10-t)*q)/(flat.size/10)/200
        tail=(q-10*np.maximum(q-v,0).mean(axis=1))/200
        assert np.isclose(tail.mean(),expected,atol=1e-10,rtol=0)
        tails.append(tail); cutoffs.append(q)
    levels={}
    for tag,cols in [('net_bb100',whole.T),('tail_bb_hand',tails)]:
        a,b,h=cols
        levels[tag]={name:estimate(serie) for name,serie in [
            ('A',a),('B',b),('H',h),('B-A',b-a),('B-H',b-h),('H-A',h-a)]}
    return levels,cutoffs

def verify():
    report=FINAL/'verdict.json'
    if not report.is_file() or not (FINAL/'验收结果.txt').is_file():
        raise SystemExit("No official published verdict: no native ledger was opened")
    v=load(report)
    native=Path(v['native_receipt']).resolve()
    assert native.parent.parent==FINAL.resolve() and native.name=='run.json'
    ledger=native.with_name('data.bin')
    r=load(native)
    assert sha(BASE/'protocol.json')==FROZEN_PROTOCOL==v['protocol_sha256']
    assert sha(ledger)==v['ledger_sha256']==r['data_sha256']
    assert r['clusters']==v['clusters']==131072 and r['deck_seed']==v['deck']==7150494462759875338
    assert r['illegal_moves']==r['settlement_errors']==0 and r['bb_ticks']==200 and r['after_rake']
    assert r['hands']==v['hands']==131072*144
    assert v['legal_and_conserved'] and v['arm_labels']==['A','B','H']
    for i,seed in enumerate(SEEDS):
        for j,iteration in enumerate([150_000_000,300_000_000]):
            model=r['input']['models'][2*i+j]
            assert (model['seed'],model['stage'])==(seed,iteration)
            assert sha(Path(model['path']))==r['model_hashes'][2*i+j]==model['sha256']
            if not j:assert model['sha256']==load(BASE/'protocol.json')['parent_model_sha256'][str(seed)]
    n=v['clusters']
    assert ledger.stat().st_size == n*3*2*8*3*2*4
    raw=np.memmap(ledger,dtype='<i4',mode='r',shape=(n,3,2,8,3,2))
    assert 0<=raw[...,1].min()<=raw[...,1].max()<=1000
    assert -60000<=raw[...,0].min()<=raw[...,0].max()<=420000
    subsets={'pooled':raw[...,0]}
    for i,s in enumerate(SEEDS):
        subsets[str(s)]=raw[:,i,...,0]
        for o in (0,1):subsets[f'{s}:orientation_{o}']=raw[:,i,o,...,0]
    for o in (0,1):subsets[f'orientation_{o}']=raw[:,:,o,...,0]
    actual={}
    for group,cells in subsets.items():
        actual[group],cuts=statistics_group(cells)
        assert cuts==v['groups'][group]['decile_cutoff_ticks_A_B_H']
        for tag,est in actual[group].items():
            for name,numbers in est.items():
                original=v['groups'][group][tag][name]
                assert np.allclose(numbers,[original['point'],*original['ci95']],rtol=0,atol=1e-9),(group,tag,name)
    whole=actual['pooled']['net_bb100']['B-A'];joint=actual['pooled']['net_bb100']['B-H']
    tail=actual['pooled']['tail_bb_hand']['B-A']
    replicate=all(actual[str(s)]['net_bb100'][t][0]>0 for s in SEEDS for t in ['B-A','B-H'])
    single_tail=all(actual[str(s)]['tail_bb_hand']['B-A'][2]>=-2 for s in SEEDS)
    passed=(min(whole[0],joint[0])>=3 and min(whole[1],joint[1])>0 and
            replicate and single_tail and tail[1]>-2 and tail[2]>=0)
    status='PASS' if passed else ('FAIL' if min(whole[2],joint[2])<3 or tail[2]<0 or not single_tail else 'INCONCLUSIVE')
    assert (v['recommend_paid_bounded_only'],v['status'])==(passed,status)
    print(json.dumps(dict(status=status,whole=whole,joint=joint,tail=tail,all_three_positive=replicate,
                          all_12_groups_checked=len(actual)==12,ledger_sha256=v['ledger_sha256'],
                          independently_checked_all_gates=True),indent=2))

def tiny():
    v=np.random.default_rng(101).integers(-5000,10000,(35,2,8,3),dtype='i4')
    v[...,1]=v[...,0]+16;v[...,2]=v[...,0]+5
    stats,cuts=statistics_group(v)
    assert np.allclose(stats['net_bb100']['B-A'],[8,8,8])
    assert np.allclose(stats['net_bb100']['B-H'],[5.5]*3)
    assert np.allclose(stats['tail_bb_hand']['B-A'],[.08]*3)
    assert cuts[1]-cuts[0]==16
    print('independent ledger and fractional decile fixture: PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--published',action='store_true')
    if p.parse_args().published:verify()
    else:tiny()
