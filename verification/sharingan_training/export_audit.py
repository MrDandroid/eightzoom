"""Independent sampled export mathematics, using actual own PLBP4/PLSA1 files."""
import json
import struct
from pathlib import Path
import numpy as np
from .job import ROOT,save

REC=np.dtype([('key','<u8'),('offset','<u8'),('n','u1'),('avg','u1')])


def expected_policy(regrets,phi,snapshot):
    r=np.asarray(regrets,dtype=np.float32)
    if snapshot is not None and sum(snapshot)>0:
        p=np.asarray(snapshot,dtype=np.float32)
    elif phi is not None and sum(phi)>0:
        p=np.asarray(phi,dtype=np.float32)
    else:p=np.maximum(r,np.float32(0))
    total=np.sum(p,dtype=np.float32)
    return p/total if total>0 else np.full(len(r),1/len(r),dtype=np.float32)


def state(path):
    with Path(path).open('rb')as f:magic,n,slots=struct.unpack('<8sQQ',f.read(24))
    assert magic==b'PLBP4\0\0\0'
    assert Path(path).stat().st_size==24+18*n+4*slots
    records=np.memmap(path,mode='r',offset=24,shape=(n,),dtype=REC)
    arena=np.memmap(path,mode='r',offset=24+18*n,shape=(slots,),dtype='<i4')
    assert np.all((records['n']>0)&(records['n']<=24)&(records['avg']<=1))
    assert np.all(records['offset']+records['n']*(1+records['avg'])<=slots)
    assert int(np.sum(records['n'].astype('u8')*(1+records['avg'])))==slots
    return records,arena


def snapshots(path):
    if not Path(path).exists():return [],None
    with Path(path).open('rb')as f:
        magic,k=struct.unpack('<8sQ',f.read(16));assert magic==b'PLSA1\0\0\0'
        coverage=list(struct.unpack('<'+'Q'*k,f.read(k*8)));n,=struct.unpack('<Q',f.read(8))
    assert Path(path).stat().st_size==24+8*k+2*n
    return coverage,np.memmap(path,mode='r',offset=24+8*k,shape=(n,),dtype='<u2')


def audit(directory):
    d=Path(directory);records,arena=state(d/'blueprint.bin');final,fvalues=state(d/'final.bin')
    assert len(records)==len(final) and len(arena)==len(fvalues)
    # Full identity/offset/shape comparison independent of hash-table scan ordering.
    assert np.array_equal(np.sort(records,order='key'),np.sort(final,order='key'))
    coverage,sums=snapshots(d/'snapshots.sum')
    rng=np.random.default_rng(873451)
    selection=np.unique(np.r_[np.linspace(0,len(records)-1,min(4096,len(records)),dtype='int64'),rng.integers(0,len(records),min(4096,len(records)))])
    errors=[];phi_seen=0;covered_seen=0
    for i in selection:
        record=records[i];off=int(record['offset']);n=int(record['n']);has_phi=bool(record['avg'])
        phi=arena[off+n:off+2*n] if has_phi else None
        s=sums[off:off+n] if not has_phi and coverage and max(coverage)>off else None
        if s is not None and not len(s)==n:s=None
        expected=expected_policy(arena[off:off+n],phi,s)
        # Native exporter rounds positive f32 probabilities x1e6 to integer regrets.
        wanted=expected*np.float32(1_000_000)
        actual=fvalues[off:off+n]
        error=float(np.max(np.abs(actual-wanted)))
        assert error<=1.01,(d,int(i),error)
        assert (actual>=0).all() and abs(int(actual.sum())-1_000_000)<=n
        if has_phi:
            assert np.all(fvalues[off+n:off+2*n]==0)
            phi_seen+=1
        elif s is not None and sum(s)>0:covered_seen+=1
        errors.append(error)
    result=dict(path=str(d),full_record_identity_equal=True,infosets=len(records),slots=len(arena),
        independent_sampled_infosets=len(selection),preflop_samples=phi_seen,snapshot_samples=covered_seen,
        snapshot_count=len(coverage),maximum_rounding_error_scaled_probability=max(errors),
        scale=1_000_000,regret_floor_observed=int(arena.min()),regret_max_observed=int(arena.max()),
        at_or_below_prune_threshold=int(np.count_nonzero(arena<=-300_000_000)),export_math_pass=True)
    return result


def main():
    results=[]
    for seed in (11,22,33):
        for t in (16,400,4496,8592,12688,16784,20000):results.append(audit(ROOT/f'seed-{seed}'/f'it-{t}'))
    save(ROOT/'independent-export-audit.json',dict(all_pass=True,checkpoints=results))
    print(json.dumps(dict(all_pass=True,checkpoints=len(results),sampled_infosets=sum(x['independent_sampled_infosets']for x in results))))


if __name__=='__main__':main()
