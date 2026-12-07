"""Audit every postflop exported integer, reading raw index and snapshot formats independently."""
from pathlib import Path
import struct, json
import numpy as np
from run_audit import OUT,fileprep,sha

def bp(path):
    with path.open('rb') as f:
        magic,n,slots=struct.unpack('<8sQQ',f.read(24))
        assert magic==b'PLBP4\0\0\0'
    dtype=np.dtype([('key','<u8'),('offset','<u8'),('n','u1'),('pre','u1')])
    assert path.stat().st_size==24+18*n+4*slots
    return np.memmap(path,dtype=dtype,mode='r',shape=(n,),offset=24), np.memmap(path,dtype='<i4',mode='r',shape=(slots,),offset=24+18*n)

def verify(seed,stage,model):
    job=model.parents[2]
    ck=(job/('audit-checkpoints' if seed!=11 and stage==7000000 else 'checkpoints')/f'checkpoint-{stage}')
    m=json.loads((ck/'complete.json').read_bytes())
    assert sha(ck/'blueprint.bin')==m['checkpoint_sha256'] and sha(ck/'snapshots.sum')==m['snapshot_sha256']
    idx,_=bp(ck/'blueprint.bin'); e,w=bp(model)
    assert len(idx)==len(e)
    # Sort by arena offset, and verify identity and shape of each raw and exported key.
    aa=np.argsort(idx['offset']); bb=np.argsort(e['offset']); assert np.array_equal(idx[aa],e[bb])
    del aa,bb
    with (ck/'snapshots.sum').open('rb') as f:
        magic,snapshots=struct.unpack('<8sQ',f.read(16)); assert magic==b'PLSA1\0\0\0'
        lengths=struct.unpack(f'<{snapshots+1}Q',f.read(8*(1+snapshots)))
        n=lengths[-1]; assert n==lengths[-2] and all(a<=b for a,b in zip(lengths,lengths[1:]))
    off=24+8*snapshots
    assert (ck/'snapshots.sum').stat().st_size==off+2*n
    sums=np.memmap(ck/'snapshots.sum',dtype='<u2',mode='r',shape=(n,),offset=off)
    rows=0; vals=0; empty=0
    for k in np.unique(e['n']):
        offs=e['offset'][(e['n']==k)&(e['pre']==0)].astype(np.int64)
        for t in range(0,len(offs),30000):
            addresses=offs[t:t+30000,None]+np.arange(k)
            counts=np.zeros_like(addresses,dtype='<f4'); covered=addresses<n
            counts[covered]=sums[addresses[covered]]
            total=counts.sum(axis=1,keepdims=True,dtype=np.float32)
            denom=np.maximum(total,1)
            p=(counts/denom)*np.float32(1_000_000)
            expected=np.floor(p.astype(np.float64)+.5).astype(np.int32)
            assert np.array_equal(w[addresses],expected),(seed,stage,int(k))
            vals+=addresses.size;rows+=len(addresses);empty+=np.count_nonzero(total[:,0]==0)
    return dict(seed=seed,stage=stage,postflop_rows=rows,postflop_action_slots=vals,empty=int(empty), snapshots=snapshots)
out=[verify(seed,stage,model) for seed in [11,22,33] for stage,model in zip((7000000,100000000),fileprep(seed)[1])]
(OUT/'export-audit.json').write_text(json.dumps(out,indent=2),'utf8')
print(out)
