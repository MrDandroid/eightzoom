"""Read native raw rows and sum files directly to measure headroom and average sample support."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np
from train import OLD, OUTPUT, publish, sha


def inspect(folder, config):
    m = json.loads((folder / 'complete.json').read_bytes())
    table = folder / 'blueprint.bin'
    sums = folder / 'snapshots.sum'
    if sha(table) != m['checkpoint_sha256'] or sha(sums) != m['snapshot_sha256']:
        raise ValueError('checkpoint hash mismatch')
    with table.open('rb') as f:
        magic, count, slots = struct.unpack('<8sQQ', f.read(24))
    row_dtype = np.dtype([('key','<u8'),('off','<u8'),('n','u1'),('pre','u1')])
    if magic != b'PLBP4\0\0\0' or table.stat().st_size != 24 + 18*count + 4*slots:
        raise ValueError('invalid raw table')
    rows = np.memmap(table, dtype=row_dtype, mode='r', offset=24, shape=(count,))
    arena = np.memmap(table, dtype='<i4', mode='r', offset=24+18*count, shape=(slots,))
    width = rows['n'].astype(np.int64)
    offsets = rows['off'].astype(np.int64)
    pre = rows['pre']
    if np.any(width == 0) or np.any(pre > 1) or np.any(offsets+width*(1+pre) > slots):
        raise ValueError('invalid raw row extent')
    counts = np.zeros(count, dtype=np.int64)
    stats = dict(action_slots=0,at_floor=0,at_or_below_prune=0,at_positive_cap=0,
                 max_positive=0,maximum_preflop_action_count=0)
    for action in range(int(width.max())):
        active = width > action
        v = arena[offsets[active]+action]
        if v.min() < -310000000:
            raise ValueError('invalid regret lower bound')
        stats['action_slots'] += int(active.sum())
        stats['at_floor'] += int((v == -310000000).sum())
        stats['at_or_below_prune'] += int((v <= config['schedule']['prune_threshold']).sum())
        stats['at_positive_cap'] += int((v == 2147483647).sum())
        stats['max_positive'] = max(stats['max_positive'],int(v.max()))
        pf = active & (pre == 1)
        if pf.any():
            observed = arena[offsets[pf]+width[pf]+action]
            if observed.min() < 0:
                raise ValueError('negative preflop cumulative count')
            stats['maximum_preflop_action_count'] = max(stats['maximum_preflop_action_count'],int(observed.max()))
            counts[pf] += observed
    pre_counts = counts[pre == 1]
    with sums.open('rb') as f:
        magic, n_snapshots = struct.unpack('<8sQ', f.read(16))
        f.seek(n_snapshots*8, 1)
        n, = struct.unpack('<Q',f.read(8))
        start = f.tell()
    if magic != b'PLSA1\0\0\0' or sums.stat().st_size != start+2*n or n_snapshots != m['snapshot_count']:
        raise ValueError('invalid snapshot file')
    max_sum = int(np.memmap(sums, dtype='<u2',mode='r',offset=start,shape=(n,)).max())
    if max_sum > n_snapshots*255:
        raise ValueError('unexpected snapshot sum')
    return dict(rows=int(count), postflop_sums_max=max_sum, folded_snapshots=int(n_snapshots),
                regret=stats, preflop=dict(rows=len(pre_counts), zero=int((pre_counts==0).sum()),
                at_most_five_counts=int((pre_counts<=5).sum()),total_weight=int(pre_counts.sum()),
                median_count=float(np.median(pre_counts)),q90_count=float(np.quantile(pre_counts,.9))),
                interpretation='Counts refer to table rows present at saving; an optimizer iteration and a preflop averaging observation are different units.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=OUTPUT)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    source = json.loads((a.run/'bind.json').read_bytes())
    old = json.loads((OLD.parent/'bind.json').read_bytes())
    d = {}
    for seed,row in source['seeds'].items():
        collection = {}
        for stage in ('original_262144','262144','1048576','4194304'):
            path = Path(old['seeds'][seed]['config'] if stage.startswith('original') else row['config'])
            n = stage.split('_')[-1]
            collection[stage] = inspect(path.parent/f'checkpoint-{n}',json.loads(path.read_bytes()))
        d[seed] = collection
    publish(a.output, dict(models=d,native_positive_cap=2147483647, floor=-310000000, snapshot_sum_type='uint16'))
