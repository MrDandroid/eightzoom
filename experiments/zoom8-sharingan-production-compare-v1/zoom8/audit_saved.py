"""Independently inspect the two raw strategy tables after the timing process exits."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from verification.zoom8_selfplay.growth50k_audit import wide_header
from verification.zoom8_selfplay.score import read_state


def inspect(checkpoint):
    data = json.loads(checkpoint.read_bytes())
    row = data['raw_proofs'][str(data['completed_boundary'])]
    records, arena = read_state(row['path'])
    preflop_weight = 0
    preflop_weighted_rows = 0
    for block in range(0, len(records), 65536):
        rows = records[block:block + 65536]
        rows = rows[rows['avg'] == 1]
        starts = rows['offset'] + rows['n']
        mass = np.zeros(len(rows), dtype='int64')
        for i in range(int(rows['n'].max(initial=0))):
            mask = rows['n'] > i
            weights = arena[starts[mask] + i]
            if np.any(weights < 0):
                raise ValueError('negative average weight')
            mass[mask] += weights
        preflop_weight += int(mass.sum())
        preflop_weighted_rows += int(np.count_nonzero(mass))
    path = Path(data['post_sums']['path'])
    count, coverage, slots = wide_header(path)
    post = np.memmap(path, mode='r', shape=(slots,), offset=24 + 8*count, dtype='<u8')
    # Each PLSA2 entry is an integer sum of the native quantized policy weights.
    return dict(iteration=data['completed_boundary'], raw_infosets=len(records),
                preflop_phi_mass=preflop_weight, preflop_phi_positive_rows=preflop_weighted_rows,
                postfold_coverages=coverage, post_sum_positive_slots=int(np.count_nonzero(post)),
                post_sum_mass=int(post.sum(dtype='uint64')))


if __name__ == '__main__':
    job = Path(sys.argv[1])
    run = json.loads((job / 'result.json').read_bytes())
    before = inspect(Path(run['source_path']))
    after = inspect(job / f"manifest-{run['end']}.json")
    for field in ('raw_infosets', 'post_sum_mass', 'post_sum_positive_slots'):
        if after[field] <= before[field]:
            raise ValueError(f'expected a measured increase for {field}')
    result = json.dumps(dict(before=before, after=after), indent=2) + '\n'
    (job / 'learning.json').write_text(result, encoding='utf-8', newline='\n')
    print(result)
