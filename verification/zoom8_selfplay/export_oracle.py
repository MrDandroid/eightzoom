"""Verify real frozen PLBP4 export weights against independent average arithmetic.

python -m verification.zoom8_selfplay.export_oracle NATIVE ANCHOR NEW_RESULT
Only one mapped index at a time; never writes or generates a model.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
from . import common_probes as cp
from .campaign import sha
from .score import mix_keys, read_state, read_snapshots


def expected_slots(weights):
    if weights and min(weights) < 0:
        raise ValueError('negative average weight')
    total = sum(weights)
    if total == 0:
        return [0 for _ in weights]
    # Float32 operations are part of the declared export format semantics.
    normalized = np.asarray(weights, dtype='f4') / np.float32(total)
    scaled = normalized * np.float32(1_000_000)
    return [int(np.floor(float(x) + .5)) for x in scaled]


def check_row(reference, exported, n):
    if reference is None and exported is None:
        return 'KEY_MISSING', 0.
    if reference is None or exported is None or len(reference) != n or len(exported) != n:
        raise ValueError('query presence/action shape mismatch')
    if list(reference) != list(exported):
        raise ValueError(f'export integer mismatch: {reference} != {exported}')
    mass = sum(reference)
    return ('AVERAGE_POSITIVE' if mass else 'AVERAGE_EMPTY'), abs(mass / 1e6 - 1) if mass else 0.


def check_shape(row, street, n):
    if int(row['n']) != n or bool(row['avg']) != (street == 0):
        raise ValueError('query action count or preflop-average flag mismatch')


def release(*arrays):
    for array in arrays:
        if array is not None:
            array._mmap.close()


def main(native, anchor, output):
    native, anchor, output = map(Path, (native, anchor, output))
    if output.exists(): raise FileExistsError(output)
    _, hashes, label, source_hash, probes = cp.read_native(native, anchor, cp.CLUSTERS)
    if sha(anchor) != hashes[label]: raise ValueError('export hash mismatch')
    hist_hash, _ = cp.freeze_histogram(probes)
    freeze = dict(format='zoom8-export-oracle-v1', native_sha256=source_hash,
                  policy_sha256=hashes[label], histogram_sha256=hist_hash, anchor=str(anchor))
    cp.write_new(output.with_suffix(output.suffix + '.freeze.json'), freeze)
    raw, snapshot, raw_hash, snapshot_hash = cp.verified_checkpoint(label, hashes[label])
    keys = mix_keys([x[2] for x,_ in probes], [x[3] for x,_ in probes])
    wanted, inverse = np.unique(keys, return_inverse=True)
    expectations = []
    records = arena = sums = None
    try:
        records, arena = read_state(raw)
        coverage, sums = read_snapshots(snapshot)
        if not coverage or sums is None or coverage[-1] != len(sums):
            raise ValueError('invalid snapshot coverage')
        indexes = cp.join_records(records, wanted)[inverse]
        for (probe,_), index in zip(probes,indexes):
            if index < 0:
                expectations.append(None);continue
            row = records[index]; n = probe[4]; offset = int(row['offset'])
            check_shape(row, probe[1], n)
            if probe[1] == 0:
                weights = arena[offset+n:offset+2*n].tolist()
            elif offset+n <= len(sums):
                weights = sums[offset:offset+n].tolist()
            elif offset >= len(sums):
                weights = [0]*n
            else: raise ValueError('snapshot splits action row')
            expectations.append(expected_slots(weights))
    finally: release(records,arena,sums)
    groups = [Counter() for _ in range(4)]; max_error = 0.
    records = arena = None
    try:
        records, arena = read_state(anchor)
        indexes = cp.join_records(records,wanted)[inverse]
        for (probe,visits), reference, index in zip(probes,expectations,indexes):
            actual = None
            if index >= 0:
                row = records[index];offset = int(row['offset']);n = probe[4]
                check_shape(row, probe[1], n)
                actual = arena[offset:offset+n].tolist()
                if bool(row['avg']) and np.any(arena[offset+n:offset+2*n]):
                    raise ValueError('export phi not cleared')
            kind,error = check_row(reference,actual,probe[4])
            groups[probe[1]][kind] += visits
            groups[probe[1]]['semantic_queries'] += 1
            max_error = max(max_error,error)
    finally: release(records,arena)
    if any(sha(p)!=h for p,h in ((anchor,hashes[label]),(raw,raw_hash),(snapshot,snapshot_hash))):
        raise ValueError('input changed during audit')
    result = dict(**freeze, exact_integer_export_match=True, semantic_queries=len(probes),
        by_street=list(map(dict,groups)), max_rounded_mass_error=max_error,
        raw_sha256=raw_hash,snapshot_sha256=snapshot_hash,new_training=0,teacher_used=False,
        limitation='One actual750k policy on existing abstract query histories/buckets. Does not reconstruct original visible states, independently verify bucket tables, or prove strategy strength. Native PLBP4 querying normalizes these positive slots; Compact quantization is a separate interface.')
    cp.write_new(output,result);print(json.dumps(result));return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('native');p.add_argument('anchor');p.add_argument('output')
    a=p.parse_args();main(a.native,a.anchor,a.output)
