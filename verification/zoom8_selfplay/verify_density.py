"""Independently verify paired checkpoint identity outside preflop phi counters.

No Store loading, sorting, training, or mutation. The only arena-sized allocation
is one boolean phi mask; index blocks hold at most 250k records and arena blocks
at most 4Mi slots. Run with the project's NumPy-enabled Python environment:

python -m verification.zoom8_selfplay.verify_density A B --output NEW_REPORT.json
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import time

import numpy as np
from .root_probe import ROOT_HISTORY, infoset_key, summary

RECORD = np.dtype([('key', '<u8'), ('offset', '<u8'), ('n', 'u1'), ('avg', 'u1')])
RECORD_CHUNK = 250_000
ARENA_CHUNK = 4 * 1024**2


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as f:
        while block := f.read(1024**2):
            result.update(block)
    return result.hexdigest()


def committed(directory):
    directory = Path(directory)
    marker = json.loads((directory / 'complete.json').read_text())
    raw = directory / 'blueprint.bin'
    actual = digest(raw)
    assert marker.get('checkpoint_sha256') == actual, f'committed checkpoint SHA256 mismatch: {raw}'
    snapshot = directory / 'snapshots.sum'
    expected = marker.get('snapshot_sha256')
    if expected is None:
        assert not snapshot.exists(), f'unexpected uncommitted snapshot: {snapshot}'
        snapshot_hash = None
    else:
        assert snapshot.exists(), f'committed snapshot missing: {snapshot}'
        snapshot_hash = digest(snapshot)
        assert snapshot_hash == expected, f'committed snapshot SHA256 mismatch: {snapshot}'
    return actual, snapshot_hash


def header(f):
    data = f.read(24)
    assert len(data) == 24, 'truncated PLBP4 header'
    magic, records, slots = struct.unpack('<8sQQ', data)
    assert magic == b'PLBP4\0\0\0', 'not PLBP4'
    return records, slots


def root_summary(fa, fb, arena_start, roots):
    buckets = []
    for bucket, (offset, n) in sorted(roots.items()):
        values = []
        for f in (fa, fb):
            f.seek(arena_start + (offset + n) * 4)
            values.append(struct.unpack('<' + 'i' * n, f.read(n * 4)))
        a, b = values
        buckets.append(dict(bucket=bucket, phi_total_a=sum(a), phi_total_b=sum(b),
                            changed_slots=sum(x != y for x, y in zip(a, b))))
    result = dict(scope='only initial seat3 root; not all positions/histories/strength',
                  root_history=ROOT_HISTORY, covered_buckets=len(buckets),
                  missing_buckets=sorted(set(range(169)) - set(roots)), buckets=buckets)
    for label in ('a', 'b'):
        counts = [row['phi_total_' + label] for row in buckets]
        result[label] = dict(phi_total=sum(counts), per_bucket=summary(counts),
                             supported_buckets=sum(x > 0 for x in counts),
                             support_counts=dict(zero=sum(x == 0 for x in counts),
                                                 one_to_four=sum(1 <= x <= 4 for x in counts),
                                                 five_to_nine=sum(5 <= x <= 9 for x in counts),
                                                 ten_or_more=sum(x >= 10 for x in counts)))
    return result


def verify(a, b, record_chunk=RECORD_CHUNK, arena_chunk=ARENA_CHUNK):
    assert 1 <= record_chunk <= RECORD_CHUNK
    assert 1 <= arena_chunk <= ARENA_CHUNK
    started = time.monotonic()
    a, b = Path(a), Path(b)
    paths = [a / 'blueprint.bin', b / 'blueprint.bin']
    before = [p.stat() for p in paths]
    sha_a, snapshot_a = committed(a)
    sha_b, snapshot_b = committed(b)
    assert snapshot_a == snapshot_b, 'postflop snapshot SHA256 differs between A/B'
    root_keys = np.array(sorted(infoset_key(ROOT_HISTORY, bucket) for bucket in range(169)), dtype='u8')
    root_buckets = {infoset_key(ROOT_HISTORY, bucket): bucket for bucket in range(169)}
    roots = {}
    index_hashes = [hashlib.sha256(), hashlib.sha256()]
    regret_hashes = [hashlib.sha256(), hashlib.sha256()]
    totals = dict(phi_changed_slots=0, phi_decreased_slots=0, phi_nonzero_slots_a=0,
                  phi_nonzero_slots_b=0, phi_new_nonzero_slots=0, phi_lost_nonzero_slots=0,
                  phi_total_a=0, phi_total_b=0)
    with paths[0].open('rb') as fa, paths[1].open('rb') as fb:
        count, slots = header(fa)
        assert (count, slots) == header(fb), 'PLBP4 record count/used slots differ'
        arena_start = 24 + count * RECORD.itemsize
        assert all(s.st_size == arena_start + slots * 4 for s in before), 'PLBP4 length differs from header'
        phi_mask = np.zeros(slots, dtype=np.bool_)
        allocation_slots = expected_phi_slots = 0
        for start in range(0, count, record_chunk):
            size = min(record_chunk, count - start) * RECORD.itemsize
            ba, bb = fa.read(size), fb.read(size)
            assert len(ba) == size and len(bb) == size, 'truncated index'
            assert ba == bb, (f'index metadata/order differs at block starting record {start}; '
                              'key/offset/n/with_avg bytes must match in original order; no sorting permitted')
            index_hashes[0].update(ba)
            index_hashes[1].update(bb)
            records = np.frombuffer(ba, dtype=RECORD)
            assert np.all((records['n'] > 0) & (records['n'] <= 24) & (records['avg'] <= 1)), 'invalid slot shape'
            assert np.all(records['offset'] <= slots), 'slot offset beyond arena'
            lengths = records['n'].astype('u8') * (1 + records['avg'].astype('u8'))
            assert np.all(records['offset'] + lengths <= slots), 'slot extends beyond arena'
            allocation_slots += int(lengths.sum(dtype='u8'))
            averaged = records[records['avg'] == 1]
            starts = averaged['offset'] + averaged['n'].astype('u8')
            expected_phi_slots += int(averaged['n'].sum(dtype='u8'))
            for column in range(24):
                # At most 250k indices per assignment, never records x slots.
                valid = averaged['n'] > column
                phi_mask[starts[valid] + column] = True
            positions = np.searchsorted(root_keys, records['key'])
            matched = (positions < len(root_keys)) & (root_keys[np.minimum(positions, len(root_keys) - 1)] == records['key'])
            for row in records[matched]:
                bucket = root_buckets[int(row['key'])]
                assert bucket not in roots and row['avg'] == 1, 'duplicate or non-preflop root key'
                roots[bucket] = (int(row['offset']), int(row['n']))
        assert allocation_slots == slots, 'allocated slot lengths do not match used arena'
        phi_slots = int(np.count_nonzero(phi_mask))
        assert phi_slots == expected_phi_slots, 'overlapping phi regions'
        for start in range(0, slots, arena_chunk):
            size = min(arena_chunk, slots - start)
            ba, bb = fa.read(size * 4), fb.read(size * 4)
            assert len(ba) == size * 4 and len(bb) == size * 4, 'truncated arena'
            av, bv = np.frombuffer(ba, dtype='<i4'), np.frombuffer(bb, dtype='<i4')
            phi = phi_mask[start:start + size]
            current = ~phi
            ac, bc = av[current], bv[current]
            if not np.array_equal(ac, bc):
                first = int(np.flatnonzero((av != bv) & current)[0]) + start
                raise AssertionError(f'current-regret bytes differ at arena slot {first}')
            regret_hashes[0].update(memoryview(ac).cast('B'))
            regret_hashes[1].update(memoryview(bc).cast('B'))
            ap, bp = av[phi], bv[phi]
            assert np.all(ap >= 0) and np.all(bp >= 0), 'negative phi counter'
            totals['phi_changed_slots'] += int(np.count_nonzero(ap != bp))
            totals['phi_decreased_slots'] += int(np.count_nonzero(bp < ap))
            totals['phi_nonzero_slots_a'] += int(np.count_nonzero(ap))
            totals['phi_nonzero_slots_b'] += int(np.count_nonzero(bp))
            totals['phi_new_nonzero_slots'] += int(np.count_nonzero((ap == 0) & (bp > 0)))
            totals['phi_lost_nonzero_slots'] += int(np.count_nonzero((ap > 0) & (bp == 0)))
            totals['phi_total_a'] += int(ap.sum(dtype='i8'))
            totals['phi_total_b'] += int(bp.sum(dtype='i8'))
        root = root_summary(fa, fb, arena_start, roots)
    for path, stat in zip(paths, before):
        after = path.stat()
        assert (stat.st_size, stat.st_mtime_ns) == (after.st_size, after.st_mtime_ns), 'checkpoint changed during verification'
    return dict(format='zoom8-paired-density-verification-v1', passed=True,
                passed_scope='verified committed SHAs, original index order/all metadata, all non-phi arena bytes, identical snapshot SHA',
                a=str(a), b=str(b), checkpoint_sha256_a=sha_a, checkpoint_sha256_b=sha_b,
                snapshot_sha256=snapshot_a, snapshots_present=snapshot_a is not None,
                index_records=count, used_slots=slots, phi_slots=phi_slots,
                current_regret_slots=slots - phi_slots, index_metadata_identical=True,
                index_sha256_a=index_hashes[0].hexdigest(), index_sha256_b=index_hashes[1].hexdigest(),
                regret_sha256_a=regret_hashes[0].hexdigest(), regret_sha256_b=regret_hashes[1].hexdigest(),
                phi_slotwise_b_ge_a=totals['phi_decreased_slots'] == 0,
                support_unit='nonzero phi action-counter slots; root also reports infoset bucket support',
                phi_mask_bytes=phi_mask.nbytes, max_index_records_per_chunk=record_chunk,
                max_arena_slots_per_chunk=arena_chunk, roots=root,
                seconds=time.monotonic() - started, **totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('a', type=Path)
    parser.add_argument('b', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output:
        assert not args.output.exists(), 'report output must be new'
    result = verify(args.a, args.b)
    text = json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n'
    if args.output:
        with args.output.open('x', encoding='utf-8') as f:
            f.write(text)
    print(text, end='')


if __name__ == '__main__':
    main()
