"""Stream only the PLBP4 index; retain 169 root records and read their small arena slices.

python -m verification.zoom8_selfplay.root_probe OUTPUT CHECKPOINT [CHECKPOINT ...]
python -m verification.zoom8_selfplay.root_probe --self-test
"""
import json
import statistics
import struct
import sys
import time
from pathlib import Path

ROOT_HISTORY = 0x243F6A8885A308D3
MASK64 = (1 << 64) - 1
RECORD = struct.Struct('<QQBB')
BLOCK_RECORDS = (8 * 1024 * 1024) // RECORD.size


def infoset_key(history, bucket):
    # Independent integer implementation of the complete Store key mixer.
    z = history ^ (((bucket + 1) * 0x9E3779B97F4A7C15) & MASK64)
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) | 1


def summary(values):
    return None if not values else dict(min=min(values), median=statistics.median(values),
                                       max=max(values), mean=statistics.fmean(values))


def normalize(values):
    mass = sum(values)
    return [v / mass for v in values] if mass > 0 else [1 / len(values)] * len(values)


def probe(checkpoint):
    checkpoint = Path(checkpoint)
    path = checkpoint / 'blueprint.bin'
    before = path.stat()
    wanted = {infoset_key(ROOT_HISTORY, b): b for b in range(169)}
    assert len(wanted) == 169
    found = {}
    started = time.monotonic()
    with path.open('rb') as f:
        header = f.read(24)
        assert len(header) == 24
        magic, count, slots = struct.unpack('<8sQQ', header)
        assert magic == b'PLBP4\0\0\0'
        arena_start = 24 + count * RECORD.size
        assert before.st_size == arena_start + slots * 4
        remaining = count
        while remaining:
            take = min(remaining, BLOCK_RECORDS)
            data = f.read(take * RECORD.size)
            assert len(data) == take * RECORD.size
            for key, offset, n, avg in RECORD.iter_unpack(data):
                bucket = wanted.get(key)
                if bucket is not None:
                    assert bucket not in found, 'duplicate root key in raw index'
                    assert n == 5 and avg == 1, 'unexpected root action/average shape'
                    assert offset + n * 2 <= slots
                    found[bucket] = (key, offset, n)
            remaining -= take
        del data
        buckets = []
        for bucket, (key, offset, n) in sorted(found.items()):
            f.seek(arena_start + offset * 4)
            data = f.read(8 * n)
            assert len(data) == 8 * n
            raw = struct.unpack('<' + 'i' * (2 * n), data)
            regrets, phi = list(raw[:n]), list(raw[n:])
            assert all(v >= 0 for v in phi)
            current = normalize([max(v, 0) for v in regrets])
            average = normalize(phi) if sum(phi) else None
            differences = [abs(a - c) for a, c in zip(average, current)] if average else None
            buckets.append(dict(bucket=bucket, record_key=key, offset=offset,
                                phi=phi, phi_total=sum(phi), current_regrets=regrets,
                                average_probability=average, current_probability=current,
                                current_is_uniform_fallback=not any(v > 0 for v in regrets),
                                total_variation=sum(differences) / 2 if differences else None,
                                max_action_probability_difference=max(differences) if differences else None))
    after = path.stat()
    assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), 'checkpoint changed while reading'
    totals = [b['phi_total'] for b in buckets]
    supported = [b for b in buckets if b['phi_total'] > 0]
    distribution = dict(zero=sum(t == 0 for t in totals), one_to_four=sum(1 <= t <= 4 for t in totals),
                        five_to_nine=sum(5 <= t <= 9 for t in totals), ten_or_more=sum(t >= 10 for t in totals))
    marker_path = checkpoint / 'complete.json'
    marker = json.loads(marker_path.read_text()) if marker_path.exists() else {}
    return dict(checkpoint=str(checkpoint), source_bytes=before.st_size, index_records=count,
                index_bytes_scanned=count * RECORD.size, arena_slots=slots,
                declared_checkpoint_sha256=marker.get('checkpoint_sha256'),
                integrity_scope='size/mtime stable; full file not rehashed',
                covered_buckets=len(buckets), missing_buckets=sorted(set(range(169)) - set(found)),
                phi_total=sum(totals), phi_total_per_observed_bucket=summary(totals),
                phi_support_bucket_counts=distribution,
                probability_difference_scope='only buckets with nonempty phi; unweighted over buckets',
                supported_buckets=len(supported),
                total_variation=summary([b['total_variation'] for b in supported]),
                max_action_probability_difference=summary([b['max_action_probability_difference'] for b in supported]),
                current_uniform_fallback_buckets=sum(b['current_is_uniform_fallback'] for b in buckets),
                seconds=time.monotonic() - started, buckets=buckets)


def self_test():
    import tempfile
    with tempfile.TemporaryDirectory(prefix='zoom8-root-probe-') as directory:
        path = Path(directory) / 'blueprint.bin'
        # Unsorted root records plus a nonroot key; bucket 0 specifically tests .get(...)=0.
        rows = [(infoset_key(ROOT_HISTORY, b), i * 10, 5, 1) for i, b in enumerate([2, 0, 1])]
        rows.insert(1, (123, 30, 2, 0))
        with path.open('wb') as f:
            f.write(struct.pack('<8sQQ', b'PLBP4\0\0\0', 4, 32))
            for row in rows:
                f.write(RECORD.pack(*row))
            f.write(struct.pack('<32i', *([10, 0, -1, 0, 0, 0, 0, 0, 0, 0]
                                        + [0, 10, 0, 0, 0, 1, 1, 0, 0, 0]
                                        + [1, 0, 0, 0, 0, 10, 0, 0, 0, 0] + [0, 0])))
        result = probe(directory)
        assert result['covered_buckets'] == 3
        assert result['phi_support_bucket_counts'] == dict(zero=1, one_to_four=1, five_to_nine=0, ten_or_more=1)
        assert result['buckets'][0]['bucket'] == 0 and result['buckets'][0]['total_variation'] == .5
        assert result['buckets'][1]['total_variation'] == 0
        assert result['buckets'][2]['average_probability'] is None
    print('root_probe self-test passed')


def main():
    if sys.argv[1:] == ['--self-test']:
        return self_test()
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    output = Path(sys.argv[1])
    assert not output.exists(), 'diagnostic output must be new'
    result = dict(format='zoom8-root-average-support-v1', root_history_key=ROOT_HISTORY,
                  scope='only initial seat3 root (UTG+1 in this canonical eight-seat straddle layout); not all positions, histories, or hand-strength conclusions',
                  rules='eight seats; 200 original BB; SB100/BB200/live straddle400 ticks; 5% rake capped at5 original BB; no preflop rake',
                  actions=['fold', 'check_call', 'raise_to_800', 'raise_to_1200', 'raise_to_40000'],
                  index_block_bytes=BLOCK_RECORDS * RECORD.size,
                  probability_math='phi/sum(phi) when positive; current=max(regret,0)/sum or uniform; Python f64 diagnostic rather than exported quantized f32',
                  limitation='phi is the inherited support-conditioned preflop average approximation; support sparsity is not asserted to be the sole cause of outcomes',
                  checkpoints=[])
    for checkpoint in sys.argv[2:]:
        print('Scanning ' + checkpoint, flush=True)
        result['checkpoints'].append(probe(checkpoint))
    with output.open('x', encoding='utf-8') as f:
        json.dump(result, f, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
        f.write('\n')
    for row in result['checkpoints']:
        print(json.dumps({k: v for k, v in row.items() if k != 'buckets'}, separators=(',', ':')))
    print('Saved ' + str(output))


if __name__ == '__main__':
    main()
