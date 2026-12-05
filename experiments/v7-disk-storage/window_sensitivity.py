"""Counterfactual mapping-window stress on a cache-resident, fixed-size fixture.

Python window_sensitivity.py NEW_OUTPUT_DIRECTORY

The 64-KiB arm changes the mapping window for this process only. All arms
read and update the same row set in the same per-worker order. All initial
rows are imported in multiplicative-hash order to make setup bounded even
when windows are tiny. Setup and full validation are excluded from timings.
"""
import argparse
import json
import subprocess
import sys
from collections import Counter
from itertools import islice
from pathlib import Path

from benchmark_io import access, timed
from legal_replay import (DISTINCT, SOURCE_SHA256, TRACE, TRACE_SHA256, Trace,
                          check_capacity)
from run import DEFAULT_SOURCE, digest, write_result
from windows_metrics import Monitor
from workload import Fixture, HIGH, WORKERS


PER_WORKER = 512
CACHE_ROWS = 1024


def measure(root, arm):
    if arm == 'old':
        from disk_store import Storage
    else:
        import fast_disk_store
        if arm == 'tiny':
            fast_disk_store._WINDOW = 65536
        Storage = fast_disk_store.Storage
    db = root / arm
    db.mkdir()

    def open_store():
        return Storage(db, cache_rows=CACHE_ROWS, shards=WORKERS, sqlite_cache_kib=256)

    trace = Trace(TRACE)
    events = [list(islice(trace.partition(w), PER_WORKER)) for w in range(WORKERS)]
    deltas = Counter((k, slot) for part in events for k, _, _, _, slot, _ in part)
    result = dict(arm=arm, total_rows=DISTINCT, cache_rows=CACHE_ROWS, workers=WORKERS,
                  operations=PER_WORKER * WORKERS, subset='First 512 visits of each frozen worker',
                  mapping_window_bytes={'old':None, 'normal':4*1024**2, 'tiny':65536}[arm])
    monitor = Monitor(db).start()
    try:
        with Fixture(DEFAULT_SOURCE) as src:
            order = sorted(range(len(src)), key=lambda i:
                           (src.meta(i)[0] * 11400714819323198485) & ((1 << 64) - 1))
            store = open_store()
            try:
                store.initialize(src.row(i) for i in order)
            finally:
                store.close()
            del order
            for name in ('read', 'update'):
                check_capacity(monitor)
                store = open_store()
                try:
                    result[name] = timed(lambda: access(store, trace, monitor, name == 'read', PER_WORKER), db)
                    if name == 'update':
                        result['checkpoint'] = timed(store.checkpoint, db)
                    result[name]['storage_counts'] = store.cache_stats()
                finally:
                    store.close()
            store = open_store()
            try:
                by_key = {src.meta(i)[0]: i for i in range(len(src))}
                expected_checksums = [sum(src.row(by_key[key])[3][slot] for key, _, _, _, slot, _ in part)
                                      for part in events]
                if expected_checksums != result['read']['result']['worker_checksums']:
                    raise ValueError('Read checksum mismatch')
                for key, n, avg, values in store.iter_rows():
                    _, n0, avg0, initial = src.row(by_key.pop(key))
                    if (n, avg) != (n0, avg0) or values != tuple(
                            min(HIGH, v + deltas[(key, j)]) for j, v in enumerate(initial)):
                        raise ValueError(f'Restored value mismatch for {key}')
                if by_key:
                    raise ValueError('Missing rows')
            finally:
                store.close()
        result['verified_all_rows'] = True
    finally:
        trace.raw.close()
        result['resource_samples'] = monitor.stop()
    check_capacity(monitor)
    write_result(root / (arm + '.json'), result)
    print(json.dumps({k:result[k]['seconds'] for k in ('read','update','checkpoint')}), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('--arm', choices=['old','normal','tiny'])
    args = cli.parse_args()
    if args.arm:
        measure(args.root, args.arm)
    else:
        if digest(DEFAULT_SOURCE) != SOURCE_SHA256 or digest(TRACE) != TRACE_SHA256:
            raise ValueError('Frozen input checksum mismatch')
        args.root.mkdir(parents=True)
        for arm in ('old','normal','tiny'):
            subprocess.run([sys.executable, '-B',__file__,str(args.root),'--arm',arm], check=True)
