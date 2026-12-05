"""Compare storage backends using complete single-key access sequences on E:.

Example: python -B benchmark_io.py E:/eightzoom/outputs/io-comparison --order old,new,new,old
Each trial starts with a new database. Each phase gets a fresh process and
application cache. Windows file caching remains enabled throughout.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

from legal_replay import (DISTINCT, SOURCE_SHA256, TRACE, TRACE_SHA256, VISITS, Trace,
                          check_capacity, verify_replay)
from run import DEFAULT_SOURCE, digest, write_result
from windows_metrics import Monitor, disk_snapshot, sample_process, volume_io
from workload import Fixture, WORKERS


def timed(f, db):
    proc0, volume0 = sample_process(), volume_io(db)
    start = time.perf_counter()
    output = f()
    seconds = time.perf_counter() - start
    proc1, volume1 = sample_process(), volume_io(db)
    return dict(seconds=seconds, result=output, process_io={
        k: proc1[k] - proc0[k] for k in ('process_read_bytes', 'process_write_bytes', 'cpu_seconds')
    }, volume_io={
        k: volume1[k] - volume0[k] for k in ('read_bytes', 'write_bytes') if k in volume0 and k in volume1
    }, peak_process_ws_bytes=proc1['peak_working_set_bytes'])


def access(store, trace, monitor, reading, per_worker=None):
    start = threading.Barrier(WORKERS)

    def worker(worker_id):
        start.wait(timeout=60)
        checksum = 0
        count = 0
        for key, _, n, avg, slot, _ in islice(trace.partition(worker_id), per_worker):
            if count % 2048 == 0:
                check_capacity(monitor)
            if reading:
                got_n, got_avg, values = store.read(key)
                if got_n != n or got_avg != avg:
                    raise ValueError(f'Invalid shape for key {key}')
                checksum += values[slot]
            else:
                store.update(key, slot, 1)
            count += 1
        return count, checksum, threading.get_native_id()

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        parts = list(pool.map(worker, range(WORKERS)))
    count = sum(x[0] for x in parts)
    expected_count = VISITS if per_worker is None else WORKERS * per_worker
    if count != expected_count or len({x[2] for x in parts}) != WORKERS:
        raise ValueError('Incomplete access replay')
    return dict(operations=count, worker_checksums=[x[1] for x in parts], workers=WORKERS)


def phase(trial, arm, name):
    if arm == 'old':
        from disk_store import Storage
    else:
        from fast_disk_store import Storage
    db = trial / 'tables'
    db.mkdir(exist_ok=True)
    monitor = Monitor(db).start()
    result = {}
    try:
        check_capacity(monitor)
        open_t = time.perf_counter()
        store = Storage(db, cache_rows=16384, shards=WORKERS, sqlite_cache_kib=256)
        result['open_seconds'] = time.perf_counter() - open_t
        try:
            if name == 'initialize':
                with Fixture(DEFAULT_SOURCE) as fixture:
                    result[name] = timed(lambda: store.initialize(fixture), db)
            else:
                trace = Trace(TRACE)
                try:
                    if name == 'verify':
                        with Fixture(DEFAULT_SOURCE) as fixture:
                            result[name] = timed(lambda: verify_replay(store, fixture, trace), db)
                    else:
                        result[name] = timed(lambda: access(store, trace, monitor, name == 'read'), db)
                        if name == 'update':
                            result['checkpoint'] = timed(store.checkpoint, db)
                finally:
                    trace.raw.close()
            result['cache_stats'] = store.cache_stats()
        finally:
            result['close'] = timed(store.close, db)
    finally:
        result['resource_samples'] = monitor.stop()
    check_capacity(monitor)
    result.update(pid=os.getpid(), closed_disk=disk_snapshot(db))
    write_result(trial / (name + '.json'), result)


def run(args):
    arms = args.order.split(',')
    if any(arm not in ('old', 'new') for arm in arms):
        raise ValueError('Use comma-separated old,new arm names')
    if digest(DEFAULT_SOURCE) != SOURCE_SHA256 or digest(TRACE) != TRACE_SHA256:
        raise ValueError('Frozen input SHA256 mismatch')
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    for index, arm in enumerate(arms, start=args.start):
        trial = root / f'{index:02d}-{arm}'
        trial.mkdir()
        write_result(trial / 'config.json', dict(arm=arm, workers=WORKERS, rows=DISTINCT,
                     visits=VISITS, cache_rows=16384, sqlite_cache_kib_per_shard=256,
                     source=str(DEFAULT_SOURCE), source_sha256=SOURCE_SHA256, trace=str(TRACE),
                     trace_sha256=TRACE_SHA256, python=sys.version,
                     cache='Fresh process at each phase; no OS cache flush; after initialization.'))
        for name in ('initialize', 'read', 'update', 'verify'):
            subprocess.run([sys.executable, '-B', __file__, str(trial), '--phase', name,
                            '--arm', arm], check=True)
        read = json.loads((trial / 'read.json').read_text())['read']
        update = json.loads((trial / 'update.json').read_text())
        print(json.dumps(dict(trial=trial.name, read_s=read['seconds'],
                              update_s=update['update']['seconds'], save_s=update['checkpoint']['seconds'])),
              flush=True)


def summarize(root):
    trials = []
    read_reference = None
    for trial in sorted(root.iterdir()):
        if not trial.is_dir() or not (trial / 'verify.json').exists():
            continue
        config = json.loads((trial / 'config.json').read_text())
        data = {name: json.loads((trial / (name + '.json')).read_text())
                for name in ('initialize', 'read', 'update', 'verify')}
        checksums = data['read']['read']['result']['worker_checksums']
        if read_reference is None:
            read_reference = checksums
        if read_reference != checksums:
            raise ValueError(f'{trial}: Different strategy reads for the same trace')
        read, write = data['read']['read'], data['update']['update']
        save = data['update']['checkpoint']
        verify = data['verify']['verify']['result']
        if verify['verified_rows'] != DISTINCT or verify['updates_verified'] != VISITS:
            raise ValueError('Full verification missing')
        trials.append(dict(trial=trial.name, arm=config['arm'], read_s=read['seconds'],
                           read_per_s=VISITS / read['seconds'], update_s=write['seconds'],
                           update_per_s=VISITS / write['seconds'], checkpoint_s=save['seconds'],
                           durable_per_s=VISITS / (write['seconds'] + save['seconds']),
                           initialized_s=data['initialize']['initialize']['seconds'],
                           updated_db_allocated_bytes=data['update']['closed_disk']['allocated_bytes'],
                           peak_read_update_ws_bytes=max(read['peak_process_ws_bytes'],
                                                         data['update']['close']['peak_process_ws_bytes']),
                           verified=verify))
    if not trials:
        raise ValueError('No completed trials')
    with Fixture(DEFAULT_SOURCE) as source:
        keys = {source.meta(i)[0]: i for i in range(len(source))}
        trace = Trace(TRACE)
        try:
            for w, got in enumerate(read_reference):
                expected = sum(source.row(keys[key])[3][slot]
                               for key, _, _, _, slot, _ in trace.partition(w))
                if expected != got:
                    raise ValueError(f'Worker {w} read checksum differs from frozen fixture')
        finally:
            trace.raw.close()
    medians = {}
    for arm in sorted({x['arm'] for x in trials}):
        group = [x for x in trials if x['arm'] == arm]
        medians[arm] = {k: statistics.median(x[k] for x in group)
                        for k in group[0] if k not in ('trial', 'arm', 'verified')}
    result = dict(trials=trials, medians=medians, read_checksums_vs_source_all_threads=True)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument('output', type=Path)
    cmd.add_argument('--order', default='old,new,new,old')
    cmd.add_argument('--start', type=int, default=1)
    cmd.add_argument('--arm', choices=['old', 'new'])
    cmd.add_argument('--phase', choices=['initialize', 'read', 'update', 'verify'])
    cmd.add_argument('--summary', action='store_true', help='Print results for completed trials')
    args = cmd.parse_args()
    if args.summary:
        summarize(args.output)
    elif args.phase:
        phase(args.output, args.arm, args.phase)
    else:
        run(args)
