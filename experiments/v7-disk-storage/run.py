"""Run the fixed V7 record replay. Each phase, including verification, has a new process."""
import argparse
import array
import hashlib
import json
import os
import shutil
import sqlite3
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


WORKERS = 20
GIB = 1024**3
DEFAULT_SOURCE = Path('E:/eightzoom/outputs/v7-live-storage-acceptance/legal-layout-test-only.bin')


def freeze_phases(count):
    return [(pattern, count, 301927 + 5087 * index) for index, pattern in
            enumerate(('hot', 'mixed', 'uniform', 'uniform', 'mixed', 'hot'))]


def scaled_space(rows, allocated):
    size = allocated * 100_000_000 / rows
    return dict(bytes_per_row=allocated/rows, decimal_GB_per_100m=size/1e9, GiB_per_100m=size/GIB)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_result(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def child(args):
    from disk_store import Storage
    from workload import Fixture, Plan, verify
    from windows_metrics import sample_process, disk_snapshot

    root = args.output.resolve()
    db_path = root / 'db'
    db_path.mkdir(exist_ok=True)
    protocol = json.loads((root/'protocol.json').read_text())
    fixture = Fixture(Path(protocol['source']))
    index = args.phase
    phases = protocol['phases']
    before = sample_process()
    stop = threading.Event()
    unsafe = threading.Event()
    observed = []
    faults = []

    def sample():
        mem = sample_process()
        disk = disk_snapshot(db_path)
        observed.append((mem['system_available_bytes'], disk['allocated_bytes']))
        if mem['system_available_bytes'] < 4 * GIB or disk['disk_free_bytes'] < 50 * GIB:
            unsafe.set()

    def observe():
        try:
            while not stop.wait(.25):
                sample()
        except Exception as exc:
            faults.append(str(exc))
            unsafe.set()

    def guard():
        if unsafe.is_set():
            raise RuntimeError(f'storage resource protection or instrumentation failed: {faults}')

    sample()
    guard()
    monitor = threading.Thread(target=observe, daemon=True)
    monitor.start()
    storage = Storage(db_path, cache_rows=protocol['cache_rows'], shards=WORKERS,
                      sqlite_cache_kib=protocol['sqlite_cache_kib_per_shard'])
    start = time.perf_counter()
    result = dict(phase=index, mode=args.mode, pid=os.getpid())
    if args.mode == 'init':
        def protected_rows():
            for pos, row in enumerate(fixture):
                if pos % 8192 == 0:
                    guard()
                yield row
        storage.initialize(protected_rows())
        result['initialization_seconds'] = time.perf_counter() - start
    elif args.mode == 'verify':
        try:
            result['verification'] = verify(fixture, storage.iter_rows(), phases[:index+1], workers=WORKERS)
        finally:
            storage.close()
    else:
        pattern, count, seed = phases[index]
        # Key arrays only. The reference policy and RNG are outside the timed region.
        operations = []
        for worker in range(WORKERS):
            keys = array.array('Q')
            slots = bytearray()
            deltas = array.array('i')
            for key, slot, delta in Plan(fixture, pattern, worker, count, seed=seed):
                keys.append(key)
                slots.append(slot)
                deltas.append(delta)
            if len(keys) != count:
                raise ValueError('wrong workload length')
            operations.append((keys, slots, deltas))
        ready = threading.Barrier(WORKERS + 1, timeout=120)
        start_event = threading.Event()
        def update(ops):
            ready.wait()
            start_event.wait()
            for pos, (key, slot, delta) in enumerate(zip(*ops)):
                if pos % 512 == 0:
                    guard()
                storage.update(key, slot, delta)
            return threading.get_native_id()
        stats_before = storage.cache_stats()
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            threads = [pool.submit(update, ops) for ops in operations]
            ready.wait()
            start = time.perf_counter()
            start_event.set()
            worker_ids = {t.result() for t in threads}
            update_seconds = time.perf_counter()-start
        assert len(worker_ids) == WORKERS
        after_updates = sample_process()
        ops = count * WORKERS
        stats_after = storage.cache_stats()
        changes = {k:stats_after[k]-stats_before[k] for k in ('hits','misses','updates','evictions','dirty_evictions')}
        if changes['updates'] != ops or changes['hits'] + changes['misses'] != ops:
            raise ValueError(f'incorrect backend operation accounting: {changes}')
        result.update(pattern=pattern, ops=ops, workers=len(worker_ids), update_seconds=update_seconds,
                      updates_per_second=ops/update_seconds, cache=changes, after_updates=after_updates)
    if args.mode != 'verify':
        sample()
        save_start = time.perf_counter()
        storage.checkpoint()
        save_seconds = time.perf_counter() - save_start
        result['checkpoint_seconds'] = save_seconds
        if args.mode == 'update':
            result['durable_updates_per_second'] = result['ops']/(result['update_seconds'] + save_seconds)
        sample()
        storage.close()
    stop.set()
    monitor.join()
    sample()
    guard()
    result.update(process_before=before, process_after=sample_process(), closed_disk=disk_snapshot(db_path),
                  min_observed_system_available=min(x[0] for x in observed),
                  peak_observed_allocated_disk=max(x[1] for x in observed))
    write_result(root/f'{args.mode}-{index}.json', result)


def run(args):
    root = args.output.resolve()
    src = args.source.resolve(strict=True)
    source_hash = digest(src)
    if src == DEFAULT_SOURCE.resolve() and source_hash != '8237ef4624d3212ff99a0ba8fd50a7854a453e4e7eda7b56330b9483da59ca93':
        raise RuntimeError('source differs from previously validated V7 layout')
    if root.exists():
        raise FileExistsError(f'choose a fresh output directory: {root}')
    root.mkdir(parents=True)
    if shutil.disk_usage(root).free < 50 * GIB:
        raise RuntimeError('disk space guard')
    phases = freeze_phases(args.count)
    write_result(root/'protocol.json', dict(source=str(src), source_sha256=source_hash, phases=phases,
                 cache_rows=args.cache_rows, sqlite_cache_kib_per_shard=256, threads=WORKERS,
                 sqlite=sqlite3.sqlite_version, python=sys.version, min_os_free_GiB=4, min_disk_free_GiB=50,
                 method='One existing record, one signed counter update per operation. No self-play, OS cache eviction or paid services.'))
    def invoke(mode, index):
        cmd = [sys.executable, '-B', str(Path(__file__).resolve()), str(root), '--mode', mode, '--phase', str(index)]
        subprocess.run(cmd, check=True)
        data = json.loads((root/f'{mode}-{index}.json').read_text(encoding='utf-8'))
        print(mode, index, data.get('pattern',''), round(data.get('updates_per_second',0)), flush=True)
        return data
    init = invoke('init', -1)
    checks = [invoke('verify', -1)]
    rows = []
    for index in range(len(phases)):
        rows.append(invoke('update', index))
        if index in (2, 5):
            checks.append(invoke('verify', index))
    if digest(src) != source_hash:
        raise ValueError('immutable source changed')
    with src.open('rb') as stream:
        stream.seek(8)
        population = int.from_bytes(stream.read(8), 'little')
    def rates(pattern):
        pair = [r for r in rows if r['pattern']==pattern]
        return dict(updates_per_second=[r['updates_per_second'] for r in pair],
                    durable_updates_per_second=[r['durable_updates_per_second'] for r in pair],
                    median_durable_updates_per_second=statistics.median(r['durable_updates_per_second'] for r in pair),
                    hit_fraction=[r['cache']['hits']/r['ops'] for r in pair])
    write_result(root/'summary.json', dict(rows=population, phases=rows, init=init, verifications=checks,
        rates={k:rates(k) for k in ('hot','mixed','uniform')},
        stable_space=scaled_space(population, rows[-1]['closed_disk']['allocated_bytes']),
        update_peak_working_set_bytes=max(r['process_after']['peak_working_set_bytes'] for r in rows),
        init_update_peak_working_set_bytes=max(r['process_after']['peak_working_set_bytes'] for r in [init,*rows]),
        verifier_peak_working_set_bytes=max(r['process_after']['peak_working_set_bytes'] for r in checks),
        peak_observed_db_bytes=max(r['peak_observed_allocated_disk'] for r in [init,*rows,*checks]),
        min_observed_available_os_bytes=min(r['min_observed_system_available'] for r in [init,*rows,*checks]),
        source_sha256=source_hash, training_iterations=0))


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    cli.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    cli.add_argument('--count', type=int, default=20000, help='updates per thread per phase')
    cli.add_argument('--cache-rows', type=int, default=16384)
    cli.add_argument('--mode', choices=('orchestrate','init','update','verify'), default='orchestrate')
    cli.add_argument('--phase', type=int, default=-1)
    opts=cli.parse_args()
    (run if opts.mode=='orchestrate' else child)(opts)
