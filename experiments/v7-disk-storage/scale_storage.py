"""Measure 100M rows physically on disk using copied counter payloads and distinct storage-only keys."""
import argparse
import json
import math
from pathlib import Path
import random
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from disk_store import Storage, partition, signed_key
from windows_metrics import Monitor, disk_snapshot, sample_process, volume_io


SHARDS = 20
STRIDE = 8191
SPAN = 1 << 31
BASE = 1 << 32
MASK = (1 << 64) - 1


def make_key(ordinal, shard, per_shard):
    # A bijection per shard. Spread signed rowids across the whole range, keep V7's odd bit.
    rank = ordinal * STRIDE % per_shard
    high_signed = (rank * SPAN // per_shard) * 2 + 1 - shard % 2 - SPAN
    high = high_signed % BASE
    tag = (shard - 16 * (high % 5)) % SHARDS
    return (high_signed * BASE + (high ^ tag)) & MASK


def key_index(k, n):
    shard = partition(k, SHARDS)
    raw = ((k >> 32) + SPAN) % BASE
    floor = (raw - 1 + shard % 2) // 2
    rank = (floor * n + SPAN - 1) // SPAN
    ordinal = rank * pow(STRIDE, -1, n) % n
    return (shard, ordinal) if make_key(ordinal, shard, n) == k else None


# Calculate the same keys in SQLite's native arithmetic. The source template contains only
# actual previously encoded n,with_avg and the signed counters from the frozen V7-layout fixture.
INSERT = '''WITH ords(x,v) AS (
    SELECT (:base+rowid-1)*8191%:n, v FROM temp.tpl WHERE rowid>:lo AND rowid<=:hi
), highs(h,v) AS (SELECT (x*2147483648/:n)*2+1-:parity-2147483648,v FROM ords),
    unsigned(h,u,v) AS (SELECT h,(h+4294967296)%4294967296,v FROM highs),
    tags(h,u,t,v) AS (SELECT h,u,(:s+80-16*(u%5))%20,v FROM unsigned)
INSERT INTO stage(k,v) SELECT h*4294967296 + ((u|t)-(u&t)),v FROM tags'''


def guard(directory):
    import shutil
    if sample_process()['system_available_bytes'] < 4 * 2**30 or shutil.disk_usage(directory).free < 50 * 2**30:
        raise RuntimeError('local resource guard, stopping')


def staged_insert(db, shard, n, start, stop, template_count, guard_dir=None):
    before = db.total_changes
    # One active shard (max 4.5M additional rows in the 100M run) per transaction.
    # Recommitting after each template would journal the same pages many times.
    with db:
        # A CTE-prefixed INSERT does not start a transaction in sqlite3 legacy mode.
        # Explicitly begin even within the connection context manager.
        if not db.in_transaction:
            db.execute('BEGIN IMMEDIATE')
        for base in range(start - start % template_count, stop, template_count):
            if guard_dir is not None:
                guard(guard_dir)
            db.execute(INSERT, dict(base=base, lo=max(0, start-base), hi=min(template_count,stop-base),
                                    s=shard, parity=shard%2, n=n))
    return db.total_changes - before


def write(path, data):
    path.write_text(json.dumps(data, indent=2), encoding='utf8')


def clone_unbuffered(a):
    """Copy the fully closed scale run into new files without priming the system data cache."""
    import ctypes as ct
    from ctypes import wintypes as wt
    source, out = a.source.resolve(), a.destination.resolve()
    previous=json.loads((source/'replay.json').read_text(encoding='utf8'))
    if previous['rows']!=a.rows or not (source/'verification.json').is_file():
        raise ValueError('requires independently verified large scale checkpoint')
    databases=['manifest.sqlite', *(f'shard-{s:02d}.sqlite' for s in range(SHARDS))]
    if any((source/'db').glob('*-journal')) or any((source/'db').glob('*-wal')):
        raise ValueError('source database must be closed')
    out.mkdir(parents=True,exist_ok=False)
    dest=out/'db';dest.mkdir()
    fn=ct.WinDLL('kernel32',use_last_error=True).CopyFileExW
    fn.argtypes=[wt.LPCWSTR,wt.LPCWSTR,ct.c_void_p,ct.c_void_p,ct.c_void_p,wt.DWORD]
    fn.restype=wt.BOOL
    t0=time.perf_counter()
    before=volume_io(dest)
    sizes={}
    for name in databases:
        old, fresh=source/'db'/name,dest/name
        guard(dest)
        if not fn(str(old),str(fresh),None,None,None,0x1001):  # NO_BUFFERING | FAIL_IF_EXISTS
            raise ct.WinError(ct.get_last_error())
        if fresh.stat().st_size!=old.stat().st_size:
            raise ValueError('copied file length mismatch')
        sizes[name]=fresh.stat().st_size
    after=volume_io(dest)
    (out/'build.json').write_bytes((source/'build.json').read_bytes())
    write(out/'cold-copy.json',dict(source=str(source),previous_updates=previous['cache']['updates'],
        seconds=time.perf_counter()-t0, flags='COPY_FILE_NO_BUFFERING|COPY_FILE_FAIL_IF_EXISTS',
        default_system_cache_unchanged=True, sizes=sizes, allocated=disk_snapshot(dest), volume_before=before,volume_after=after))


def capture_size(store):
    counts = []
    for p in store._parts:
        db = p.db
        counts.append(dict(live=db.execute('SELECT COUNT(*) FROM live').fetchone()[0],
                           stage=db.execute('SELECT COUNT(*) FROM stage').fetchone()[0],
                           freelist_pages=db.execute('PRAGMA freelist_count').fetchone()[0],
                           pages=db.execute('PRAGMA page_count').fetchone()[0]))
    return dict(shards=counts, live_rows=sum(i['live'] for i in counts), path=disk_snapshot(store.directory),
                allocated_sqlite_bytes=sum(i['pages'] for i in counts)*4096,
                reusable_freelist_bytes=sum(i['freelist_pages'] for i in counts)*4096)


def build(a):
    if a.destination.exists() and not a.resume:
        raise ValueError('Choose a fresh output directory')
    a.destination.mkdir(parents=True,exist_ok=a.resume)
    out = a.destination
    store = Storage(out/'db', cache_rows=0)
    n = a.rows // SHARDS
    targets = list(map(int, a.milestones.split(',')))
    if sorted(set(targets)) != targets or targets[-1] != a.rows or any(t%SHARDS for t in targets):
        raise ValueError('Require increasing exact multiples of 20 ending at --rows')
    if not (1 < n <= SPAN) or math.gcd(STRIDE,n) != 1:
        raise ValueError('unsupported key domain')
    baseline = sample_process()
    monitor = Monitor(store.directory, .25).start()
    device_before = volume_io(store.directory)
    started = time.perf_counter()
    previous = 0
    report = dict(generated_rows=a.rows, input_directory=str(a.source), backend='identical live and stage schema, real checkpoint publish',
        synthetic_keys=True, shape_and_value_source='cyclic copy of each source shard V7-layout encoded rows',
        memory=dict(build_shard_cache_kib=262144),
        milestones=[], template_rows=0, key_collisions_with_input=0)
    if a.resume:
        report=json.loads((out/'build.json').read_text(encoding='utf8'))
        if report['generated_rows']!=a.rows or Path(report['input_directory']).resolve()!=a.source.resolve():
            raise ValueError('resume configuration mismatch')
        previous=report['milestones'][-1]['rows']
        current=capture_size(store)
        if current['live_rows'] != previous or any(p['stage'] for p in current['shards']):
            raise ValueError('recovery did not restore the exact last committed row count')
        targets=[i for i in targets if i>previous]
        if not targets:
            raise ValueError('already complete')
        report.update(resumed_at_rows=previous, template_rows=0,
                      resume_note='Verified durable checkpoint after interrupting auxiliary import; single transaction per shard after resume')
    for i,p in enumerate(store._parts):
        source = (a.source/f'shard-{i:02d}.sqlite').resolve()
        with sqlite3.connect(source.as_uri()+'?mode=ro&immutable=1', uri=True) as origin:
            if origin.execute('select count(*) from stage').fetchone()[0]:
                raise ValueError('source is not a clean complete checkpoint')
            db = p.db
            db.execute('PRAGMA temp_store=MEMORY')
            db.execute('CREATE TEMP TABLE tpl(v BLOB)')
            rows = origin.execute('select k,v from live order by k')
            def payloads():
                for k,v in rows:
                    if key_index(k&MASK,n) is not None:
                        raise ValueError('generated address collides with source key')
                    yield (v,)
            with db:
                db.executemany('insert into temp.tpl(v) values(?)', payloads())
            count = db.execute('select count(*) from temp.tpl').fetchone()[0]
            if not count:
                raise ValueError('empty source shard')
            report['template_rows'] += count
    for target in targets:
        t0 = time.perf_counter()
        for i,p in enumerate(store._parts):
            db = p.db
            db.execute('PRAGMA cache_size=-262144')  # One active loading shard only. Restore replay budget after use.
            count = db.execute('select count(*) from temp.tpl').fetchone()[0]
            actual = staged_insert(db,i,n,previous//SHARDS,target//SHARDS,count,store.directory)
            if actual != (target-previous)//SHARDS:
                raise ValueError('row insert count mismatch')
            db.execute('PRAGMA cache_size=-1024')
            db.execute('PRAGMA shrink_memory')
            print(f'staged {i+1}/{SHARDS} for {target}', flush=True)
        staged = time.perf_counter()
        pre = disk_snapshot(store.directory)
        guard(store.directory)
        store._publish(initializing=not previous)  # Same native sqlite merge & manifest as the replay store.
        saved = time.perf_counter()
        sizes = capture_size(store)
        if sizes['live_rows'] != target or any(p['stage'] for p in sizes['shards']):
            raise ValueError('stored row count mismatch')
        for i,p in enumerate(store._parts):
            count = p.db.execute('select count(*) from temp.tpl').fetchone()[0]
            for j in (0, target//(2*SHARDS), target//SHARDS-1):
                v, = p.db.execute('select v from live where k=?',(signed_key(make_key(j,i,n)),)).fetchone()
                expected, = p.db.execute('select v from temp.tpl where rowid=?',(j%count+1,)).fetchone()
                if v != expected:
                    raise ValueError('address/payload mismatch')
        report['milestones'].append(dict(rows=target, stage_seconds=staged-t0, checkpoint_seconds=saved-staged,
                                         pre_checkpoint=pre, post_checkpoint=sizes, volume_snapshot=volume_io(store.directory)))
        write(out/'build.json',report)
        previous=target
    store.close()
    report.update(closed=disk_snapshot(out/'db'), process_before=baseline, process_after=sample_process(),
                  monitor=monitor.stop(), seconds_this_invocation=time.perf_counter()-started,
                  volume_before=device_before, volume_after=volume_io(out/'db'))
    write(out/'build.json',report)


def replay(a):
    out = a.destination
    data = json.loads((out/'build.json').read_text(encoding='utf8'))
    if data['generated_rows'] != a.rows or data['milestones'][-1]['rows'] != a.rows:
        raise ValueError('incomplete scale image')
    store = Storage(out/'db',cache_rows=a.cache_rows,sqlite_cache_kib=a.sqlite_cache_kib)
    workers, n = SHARDS, a.rows//SHARDS
    gate = threading.Barrier(workers+1)
    def run(w):
        rng = random.Random(390551+w)
        gate.wait()
        for j in range(a.updates):
            if not j%2048:
                guard(store.directory)
            shard = rng.randrange(SHARDS)
            key = make_key(rng.randrange(n),shard,n)
            store.update(key,0,1)
    m = Monitor(store.directory,.25).start()
    before = sample_process()
    io_before=volume_io(store.directory)
    with ThreadPoolExecutor(workers) as pool:
        tasks=[pool.submit(run,i) for i in range(workers)]
        t0=time.perf_counter()
        gate.wait()
        for task in tasks: task.result()
    updated=time.perf_counter()
    after_updates=sample_process()
    io_updated=volume_io(store.directory)
    stats=store.cache_stats()
    store.checkpoint()
    flushed=time.perf_counter()
    store.close()
    closed=time.perf_counter()
    if stats['updates'] != a.updates*workers:
        raise ValueError('update count mismatch')
    write(out/'replay.json',dict(rows=a.rows,workers=workers, per_worker_updates=a.updates,
          sqlite_cache_kib_per_shard=a.sqlite_cache_kib, hot_cache_rows=a.cache_rows,
          rng='random.Random(390551+worker), shard=randrange(20), ordinal=randrange(n)',
          pattern='global uniform existing row, one signed saturating increment, allocator and RNG included',
          update_seconds=updated-t0, updates_per_second=stats['updates']/(updated-t0),
          updates_per_second_with_checkpoint=stats['updates']/(flushed-t0),checkpoint_seconds=flushed-updated,
          close_seconds=closed-flushed,cache=stats,before=before,after_updates=after_updates,
          after_close=sample_process(),closed=disk_snapshot(out/'db'),monitor=m.stop(),
          volume_before=io_before,volume_updated=io_updated,volume_closed=volume_io(out/'db')))


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('command',choices=('build','replay','clone'))
    cli.add_argument('--destination',type=Path, required=True)
    cli.add_argument('--source',type=Path)
    cli.add_argument('--resume',action='store_true',help='recover and continue from last recorded completed checkpoint')
    cli.add_argument('--rows',type=int,default=100_000_000)
    cli.add_argument('--milestones',default='10000000,100000000')
    cli.add_argument('--cache-rows',type=int,default=16384)
    cli.add_argument('--sqlite-cache-kib',type=int,default=256)
    cli.add_argument('--updates',type=int,default=10000)
    args=cli.parse_args()
    {'build':build, 'replay':replay, 'clone':clone_unbuffered}[args.command](args)
