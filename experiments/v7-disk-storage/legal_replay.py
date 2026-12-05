"""Replay the exact 60,000 frozen legal paths. No training or new poker sampling."""
import argparse
import array
import concurrent.futures
import json
import mmap
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time

from disk_store import Storage
from run import DEFAULT_SOURCE, digest, write_result
from windows_metrics import Monitor, disk_snapshot, sample_process
from workload import Fixture, HIGH, WORKERS

TRACE = Path("E:/eightzoom/outputs/v7-disk-storage-legal-path-input/trace.bin")
TRACE_SHA256 = "c4ec03b5658684a8218e6d0288f1c15fd06c3bf3c5085a13aa1201a9cbce998c"
SOURCE_SHA256 = "8237ef4624d3212ff99a0ba8fd50a7854a453e4e7eda7b56330b9483da59ca93"
VISITS, DISTINCT, SINGLETONS = 693066, 533294, 502153
HEADER = struct.Struct("<8s21Q")
EVENT = struct.Struct("<QIBBBB")  # exact key, hand, legal actions, average-row flag, chosen action, street
GIB = 1024 ** 3


class Trace:
    def __init__(self, path):
        with Path(path).open("rb") as f:
            self.raw = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        magic, *self.bounds = HEADER.unpack_from(self.raw)
        if (magic != b"V7TRACE1" or self.bounds != sorted(self.bounds)
                or self.bounds[0] != 0 or self.bounds[-1] != VISITS
                or len(self.raw) != HEADER.size + VISITS * EVENT.size):
            self.raw.close()
            raise ValueError("Invalid trace framing or length")

    def partition(self, worker):
        start, end = self.bounds[worker:worker + 2]
        with memoryview(self.raw)[HEADER.size + start*EVENT.size:HEADER.size + end*EVENT.size] as view:
            yield from EVENT.iter_unpack(view)


def check_capacity(monitor):
    if monitor.error is not None:
        raise RuntimeError("Resource sampler failed") from monitor.error
    if (monitor.stats["min_system_available_bytes"] < 4 * GIB
            or monitor.stats["min_disk_free_bytes"] < 50 * GIB):
        raise RuntimeError("Local RAM or disk protection reached")


def update(store, trace, monitor):
    gate = threading.Barrier(WORKERS + 1, timeout=120)
    start = threading.Event()

    def apply(worker):
        gate.wait()
        start.wait()
        for i, (key, _, _, _, slot, _) in enumerate(trace.partition(worker)):
            if i % 1024 == 0:
                check_capacity(monitor)
            store.update(key, slot, 1)
        return threading.get_native_id()

    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        jobs = [pool.submit(apply, w) for w in range(WORKERS)]
        gate.wait()
        t0 = time.perf_counter()
        start.set()
        workers = {j.result() for j in jobs}
        t1 = time.perf_counter()
    if len(workers) != WORKERS:
        raise RuntimeError("Worker count mismatch")
    counters = store.cache_stats()
    if counters["hits"] + counters["misses"] != VISITS or counters["updates"] != VISITS:
        raise ValueError("Cache/update accounting mismatch")
    t2 = time.perf_counter()
    store.checkpoint()
    t3 = time.perf_counter()
    return {"worker_count": len(workers), "updates": VISITS, "update_seconds": t1-t0,
            "checkpoint_seconds": t3-t2, "updates_per_second": VISITS/(t1-t0),
            "durable_updates_per_second": VISITS/(t1 - t0 + t3 - t2), "cache": counters}


def verify_replay(store, fixture, trace):
    # Independent full scan from original payloads, never using value-returning
    # calls from the writer to decide expected values.
    original = {fixture.meta(i)[0]: i for i in range(len(fixture))}
    if len(original) != DISTINCT:
        raise ValueError("Source keys missing/duplicated")
    increments = array.array("I", [0]) * fixture.cells
    visits = array.array("I", [0]) * len(fixture)
    by_street = [0] * 4
    for worker in range(WORKERS):
        previous = 3000*worker - 1
        for key, hand, n, avg, slot, street in trace.partition(worker):
            if (not previous <= hand <= previous + 1 or not 3000*worker <= hand < 3000*(worker+1)):
                raise ValueError("Trace partition altered hand ordering or crossed whole-hand boundary")
            previous = hand
            row = original[key]
            _, offset, original_n, original_avg = fixture.meta(row)
            if (n, avg) != (original_n, original_avg) or slot >= n or street >= len(by_street):
                raise ValueError("Trace diverged from original V7 legal actions")
            increments[offset + slot] += 1
            visits[row] += 1
            by_street[street] += 1
        if previous != 3000*(worker+1) - 1:
            raise ValueError("Incomplete hand partition")
    seen = bytearray(len(fixture))
    rows = cells = 0
    for key,n,avg,actual in store.iter_rows():
        i = original[key]
        if seen[i]:
            raise ValueError("Duplicate stored row")
        seen[i] = 1
        _,n0,avg0,old = fixture.row(i)
        _,offset,_,_ = fixture.meta(i)
        if (n,avg,len(actual)) != (n0,avg0,len(old)):
            raise ValueError(f"Changed action layout for key {key}")
        for slot,(v,got) in enumerate(zip(old,actual)):
            if min(HIGH,v + increments[offset + slot]) != got:
                raise ValueError(f"Restored counter mismatch for key {key} slot {slot}")
        rows += 1
        cells += len(old)
    if ((rows,cells,sum(by_street)) != (DISTINCT,fixture.cells,VISITS)
            or visits.count(1) != SINGLETONS or not all(visits)):
        raise ValueError("Full-table coverage or archived frequency summary mismatch")
    return {"verified_rows":rows,"verified_cells":cells,"updates_verified":sum(by_street),
            "singleton_keys":SINGLETONS,"distinct_keys":DISTINCT,"visits_by_street":by_street}


def child(root,mode):
    p=json.loads((root/"protocol.json").read_text(encoding="utf8"))
    store_path=root/"db"
    monitor=Monitor(store_path).start()
    check_capacity(monitor)
    starting=sample_process()
    store=Storage(store_path, cache_rows=p["cache_rows"], shards=WORKERS, sqlite_cache_kib=256)
    try:
        if mode == "init":
            with Fixture(p["source"]) as fixture:
                store.initialize(fixture)
            store.checkpoint()
            result={"initial_rows":DISTINCT}
        else:
            trace=Trace(p["trace"])
            try:
                if mode=="update":
                    result=update(store,trace,monitor)
                else:
                    with Fixture(p["source"]) as fixture:
                        result=verify_replay(store,fixture,trace)
            finally:
                trace.raw.close()
    finally:
        store.close()
    peak=monitor.stop()
    check_capacity(monitor)
    result.update(pid=os.getpid(),process_start=starting,process_end=sample_process(),
                  sampled=peak,closed_disk=disk_snapshot(store_path))
    write_result(root/f"{mode}.json",result)


def run(args):
    if digest(args.source)!=SOURCE_SHA256 or digest(args.trace)!=TRACE_SHA256:
        raise ValueError("Frozen input or access sequence does not match")
    root=args.output.resolve()
    root.mkdir(parents=True,exist_ok=False)
    (root/"db").mkdir()
    write_result(root/"protocol.json",dict(
        source=str(args.source.resolve()),source_sha256=SOURCE_SHA256,
        trace=str(args.trace.resolve()),trace_sha256=TRACE_SHA256,
        workers=WORKERS,shards=WORKERS,cache_rows=16384,sqlite_cache_kib_per_shard=256,
        scope="Exact keys and chosen actions in 60,000 frozen non-learning uniform legal paths. "
              "Each lookup adds one to its chosen action counter. Each worker replays 3,000 contiguous "
              "whole hands in order; concurrent interleaving varies. Numeric baselines borrowed from V6."))
    results={}
    for mode in ("init","update","verify"):
        subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),str(root),"--mode",mode],check=True)
        results[mode]=json.loads((root/f"{mode}.json").read_text(encoding="utf8"))
    if digest(args.source)!=SOURCE_SHA256 or digest(args.trace)!=TRACE_SHA256:
        raise ValueError("Inputs changed during replay")
    write_result(root/"summary.json",results)
    print(json.dumps({**{k:results["update"][k] for k in
          ("updates","updates_per_second","durable_updates_per_second","cache")},
          **{k: results["verify"][k] for k in ("verified_rows","verified_cells","singleton_keys")}}))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    cli.add_argument("--source",type=Path,default=DEFAULT_SOURCE)
    cli.add_argument("--trace",type=Path,default=TRACE)
    cli.add_argument("--mode",choices=("run","init","update","verify"),default="run")
    args=cli.parse_args()
    if args.mode=="run":
        run(args)
    else:
        child(args.output,args.mode)
