"""Replay the frozen seed-11 visit mix in twenty concurrent workers.

python -B growing_bench.py E:/eightzoom/outputs/v7-growing-disk-v1/input NEW_RESULT_DIRECTORY

Every arm uses the same growing storage implementation and durability boundary.
Only the number of pending rows per write batch differs. Four fresh stores
are run sequentially, in counterbalanced order. Verification uses a separate
process, to keep its full-table oracle out of the writer's memory measurement.
"""
import argparse
import json
import math
import os
import sqlite3
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

from benchmark_io import timed
from legal_replay import check_capacity
from run import scaled_space, write_result
from windows_metrics import Monitor, disk_snapshot, sample_process


WORKERS = 20
CACHE_ROWS = 16384
BATCH_ROWS = (1, 256, 256, 1)


def settings(batch):
    return dict(cache_rows=CACHE_ROWS, shards=WORKERS, sqlite_cache_kib=256, batch_rows=batch)


def latency(values):
    if not values:
        return None
    series = sorted(values)
    return {f"p{pct}_us": series[math.ceil(pct * len(series) / 100) - 1] / 1000
            for pct in (50, 95, 99)} | {"samples": len(series)}


def play_half(store, pool, streams, lengths, monitor):
    gate = threading.Barrier(WORKERS)

    def worker(w):
        gate.wait(timeout=60)
        created = changed = visits = 0
        first_times, repeat_times = [], []
        for key, n, avg, cell, delta in islice(streams[w], lengths[w]):
            if visits % 2048 == 0:
                check_capacity(monitor)
            sample = visits % 256 == w
            if sample:
                before = time.perf_counter_ns()
            fresh, values = store.visit(key, n, avg, cell, delta)
            if sample:
                (first_times if fresh else repeat_times).append(time.perf_counter_ns() - before)
            if len(values) != n * (1 + avg):
                raise ValueError(f"Visit returned a different action layout for {key}")
            created += fresh
            changed += cell is not None
            visits += 1
        if visits != lengths[w]:
            raise ValueError("Incomplete per-worker input")
        return visits, created, changed, threading.get_native_id(), first_times, repeat_times

    stats = list(pool.map(worker, range(WORKERS)))
    if len({r[3] for r in stats}) != WORKERS:
        raise ValueError("Did not use twenty simultaneous worker threads")
    return dict(visits=sum(r[0] for r in stats), created=sum(r[1] for r in stats),
                changed=sum(r[2] for r in stats),
                first_visit_latency=latency([t for r in stats for t in r[4]]),
                repeat_visit_latency=latency([t for r in stats for t in r[5]]))


def trial_phase(args):
    from growing_store import GrowingStore
    from growing_trace import Trace, verify

    trial = args.output
    db = trial / "db"
    db.mkdir(exist_ok=True)
    config = settings(args.batch)
    monitor = Monitor(db, interval=.10).start()
    report = dict(pid=os.getpid(), config=config)
    try:
        check_capacity(monitor)
        start = time.perf_counter()
        store = GrowingStore(db, **config)
        report["open_seconds"] = time.perf_counter() - start
        report["before_work"] = sample_process()
        try:
            if args.phase == "verify":
                report["verification"] = timed(lambda: verify(args.input, store.iter_rows()), db)
            else:
                with Trace(args.input) as trace, ThreadPoolExecutor(WORKERS) as pool:
                    if trace.workers != WORKERS:
                        raise ValueError("Trace worker count mismatch")
                    streams = [iter(trace.partition(w)) for w in range(WORKERS)]
                    first = [length // 2 for length in trace.counts]
                    totals = [length - initial for length, initial in zip(trace.counts, first)]
                    halves = []
                    for lengths in (first, totals):
                        work = timed(lambda: play_half(store, pool, streams, lengths, monitor), db)
                        before_save = store.stats()
                        save = timed(store.checkpoint, db)
                        halves.append(dict(work=work, before_checkpoint=before_save,
                                           checkpoint=save, after_checkpoint=store.stats()))
                        check_capacity(monitor)
                    if any(next(stream, None) is not None for stream in streams):
                        raise ValueError("Trace has trailing visits")
                    visits = sum(half["work"]["result"]["visits"] for half in halves)
                    created = sum(half["work"]["result"]["created"] for half in halves)
                    if (visits, created) != (trace.visits, trace.distinct):
                        raise ValueError(f"Original distinct/visit totals mismatch: {created}/{visits}")
                    report.update(halves=halves, visits=visits, created=created)
        finally:
            report["close"] = timed(store.close, db)
        report["closed_disk"] = disk_snapshot(db)
    finally:
        report["resources"] = monitor.stop()
    check_capacity(monitor)
    write_result(trial / f"{args.phase}.json", report)


def summarize(output):
    trials = []
    for i, batch in enumerate(BATCH_ROWS, start=1):
        trial = output / f"{i:02d}-b{batch}"
        replay = json.loads((trial / "replay.json").read_text(encoding="utf8"))
        verify = json.loads((trial / "verify.json").read_text(encoding="utf8"))
        visits, keys = replay["visits"], replay["created"]
        seconds = sum(h["work"]["seconds"] for h in replay["halves"])
        save = sum(h["checkpoint"]["seconds"] for h in replay["halves"])
        resources = replay["resources"]
        final_bytes = replay["closed_disk"]["allocated_bytes"]
        activity = [h[k] for h in replay["halves"] for k in ("work", "checkpoint")]
        process_io = {k: sum(unit["process_io"][k] for unit in activity)
                      for k in ("process_read_bytes", "process_write_bytes", "cpu_seconds")}
        volume = {k: sum(unit["volume_io"][k] for unit in activity)
                  for k in ("read_bytes", "write_bytes") if all(k in u["volume_io"] for u in activity)}
        trials.append(dict(trial=trial.name, batch=batch, visits=visits, keys=keys,
                           repeats=visits - keys, work_s=seconds, checkpoint_s=save,
                           visits_per_s=visits / seconds, durable_visits_per_s=visits / (seconds + save),
                           peak_working_set_bytes=resources["peak_working_set_bytes"],
                           peak_private_commit_bytes=resources["peak_private_commit_bytes"],
                           final_allocated_bytes=final_bytes,
                           peak_sampled_disk_bytes=resources["peak_sampled_allocated_bytes"],
                           estimated_decimal_gb_per_100m=scaled_space(keys, final_bytes)["decimal_GB_per_100m"],
                           reopen_s=verify["open_seconds"], verify_s=verify["verification"]["seconds"],
                           process_io=process_io, volume_io_including_other_activity=volume,
                           store_totals=replay["halves"][-1]["after_checkpoint"],
                           verification=verify["verification"]["result"]))
    medians = {}
    for batch in sorted(set(BATCH_ROWS)):
        group = [x for x in trials if x["batch"] == batch]
        medians[str(batch)] = {k: statistics.median(x[k] for x in group)
                               for k in group[0] if k != "batch" and isinstance(group[0][k], (int, float))}
    comparisons = [dict(single=single["trial"], batch=batch["trial"],
                        work_speedup=batch["visits_per_s"] / single["visits_per_s"],
                        durable_speedup=batch["durable_visits_per_s"] / single["durable_visits_per_s"])
                   for single, batch in ((trials[0], trials[1]), (trials[3], trials[2]))]
    return dict(trials=trials, medians=medians, adjacent_pairs=comparisons)


def main(args):
    if args.phase:
        trial_phase(args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    write_result(args.output / "protocol.json",
                 dict(input=str(args.input), order=BATCH_ROWS, workers=WORKERS, cache_rows=CACHE_ROWS,
                      sqlite_cache_kib_per_shard=256, checkpoints=2, fsync_policy="same in both arms",
                      python=sys.version, sqlite=sqlite3.sqlite_version,
                      gil_enabled=sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else None,
                      ram_floor_bytes=4*2**30, disk_floor_bytes=50*2**30,
                      conditions="Fresh empty store per arm. Fresh verifier process. Default OS cache. "
                                 "Two checkpoints at fixed thread input boundaries, midpoint and end. "
                                 "No self-play. Closed disk measures storage backend only."))
    for i, batch in enumerate(BATCH_ROWS, start=1):
        trial = args.output / f"{i:02d}-b{batch}"
        trial.mkdir()
        for phase in ("replay", "verify"):
            subprocess.run([sys.executable, "-B", __file__, str(args.input), str(trial),
                            "--phase", phase, "--batch", str(batch)], check=True)
        replay = json.loads((trial / "replay.json").read_text(encoding="utf8"))
        print(trial.name, replay["visits"], replay["created"],
              [round(h["work"]["seconds"], 2) for h in replay["halves"]], flush=True)
    write_result(args.output / "summary.json", summarize(args.output))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--phase", choices=("replay", "verify"))
    cli.add_argument("--batch", type=int, default=256)
    main(cli.parse_args())
