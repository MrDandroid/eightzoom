"""Windows-only local ABBA speed run using the ignored real Trainer benchmark.

Build with cargo test --release --features online-qa --bin zoom8_mccfr --no-run.
Pass the printed test executable, a frozen seed-11 30B config and a NEW output directory.
"""
import argparse
from bisect import bisect_right
import ctypes
from ctypes import wintypes
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

GIB = 1 << 30
TEST = "online_growth_qa::local_performance::run"


class ProcessMemory(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
        (key, ctypes.c_size_t) for key in "peak_rss rss peak_paged paged peak_np np page peak_page".split()
    ]


class HostMemory(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("load", wintypes.DWORD)] + [
        (key, ctypes.c_ulonglong) for key in "total free commit free_commit virt free_virt extended".split()
    ]


def memory(process):
    p, h = ProcessMemory(), HostMemory()
    p.size, h.size = ctypes.sizeof(p), ctypes.sizeof(h)
    handle = wintypes.HANDLE(int(process._handle))
    if not ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(p), p.size):
        raise ctypes.WinError()
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(h)):
        raise ctypes.WinError()
    return h.free, p.peak_rss


def windows(report, first_iteration=0):
    samples = report["samples"]
    start = report["training_start"] if not first_iteration else next(
        r[1] for r in samples if r[0] == first_iteration
    )
    samples = [r for r in samples if r[0] > first_iteration]
    end = samples[-1][1]
    stamps = [r[1] for r in samples]
    counts = [first_iteration] + [r[0] for r in samples]
    # A 5 s moving window changes only at a completed batch or 5 s after one.
    # Include both sides of each boundary, so a pause is not interpolated away.
    growth = [r for r in samples if r[4]]
    gstarts, gends = [r[2] for r in growth], [r[3] for r in growth]
    breaks = {start+5, end}
    for ts in stamps:
        breaks.update([ts, ts+5])
    for a, b in zip(gstarts, gends):
        breaks.update([a, b+5])
    min_5 = min_growth = None
    for origin in breaks:
        for t in (origin, math.nextafter(origin, -math.inf), math.nextafter(origin, math.inf)):
            if not start+5 <= t <= end:
                continue
            rate = (counts[bisect_right(stamps, t)] - counts[bisect_right(stamps, t-5)])/5
            min_5 = rate if min_5 is None else min(min_5, rate)
            i = bisect_right(gends, t-5)
            if i < len(gstarts) and gstarts[i] < t:
                min_growth = rate if min_growth is None else min(min_growth, rate)
    evenly = []
    for i in range(max(0, int((end-start-5)*10)+1)):
        t = start+5+i/10
        evenly.append((counts[bisect_right(stamps, t)]-counts[bisect_right(stamps, t-5)])/5)
    evenly.sort()
    return {"min_rolling_5s_ips": min_5, "min_growth_5s_ips": min_growth,
            "p10_rolling_5s_ips": evenly[int(0.1*(len(evenly)-1))] if evenly else None,
            "window_grid_fraction_below_4000": sum(v<4000 for v in evenly)/len(evenly) if evenly else None,
            "window_grid_fraction_at_most_3347": sum(v<=3347 for v in evenly)/len(evenly) if evenly else None,
            "training_seconds":end-start,
            "training_ips":(report["iterations"]-first_iteration)/(end-start),
            "index_growth_boundaries":len(growth), "index_growth_seconds":sum(r[3]-r[2] for r in growth)}


def summarize(directory):
    groups = {}
    attribution = []
    for r in json.loads((directory/"results.json").read_bytes()):
        name = "round-%d-%s" % (r["number"], r["arm"])
        raw = json.loads((directory/name/"measurement.json").read_bytes())
        samples = raw["samples"]
        expansion = [x for x in samples if x[4]]
        consecutive = max((sum(1 for _ in seq) for k,seq in itertools.groupby(samples,key=lambda x:x[4]) if k),default=0)
        # Overlap with a sliding 5s interval peaks at a split end or at a split start plus five.
        def overlap(t):
            return sum(max(0, min(t,x[3])-max(t-5,x[2])) for x in expansion)
        peak = max((overlap(t) for x in expansion for t in (x[2]+5,x[3])), default=0)
        groups.setdefault(r["arm"],[]).append(dict(r, elapsed=raw["end"], burst=consecutive, overlap=peak))
        attribution.append(dict(arm=name, whole=raw["end"], admit_s=sum(x[3]-x[2] for x in samples),
                                updates_and_joined_s=sum(x[1]-x[3] for x in samples),
                                migration_s=sum(x[3]-x[2] for x in expansion), load_startup_s=raw["training_start"]))
    comparison = {}
    for arm, runs in groups.items():
        comparison[arm] = dict(weighted_ips=sum(r["iterations"] for r in runs)/sum(r["elapsed"] for r in runs),
            observed_lowest_5s=min((r["min_rolling_5s_ips"] for r in runs if r["min_rolling_5s_ips"] is not None),default=None),
            observed_lowest_5s_with_split=min((r["min_growth_5s_ips"] for r in runs if r["min_growth_5s_ips"] is not None),default=None),
            peak_rss_gib=max(r["peak_rss_gib"] for r in runs), peak_consecutive_split_batches=[r["burst"] for r in runs],
            max_split_wall_in_5s=[r["overlap"] for r in runs], peak_index_growths=[r["index_growth_boundaries"] for r in runs],
            second_half_ips=[r["aligned_late_phase"]["training_ips"] for r in runs],nodes_to_iterations=[r["nodes"]/r["iterations"] for r in runs])
    a,b=comparison["A"],comparison["B"]
    comparison["relative_pooled_gain"]=b["weighted_ips"]/a["weighted_ips"]-1
    comparison["lowest_5s_gain"]=(b["observed_lowest_5s"]/a["observed_lowest_5s"]-1
                                   if a["observed_lowest_5s"] and b["observed_lowest_5s"] is not None else None)
    (directory/"comparison.json").write_text(json.dumps(comparison,indent=2))
    (directory/"time-attribution.json").write_text(json.dumps(attribution,indent=2))


def execute(args):
    args.output.mkdir(exist_ok=False)
    config = args.config.read_bytes()
    cfg = json.loads(config)
    assert cfg["seed"] == 11 and cfg["planned_iterations"] == 30_000_000_000
    assert args.iterations % 512 == 0 and 0 < args.iterations < cfg["schedule"]["discount_interval"]
    plan = dict(sha256=hashlib.sha256(config).hexdigest(), binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest(),
                iterations=args.iterations, workers=20, order=args.order, window_seconds=5,
                windows="all full rolling windows from first admission through final completed batch, without interpolation",
                reported_low_speed_band="below 4000 and at most 3347 iterations/s; 0.1s grid for time shares",
                aligned_late_phase="second half by completed iterations, to independently compare after warmup",
                portable_production_flags=args.production_flags,
                limits={"free_ram_gib":4,"free_disk_gib":50})
    (args.output/"plan.json").write_text(json.dumps(plan, indent=2))
    rows = []
    for i,mode in enumerate(args.order):
        run = args.output/("round-%d-%s"%(i+1,mode))
        run.mkdir()
        (run/"config.json").write_bytes(config)
        env = {k:v for k,v in os.environ.items() if not k.startswith(("ZOOM8_", "RAYON_"))}
        env.update(ZOOM8_ONLINE_GROWTH="1", ZOOM8_PACED_GROWTH="1" if mode=="B" else "0",
                   ZOOM8_THREADS="20", RAYON_NUM_THREADS="20",
                   ZOOM8_LOCAL_AB_ITERS=str(args.iterations), ZOOM8_LOCAL_AB_DIR=str(run))
        if args.production_flags:
            env.update(ZOOM8_LOCAL_AB_PRODUCTION_FLAGS="1", ZOOM8_FAST_CLAIMS="1",
                       ZOOM8_COMBINE_CLAIMS="1", ZOOM8_PARALLEL_LEDGER="1")
        minima,peak = None,0
        log_path = args.output/(run.name + ".log")
        with log_path.open("wb") as log:
            proc = subprocess.Popen([args.binary, "--exact", TEST, "--ignored", "--nocapture", "--test-threads=1"],
                                    stdout=log,stderr=subprocess.STDOUT,env=env)
            try:
                while proc.poll() is None:
                    free,rss = memory(proc)
                    minima = free if minima is None else min(minima, free)
                    peak = max(peak,rss)
                    if free < 4*GIB or shutil.disk_usage(run).free < 50*GIB:
                        raise RuntimeError("local benchmark reached its physical resource floor")
                    time.sleep(.25)
                if proc.returncode:
                    raise RuntimeError("training process failed; see "+str(log_path))
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
        r = json.loads((run/"measurement.json").read_bytes())
        assert r["iterations"]==args.iterations and r["workers"]==20 and r["batch"]==256 and r["config_sha256"]==plan["sha256"]
        assert r.get("portable_production_flags", False) == args.production_flags
        result = {k:r[k] for k in ("iterations","rows","nodes","slots","initial_capacity","final_capacity")}
        result.update(windows(r), arm=mode, number=i+1, peak_rss_gib=peak/GIB, min_free_gib=minima/GIB,
                      whole_ips=r["iterations"]/r["end"], preparation_seconds=r["training_start"],
                      aligned_late_phase=windows(r, args.iterations//2))
        rows.append(result)
        (args.output/"results.json").write_text(json.dumps(rows,indent=2))
        print(json.dumps(result), flush=True)
    summarize(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary","config","output"):
        parser.add_argument("--"+key, type=lambda x: Path(x).absolute(), required=True)
    parser.add_argument("--iterations", type=int, default=786432)
    parser.add_argument("--order", choices=("ABBA","AB"), default="ABBA")
    parser.add_argument("--production-flags", action="store_true",
                        help="enable the server's portable allocator, chunk preparation and partitioned ledger paths")
    execute(parser.parse_args())
