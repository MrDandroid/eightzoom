"""Compare two cold launches to two durable checkpoints in one process on a fixed seed."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import psutil

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from verification.zoom8_selfplay.score import read_state

ROOT = Path("E:/eightzoom")
SOURCE = ROOT / "outputs/zoom8-live-training-test-rolling-1796276974303775700/model"
BUCKETS = ROOT / "data/eightzoom-real-v1-20261124/buckets-200"
BASE = ROOT / "build/zoom8-rolling-v1/release/train_growth.exe"
EVAL = BASE.with_name("evaluate_growth.exe")
GIB = 1024**3
DEAL_SEED = 27669543361
START, MID, END = 22000, 26000, 30000


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def stage_model(directory, source, boundary):
    directory.mkdir(parents=True)
    shutil.copyfile(source / "config.json", directory / "config.json")
    shutil.copyfile(source / f"manifest-{boundary}.json", directory / "manifest.json")


def invoke(args, log):
    def measure():
        return psutil.virtual_memory().available, shutil.disk_usage(log.parent).free

    def guarded(ram, disk):
        return ram >= 4 * GIB and disk >= 50 * GIB

    ram, disk = measure()
    if not guarded(ram, disk):
        raise RuntimeError("RAM/disk guard prevents start")
    metrics = {"min_free_ram": ram, "min_free_disk": disk, "peak_rss": 0}
    stop = threading.Event()
    phases = defaultdict(float)
    phase = "launch"
    start = phase_start = time.perf_counter()
    command = [str(a) for a in args]
    with log.open("x", encoding="utf-8", newline="\n") as f, subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8"
    ) as p:
        proc = psutil.Process(p.pid)
        def monitor():
            while not stop.is_set():
                ram, disk = measure()
                metrics["min_free_ram"] = min(metrics["min_free_ram"], ram)
                metrics["min_free_disk"] = min(metrics["min_free_disk"], disk)
                if not guarded(ram, disk):
                    p.kill()
                    return
                try:
                    metrics["peak_rss"] = max(metrics["peak_rss"], proc.memory_info().rss)
                except psutil.NoSuchProcess:
                    return
                stop.wait(0.25)
        monitor_thread = threading.Thread(target=monitor)
        monitor_thread.start()
        try:
            for line in p.stdout:
                t = time.perf_counter()
                f.write(json.dumps({"elapsed_s": t-start, "line": line.rstrip()})+"\n")
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if msg.get("event") == "live-stage":
                    phases[phase] += t-phase_start
                    phase, phase_start = msg["stage"], t
            code = p.wait()
        finally:
            stop.set()
            monitor_thread.join()
    now = time.perf_counter()
    phases[phase] += now-phase_start
    result = dict(command=command, wall_s=now-start, phases_s=dict(phases), exit=code, **metrics)
    write(log.with_suffix(".result.json"), result)
    if code:
        raise RuntimeError(f"command exited {code}; see {log}")
    return result


def train(model, native, target, resident, label):
    args = [native, "--rolling", "--disk-history", "--temporal", "--resume",
            "--buckets", BUCKETS, "--out-dir", model, "--live-stop", model/"STOP",
            "--target", target, "--seed", 11, "--threads", 1, "--seconds", 1800]
    if resident:
        args.extend(["--resident-checkpoint-every", MID-START])
    result = invoke(args, model.parent/(label+".jsonl"))
    observed = read(model/"manifest.json")["completed_boundary"]
    if observed != target:
        raise ValueError(f"expected {target}, reached {observed}")
    return result


def evaluate(model, boundary, job):
    path = job / f"{model.name}-{boundary}-eval.jsonl"
    invoke([EVAL, model/f"manifest-{boundary}.json", BUCKETS, 16, DEAL_SEED, path,
            "--live-checkpoint"], job / f"{model.name}-{boundary}-eval-trace.jsonl")
    rows = [json.loads(l) for l in path.read_bytes().splitlines()]
    assert rows[0]["deck_seed"] == DEAL_SEED and rows[0]["clusters_per_field"] == 16
    assert rows[-1]["unchanged_after_evaluation"] and rows[-1]["consumed_sha256"] == rows[0]["consumed_sha256"]
    summary = next(r for r in rows if r["type"] == "summary")
    assert summary["complete_hands"] == 16*3*8
    assert summary["illegal_count"] == 0 and summary["conservation_failures"] == 0
    clusters = [r for r in rows if r["type"] == "cluster"]
    outcomes = {(r["field"], r["cluster"]): (r["returns_ticks"], r["rake_ticks"]) for r in clusters}
    assert len(clusters) == len(outcomes) == 48
    return dict(counts=summary["counts"], outcomes=outcomes)


def exported(model, boundary, job):
    path = job / f"{model.name}-{boundary}-export"
    invoke([EVAL, model/f"manifest-{boundary}.json", BUCKETS, 1, DEAL_SEED, path,
            "--live-checkpoint", "--export-post-average"],
           job / f"{model.name}-{boundary}-export-trace.jsonl")
    return path / "average.bin"


def identical_table(left, right):
    if digest(left) == digest(right):
        return True
    # A multithreaded readback may permute hash-table slots while retaining the keyed mapping.
    ra, wa = read_state(left)
    rb, wb = read_state(right)
    assert np.array_equal(wa, wb) and np.array_equal(np.sort(ra, order="key"), np.sort(rb, order="key"))
    return False


def compare(left, right, boundary, job, reference_result, reference_export):
    a, b = [read(model/f"manifest-{boundary}.json") for model in (left, right)]
    raw, sums = [], []
    for m in (a, b):
        raw.append(Path(m["raw_proofs"][str(boundary)]["path"]))
        sums.append(Path(m["post_sums"]["path"]))
    same_raw = identical_table(*raw)
    assert digest(sums[0]) == digest(sums[1])
    assert a["snapshots"] == b["snapshots"]
    assert a["profile"] == b["profile"]
    assert reference_result == evaluate(right,boundary,job)
    same_export = identical_table(reference_export, exported(right,boundary,job))
    return dict(boundary=boundary, candidate=right.name, raw_byte_identical=same_raw, all_raw_values_and_keys_equal=True,
                average_file_byte_identical=same_export, all_average_keys_and_weights_equal=True,
                snapshot_sums_sha256=digest(sums[1]), identical_frame_metadata=len(a["snapshots"]),
                identical_returns_rake_and_coverage=True, hands=16*3*8)


def run(args):
    job, old, new = args.job.resolve(), args.old.resolve(), args.new
    baseline, resident, restored = [job/name for name in ("baseline","resident","restored")]
    if args.mode == "baseline":
        job.mkdir(parents=True, exist_ok=False)
        write(job/"inputs.json", dict(start=START, mid=MID, end=END, source=str(SOURCE),
              source_sha256=digest(SOURCE/f"manifest-{START}.json"), native_sha256=digest(old),
              evaluator_sha256=digest(EVAL), threads=1, paired_clusters=16, deck_seed=DEAL_SEED))
        stage_model(baseline, SOURCE, START)
        results = [train(baseline,old,n,False,f"baseline-{n}") for n in (MID,END)]
        write(job/"baseline.json", results)
        return
    if args.mode == "resident":
        assert new is not None
        new = new.resolve()
        before = digest(new)
        stage_model(resident, SOURCE, START)
        result = train(resident,new,END,True,"resident-cycle")
        result["native_sha256"] = digest(new)
        assert result["native_sha256"] == before
        write(job/"resident.json", result)
        return
    stage_model(restored, resident, MID)
    # Require a separate cold process using the original binary to accept the saved generation.
    train(restored,old,END,False,"resume-interior")
    checks = []
    for n in (MID,END):
        ref = evaluate(baseline,n,job)
        reference_export = exported(baseline,n,job)
        checks.append(compare(baseline,resident,n,job,ref,reference_export))
        if n == END:
            checks.append(compare(baseline,restored,n,job,ref,reference_export))
    old_runs = read(job/"baseline.json")
    new_run = read(job/"resident.json")
    old_seconds = sum(r["wall_s"] for r in old_runs)
    new_seconds = new_run["wall_s"]
    inputs = read(job/"inputs.json")
    assert inputs["source_sha256"] == digest(SOURCE/f"manifest-{START}.json")
    assert inputs["native_sha256"] == digest(old) and inputs["evaluator_sha256"] == digest(EVAL)
    write(job/"verify.json",dict(
        checks=checks, baseline_seconds=old_seconds, resident_seconds=new_seconds,
        speedup=old_seconds/new_seconds, intervals=[MID-START, END-MID],
        inputs=inputs, native_resident_sha256=new_run["native_sha256"],
        baseline_processes=old_runs, resident_process=new_run, raw_directory=str(job),
        timing_scope="One fixed-seed pair; two 4k checkpoint intervals, 1 worker. Wall time includes save and verification.",
        comparison="Raw and average files compared bytewise first. If bytes differ, sort all index rows by key, compare all row fields and compare every arena weight at its physical offset.",
        raw_trace_sha256={p.name: digest(p) for p in sorted(job.glob("*.jsonl"))},
    ))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job",type=Path)
    parser.add_argument("mode",choices=("baseline","resident","verify"))
    parser.add_argument("--new",type=Path)
    parser.add_argument("--old",type=Path,default=BASE)
    run(parser.parse_args())
