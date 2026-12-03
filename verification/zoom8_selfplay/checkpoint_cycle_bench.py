"""Time two real 50k autosave cycles from an immutable checkpoint on Windows.

Run as a module with BASE_MANIFEST EXISTING_TRAINER NEW_OR_EXISTING_JOB_DIR
and either 'restart' or 'resident'. Use the same job directory for both arms.
All training writes go into new per-arm directories.
"""
import argparse
from collections import Counter
from functools import partial
import hashlib
import json
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time

import psutil

from . import live_training as live
from .resource_estimator import host_info


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_events(stream, events):
    for line in stream:
        events.put((time.perf_counter(), line))


def measure(command, dest, start_iteration, target, ack=None):
    elapsed = Counter()
    phase = "launch"
    batches = 0
    min_ram = psutil.virtual_memory().available
    peak_rss = 0
    started = last = time.perf_counter()
    events = queue.Queue()
    with (dest.with_suffix(".jsonl")).open("x", encoding="utf8") as log, dest.with_suffix(".stdout").open("x") as out:
        with subprocess.Popen(command, stdout=out, stderr=subprocess.PIPE, text=True, encoding="utf8") as p:
            worker = threading.Thread(target=read_events, args=(p.stderr, events), daemon=True)
            worker.start()
            proc = psutil.Process(p.pid)
            try:
                while p.poll() is None or worker.is_alive() or not events.empty():
                    available = psutil.virtual_memory().available
                    min_ram = min(min_ram, available)
                    if live.resource_stop(0, available, shutil.disk_usage(dest.parent).free, protection_only=True):
                        raise RuntimeError("benchmark reached system RAM or disk protection floor")
                    try:
                        peak_rss = max(peak_rss, proc.memory_info().rss)
                    except psutil.NoSuchProcess:
                        pass
                    try:
                        now, line = events.get(timeout=0.25)
                    except queue.Empty:
                        continue
                    try:
                        e = json.loads(line)
                    except ValueError:
                        e = {"message": line.strip()}
                    if e.get("event") == "live-stage":
                        elapsed[phase] += now - last
                        phase, last = e["stage"], now
                    if e.get("event") == "growth-boundary":
                        batches += 1
                    if ack and e.get("event") == "live-checkpoint" and e["boundary"] < target:
                        ack(e)
                    log.write(json.dumps({"wall_s": now-started, **e})+"\n")
                    log.flush()
                worker.join()
                if p.returncode:
                    raise RuntimeError(f"native exit {p.returncode}; see {log.name}")
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait()
                p.stderr.close()
    end = time.perf_counter()
    elapsed[phase] += end - last
    receipts = [json.loads(line) for line in dest.with_suffix(".stdout").read_text().splitlines() if line.strip()]
    if not receipts or receipts[-1].get("status") != "completed" or receipts[-1].get("boundary") != target:
        raise RuntimeError(f"no completion receipt for {target}")
    if batches * 1000 != target - start_iteration:
        raise RuntimeError(f"stopped early: {batches} batches from {start_iteration}")
    return dict(wall_seconds=end-started, phases_seconds=elapsed, batches=batches,
                min_available_ram=min_ram, peak_working_set=peak_rss)


def admit_next_cycle(event, arm, ack_path, parent):
    number = event["boundary"]
    version = arm/f"manifest-{number}.json"
    saved = live.read(version)
    if (not event["awaiting_ack"] or not version.samefile(event["manifest"])
            or saved != live.read(arm/"manifest.json") or saved["completed_boundary"] != number
            or saved["last_session"]["resume_from"] != parent["completed_boundary"]
            or saved["parent_raw_sha256"] != parent["raw_proofs"][str(parent["completed_boundary"])]["sha256"]):
        raise ValueError("intermediate durable generation does not match its parent")
    if live.resource_stop(0, psutil.virtual_memory().available,
                          shutil.disk_usage(arm).free - live.checkpoint_disk_reserve(saved),
                          protection_only=True):
        raise RuntimeError("insufficient resources for next checkpoint")
    live.atomic(ack_path, number)


def compare_cycles(job):
    totals = {}
    for mode in ("restart", "resident"):
        arm = live.read(job/mode/"result.json")
        phases = Counter()
        for call in arm["calls"]:
            phases.update(call["phases_seconds"])
        totals[mode] = {
            "wall_seconds": arm["wall_seconds"],
            "iterations": arm["iterations"],
            "durable_iterations_per_hour": arm["durable_iterations_per_hour"],
            "startup_and_restore_seconds": sum(v for k, v in phases.items() if k not in {"training", "saving_checkpoint"}),
            "training_and_batch_snapshots_seconds": phases["training"],
            "save_verify_and_publish_seconds": phases["saving_checkpoint"],
            "peak_process_working_set_bytes": max(call["peak_working_set"] for call in arm["calls"]),
            "minimum_system_available_bytes": min(call["min_available_ram"] for call in arm["calls"]),
            "executable_sha256": arm["exe_sha256"],
        }
    old, new = totals["restart"], totals["resident"]
    if old["iterations"] != new["iterations"]:
        raise ValueError("arms completed different iteration counts")
    return {
        "restart": old,
        "resident": new,
        "seconds_saved": old["wall_seconds"] - new["wall_seconds"],
        "throughput_ratio": new["durable_iterations_per_hour"] / old["durable_iterations_per_hour"],
        "scope": "Same immutable starting checkpoint and Store capacities. One Windows run per arm. "
                 "OS file cache not reset. Timing includes native launch, durable saves and controller acknowledgement "
                 "in resident mode. Separate intermediate restore is excluded. No evaluation of playing strength.",
    }


def run(source, exe, job, mode, workers, verify_reader=None):
    source, exe, job = source.resolve(), exe.resolve(), job.resolve()
    job.mkdir(exist_ok=True, parents=True)
    frozen = job/"protocol.json"
    m = live.read(source)
    budget = live.continuous_budget()
    if not frozen.exists():
        capacity = live.plan_from_manifest(m, workers, budget, host_info().bucket_bytes, protection_only=True)
        live.atomic(frozen, dict(source=str(source), manifest_sha256=digest(source),
                    source_iteration=m["completed_boundary"], workers=workers, capacity=capacity,
                    cycle=50000, cycles=2, ram_floor=4*live.GIB, disk_floor=50*live.GIB))
    freeze = live.read(frozen)
    if digest(source) != freeze["manifest_sha256"] or workers != freeze["workers"]:
        raise ValueError("different starting model or worker count")
    capacity = freeze["capacity"]
    if shutil.disk_usage(job).free < 50*live.GIB + 2*live.checkpoint_disk_reserve(m):
        raise ValueError("insufficient disk for both durable saves")
    arm = job/mode
    arm.mkdir()
    shutil.copyfile(source, arm/"manifest.json")
    shutil.copyfile(source.parent/"config.json", arm/"config.json")
    initial = freeze["source_iteration"]
    cycle = freeze["cycle"]
    end = initial + 2*cycle
    calls = [initial+cycle, end] if mode=="restart" else [end]
    results = []
    before = initial

    def native_command(program, output, target):
        return [str(program), "--seed", str(m["seed"]), "--target", str(target),
            "--buckets", str(live.BUCKETS), "--out-dir", str(output), "--resume", "--temporal",
            "--disk-history", "--rolling", "--allocation-slots", str(capacity["allocation_slots"]),
            "--index-infosets", str(capacity["index_max_infosets"]),
            "--live-memory-bytes", str(live.continuous_budget()), "--seconds", "36000",
            "--live-stop", str(output/"STOP"), "--threads", str(workers)]

    for target in calls:
        command = native_command(exe, arm, target)
        ack = None
        if mode=="resident":
            ack_path = arm/"ack.json"
            command.extend(["--resident-checkpoint-every", str(cycle), "--resident-ack", str(ack_path)])
            ack = partial(admit_next_cycle, arm=arm, ack_path=ack_path, parent=m)
        results.append(measure(command, arm/str(target), before, target, ack))
        before = target
    for boundary in [initial+cycle,end]:
        saved = live.read(arm/f"manifest-{boundary}.json")
        if saved["completed_boundary"] != boundary or saved["post_model"]["storage"] != live.ROLLING:
            raise ValueError("rolling recovery generation missing")
    secs = sum(r["wall_seconds"] for r in results)
    live.atomic(arm/"result.json", dict(iterations=2*cycle, exe_sha256=digest(exe),
                wall_seconds=secs, durable_iterations_per_hour=2*cycle*3600/secs, calls=results))
    if verify_reader:
        proof = arm/"independent-restore"
        proof.mkdir()
        middle = initial + cycle
        shutil.copyfile(arm/f"manifest-{middle}.json", proof/"manifest.json")
        shutil.copyfile(arm/"config.json", proof/"config.json")
        reader = verify_reader.resolve()
        result = measure(native_command(reader, proof, middle), proof/"restore", middle, middle)
        result.update(reader_sha256=digest(reader), boundary=middle,
                      manifest_sha256=digest(proof/"manifest.json"))
        if result["phases_seconds"].get("loading_checkpoint", 0) <= 0:
            raise ValueError("independent reader did not load the checkpoint")
        live.atomic(proof/"result.json", result)
    if mode == "resident" and (job/"restart"/"result.json").is_file():
        live.atomic(job/"comparison.json", compare_cycles(job))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "exe", "job"):
        parser.add_argument(name, type=Path)
    parser.add_argument("mode", choices=["restart","resident"])
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--verify-reader", type=Path, help="freshly load the intermediate durable save using this independent trainer")
    run(**vars(parser.parse_args()))
