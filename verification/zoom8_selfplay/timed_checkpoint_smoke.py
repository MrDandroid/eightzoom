"""Exercise the Windows timer, manual stop, and recovery using an isolated rolling checkpoint."""
import argparse
import json
from pathlib import Path
import queue
import shutil
import subprocess
import threading
import time

import psutil

from . import live_training as live
from .checkpoint_cycle_bench import digest, read_events


def stage(manifest, directory):
    directory.mkdir()
    shutil.copyfile(manifest, directory/"manifest.json")
    shutil.copyfile(manifest.parent/"config.json", directory/"config.json")


def exercise(executable, directory, target, *, seconds=None, stop_after=None):
    manifest = live.read(directory/"manifest.json")
    start = manifest["completed_boundary"]
    command = [str(executable), "--resume", "--rolling", "--temporal", "--disk-history",
               "--buckets", str(live.BUCKETS), "--out-dir", str(directory),
               "--live-stop", str(directory/"STOP"), "--target", str(target),
               "--seed", str(manifest["seed"]), "--threads", "1", "--seconds", "900"]
    if seconds is not None:
        command += ["--resident-checkpoint-seconds", str(seconds), "--resident-ack", str(directory/"ack.json")]
    events = queue.Queue()
    saves = []
    clocks = 0
    since = time.monotonic()
    with (directory/"events.jsonl").open("x", encoding="utf-8") as log, (directory/"receipt.json").open("x") as out:
        with subprocess.Popen(command, stdout=out, stderr=subprocess.PIPE, text=True, encoding="utf-8") as proc:
            reader = threading.Thread(target=read_events, args=(proc.stderr, events), daemon=True)
            reader.start()
            try:
                while proc.poll() is None or reader.is_alive() or not events.empty():
                    if time.monotonic()-since > 300 or live.resource_stop(
                            0, psutil.virtual_memory().available, shutil.disk_usage(directory).free, protection_only=True):
                        raise RuntimeError("smoke timeout or insufficient available RAM/disk")
                    try:
                        _, line = events.get(timeout=0.25)
                    except queue.Empty:
                        continue
                    log.write(line)
                    e = json.loads(line)
                    kind = e.get("event")
                    if kind == "checkpoint-clock-started":
                        if e["interval_seconds"] != seconds:
                            raise ValueError("native countdown differs from requested timer")
                        clocks += 1
                    elif kind == "growth-boundary" and stop_after is not None and e["boundary"] >= stop_after:
                        (directory/"STOP").touch()
                    elif kind == "live-checkpoint":
                        boundary = e["boundary"]
                        saved = live.read(e["manifest"])
                        if saved != live.read(directory/"manifest.json") or saved["completed_boundary"] != boundary:
                            raise ValueError("announced an unpublished save")
                        saves.append(boundary)
                        if e["awaiting_ack"]:
                            live.atomic(directory/"ack.json", boundary)
                if proc.returncode:
                    raise RuntimeError(f"trainer exit {proc.returncode}: {log.name}")
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                reader.join()
                proc.stderr.close()
    receipt = live.read(directory/"receipt.json")
    if receipt["status"] != "completed":
        raise ValueError(receipt)
    return dict(start=start, end=receipt["boundary"], seconds=seconds, saves=saves,
                clock_starts=clocks, reason=receipt.get("live_stop_reason"))


def same_policy(directory, other):
    left, right = [live.read(d/"manifest.json") for d in (directory, other)]
    boundary = str(left["completed_boundary"])
    if (left["completed_boundary"] != right["completed_boundary"] or left["snapshots"] != right["snapshots"]
            or left["raw_proofs"][boundary]["sha256"] != right["raw_proofs"][boundary]["sha256"]
            or left["post_sums"]["sha256"] != right["post_sums"]["sha256"]):
        raise ValueError("different raw strategy, average sums, or snapshot history")


def run(source, candidate, job):
    job.mkdir(parents=True, exist_ok=False)
    start = live.read(source)["completed_boundary"]
    target = start + 10_000
    short, reference, recovered, long = [job/s for s in ("timed", "reference", "restore", "manual")]
    stage(source, short)
    timed = exercise(candidate, short, target, seconds=1)
    if len(timed["saves"]) < 2 or timed["saves"][-1] != target or timed["clock_starts"] != len(timed["saves"]):
        raise ValueError(f"timer did not publish an intermediate save and restart its countdown: {timed}")
    stage(source, reference)
    exercise(live.ROLLING_EXE, reference, target)
    stage(short/f'manifest-{timed["saves"][0]}.json', recovered)
    exercise(live.ROLLING_EXE, recovered, target)
    same_policy(reference, short)
    same_policy(reference, recovered)
    stage(source, long)
    manual = exercise(candidate, long, start + 70_000, seconds=1800, stop_after=start + 51_000)
    if (manual["reason"] != "user_stop" or manual["saves"] != [manual["end"]] or manual["clock_starts"] != 1
            or not start + 51_000 <= manual["end"] < start + 70_000):
        raise ValueError(f"unexpected save or lost manual stop: {manual}")
    result = dict(source_sha256=digest(source), native_sha256=digest(candidate), timed=timed,
                  manual=manual, reference_and_recovery_match_raw_average_and_history=True)
    live.atomic(job/"result.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "candidate", "job"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
