"""Run the fixed field and sample size once, then verify individual hands before scoring."""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil

from protocol import HERE, OUTPUT, publish, read, sha

SEALED = "79a7ff6438d9a8b72fba63ae2b8486c7fc0514b5e205c09afe0a0c895a701bdc"
EXE = OUTPUT.parent / (HERE.name+"-build") / "target/release/single_raise_budget.exe"
GIB = 2**30


def execute(command, directory, label):
    start = time.monotonic()
    min_available = psutil.virtual_memory().available
    min_disk = shutil.disk_usage(directory).free
    peak = 0

    def check():
        if min_available < 4*GIB or min_disk < 50*GIB:
            raise RuntimeError("local memory or disk safety floor reached")

    check()
    with (directory/(label+".log")).open("xb") as log, subprocess.Popen(
            [str(arg) for arg in command], stdout=log, stderr=subprocess.STDOUT) as proc:
        watch = psutil.Process(proc.pid)
        try:
            while proc.poll() is None:
                min_available = min(min_available, psutil.virtual_memory().available)
                min_disk = min(min_disk, shutil.disk_usage(directory).free)
                check()
                try:
                    peak = max(peak, watch.memory_info().rss)
                except psutil.NoSuchProcess:
                    pass
                time.sleep(.5)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"{label} failed ({proc.returncode}), see {log.name}")
    return dict(seconds=time.monotonic()-start, peak_process_rss_bytes=peak,
                min_available_ram_bytes=min_available, min_free_disk_bytes=min_disk)


def report(base):
    raw = base/"raw"
    freeze = HERE/"freeze.json"
    meta = read(base/"simulation.json")
    if sha(freeze) != SEALED or meta["freeze_sha256"] != SEALED:
        raise ValueError("mismatched experiment freeze")
    for filename, digest in meta["raw_sha256"].items():
        if sha(raw/filename) != digest:
            raise ValueError(f"changed raw output {filename}")
    checks = [sys.executable, HERE/"verify.py", freeze, raw/"fresh.jsonl", raw/"integrity.json", base/"verified.json",
              "--golden", raw/"parity.jsonl"]
    verified_cost = execute(checks, base, "verify")
    scoring = [sys.executable, HERE/"score.py", freeze, raw/"fresh.jsonl", base/"result.json", "--receipt",base/"verified.json"]
    score_cost = execute(scoring, base, "score")
    proof = dict(freeze_sha256=SEALED, simulation_sha256=sha(base/"simulation.json"), verified_sha256=sha(base/"verified.json"),
                 result_sha256=sha(base/"result.json"), verification=verified_cost, scoring=score_cost)
    publish(base/"report.json", proof)
    print("Verified and scored", base, flush=True)


def run(base):
    if base == OUTPUT.parent or not base.is_relative_to(OUTPUT.parent):
        raise ValueError("use a new location under experiments/generated")
    freeze = HERE/"freeze.json"
    if sha(freeze) != SEALED:
        raise ValueError("unrecognized protocol")
    f = read(freeze)
    for spec in f["models"].values():
        if sha(spec["manifest"]) != spec["sha256"]:
            raise ValueError("parent checkpoint identity differs")
    binary = sha(EXE)
    raw = base/"raw"
    command = [EXE, f["models"]["early"]["manifest"], f["models"]["late"]["manifest"], f["buckets"],
               f["clusters"], f["deck_seed"], raw]
    base.mkdir(exist_ok=False, parents=True)
    meta = execute(command, base, "native")
    meta.update(freeze_sha256=SEALED, exe_sha256=binary, command=list(map(str,command)),
                raw_sha256={name:sha(raw/name) for name in ("parity.jsonl","fresh.jsonl","integrity.json")})
    publish(base/"simulation.json", meta)
    print("Simulation complete, checking the recorded hands.", flush=True)
    report(base)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.out.resolve())
