"""Run one preregistered evaluation block against the frozen export (no training)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import psutil

ROOT = Path(__file__).resolve().parent
BUNDLE = Path("E:/eightzoom/releases/mixed-50-300bb-v6-fill/训练控制台")
SEED = BUNDLE / "experiments/generated/zoom8-mixed-v6-desktop/run-1/seed-11"

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def resources():
    return psutil.virtual_memory().available, shutil.disk_usage(ROOT).free

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("block", choices=("replay", "fresh"))
    args = parser.parse_args()
    spec = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
    cfg = SEED / "setup.json"
    model = SEED / "exports/100000000/policy.bin"
    if digest(cfg) != spec["sha256_config"] or digest(model) != spec["sha256_policy"]:
        raise RuntimeError("frozen config or model changed")
    ram, disk = resources()
    if ram < 4*2**30 or disk < 51*2**30:
        raise RuntimeError("resource floor exceeded")
    name = args.block
    plan = spec[name]
    stdout = ROOT / (name + ".jsonl")
    argv = [str(args.executable.resolve()), str(cfg), str(BUNDLE / "buckets"), str(plan["clusters"]),
            str(plan["deck_seed"]), str(stdout), str(model)]
    env = {k:v for k,v in os.environ.items() if not k.upper().startswith("ZOOM8_")}
    start = time.monotonic()
    with subprocess.Popen(argv, env=env, creationflags=subprocess.CREATE_NO_WINDOW) as proc:
        try:
            while True:
                try:
                    code = proc.wait(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    avail, free = resources()
                    ram, disk = min(avail,ram), min(disk,free)
                    if avail < 4*2**30 or free < 50*2**30:
                        raise RuntimeError("resource floor exceeded")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    if code:
        raise RuntimeError(f"evaluation exited {code}")
    meta = dict(block=name, command=argv, seconds=round(time.monotonic()-start,3),
                min_available_ram_gib=round(ram/2**30,2), min_free_disk_gib=round(disk/2**30,2),
                executable_sha256=digest(args.executable), ledger_bytes=stdout.stat().st_size)
    (ROOT / (name + "-run.json")).write_text(json.dumps(meta, indent=2, ensure_ascii=False),encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))
if __name__ == "__main__":
    main()
