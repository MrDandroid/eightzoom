"""Replay only field 2 of the archived schedule; test and full runs never deal new cards."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

import psutil


HERE = Path(__file__).resolve().parent
EXP = HERE.parent
OUT = EXP/"generated"/HERE.name
ORIGIN = EXP/"zoom8-mixed-v3-direct-dose-transfer-v1"
RAW = EXP/"generated"/ORIGIN.name
SPECS = EXP/"generated/mixed-v3-desktop-16m-review-v1/selfmatch"
OPP = EXP/"zoom8-mixed-v3-search-transfer-v1/opponents.rs"


def read(f):
    return json.loads(f.read_bytes())


def digest(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def run(mode):
    design = read(HERE/"design.json")
    original = read(ORIGIN/"result.json")
    exe = OUT/"pressure-judge.exe"
    schedule = RAW/"confirm.json"
    for path, declared in ((ORIGIN/"freeze.json",design["original_freeze_sha256"]),
                           (schedule,design["schedule_sha256"]),(OPP,design["opponent_sha256"])):
        if digest(path) != declared:
            raise ValueError(f"original source mismatch: {path}")
    for name, sha in original["ledger_sha256"].items():
        if digest(RAW/"confirm-runs"/name) != sha:
            raise ValueError(f"changed original ledger: {name}")
    count = design["clusters"] if mode == "confirm" else 8
    stage = OUT/(mode+"-runs")
    stage.mkdir(exist_ok=False,parents=True)
    children = []
    streams = []
    start = time.monotonic()
    min_ram, min_disk = 2**63, 2**63
    peak_rss = 0

    def protect():
        nonlocal min_ram, min_disk, peak_rss
        min_ram = min(min_ram,psutil.virtual_memory().available)
        min_disk = min(min_disk,shutil.disk_usage(OUT).free)
        if min_ram < 4*2**30 or min_disk < 50*2**30:
            raise RuntimeError("host RAM or disk protection reached")
        rss = 0
        for p in children:
            try:
                rss += psutil.Process(p.pid).memory_info().rss
            except psutil.NoSuchProcess:
                pass
        peak_rss = max(peak_rss,rss)

    try:
        protect()
        for seed in design["seeds"]:
            folder = stage/f"seed-{seed}"
            folder.mkdir()
            log = (folder/"stderr.log").open("xb")
            streams.append(log)
            cmd = [exe,SPECS/f"early-{seed}.json",SPECS/f"late-{seed}.json",schedule,
                   str(count),str(seed),"4",folder]
            children.append(subprocess.Popen(cmd,stderr=log))
        while any(p.poll() is None for p in children):
            protect()
            if any(p.poll() not in (None,0) for p in children):
                raise RuntimeError("native replay failed")
            time.sleep(.25)
        if any(p.wait() != 0 for p in children):
            raise RuntimeError("native replay failed")
    finally:
        for p in children:
            if p.poll() is None:
                p.kill()
                p.wait()
        for f in streams:
            f.close()
    receipt = dict(mode=mode,clusters=count,original_schedule_sha256=digest(schedule),
                   original_ledger_sha256=original["ledger_sha256"],native_sha256=digest(exe),
                   design_sha256=digest(HERE/"design.json"),wall_seconds=time.monotonic()-start,
                   minimum_free_ram_bytes=min_ram,minimum_free_disk_bytes=min_disk,peak_native_rss_bytes=peak_rss)
    (stage/"run.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8",newline="\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("smoke","confirm"))
    run(p.parse_args().mode)
