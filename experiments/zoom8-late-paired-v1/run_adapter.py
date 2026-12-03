"""Run the exact late-model reader, enforcing independent old-deal parity before new deals."""
from pathlib import Path
import shutil
import subprocess
import time

import psutil

from parity import verify
from run import FREEZE, GIB, PRIOR, RAW, ROOT, publish, read, sha


def main():
    f = read(FREEZE)
    if sha(FREEZE) != "1522e835f520e84aa000d52e92b9143deb87d2bb5e598407c60b91624596f3bb":
        raise ValueError("study freeze differs")
    prior = read(PRIOR/"freeze.json")
    spec = f["models"][1]
    if sha(spec["manifest"]) != spec["sha256"]:
        raise ValueError("late model differs")
    reference = Path(read(PRIOR/"result.json")["raw_directory"])/"11-2009000.jsonl"
    exe = ROOT/"experiments/generated/zoom8-late-paired-v1-build/target/release/late_eval.exe"
    prior_out = RAW/"historical.jsonl"
    ready = RAW/"historical.jsonl.ready"
    approved = RAW/"historical.pass.json"
    out = RAW/"late.jsonl"
    if any(p.exists() for p in [out, prior_out, ready, approved, RAW/"late.ok.json"]):
        raise ValueError("output already exists")
    cmd = [str(x) for x in [exe,spec["manifest"],f["buckets"],f["clusters"],f["deck_seed"],out,
                            "--live-checkpoint",512,prior["deck_seed"],prior_out,approved]]
    exe_sha = sha(exe)
    low = psutil.virtual_memory().available
    start = time.monotonic()
    peak = 0
    verified = False
    with (RAW/"late.log").open("xb") as log, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT) as proc:
        watched = psutil.Process(proc.pid)
        try:
            while proc.poll() is None:
                low = min(low, psutil.virtual_memory().available)
                if low < 4*GIB or shutil.disk_usage(RAW).free < 50*GIB:
                    raise RuntimeError("system RAM/disk safety floor")
                try:
                    peak = max(peak, watched.memory_info().rss)
                except psutil.NoSuchProcess:
                    pass
                if not verified and ready.is_file():
                    if out.exists():
                        raise RuntimeError("fresh evaluation opened before historical validation")
                    verify(reference, prior_out, approved)
                    verified = True
                    parity_seconds = time.monotonic()-start
                    print("All 12,288 historical returns and rake amounts matched. Fresh evaluation admitted.",flush=True)
                time.sleep(.5)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    if proc.returncode or not verified or not out.is_file() or sha(exe) != exe_sha:
        raise RuntimeError(f"adapter incomplete; exit {proc.returncode}")
    publish(RAW/"late.ok.json", dict(raw_sha256=sha(out), min_free_bytes=low, peak_rss_bytes=peak,
            wall_seconds=time.monotonic()-start, through_historical_parity_seconds=parity_seconds,
            historical_validation_sha256=sha(approved), executable_sha256=exe_sha, command=cmd))
    print("Late model complete", flush=True)


if __name__ == "__main__":
    main()
