"""Offline evaluation only. Commands run sequentially and retain their inputs and receipts."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "protocol.json"
EXE = ROOT / "driver/v6_raiser_probe.exe"
INPUT = ROOT / "input.json"
SCORER = ROOT / "analysis/score.py"
SCORING_PYTHON = Path("E:/eightzoom/outputs/eightzoom-neural-runtime/Scripts/python.exe")
GIB = 1024 ** 3

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def record(path, data):
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, indent=2)
        out.write("\n")

def run_guarded(args, log):
    assert shutil.disk_usage(ROOT).free >= 50 * GIB and psutil.virtual_memory().available >= 4 * GIB
    start = time.monotonic()
    peak = 0
    with log.open("xb") as stream:
        p = subprocess.Popen([str(v) for v in args], stdout=stream, stderr=subprocess.STDOUT)
        monitor = psutil.Process(p.pid)
        try:
            while p.poll() is None:
                if shutil.disk_usage(ROOT).free < 50 * GIB or psutil.virtual_memory().available < 4 * GIB:
                    raise RuntimeError("system reserve reached")
                try:
                    peak = max(peak, monitor.memory_info().rss)
                except psutil.NoSuchProcess:
                    pass
                time.sleep(0.4)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
        if p.returncode:
            raise RuntimeError(f"exit {p.returncode}, see {log}")
    return {"elapsed_wall_s":round(time.monotonic()-start,3), "sampled_peak_worker_rss_bytes":peak}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["development","fit","lock","final","score"])
    parser.add_argument("--threads", type=int, default=16)
    arg = parser.parse_args()
    cfg = json.loads(PROTOCOL.read_bytes())
    inputs = json.loads(INPUT.read_bytes())
    assert digest(INPUT) == cfg["input_sha256"]
    assert all(digest(Path(m["path"])) == m["sha256"] for m in inputs["models"])
    if arg.stage in ("development","final"):
        out = ROOT / arg.stage
        if arg.stage == "final":
            frozen = json.loads((ROOT / "holdout-lock.json").read_bytes())
            for rel, value in frozen["sha256"].items():
                assert digest(ROOT / rel) == value, rel
        out.mkdir()
        run = cfg[arg.stage]
        cmd = [EXE, INPUT, run["clusters"], run["deck_seed"], out, arg.threads]
    elif arg.stage == "lock":
        files = [INPUT, PROTOCOL, EXE, SCORER, ROOT / "development/run.json", ROOT / "development/data.bin"]
        files.extend(p for p in (ROOT / "fit").rglob("*") if p.is_file())
        assert any(p.suffix == ".npz" for p in files)
        assert not (ROOT / "final").exists()
        record(ROOT / "holdout-lock.json", {"sha256":{p.relative_to(ROOT).as_posix():digest(p) for p in files}})
        return
    else:
        mode = arg.stage
        src = ROOT / ("development" if mode=="fit" else "final") / "data.bin"
        out = ROOT / ("fit" if mode=="fit" else "results")
        assert not out.exists()
        cmd = [SCORING_PYTHON, SCORER, mode, "--data", src, "--out", out]
        if mode == "score":
            cmd.extend(["--fit", ROOT / "fit"])
            frozen = json.loads((ROOT / "holdout-lock.json").read_bytes())
            assert all(digest(ROOT / p) == v for p,v in frozen["sha256"].items())
    perf = run_guarded(cmd, ROOT / (arg.stage + ".log"))
    record(ROOT / (arg.stage + ".receipt.json"), {"command":[str(x) for x in cmd], **perf})
    print(arg.stage, perf, flush=True)

if __name__ == "__main__":
    main()
