"""Read-only paired evaluation of two seed-11 training checkpoints."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from statistics import NormalDist
import subprocess
import time

import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = ROOT / "experiments/zoom8-blueprint-learning-recheck-v1"
GENERATED = (ROOT / "experiments/generated").resolve()
RAW = Path(os.environ.get("EIGHTZOOM_LATE_EVAL_OUTPUT", str(GENERATED/"zoom8-late-paired-v1"))).resolve()
if not RAW.is_relative_to(GENERATED) or RAW == GENERATED:
    raise ValueError("use an output subdirectory under experiments/generated")
FREEZE = HERE / "freeze.json"
DECK_LABEL = "eightzoom-late-paired-v1|2026-12-03|fresh|seed11|1000000-2009000"
GIB = 2**30


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(path, value):
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def freeze():
    prior = read(PRIOR/"freeze.json")
    dev = read(PRIOR/"result.json")["later"]["11-2009000"]["delta"]
    sd = dev["se_bb100"] * math.sqrt(dev["independent_deal_clusters"])
    normal = NormalDist()
    need = math.ceil(((normal.inv_cdf(.975)+normal.inv_cdf(.8))*sd/25)**2)
    n = math.ceil(need / 1024) * 1024
    deck = int.from_bytes(hashlib.sha256(DECK_LABEL.encode()).digest()[:8], "big")
    assert deck != prior["deck_seed"]
    models = [dict(a, clusters=n) for a in prior["models"] if a["seed"] == 11 and a["stage"] >= 1_000_000]
    assert [r["stage"] for r in models] == [1_000_000, 2_009_000]
    for m in models:
        assert sha(m["manifest"]) == m["sha256"]
    exes = {k:v for k,v in prior["executable_hashes"].items() if k in {prior["control_exe"], *(m["exe"] for m in models)}}
    assert len(exes) == 3 and all(sha(k)==v for k,v in exes.items())
    publish(FREEZE, dict(deck_seed=deck, deck_seed_label=DECK_LABEL, clusters=n, buckets=prior["buckets"],
        models=models, control_exe=prior["control_exe"], executable_hashes=exes, config=prior["config"],
        prior_freeze_sha256=sha(PRIOR/"freeze.json"), prior_result_sha256=sha(PRIOR/"result.json"),
        design_pilot_clusters=dev["independent_deal_clusters"], design_pilot_sd_bb100=sd,
        needed_clusters_for_80pct_two_sided_25_vs_zero=need,
        power_scope="Power only for a 95% lower bound above zero, not for passing all gates at true +25.",
        practical_bb100=25, fields=["rank_price_tree","categorical_spend_budget","synthetic_stochastic_lag"],
        primary="late minus early; equal weights over 8 hero seats and 3 fields; normal paired 95% CI over deal clusters",
        decision="Seek replication for point >=25, lower>0, no source with upper<0, late-minus-fold upper>=0 and old tail gate NO_OBSERVED_REGRESSION; FAIL for upper<25, any adverse field, clearly below fold, or significant tail loss; otherwise INCONCLUSIVE. Single seed alone cannot promote.",
        secondary="absolute net returns, per-field paired CI, full-stack loss probability, CVaR10, by-street lookup coverage; descriptive source intervals as in original gate",
        integrity="Use frozen native evaluation, or an exact read-only adapter only after reproducing the 512 prior deal clusters on every source and seat including rake and counts. Do not select policies using results.",
        stopping="Fixed sample. Stop on invalid data or unavailable resources; no stopping/reseeding by return.",
        new_training=0, search=False, api_cost=0))


def execute(label, args, out):
    if (RAW/(label+".ok.json")).exists() or out.exists():
        raise ValueError("run already exists; preserve partial evidence before retrying")
    if psutil.virtual_memory().available < 4*GIB or shutil.disk_usage(RAW).free < 50*GIB:
        raise RuntimeError("insufficient system headroom")
    start = time.monotonic()
    low = psutil.virtual_memory().available
    peak = 0
    with (RAW/(label+".log")).open("xb") as log, subprocess.Popen([str(a) for a in args], stdout=log, stderr=subprocess.STDOUT) as proc:
        watched = psutil.Process(proc.pid)
        try:
            while proc.poll() is None:
                low = min(low, psutil.virtual_memory().available)
                try:
                    peak = max(peak, watched.memory_info().rss)
                except psutil.NoSuchProcess:
                    pass
                if low < 4*GIB or shutil.disk_usage(RAW).free < 50*GIB:
                    raise RuntimeError("RAM/disk protection reached")
                time.sleep(.5)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"native exit {proc.returncode}, see {log.name}")
    publish(RAW/(label+".ok.json"), dict(raw_sha256=sha(out), min_free_bytes=low, peak_rss_bytes=peak,
                                         wall_seconds=time.monotonic()-start, command=[str(a) for a in args]))
    print(label, "completed", flush=True)


def native(label, f):
    out = RAW/(label+".jsonl")
    if label == "controls":
        exe = f["control_exe"]
        config = Path(exe).parent.parent/"eval-config.json"
        assert read(config) == f["config"]
        manifest = str(config)
    else:
        arm = f["models"][int(label=="late")]
        exe, manifest = arm["exe"], arm["manifest"]
        assert sha(manifest) == arm["sha256"]
    assert sha(exe) == f["executable_hashes"][exe]
    args = [exe, manifest, f["buckets"], f["clusters"], f["deck_seed"], out]
    if label == "late":
        args.append("--live-checkpoint")
    execute(label, args, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("steps", nargs="+", choices=["freeze","controls","early","late"])
    args = parser.parse_args()
    RAW.mkdir(exist_ok=True, parents=True)
    for step in args.steps:
        if step == "freeze":
            freeze()
        else:
            native(step, read(FREEZE))
