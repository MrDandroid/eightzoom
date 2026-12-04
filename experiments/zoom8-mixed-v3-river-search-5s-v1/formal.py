"""Seal the executable and all evaluation inputs. Launch the single formal paired run."""
import argparse
from datetime import datetime, timezone
import shutil
import subprocess
import sys
import time

import psutil
from schedule import DATA, HERE, EXP, SEEDS, old

digest = old.sha

REGISTRATION = HERE / "freeze.json"
EXECUTABLE = DATA / "river-judge.exe"
SOURCES = ("protocol.json","schedule.py","judge.rs","river_search.rs","run.py","score.py","replay.py","formal.py")
GIB = 1024**3


def bindings():
    development = old.read(DATA / "dev-final-score-verified.json")
    previous = old.read(DATA / "dev-score.json")
    for key in ("overall","by_source","by_model_seed","power","archived_direct_check"):
        old.check(development[key] == previous[key], "development observations changed after audit logging")
    reference = old.read(DATA / "control-inputs.json")
    configs = EXP / "generated/mixed-v3-desktop-16m-review-v1/selfmatch"
    n = development["power"]["recommended_clusters"]
    models = {str(s):old.read(configs / f"late-{s}.json") for s in SEEDS}
    old.check((DATA / "confirm.json").exists() and len(old.read(DATA / "confirm.json")["stacks"]) == n,
              "confirm size does not match prospective power plan")
    hashes = old.read(DATA / "exclusion-inputs.json")["layouts_sha256"]
    proof = old.read(DATA / "exclusion-proof.json")
    old.check(proof["accepted"] and proof["layouts_sha256"] == hashes and hashes["confirm"] == digest(DATA / "confirm.json"),
              "missing exact holdout exclusion")
    old.check(old.read(DATA / "dev-final-audit/run.json")["executable_sha256"] == digest(EXECUTABLE),
              "development did not use the final binary")
    return dict(clusters=n, schedule_sha256=hashes["confirm"], dev_schedule_sha256=hashes["dev"],
                executable_sha256=digest(EXECUTABLE), sources_sha256={s:digest(HERE / s) for s in SOURCES},
                policy_sha256={s:m["sha256"] for s,m in models.items()},
                model_spec_sha256={s:digest(configs / f"late-{s}.json") for s in models},
                bucket_sha256=reference["bucket_hashes"], development_power=development["power"],
                evidence={s:digest(DATA / s) for s in ("dev-final-score-verified.json","dev-replay.json","exclusion-proof.json")})


def launch(freeze):
    stage = DATA / "confirm-runs"
    old.check(not stage.exists(), "the formal dataset already has a run directory")
    cmd = [sys.executable, HERE / "run.py", "run", "--phase","confirm","--stage",stage.name,
           "--count",str(freeze["clusters"]),"--workers","4","--freeze",REGISTRATION]
    min_ram, min_disk, peak_rss = 1 << 63, 1 << 63, 0
    def sample():
        nonlocal min_ram,min_disk
        mem, disk = psutil.virtual_memory().available, shutil.disk_usage(DATA).free
        min_ram, min_disk = min(min_ram, mem), min(min_disk, disk)
        old.check(mem >= 4*GIB and disk >= 50*GIB, "resource floor reached")
    sample()
    t = time.monotonic()
    with subprocess.Popen(cmd) as proc:
        tree = psutil.Process(proc.pid)
        try:
            while proc.poll() is None:
                sample()
                rss = 0
                for p in [tree, *tree.children(recursive=True)]:
                    try:
                        rss += p.memory_info().rss
                    except psutil.NoSuchProcess:
                        continue
                peak_rss = max(peak_rss, rss)
                time.sleep(0.2)
            old.check(proc.returncode == 0, "formal judge failed")
        except BaseException:
            if proc.poll() is None:
                for p in reversed(tree.children(recursive=True)):
                    try:
                        p.kill()
                    except psutil.NoSuchProcess:
                        continue
                proc.kill()
            raise
    old.publish(DATA / "formal-resources.json", dict(wall_seconds=time.monotonic()-t,
                min_available_bytes=min_ram, min_free_disk_bytes=min_disk, peak_summed_rss_bytes=peak_rss))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("seal","run"))
    args = p.parse_args()
    values = bindings()
    if args.action == "seal":
        old.check(not (DATA/"confirm-runs").exists(), "formal execution preceded registration")
        old.check(not REGISTRATION.exists(), "already sealed")
        old.publish(REGISTRATION, dict(sealed_utc=datetime.now(timezone.utc).isoformat(), **values))
        print(REGISTRATION,digest(REGISTRATION))
    else:
        saved = old.read(REGISTRATION)
        old.check(all(saved[k] == v for k,v in values.items()), "frozen input or code has changed")
        launch(saved)
