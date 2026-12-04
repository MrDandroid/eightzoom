"""Seal exact inputs, then execute a single evaluation with RAM/disk guards."""
import argparse
from datetime import datetime, timezone
import shutil
import subprocess
import sys
import time
import psutil
from schedule import DATA, HERE, RIVER, SPECS, SEEDS, old

SOURCE = ("protocol.json","schedule.py","turn_search.rs","judge.rs","run.py","score.py",
          "audit_stats.py","formal.py","replay.py")
REGISTRATION = HERE/"freeze.json"
GIB = 1024**3


def inputs():
    score = old.read(DATA/"dev-score.json")
    initial = old.read(DATA/"dev-runs/run.json")
    dev = old.read(DATA/"dev-final-audit/run.json")
    exe = DATA/"turn-judge.exe"
    old.check(dev["executable_sha256"] == old.sha(exe), "final development binary mismatch")
    old.check(initial["schedule_sha256"] == dev["schedule_sha256"] and
              dev["clusters"] == score["deal_clusters"] == 256, "incomplete development")
    old.check(score["archived_direct_check"]["complete_paired_hands"] == 1152,
              "development A did not match archived river")
    verified = old.read(DATA/"dev-final-score-verified.json")
    for field in ("overall","by_source","by_model_seed","power","first_support","archived_direct_check"):
        old.check(verified[field] == score[field], "development scoring differs between compiled versions")
    old.check(dev["legacy_control"]["hands"]==1152 and dev["legacy_control"]["identical_river_queries"]>0,
              "frozen river decisions were not compared against the archived executable")
    old.check(old.read(DATA/"dev-replay.json")["settlements_checked"] > 0, "independent replay required")
    p = old.read(RIVER/"freeze.json")
    old.check(old.sha(RIVER/"river_search.rs") == p["sources_sha256"]["river_search.rs"], "river algorithm differs")
    n = score["power"]["recommended_clusters"]
    old.check(len(old.read(DATA/"confirm.json")["stacks"]) == n, "unregistered sample size")
    proof = old.read(DATA/"exclusion-proof.json")
    hashes = {stage:old.sha(DATA/f"{stage}.json") for stage in ("dev","confirm")}
    old.check(proof["accepted"] and proof["layouts_sha256"] == hashes, "holdout proof mismatch")
    return dict(clusters=n, schedule_sha256=hashes["confirm"], dev_sha256=hashes["dev"],
                executable_sha256=old.sha(exe), policy_sha256={str(s):old.read(SPECS/f"late-{s}.json")["sha256"] for s in SEEDS},
                model_spec_sha256={str(s):old.sha(SPECS/f"late-{s}.json") for s in SEEDS},
                source_sha256={f:old.sha(HERE/f) for f in SOURCE}, archived_river_sha256=old.sha(RIVER/"river_search.rs"),
                archived_scorer_sha256=old.sha(RIVER/"score.py"), archived_river_executable=p["executable_sha256"],
                receipts={f:old.sha(DATA/f) for f in ("dev-score.json","dev-final-score-verified.json",
                           "dev-replay.json","exclusion-proof.json")}, power=score["power"])


def confirm(reg):
    stage = DATA/"confirm-runs"
    old.check(not stage.exists(), "formal evaluation already started")
    cmd = [sys.executable,HERE/"run.py","run","--phase","confirm","--stage",stage.name,
           "--count",str(reg["clusters"]),"--workers","4","--freeze",REGISTRATION]
    minimum_mem, minimum_disk, peak_rss = 1<<63, 1<<63, 0

    def protect():
        nonlocal minimum_mem,minimum_disk
        minimum_mem = min(minimum_mem,psutil.virtual_memory().available)
        minimum_disk = min(minimum_disk,shutil.disk_usage(DATA).free)
        old.check(minimum_mem>=4*GIB and minimum_disk>=50*GIB,"local resource floor reached")

    protect()
    start = time.monotonic()
    with subprocess.Popen(cmd) as proc:
        root = psutil.Process(proc.pid)
        try:
            while proc.poll() is None:
                protect()
                rss = 0
                for p in [root,*root.children(recursive=True)]:
                    try:
                        rss += p.memory_info().rss
                    except psutil.NoSuchProcess:
                        continue
                peak_rss = max(peak_rss,rss)
                time.sleep(.2)
            old.check(proc.returncode == 0,"formal evaluation failed")
        except BaseException:
            if proc.poll() is None:
                for child in reversed(root.children(recursive=True)):
                    try:
                        child.kill()
                    except psutil.NoSuchProcess:
                        continue
                proc.kill()
            raise
    old.publish(DATA/"resources.json",dict(wall_seconds=time.monotonic()-start,minimum_available_ram_bytes=minimum_mem,
                minimum_free_disk_bytes=minimum_disk,peak_sampled_process_tree_rss_bytes=peak_rss))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("seal","run"))
    args = parser.parse_args()
    bundle = inputs()
    if args.action == "seal":
        old.check(not REGISTRATION.exists() and not (DATA/"confirm-runs").exists(),"already registered or run")
        old.publish(REGISTRATION,dict(sealed_utc=datetime.now(timezone.utc).isoformat(),**bundle))
        print(old.sha(REGISTRATION))
    else:
        reg = old.read(REGISTRATION)
        old.check(all(reg[k] == v for k,v in bundle.items()),"a preregistered input has changed")
        confirm(reg)
