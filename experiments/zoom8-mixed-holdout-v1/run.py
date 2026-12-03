"""Run the frozen development pilot, size one blind confirmation, and score complete paired hands."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import time

import psutil

from protocol import HERE, ROOT, SEEDS, bind, check, publish, read, sha
from score import decision, power_plan, score_phase

DEFAULT=ROOT/"experiments/generated/zoom8-mixed-holdout-v1"
JUDGE=ROOT/"experiments/generated/zoom8-mixed-judge-build/release/mixed_holdout_judge.exe"


def limit_check(path):
    available=psutil.virtual_memory().available
    disk=shutil.disk_usage(path).free
    check(available>=4*(1<<30) and disk>=50*(1<<30),"reached the 4GiB RAM or 50GiB disk reserve")
    return available,disk


def execute(exe,args,target):
    receipt=target.with_suffix(target.suffix+".receipt.json")
    identity=dict(exe_sha256=sha(exe),arguments=[str(s) for s in args])
    if target.exists():
        saved=read(receipt)
        check(all(saved[k]==v for k,v in identity.items()) and saved["raw_sha256"]==sha(target),
              "existing output does not match this immutable run")
        return saved
    initial_ram,initial_disk=limit_check(target.parent)
    start=time.monotonic()
    staging=target.with_name(f"{target.name}.{os.getpid()}.{time.time_ns()}.partial")
    peak=0
    min_ram,min_disk=initial_ram,initial_disk
    with subprocess.Popen([exe,*map(str,args),staging]) as proc:
        monitor=psutil.Process(proc.pid)
        try:
            while proc.poll() is None:
                free_ram,free_disk=limit_check(target.parent)
                min_ram=min(min_ram,free_ram)
                min_disk=min(min_disk,free_disk)
                try:
                    peak=max(peak,monitor.memory_info().rss)
                except psutil.NoSuchProcess:
                    pass
                try:
                    proc.wait(timeout=.25)
                except subprocess.TimeoutExpired:
                    pass
            check(proc.returncode==0,"native judge failed; incomplete file retained for diagnosis")
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
            raise
    record=dict(**identity,raw_sha256=sha(staging),elapsed_seconds=time.monotonic()-start,
                peak_observed_rss_bytes=peak,min_available_ram_bytes=min_ram,min_free_disk_bytes=min_disk)
    # Publish the small receipt before the complete output; a crash cannot expose partial results.
    if receipt.exists():
        check(read(receipt)["raw_sha256"]==record["raw_sha256"],"previous completed digest differs")
    else:
        publish(receipt,record)
    staging.rename(target)
    return record


def guarded_score(base,phase,n,f):
    limit_check(base)
    start=time.monotonic()
    result=score_phase(base,phase,n,f)
    record=base/(phase+".scoring-resources.json")
    if not record.exists():
        publish(record,dict(elapsed_seconds=time.monotonic()-start,peak_working_set_bytes=psutil.Process().memory_info().peak_wset
            if os.name=="nt" else psutil.Process().memory_info().rss))
    return result


def run(base,exe,exports):
    freeze=bind(base,read(exports))
    pinned=base/"freeze.json"
    model_keys=[f"{stage}-{s}" for s in SEEDS for stage in ("early","late")]
    arms=["fold","uniform",*model_keys]
    seal=dict(freeze_sha256=sha(pinned),judge_sha256=sha(exe),design_sha256=sha(base/"design.json"),
              scorer_sha256=sha(HERE/"score.py"),oracle_sha256=sha(HERE/"reference.py"),
              control_sha256=sha(HERE/"run.py"),design_code_sha256=sha(HERE/"protocol.py"))
    publish(base/"version-lock.json",seal)
    execute(exe,["exclusions",pinned],base/"exclusions.json")
    exclusions=read(base/"exclusions.json")
    check(exclusions["accepted"] and exclusions["training_layouts_scanned"]==len(SEEDS)*freeze["late_iteration"]
          and exclusions["heldout_distinct_multisets"]==freeze["max_confirm_deals"]+freeze["dev_deals"]
          and exclusions["layouts_sha256"]==freeze["layouts_sha256"],"native holdout-exclusion proof failed")
    size=freeze["dev_deals"]
    for phase in ("dev","confirm"):
        directory=base/phase
        directory.mkdir(exist_ok=True)
        for arm in arms:
            print(f"{phase}: {size} independent clusters, {arm}",flush=True)
            execute(exe,["eval",pinned,phase,size,arm],directory/(arm+".jsonl"))
        result=guarded_score(base,phase,size,freeze)
        publish(base/(phase+".scores.json"),result)
        if phase=="dev":
            power=power_plan(result["iid_paired_cluster_sd_bb100"],freeze)
            visits=[read((directory/(a+".jsonl.receipt.json"))) for a in arms]
            dev_seconds=sum(v["elapsed_seconds"] for v in visits)
            power.update(dev_native_elapsed_seconds=dev_seconds,
                  projected_confirm_seconds_if_linear=dev_seconds*power["total_deals"]/size,
                  note_on_time="Dev includes model loading; actual blind duration is separately measured.",
                  dev_scores_sha256=sha(base/"dev.scores.json"),judge_sha256=seal["judge_sha256"],
                  version_lock_sha256=sha(base/"version-lock.json"))
            publish(base/"power-freeze.json",power)
            if not power["feasible"]:
                publish(base/"verdict.json",dict(verdict="INCONCLUSIVE",reason="pilot cannot resolve the target in its preregistered cap",power=power))
                return
            size=power["total_deals"]
    verdict=decision(result["results"],freeze["practical_gain_bb100"])
    verdict.update(confirmation_sha256=sha(base/"confirm.scores.json"),power_freeze_sha256=sha(base/"power-freeze.json"),
                   version_lock_sha256=sha(base/"version-lock.json"))
    publish(base/"verdict.json",verdict)
    print(verdict,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("exports",type=Path,help="three-seed early/late export map")
    p.add_argument("--out",type=Path,default=DEFAULT)
    p.add_argument("--exe",type=Path,default=JUDGE)
    args=p.parse_args()
    run(args.out.resolve(),args.exe.resolve(),args.exports)
