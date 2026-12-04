"""Lock formal allocation before play and monitor the single native run."""
import argparse
from datetime import datetime, timezone
import shutil
import subprocess
import sys
import time
import psutil
from design import DATA, HERE, TURN, SEEDS, prior, old

FROZEN=HERE/"freeze.json"
EXE=DATA/"transfer-judge.exe"
FILES=("design.py","formal.py","judge.rs","opponents.rs","opponents.json","protocol.json","run.py",
       "transfer_stats.py","verify_ledger.py","verify_opponent_actions.py")


def binding():
    stage=old.read(DATA/"dev-runs/run.json")
    dev=old.read(DATA/"dev-score.json")
    control=old.read(DATA/"legacy-check.json")
    previous=old.read(TURN/"freeze.json")
    hashes={p:old.sha(DATA/f"{p}.json") for p in ("dev","confirm")}
    corrected=old.read(DATA/"exclusions.json")
    old.check(stage["executable_sha256"]==control["transfer_executable_sha256"]==old.sha(EXE),"executable changed")
    old.check(stage["turn_sha256"]==previous["source_sha256"]["turn_search.rs"] and
              stage["river_sha256"]==previous["archived_river_sha256"] and
              stage["opponents_sha256"]==old.sha(HERE/"opponents.rs"),"candidate or opponents changed after development")
    n=dev["required_clusters"]
    old.check(stage["schedule_sha256"]==hashes["dev"] and stage["clusters"]==dev["clusters"]==256 and
              len(old.read(DATA/"confirm.json")["stacks"])==n,"incomplete or different schedule")
    old.check(corrected["accepted"] and corrected["layouts_sha256"]==hashes,"wrong holdout exclusion")
    old.check(control["complete_hand_triples"]==1152 and control["compared_search_decisions"]>0 and
              old.read(DATA/"dev-replay.json")["completed_arms"]==32*72*3, "replay proof absent")
    return dict(clusters=n,executable_sha256=old.sha(EXE),dev_schedule_sha256=hashes["dev"],
                schedule_sha256=hashes["confirm"],source_sha256={f:old.sha(HERE/f) for f in FILES},
                frozen_turn=stage["turn_sha256"],frozen_river=stage["river_sha256"],
                frozen_scorer=old.sha(prior.RIVER/"score.py"),power=dev["power_plans"],
                model_sha256={s:old.read(prior.SPECS/f"late-{s}.json")["sha256"] for s in map(str,SEEDS)},
                model_specs=stage["model_specs"] if "model_specs" in stage else
                {s:old.sha(prior.SPECS/f"late-{s}.json") for s in map(str,SEEDS)},
                receipts={f:old.sha(DATA/f) for f in ("dev-score.json","dev-replay.json","dev-opponent-replay.json",
                          "legacy-check.json","exclusions.json","opponent-development-profile.json")})


def run(reg):
    gib=2**30
    mins=[1<<63,1<<63]
    peak=0
    def protect():
        mins[0]=min(mins[0],psutil.virtual_memory().available)
        mins[1]=min(mins[1],shutil.disk_usage(DATA).free)
        old.check(mins[0]>=4*gib and mins[1]>=50*gib,"system RAM or disk protection reached")
    protect()
    stage=DATA/"confirm-runs"
    old.check(not stage.exists(),"formal run already exists")
    cmd=[sys.executable,HERE/"run.py","run","--phase","confirm","--count",str(reg["clusters"]),
         "--stage",stage.name,"--workers","4","--freeze",FROZEN]
    start=time.monotonic()
    with subprocess.Popen(cmd) as proc:
        root=psutil.Process(proc.pid)
        try:
            while proc.poll() is None:
                protect()
                rss=0
                for p in [root,*root.children(recursive=True)]:
                    try:
                        rss+=p.memory_info().rss
                    except psutil.NoSuchProcess:
                        continue
                peak=max(peak,rss)
                time.sleep(.2)
            old.check(proc.returncode==0,"formal execution failed")
        except BaseException:
            if proc.poll() is None:
                for p in reversed(root.children(recursive=True)):
                    try:
                        p.kill()
                    except psutil.NoSuchProcess:
                        continue
                proc.kill()
            raise
    old.publish(DATA/"resources.json",dict(wall_seconds=time.monotonic()-start,minimum_available_ram=mins[0],
                minimum_free_disk=mins[1],peak_sampled_process_tree_rss=peak))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("seal","run"))
    args=p.parse_args()
    binding_now=binding()
    if args.action=="seal":
        old.check(not FROZEN.exists() and not (DATA/"confirm-runs").exists(),"already sealed or run")
        old.publish(FROZEN,dict(sealed_utc=datetime.now(timezone.utc).isoformat(),**binding_now))
        print(old.sha(FROZEN))
    else:
        record=old.read(FROZEN)
        old.check(all(record[k]==v for k,v in binding_now.items()),"frozen input mismatch")
        run(record)
