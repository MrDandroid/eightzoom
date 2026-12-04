"""Evaluate the one sealed dose test after all matched checkpoints are complete."""
import argparse
from pathlib import Path
import random
from design import G,HERE,JUDGE,JUDGE_SHA,N,OUT,SEEDS,STAGES,TRAIN,V1,bind,check,design,identity,publish,read,sha
from run import execute,limit_check
from score_dose import STAGE_NAMES,score


def exclude(out):
    f=design(out)
    check(sha(JUDGE)==JUDGE_SHA,"previous native judge changed")
    p=out/"design.json"
    execute(JUDGE,["exclusions",p],out/"exclusions.json")
    report=read(out/"exclusions.json")
    check(report["accepted"] and report["training_layouts_scanned"]==3*STAGES[-1]
          and report["heldout_distinct_multisets"]==N+1
          and report["layouts_sha256"]==f["layouts_sha256"],"training stack overlap")
    path=G/"zoom8-mixed-rank-actions-v1/dev.json"
    schedule=read(path)
    expected=f["rank_action_domain"]
    rng=random.Random(expected["layout_rng"])
    check(schedule["deck_seed"]==expected["deck_seed"] and
          schedule["stacks"]==[[rng.randint(10000,60000) for _ in range(8)] for _ in range(expected["clusters"])],
          "rank action diagnostic schedule changed")
    cs,ds=identity(schedule)
    for k in ("dev","confirm"):
        cc,dd=identity(read(out/(k+".json")))
        check(not(cc&cs or dd&ds),"rank dose and action trials overlap")
    publish(out/"action-exclusions.json",dict(accepted=True,rank_actions_sha256=sha(path),
            heldout_orbits_excluded=len(cs),deal_roots_excluded=len(ds),design_sha256=sha(p)))


def run(out,path):
    exclude(out)
    f=bind(out,path)
    sources=[HERE/"design.py",HERE/"score_dose.py",HERE/"run_dose.py",V1/"score.py",V1/"reference.py",V1/"run.py"]
    publish(out/"version-lock.json",dict(freeze_sha256=sha(out/"freeze.json"),native_judge_sha256=sha(JUDGE),
            code_sha256={p.relative_to(HERE.parent).as_posix():sha(p) for p in sources},
            exclusions_sha256=sha(out/"exclusions.json"),action_exclusions_sha256=sha(out/"action-exclusions.json")))
    folder=out/"confirm"
    folder.mkdir(exist_ok=True)
    for arm in ["fold",*[f"{stage}-{s}" for s in SEEDS for stage in STAGE_NAMES]]:
        print("frozen IID",arm,N,flush=True)
        execute(JUDGE,["eval",out/"freeze.json","confirm",N,arm],folder/(arm+".jsonl"))
    limit_check(out)
    results=score(out,f)
    limit_check(out)
    publish(out/"scores.json",results)
    print(results["economic_gates"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bind",type=Path,default=TRAIN/"bind.json")
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--exclude-only",action="store_true")
    a=p.parse_args()
    if a.exclude_only:
        exclude(a.out.resolve())
    else:
        run(a.out.resolve(),a.bind)
