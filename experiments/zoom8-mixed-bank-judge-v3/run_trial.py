"""Validate both estimators on development deals and open at most one qualified holdout."""
import argparse
from pathlib import Path
import sys
from design import COMPAT, EXPS, HERE, OUT, V1, bind, check, mix, publish, read, sha
from build import EXE
from engineering import BASE as ENGINEERING
from run import execute, limit_check


def integrity(out, manifest, engineering):
    freeze = bind(out, manifest)
    f = out / "freeze.json"
    proof = read(engineering)
    check(proof.get("accepted") is True and proof["actual_checked_hands"]==3072
          and proof["verifier_sha256"]==sha(HERE/"raw_witness.py")
          and proof["engineering_freeze_sha256"]==sha(ENGINEERING/"freeze.json")
          and all(proof["arms"][arm]["raw_sha256"]==sha(ENGINEERING/"dev"/(arm+".jsonl"))
                  for arm in ("bank-early-719","bank-late-719")), "independent engineering witness must pass")
    check(sha(COMPAT) == "99b3a73b37e7121085ed3dbedb65ba83d4def00c9379ab670a240c6a9b8ae81e",
          "frozen conventional judge binary changed")
    ep = read(ENGINEERING/"dev.json")
    tiny = {tuple(sorted(v)) for v in ep["stacks"]}
    ids = {ep["deck_seed"] ^ mix(c) for c in range(len(tiny))}
    for phase in ("dev","confirm"):
        phase_schedule = read(out/(phase+".json"))
        check(all(tuple(sorted(v)) not in tiny and (phase_schedule["deck_seed"] ^ mix(c)) not in ids
                  for c,v in enumerate(phase_schedule["stacks"])), "engineering and formal layouts/deals overlap")
    execute(COMPAT,["exclusions",f],out/"exclusions.json")
    excluded=read(out/"exclusions.json")
    check(excluded["accepted"] and excluded["training_layouts_scanned"]==3*262144
          and excluded["heldout_distinct_multisets"]==freeze["dev_deals"]+freeze["max_confirm_deals"]
          and excluded["layouts_sha256"]==freeze["layouts_sha256"], "unseen-stack exclusion verification failed")
    proof_files=[HERE/"bank.rs",HERE/"build.py",HERE/"design.py",HERE/"run_trial.py",HERE/"score.py",
                 HERE/"raw_witness.py",HERE/"test_score.py",
                 HERE/"engineering.py",V1/"reference.py",V1/"run.py",V1/"src/main.rs"]
    publish(out/"version-lock.json",dict(freeze_sha256=sha(f), bank_exe_sha256=sha(EXE),
            legacy_exe_sha256=sha(COMPAT),engineering_witness_sha256=sha(engineering),
            engineering_orbits_excluded=len(tiny),exclusions_sha256=sha(out/"exclusions.json"),
            sources={p.relative_to(EXPS).as_posix():sha(p) for p in proof_files}))
    return freeze


def evaluate(out, phase,n,arms):
    import subprocess
    dest=out/phase
    dest.mkdir(exist_ok=True)
    f=out/"freeze.json"
    for arm in arms:
        exe=EXE if arm.startswith("bank-") else COMPAT
        print(f"{phase} {arm} {n} deal clusters",flush=True)
        execute(exe,["eval",f,phase,n,arm],dest/(arm+".jsonl"))
    result=out/(phase+".scores.json")
    if not result.exists():
        limit_check(out)
        subprocess.run([sys.executable,HERE/"score.py",f,dest,phase,str(n),result],check=True)
        limit_check(out)
    scored=read(result)
    check(scored["phase"]==phase, "scores for different phase")
    return scored["gate"]


def run(out,manifest,engineering):
    f=integrity(out,manifest,engineering)
    arms=["fold","uniform",*[f"{a}-{s}" for s in f["seeds"]
                            for a in ("early","late","bank-early","bank-late")]]
    g=evaluate(out,"dev",f["dev_deals"],arms)
    if not g["eligible_for_blind"]:
        check(not (out/"confirm").exists(), "development-rejected candidate has confirmation outputs")
        decision=dict(stopped_at="development",blind_deals_played=0,
                      verdict=g.get("verdict","INCONCLUSIVE"),gate=g)
    else:
        n=g["total_blind_deals"]
        check(type(n) is int and n<=f["max_confirm_deals"] and n%4==0 and n>=2048,"unregistered holdout size")
        publish(out/"blind-entry.json",dict(phase="confirm",deals=n,design_sha256=sha(out/"design.json"),
                lock_sha256=sha(out/"version-lock.json"),dev_score_sha256=sha(out/"dev.scores.json")))
        final=evaluate(out,"confirm",n,arms)
        decision=dict(stopped_at="confirmation",blind_deals_played=n,verdict=final["verdict"],gate=final)
    decision["dev_scores_sha256"]=sha(out/"dev.scores.json")
    decision["version_lock_sha256"]=sha(out/"version-lock.json")
    if decision["blind_deals_played"]:
        decision["confirm_scores_sha256"]=sha(out/"confirm.scores.json")
    publish(out/"verdict.json",decision)
    print(decision,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("engineering_witness",type=Path)
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    run(a.out.resolve(),a.manifest,a.engineering_witness)
