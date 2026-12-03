"""Score development, apply the frozen engineering and learning guards, then permit one blind run."""
import argparse
from pathlib import Path
from design import HERE,V1,OUT,JUDGE,SEEDS,bind,check,publish,read,sha
from run import execute,guarded_score
from score_candidate import adjudicate,gate,matched_comparison


def run(out,exe,models,matched):
    f=bind(out,models,matched)
    file=out/"freeze.json"
    sources=[HERE/"design.py",HERE/"score_candidate.py",HERE/"run_candidate.py",V1/"score.py",
             V1/"reference.py",V1/"protocol.py",V1/"run.py",V1/"src/main.rs"]
    lock=dict(freeze_sha256=sha(file),exe_sha256=sha(exe),source_sha256={
              p.relative_to(HERE.parent).as_posix():sha(p) for p in sources})
    publish(out/"version-lock.json",lock)
    execute(exe,["exclusions",file],out/"exclusions.json")
    exclusion=read(out/"exclusions.json")
    check(exclusion["accepted"] and exclusion["training_layouts_scanned"]==len(SEEDS)*f["late_iteration"]
          and exclusion["heldout_distinct_multisets"]==f["max_confirm_deals"]+f["dev_deals"]
          and exclusion["layouts_sha256"]==f["layouts_sha256"],"failed exhaustive layout-identity audit")
    n=f["dev_deals"]
    main=["fold","uniform",*[f"{stage}-{s}" for s in SEEDS for stage in ("early","late")]]
    for phase in ("dev","confirm"):
        dest=out/phase
        dest.mkdir(exist_ok=True)
        arms=main+[a for a in f["models"] if a.startswith("matched-")] if phase=="dev" else main
        for arm in arms:
            print(phase,arm,n,flush=True)
            execute(exe,["eval",file,phase,n,arm],dest/(arm+".jsonl"))
        scores=guarded_score(out,phase,n,f)
        publish(out/(phase+".scores.json"),scores)
        if phase=="dev":
            ab=matched_comparison(out,f)
            publish(out/"matched-ab.json",ab)
            guard=gate(scores,ab,f)
            guard.update(dev_score_sha256=sha(out/"dev.scores.json"),matched_sha256=sha(out/"matched-ab.json"),
                         version_lock_sha256=sha(out/"version-lock.json"))
            publish(out/"dev-gate.json",guard)
            if not guard["eligible_for_blind"]:
                check(not (out/"confirm").exists(),"rejected development candidate already opened blind output")
                publish(out/"verdict.json",dict(verdict="FAIL" if not guard["dev_guard_pass"] else "INCONCLUSIVE",
                    stopped_at="development",blind_deals_played=0,dev_guard=guard))
                print("Development stop",guard,flush=True)
                return
            n=guard["total_blind_deals"]
    verdict=adjudicate(scores,f["practical_gain_bb100"])
    verdict.update(stopped_at="confirmation",blind_deals_played=n,dev_gate_sha256=sha(out/"dev-gate.json"),
                   blind_score_sha256=sha(out/"confirm.scores.json"))
    publish(out/"verdict.json",verdict)
    print(verdict,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("bind",type=Path)
    p.add_argument("matched",type=Path)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--exe",type=Path,default=JUDGE)
    args=p.parse_args()
    run(args.out.resolve(),args.exe.resolve(),args.bind,args.matched)
