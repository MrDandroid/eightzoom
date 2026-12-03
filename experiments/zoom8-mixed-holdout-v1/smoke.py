"""Exercise the complete independent raw audit on the engineering seed, excluded from the pilot."""
import argparse
from pathlib import Path
import random
from protocol import GAME, SIZING, STRATA, ROOT, check, label_seed, make_layout, publish, read, sha
from run import JUDGE, execute
from score import load_arm


def smoke(base, policy, exe):
    side=read(str(policy)+".export.json")
    check((side["rules"],side["seed"]) in (("zoom8-mixed-depth-v1",719),("zoom8-mixed-depth-v2",720))
          and side["mode"]=="average_or_uniform","use only the dedicated engineering seeds")
    cfg=read(Path(side["source"]).parent/"config.json")
    base.mkdir(parents=True,exist_ok=True)
    (base/"smoke").mkdir(exist_ok=True)
    rng=random.Random(label_seed("engineering-only","layouts"))
    n=32
    stacks=[make_layout(rng,STRATA[i%4]) for i in range(n)]
    sch=dict(stacks=stacks,deck_seed=label_seed("engineering-only","decks"))
    publish(base/"smoke.json",sch)
    f=dict(game=GAME,sizing=SIZING,models={"engineering":dict(sha256=sha(policy),file=str(policy.resolve()),rules=side["rules"])},
           buckets=str(Path(cfg["buckets"]).resolve()),bucket_hashes=cfg["bucket_hashes"],
           layouts_sha256={"smoke":sha(base/"smoke.json")})
    publish(base/"fixture.json",f)
    receipts={}
    for arm in ("engineering","uniform","fold"):
        target=base/"smoke"/(arm+".jsonl")
        execute(exe,["eval",base/"fixture.json","smoke",n,arm],target)
        _,_,receipts[arm]=load_arm(base,"smoke",n,arm,f,sch)
    publish(base/"oracle-smoke.json",receipts)
    print(receipts)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"experiments/generated/zoom8-mixed-judge-smoke")
    p.add_argument("--policy",type=Path,default=ROOT/"experiments/generated/zoom8-mixed-core-v1/verified/full.bin")
    p.add_argument("--exe",type=Path,default=JUDGE)
    a=p.parse_args()
    smoke(a.out.resolve(),a.policy.resolve(),a.exe.resolve())
