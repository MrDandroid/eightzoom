"""Run the fixed-seed 719 fixture on disjoint engineering-only decks."""
from pathlib import Path
import random
from design import COMPAT, EXPS, GAME, HERE, SIZING, STRATA, check, domain, make_layout, publish, read, sha
from build import EXE
from run import execute


BASE=EXPS/"generated/zoom8-bank-judge-engineering-v3"


def engineering():
    BASE.mkdir(exist_ok=True,parents=True)
    deck_seed=domain("engineering","deals")
    rng=random.Random(domain("engineering","layouts"))
    layouts=[make_layout(rng,STRATA[c%4]) for c in range(16)]
    path=BASE/"dev.json"
    publish(path,dict(phase="dev",deck_seed=deck_seed,stratum_cycle=list(STRATA),stacks=layouts))
    bind=read(EXPS/"generated/zoom8-bank-engineering-v3/bind.json")["seeds"]["719"]
    cfg=read(bind["config"])
    models={}
    for stage,count in (("early",16),("late",64)):
        file=Path(bind["bank_"+stage])
        models[f"bank-{stage}-719"]=dict(file=str(file),count=count,seed=719,stage=count*8,sha256=sha(file))
        avg=Path(bind[stage])
        models[f"{stage}-719"]=dict(file=str(avg),sha256=sha(avg),rules="zoom8-mixed-depth-v2",stage=count*8)
    f=BASE/"freeze.json"
    publish(f,dict(game=GAME,sizing=SIZING,seeds=[719],models=models,buckets=cfg["buckets"],
                   bucket_hashes=cfg["bucket_hashes"],layouts_sha256={"dev":sha(path)},dev_deals=16))
    output=BASE/"dev"
    output.mkdir(exist_ok=True)
    for arm in models:
        exe=EXE if arm.startswith("bank-") else COMPAT
        execute(exe,["eval",f,"dev",16,arm],output/(arm+".jsonl"))
    return f


if __name__=="__main__":
    print(engineering())
