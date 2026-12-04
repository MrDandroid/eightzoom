"""Generate one new development schedule and one preregistered held-out schedule."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import random

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
DATA=EXP/"generated"/HERE.name
TURN=EXP/"zoom8-mixed-v3-turn-search-10s-v1"
spec=importlib.util.spec_from_file_location("prior_turn_schedule",TURN/"schedule.py")
prior=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
old=prior.old
SEEDS=prior.SEEDS
SOURCES=("sampled_equity_utility","draw_potential_ladder","initiative_pressure_mix")
BB=200


def schedule(phase,n):
    def seed(purpose):
        h=hashlib.sha256(f"eightzoom/{HERE.name}/{phase}/{purpose}".encode()).digest()
        return int.from_bytes(h[:8],"big")
    rng=random.Random(seed("layouts"))
    return dict(phase=phase,deck_seed=seed("decks"),stratum_cycle=["iid"],
                stacks=[old.make_layout(rng,"iid") for _ in range(n)])


def prepare(phase,n):
    DATA.mkdir(parents=True,exist_ok=True)
    binding=old.read(prior.prev.PREV/"receipts/freeze.json")
    layouts,roots=prior.prev.prior_domains(binding)
    history=[*(prior.prev.DATA/f"{p}.json" for p in ("dev","confirm")),
             *(prior.river.PREVIOUS/p/"confirm.json" for p in ("external","selfmatch")),
             *(d/f"{p}.json" for d in (prior.RIVER_DATA,prior.DATA) for p in ("dev","confirm"))]
    for file in history:
        doc=old.read(file)
        for i,row in enumerate(doc["stacks"]):
            layouts.add(tuple(sorted(row)))
            roots.add(doc["deck_seed"] ^ old.mix(i))
    roots.update(0x737570706f72742a ^ old.mix(i) for i in range(320_000))
    historical=dict(old_deck_roots=len(roots),old_stack_multisets=len(layouts))
    value=schedule(phase,n)
    old.publish(DATA/f"{phase}.json",value)
    docs=[value] if phase=="dev" else [old.read(DATA/"dev.json"),value]
    inverse=pow(0xD1B54A32D192ED03,-1,1<<64)
    for doc in docs:
        for i,row in enumerate(doc["stacks"]):
            stack=tuple(sorted(row))
            root=doc["deck_seed"]^old.mix(i)
            old.check(root not in roots and stack not in layouts,"held-out deal/layout repeated")
            old.check(all(((old.mix(root)^s)*inverse)%(1<<64)>=prior.HORIZON for s in SEEDS),"training deck overlap")
            layouts.add(stack)
            roots.add(root)
    old.publish(DATA/f"{phase}-history.json",dict(**historical,schedule_sha256=old.sha(DATA/f"{phase}.json")))
    if phase=="confirm":
        f=DATA/"exclusion-inputs.json"
        hashes={k:old.sha(DATA/f"{k}.json") for k in ("dev","confirm")}
        old.publish(f,dict(seeds=list(SEEDS),late_iteration=prior.HORIZON,layouts_sha256=hashes))
        exe=prior.river.EXE
        old.check(old.sha(exe)==binding["judge_sha256"],"archived checker changed")
        out=DATA/"exclusions.json"
        old.execute(exe,["exclusions",f],out)
        proof=old.read(out)
        old.check(proof["accepted"] and proof["layouts_sha256"]==hashes and
                  proof["training_layouts_scanned"]==prior.HORIZON*len(SEEDS) and
                  proof["heldout_distinct_multisets"]==proof["heldout_distinct_vectors"]==sum(len(d["stacks"]) for d in docs),
                  "incomplete train/test check")
    print(old.sha(DATA/f"{phase}.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("dev","confirm"))
    p.add_argument("clusters",type=int)
    a=p.parse_args()
    if a.clusters<1:
        p.error("clusters must be positive")
    prepare(a.phase,a.clusters)
