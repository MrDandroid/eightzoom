"""Fix new mixed-stack deals; verify training and previous test exclusions; run the archived river control."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
import random
import subprocess
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DATA = EXP / "generated" / HERE.name
RIVER = EXP / "zoom8-mixed-v3-river-search-5s-v1"
RIVER_DATA = EXP / "generated" / RIVER.name
spec = importlib.util.spec_from_file_location("river_schedule_binding", RIVER / "schedule.py")
river = importlib.util.module_from_spec(spec)
# The archived scheduler imports its own files named "score" and "run". Keep
# those bindings private when a caller has already loaded the turn scorer.
previous_modules = {k:sys.modules.pop(k,None) for k in ("score","run")}
try:
    spec.loader.exec_module(river)
finally:
    for name, module in previous_modules.items():
        if module is None:
            sys.modules.pop(name,None)
        else:
            sys.modules[name] = module
old, prev = river.old, river.prev
SEEDS, HORIZON = river.SEEDS, river.HORIZON
SPECS = river.PREVIOUS / "selfmatch"


def make(phase, count):
    def key(purpose):
        d = hashlib.sha256(f"eightzoom/mixed-v3-turn-search-10s-v1/{phase}/{purpose}".encode()).digest()
        return int.from_bytes(d[:8], "big")
    rng = random.Random(key("layouts"))
    return dict(phase=phase, deck_seed=key("decks"), stratum_cycle=["iid"],
                stacks=[old.make_layout(rng,"iid") for _ in range(count)])


def prepare(phase, count):
    model = old.read(prev.PREV / "receipts/freeze.json")
    orbits, roots = prev.prior_domains(model)
    for doc in [*(old.read(prev.DATA / f"{p}.json") for p in ("dev","confirm")),
                *(old.read(river.PREVIOUS / p / "confirm.json") for p in ("external","selfmatch")),
                *(old.read(RIVER_DATA / f"{p}.json") for p in ("dev","confirm"))]:
        for i, row in enumerate(doc["stacks"]):
            orbits.add(tuple(sorted(row)))
            roots.add(doc["deck_seed"] ^ old.mix(i))
    roots.update(0x737570706f72742a ^ old.mix(i) for i in range(320_000))
    prior = dict(historical_roots=len(roots), historical_stack_orbits=len(orbits))
    doc = make(phase, count)
    old.publish(DATA / f"{phase}.json", doc)
    inverse = pow(0xD1B54A32D192ED03, -1, 1 << 64)
    stages = [doc] if phase == "dev" else [old.read(DATA/"dev.json"),doc]
    for stage in stages:
        for i, row in enumerate(stage["stacks"]):
            orbit = tuple(sorted(row))
            ticket = stage["deck_seed"] ^ old.mix(i)
            old.check(ticket not in roots and orbit not in orbits, "historical holdout overlap")
            old.check(all(((old.mix(ticket) ^ s) * inverse) % (1 << 64) >= HORIZON for s in SEEDS),
                      "training deal RNG overlap")
            roots.add(ticket)
            orbits.add(orbit)
    if phase == "confirm":
        hashes = {p:old.sha(DATA / f"{p}.json") for p in ("dev","confirm")}
        args = DATA / "exclusion-inputs.json"
        old.publish(args, dict(seeds=list(SEEDS),late_iteration=HORIZON,layouts_sha256=hashes))
        old.check(old.sha(river.EXE) == model["judge_sha256"], "archived exclusion binary changed")
        path = DATA / "exclusion-proof.json"
        old.execute(river.EXE, ["exclusions",args], path)
        proof = old.read(path)
        old.check(proof["accepted"] and proof["training_layouts_scanned"] == len(SEEDS)*HORIZON
                  and proof["layouts_sha256"] == hashes and
                  proof["heldout_distinct_multisets"] == proof["heldout_distinct_vectors"] ==
                  sum(len(s["stacks"]) for s in stages), "incomplete exclusion proof")
    old.publish(DATA / f"{phase}-history-check.json",dict(**prior, schedule_sha256=old.sha(DATA / f"{phase}.json")))


def river_reference():
    freeze = old.read(RIVER / "freeze.json")
    exe = RIVER_DATA / "river-judge.exe"
    old.check(old.sha(exe)==freeze["executable_sha256"], "archived river binary changed")
    dest = DATA / "legacy-control"
    dest.mkdir(exist_ok=False)
    for s in SEEDS:
        subprocess.run([exe,SPECS/f"late-{s}.json",DATA/"dev.json","16",str(s),"4",dest/f"seed-{s}"],check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("dev","confirm","river-reference"))
    p.add_argument("count",nargs="?",type=int)
    args = p.parse_args()
    DATA.mkdir(exist_ok=True,parents=True)
    if args.phase == "river-reference":
        river_reference()
    else:
        if args.count is None or args.count < 1:
            p.error("supply a positive number of clusters")
        prepare(args.phase,args.count)
