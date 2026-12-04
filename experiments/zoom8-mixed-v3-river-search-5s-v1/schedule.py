"""Prepare fresh IID deal/stack pairs, exclude training, and replay A with the archived judge."""
import argparse
import hashlib
import importlib.util
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DATA = EXP / "generated" / HERE.name
PREVIOUS = EXP / "generated/mixed-v3-desktop-16m-review-v1"
spec = importlib.util.spec_from_file_location("registered_holdout", EXP / "zoom8-mixed-checkpoint-choice-v1/prepare.py")
prev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)
old = prev.old
SEEDS = (11, 22, 33)
HORIZON = 16_711_680
EXE = EXP / "generated/zoom8-mixed-local-migration-v1-judge-build/target/release/mixed_holdout_judge.exe"


def seed(phase, purpose):
    label = f"eightzoom/mixed-v3-river-search-5s-v1/{phase}/{purpose}"
    return int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "big")


def make(phase, count):
    rng = random.Random(seed(phase, "layouts"))
    old.publish(DATA / f"{phase}.json", dict(phase=phase, deck_seed=seed(phase, "decks"),
                stratum_cycle=["iid"], stacks=[old.make_layout(rng, "iid") for _ in range(count)]))


def domains(phase):
    model = old.read(prev.PREV / "receipts/freeze.json")
    orbits, roots = prev.prior_domains(model)
    def add(doc, check):
        inverse = pow(0xD1B54A32D192ED03, -1, 1 << 64)
        for i, row in enumerate(doc["stacks"]):
            orbit = tuple(sorted(row))
            ticket = doc["deck_seed"] ^ old.mix(i)
            if check:
                old.check(orbit not in orbits and ticket not in roots, f"duplicate schedule entry {i}")
                old.check(all(((old.mix(ticket) ^ s) * inverse) % (1 << 64) >= HORIZON for s in SEEDS),
                          f"training deal RNG in holdout {i}")
            orbits.add(orbit)
            roots.add(ticket)
    for name in ("dev", "confirm"):
        add(old.read(prev.DATA / (name + ".json")), False)
    for name in ("external", "selfmatch"):
        add(old.read(PREVIOUS / name / "confirm.json"), False)
    prior = dict(historical_deal_roots=len(roots), historical_stack_orbits=len(orbits))
    add(old.read(DATA / "dev.json"), True)
    if phase == "confirm":
        add(old.read(DATA / "confirm.json"), True)
        hashes = {p: old.sha(DATA / (p + ".json")) for p in ("dev", "confirm")}
        f = DATA / "exclusion-inputs.json"
        old.publish(f, dict(seeds=list(SEEDS), late_iteration=HORIZON, layouts_sha256=hashes))
        old.check(old.sha(EXE) == model["judge_sha256"], "archived exclusion binary changed")
        out = DATA / "exclusion-proof.json"
        old.execute(EXE, ["exclusions", f], out)
        proof = old.read(out)
        count = sum(len(old.read(DATA / (p + ".json"))["stacks"]) for p in hashes)
        old.check(proof["accepted"] and proof["training_layouts_scanned"] == len(SEEDS)*HORIZON
                  and proof["layouts_sha256"] == hashes
                  and proof["heldout_distinct_multisets"] == proof["heldout_distinct_vectors"] == count,
                  "incomplete exclusion proof")
    old.publish(DATA / (phase + "-history-check.json"), {**prior, "schedule_sha256":old.sha(DATA / (phase + ".json"))})


def reference():
    parent = old.read(PREVIOUS / "external/freeze.json")
    old.check(old.sha(EXE) == parent["judge_sha256"], "archived A judge changed")
    f = DATA / "control-inputs.json"
    old.publish(f, {**parent, "layouts_sha256":{"dev":old.sha(DATA / "dev.json")}})
    dest = DATA / "legacy-control"
    dest.mkdir(exist_ok=True)
    for s in SEEDS:
        old.execute(EXE, ["eval", f, "dev", 16, f"late-{s}"], dest / f"seed-{s}.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("dev", "confirm", "legacy-control"))
    parser.add_argument("count", nargs="?", type=int)
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    if args.phase == "legacy-control":
        reference()
    else:
        if args.count is None or args.count <= 0:
            parser.error("supply a positive cluster count")
        make(args.phase, args.count)
        domains(args.phase)
        print(json.dumps(old.read(DATA / (args.phase + "-history-check.json"))))
