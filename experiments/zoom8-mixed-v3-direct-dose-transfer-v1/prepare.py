"""Prepare two deterministic deal schedules and bind their six original policy files."""
import hashlib
import importlib.util
import json
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DATA = EXP / "generated" / HERE.name
PREVIOUS = EXP / "zoom8-mixed-v3-search-transfer-v1"
_spec = importlib.util.spec_from_file_location("frozen_transfer_schedules", PREVIOUS / "design.py")
previous = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(previous)
old = previous.old
turn = previous.prior
SPECS = turn.SPECS


def model_binding(protocol):
    refs = {
        "early": old.read(EXP / "zoom8-mixed-checkpoint-choice-v1/baseline.json"),
        "late": old.read(EXP / "zoom8-mixed-desktop-16m-local-baseline-v1/baseline.json"),
    }
    out = {}
    shared = None
    bucket_hashes = {}
    for arm, ref in refs.items():
        for seed in protocol["seeds"]:
            key = f"{arm}-{seed}"
            path = SPECS / f"{key}.json"
            info = old.read(path)
            policy_hash = old.sha(Path(info["file"]))
            old.check(policy_hash == info["sha256"] == ref["policies"][str(seed)]["sha256"], "policy mismatch")
            old.check(info["stage"] == ref["iterations_per_seed"] == protocol["iterations"][arm]
                      and info["seed"] == seed and info["rules"] == "zoom8-mixed-depth-v3", "wrong model")
            common = {k: info[k] for k in ("game", "sizing", "buckets", "bucket_hashes", "rules")}
            if shared is None:
                shared = common
                bucket_hashes = {f: old.sha(Path(info["buckets"]) / f) for f in info["bucket_hashes"]}
                old.check(bucket_hashes == info["bucket_hashes"], "different card buckets")
            old.check(common == shared, "policy game, menu or bucket tables differ")
            out[key] = {"policy_sha256": policy_hash, "spec_sha256": old.sha(path)}
    return {"exports": out, "shared": shared}


def prepare():
    DATA.mkdir(exist_ok=True, parents=True)
    protocol = old.read(HERE / "protocol.json")
    source_hash = old.read(PREVIOUS / "opponents.json")["source_sha256"]
    old.check(old.sha(PREVIOUS / "opponents.rs") == protocol["opponent_sha256"] == source_hash, "opponents changed")
    old.publish(DATA / "models.json", model_binding(protocol))
    binding = old.read(turn.prev.PREV / "receipts/freeze.json")
    layouts, roots = turn.prev.prior_domains(binding)
    previous_schedules = [turn.river.PREVIOUS / p / "confirm.json" for p in ("external", "selfmatch")]
    for folder in (turn.prev.DATA, turn.RIVER_DATA, turn.DATA, previous.DATA):
        previous_schedules.extend(folder / f"{p}.json" for p in ("dev", "confirm"))
    for path in previous_schedules:
        doc = old.read(path)
        for i, row in enumerate(doc["stacks"]):
            layouts.add(tuple(sorted(row)))
            roots.add(doc["deck_seed"] ^ old.mix(i))
    roots.update(0x737570706f72742a ^ old.mix(i) for i in range(320_000))
    historical = {"historical_deal_roots": len(roots), "historical_stack_multisets": len(layouts)}
    inverse = pow(0xD1B54A32D192ED03, -1, 1 << 64)
    hashes = {}
    for phase in ("dev", "confirm"):
        def key(purpose):
            label = f"eightzoom/{HERE.name}/{phase}/{purpose}".encode()
            return int.from_bytes(hashlib.sha256(label).digest()[:8], "big")
        deck = key("decks")
        rand = random.Random(key("layouts"))
        rows = []
        for i in range(protocol["sample"][phase]):
            row = old.make_layout(rand, "iid")
            slot = tuple(sorted(row))
            root = deck ^ old.mix(i)
            old.check(root not in roots and slot not in layouts, "held-out schedule overlaps")
            old.check(all(((old.mix(root) ^ s) * inverse) % (1 << 64) >= turn.HORIZON
                          for s in protocol["seeds"]), "training deck overlap")
            layouts.add(slot)
            roots.add(root)
            rows.append(row)
        path = DATA / f"{phase}.json"
        old.publish(path, {"phase":phase, "deck_seed":deck, "stratum_cycle":["iid"], "stacks":rows})
        hashes[phase] = old.sha(path)
    args = DATA / "exclusion-inputs.json"
    old.publish(args, {"seeds":protocol["seeds"],"late_iteration":turn.HORIZON,"layouts_sha256":hashes})
    old.check(old.sha(turn.river.EXE) == binding["judge_sha256"], "original holdout exclusion checker changed")
    proof_path = DATA / "exclusions.json"
    old.execute(turn.river.EXE, ["exclusions", args], proof_path)
    proof = old.read(proof_path)
    n = protocol["sample"]["dev"] + protocol["sample"]["confirm"]
    old.check(proof["accepted"] and proof["layouts_sha256"] == hashes
              and proof["training_layouts_scanned"] == len(protocol["seeds"]) * turn.HORIZON
              and proof["heldout_distinct_multisets"] == proof["heldout_distinct_vectors"] == n, "incomplete exclusion")
    old.publish(DATA / "history.json", {**historical,"schedule_sha256":hashes})
    print(json.dumps({**historical, **proof}))


if __name__ == "__main__":
    prepare()
