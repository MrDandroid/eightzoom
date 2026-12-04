"""Build the one registered schedule and check it against all mixed training stack draws."""
import hashlib
import random
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PREV = EXP / "zoom8-mixed-local-migration-v1"
GEN = EXP / "generated"
DATA = GEN / HERE.name
ARCHIVE = GEN / PREV.name
FREEZE = "90c768456dc8359d592cfebb5d305646594c67d4a3e6faffe20701e8a6b463f9"
sys.path.insert(0, str(PREV))
import judge as old


def prior_domains(binding):
    stacks, roots = old.historical_exclusions()
    for phase, digest in binding["layouts_sha256"].items():
        path = ARCHIVE / (phase + ".json")
        old.check(old.sha(path) == digest, "previous migration schedule checksum mismatch")
        schedule = old.read(path)
        for i, row in enumerate(schedule["stacks"]):
            stacks.add(tuple(sorted(row)))
            roots.add(schedule["deck_seed"] ^ old.mix(i))
    smoke = old.read(ARCHIVE / "judge-smoke/smoke.json")
    for i, row in enumerate(smoke["stacks"]):
        stacks.add(tuple(sorted(row)))
        roots.add(smoke["deck_seed"] ^ old.mix(i))
    # All three final models shared the same engineering deals and layouts.
    selfplay = old.read(PREV / "selfplay.json")
    path = ARCHIVE / "selfplay/seed-11.jsonl"
    old.check(old.sha(path) == selfplay["seed_exports"]["11"]["ledger_sha256"], "self-play fixture changed")
    import json
    with path.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            stacks.add(tuple(sorted(row["stacks"])))
            roots.add(0x4d335f534d4f4b45 ^ old.mix(row["id"]))
    return stacks, roots


def prepare():
    protocol = HERE / "protocol.json"
    p = old.read(protocol)
    old.check(old.sha(protocol) == FREEZE, "protocol changed")
    e = p["evaluation"]
    for field, suffix in (("deck_seed", "decks"), ("layout_seed", "layouts")):
        digest = hashlib.sha256((e["label_prefix"] + suffix).encode()).digest()
        old.check(int.from_bytes(digest[:8], "big") == e[field], "seed derivation mismatch")
    frozen_models = PREV / "receipts/freeze.json"
    old.check(old.sha(frozen_models) == p["source_freeze_sha256"], "checkpoint registration changed")
    binding = old.read(frozen_models)
    orbits, roots = prior_domains(binding)
    prior_roots, prior_orbits = len(roots), len(orbits)
    DATA.mkdir(exist_ok=True, parents=True)
    layouts = {}
    counts = e["clusters"]
    inverse = pow(0xD1B54A32D192ED03, -1, 1 << 64)
    for phase, n, deck, seed in (
        ("dev", 1, e["deck_seed"] ^ 0xFA13F65D, e["layout_seed"] ^ 0x8A811C5B),
        ("confirm", counts, e["deck_seed"], e["layout_seed"]),
    ):
        # dev is an unused sentinel required by the frozen exclusion program.
        rng = random.Random(seed)
        rows = []
        for i in range(n):
            layer = e["stratum_cycle"][i % 4]
            row = old.make_layout(rng, layer)
            ticket = deck ^ old.mix(i)
            stack_key = tuple(sorted(row))
            old.check(ticket not in roots and stack_key not in orbits, "held-out domain overlap")
            for training_seed in p["training_seeds"]:
                index = ((old.mix(ticket) ^ training_seed) * inverse) % (1 << 64)
                old.check(index >= p["iterations"], "held-out shuffle reuses a training entry RNG")
            rows.append(row)
            roots.add(ticket)
            orbits.add(stack_key)
        path = DATA / (phase + ".json")
        old.publish(path, dict(phase=phase, deck_seed=deck, stratum_cycle=e["stratum_cycle"], stacks=rows))
        layouts[phase] = old.sha(path)
    check_spec = DATA / "exclusion-inputs.json"
    old.publish(check_spec, dict(layouts_sha256=layouts, seeds=p["training_seeds"],
                                late_iteration=p["iterations"]))
    exe = GEN / (PREV.name + "-judge-build") / "target/release/mixed_holdout_judge.exe"
    old.check(old.sha(exe) == binding["judge_sha256"], "original exclusion program changed")
    path = DATA / "exclusions.json"
    old.execute(exe, ["exclusions", check_spec], path)
    proof = old.read(path)
    expected = p["iterations"] * len(p["training_seeds"])
    old.check(proof["accepted"] and proof["training_layouts_scanned"] == expected
              and proof["heldout_distinct_multisets"] == proof["heldout_distinct_vectors"] == counts+1
              and proof["layouts_sha256"] == layouts, "incomplete train/test exclusion")
    record = dict(accepted=True, protocol_sha256=FREEZE, schedule_sha256=layouts["confirm"],
                  exclusions_sha256=old.sha(path), training_layouts_scanned=expected, evaluated_layouts=counts,
                  distinct_evaluation_stack_multisets=counts, excluded_historical_deck_roots=prior_roots,
                  excluded_historical_stack_multisets=prior_orbits, model_binding_sha256=old.sha(frozen_models))
    old.publish(HERE / "schedule-receipt.json", record)
    print(record)


if __name__ == "__main__":
    prepare()
