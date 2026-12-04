"""Independent policy replay, ledger checks and paired inference for the cross-seed match."""
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from itertools import permutations, product
from pathlib import Path
from statistics import NormalDist
import json
import math

import numpy as np


HERE = Path(__file__).resolve().parent
GEN = HERE.parent / "generated"
BASE = GEN / HERE.name
PREVIOUS = GEN / "zoom8-fixed200-100m-validation-v1"
SOURCE = HERE.parent / PREVIOUS.name / "protocol.json"
loader = spec_from_file_location("independent_checkpoint_replay",
                                 HERE.parent / "zoom8-fixed200-checkpoint-match-v1/verify.py")
reference = module_from_spec(loader)
loader.loader.exec_module(reference)
replay = reference.replay
check, read, sha = replay.check, replay.read, replay.sha
SEEDS = (11, 22, 33)
AGES = {"early": 25_000_000, "late": 100_000_000}
FROZEN = "ff78588f9c07dd587464451adf62201df7872f18167e2bca792172efd0145026"
RULES = dict(players=8, bb=200, sb=100, stacks=[40_000]*8, cap_bb=10,
             rake_bps=500, rake_preflop=False)


def frozen_models():
    design = read(SOURCE)
    binding = read(PREVIOUS / "judge-complete.json")
    check(binding["accepted"] and binding["protocol_sha256"] == sha(SOURCE), "invalid original binding")
    models, specs = {}, {}
    for seed, age in product(SEEDS, AGES):
        arm = f"compact-{AGES[age]}-{seed}"
        path = PREVIOUS / "specs" / (arm + ".json")
        check(sha(path) == binding["arm_specs"][arm], "original specification changed")
        spec = read(path)
        identity = spec["model_sha256"]
        sidecar = Path(spec["model"] + ".export.json")
        side = read(sidecar)
        check(identity == design["models"][arm] == side["policy_sha256"] and
              sha(sidecar) == spec["export_sha256"] and spec["arm"] == arm and
              spec["training_seed"] == side["seed"] == seed and spec["stage"] == side["iteration"] == AGES[age] and
              side["rules"] == "zoom8-fixed-200bb-compact-v2" and side["mode"] == "average_or_uniform"
              and spec["game"] == RULES, "wrong model identity or export mode")
        models[seed, age] = replay.Policy(spec)  # Independent byte decoder checks the policy's digest.
        specs[seed, age] = spec
    common = next(iter(specs.values()))
    for spec in specs.values():
        check(all(spec[k] == common[k] for k in ("game", "sizing", "buckets", "bucket_hashes")),
              "different profiles in matched roles")
    for name, identity in common["bucket_hashes"].items():
        check(sha(Path(common["buckets"]) / name) == identity, "card abstraction changed")
    return specs, models


def paired_metric(ticks, hands_per_deal, age_family=False):
    rates = ticks * (100 / (RULES["bb"] * hands_per_deal))
    mean = float(rates.mean())
    error = math.sqrt(float(np.sum((rates - mean)**2)) / (len(rates) * (len(rates)-1)))
    half = NormalDist().inv_cdf(0.975) * error
    metric = {"bb100": mean, "se_bb100": error, "paired95": [mean-half, mean+half]}
    if age_family:
        adjusted = NormalDist().inv_cdf(1 - 0.05/4) * error
        metric["simultaneous95"] = [mean-adjusted, mean+adjusted]
    return metric


def check_cell(label, header, ledger, traced, model_pair, config, buckets, deck_seed, n):
    with traced.open("rb") as stream:
        actual = json.loads(next(stream))
        check(all(actual.get(k) == v for k, v in header.items()), f"wrong header in {label}")
        samples = [json.loads(next(stream)) for _ in range(8)]
        trailer = json.loads(next(stream))
        check(trailer["type"] == "summary" and trailer["complete_hands"] == n*8 and
              trailer["illegal"] == trailer["settlement_errors"] == 0 and next(stream, None) is None,
              f"incomplete or invalid sidecar in {label}")
    check(ledger.stat().st_size == n*8*9*4, f"ledger size in {label}")
    raw = np.memmap(ledger, mode="r", dtype="<i4", shape=(n, 8, 9))
    totals = np.zeros(n, dtype=np.int64)
    checks = Counter()
    for start in range(0, n, 4096):
        stop = min(start+4096, n)
        block = raw[start:stop]
        net, rake = block[:, :, :8], block[:, :, 8]
        check(net.min() >= -40_000 and net.max() <= 280_000 and rake.min() >= 0 and
              rake.max() <= 2_000 and np.all(net.sum(axis=2, dtype=np.int64) == -rake),
              f"unbalanced table or invalid stack payout in {label}")
        # Each hand contains the focal player at exactly one seat: pick that seat independently.
        for focal_seat in range(8):
            totals[start:stop] += net[:, focal_seat, focal_seat]
    for c in range(replay.SAMPLE):
        if c < len(samples):
            sample = samples[c]
            check(sample["type"] == "cluster" and sample["cluster"] == c and
                  tuple(sample["deck"]) == reference.ref.deck(deck_seed, c) and len(sample["trace"]) == 8 and
                  np.array_equal(sample["net"], raw[c, :, :8]) and np.array_equal(sample["rake"], raw[c, :, 8]),
                  f"trace/ledger/card mismatch in {label}/{c}")
        for seat in range(8):
            net, rake, actions = reference.independent_hand(deck_seed, c, 1 << seat, config, buckets, model_pair)
            check(np.array_equal(raw[c,seat], [*net, rake]), f"independent table mismatch {label}/{c}/{seat}")
            checks["independently_replayed_tables"] += 1
            if c < len(samples):
                check(actions == samples[c]["trace"][seat], f"independent actor/action/source {label}/{c}/{seat}")
                checks["independently_checked_decisions"] += len(actions)
    checks["terminal_tables_checked"] += n * 8
    return totals, checks


def verify():
    protocol = HERE / "protocol.json"
    design = read(protocol)
    receipt = read(BASE / "judge-complete.json")
    freeze = sha(protocol)
    n, deck_seed = (design["evaluation"][k] for k in ("clusters", "deck_seed"))
    check(receipt["accepted"] and receipt["protocol_sha256"] == freeze == FROZEN and
          design["source_protocol_sha256"] == sha(SOURCE), "invalid frozen design")
    specs, models = frozen_models()
    config = specs[11, "early"]
    buckets = replay.sample_buckets(deck_seed, Path(config["buckets"]))
    totals = np.zeros(n, dtype=np.int64)
    by_seed = {s: np.zeros_like(totals) for s in SEEDS}
    by_stage = {age: np.zeros_like(totals) for age in AGES}
    checks = Counter()
    labels = set()
    for hero, opponent in permutations(SEEDS, 2):
        for opp_age, hero_age in product(AGES, repeat=2):
            label = f"seed{hero}-vs{opponent}-{opp_age}-{hero_age}"
            labels.add(label)
            raw = BASE / "raw" / (label + ".bin")
            trace = raw.with_suffix(".trace.jsonl")
            check(sha(raw) == receipt["raw_sha256"][label] and sha(trace) == receipt["trace_sha256"][label],
                  f"changed ledger or witness in {label}")
            hs, os = specs[hero, hero_age], specs[opponent, opp_age]
            header = dict(type="header", hero_seed=hero, opponent_seed=opponent,
                          hero_iteration=AGES[hero_age], opponent_iteration=AGES[opp_age],
                          hero_sha256=hs["model_sha256"], opponent_sha256=os["model_sha256"],
                          protocol_sha256=freeze, deck_seed=deck_seed, clusters=n,
                          game=RULES, sizing=hs["sizing"])
            delta, checked = check_cell(label, header, raw, trace, [models[opponent, opp_age], models[hero, hero_age]],
                                        config, buckets, deck_seed, n)
            if hero_age == "early":
                delta *= -1
            totals += delta
            by_seed[hero] += delta
            by_stage[opp_age] += delta
            checks.update(checked)
    check(set(receipt["raw_sha256"]) == labels == set(receipt["trace_sha256"]), "extra or missing match cells")
    check(receipt["complete_hands"] == checks["terminal_tables_checked"], "incorrect number of completed tables")
    check(np.array_equal(totals, sum(by_seed.values())) and np.array_equal(totals, sum(by_stage.values())),
          "inconsistent subgroups")
    primary = paired_metric(totals, 96)  # 3 focal seeds * 2 opponent seeds * 2 opponent ages * 8 seats.
    return dict(accepted=True, protocol_sha256=freeze, native_receipt_sha256=sha(BASE / "judge-complete.json"),
                matched_cells=len(labels), independent_deal_clusters=n, checks=dict(checks),
                primary=primary, by_focal_seed={s:paired_metric(v,32) for s,v in by_seed.items()},
                by_opponent_stage={age:paired_metric(v,48,age_family=True) for age,v in by_stage.items()})


if __name__ == "__main__":
    report = verify()
    # JSON object keys must stay strings for idempotent write verification.
    replay.publish(HERE / "verification.json", json.loads(json.dumps(report)))
    print(json.dumps(report))
