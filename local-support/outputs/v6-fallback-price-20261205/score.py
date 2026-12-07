"""Score the inference-only intervention. Each independent deal is one statistical cluster."""
import argparse
from collections import Counter
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import struct

import numpy as np


HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "v6-continuation-100m"
SCORER = ORIGINAL / "frozen_scoring.py"
FIELDS = ("rank_price_tree", "categorical_spend_budget", "synthetic_stochastic_lag")
ARMS = ("v6_uniform", "v6_sha_price")
SOURCES = ("KEY_MISSING", "EMPTY_EXPORT_WEIGHT")
PARITY_FIELDS = ("returns_ticks", "rake_ticks", "hero_decisions_by_street", "missing_by_street",
                 "empty_export_weights_by_street", "matched_by_street", "shape_mismatch_by_street")
PACK = struct.Struct("<36i")
IDENTITY = "d0fd58752531272126043f90c85d85b68ac294c239190f1b2191b7bd9d054715"


def check(value, message):
    if not value:
        raise ValueError(message)


def load_metric():
    expected = json.loads((ORIGINAL / "evaluation-protocol.json").read_bytes())["scorer_sha256"]
    check(hashlib.sha256(SCORER.read_bytes()).hexdigest() == expected, "original scorer changed")
    spec = importlib.util.spec_from_file_location("frozen_metrics", SCORER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.matched


def open_bytes(path):
    return gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")


def fingerprint(row):
    payload = PACK.pack(*(v for key in PARITY_FIELDS for v in row[key]))
    return hashlib.sha256(payload).digest()


def score(path, archive):
    matched = load_metric()
    events = {arm: {} for arm in ARMS}
    summaries = {}
    integrity = False
    with open_bytes(path) as stream:
        header = json.loads(next(stream))
        n = header["clusters_per_field"]
        check(n >= 2 and header["type"] == "protocol" and header["fields"] == 3
              and header["hero_rotations"] == 8 and header["original_bb_ticks"] == 200
              and tuple(header["diagnostic_arms"]) == ARMS and len(header["models"]) == 1
              and header["model_sha256"] == {header["models"][0]: IDENTITY}, "invalid diagnostic header")
        deck = header["deck_seed"]
        plan = json.loads((HERE / "protocol.json").read_bytes())["replay" if archive else "fresh"]
        check((n, deck) == (plan["clusters"], plan["deck_seed"]), "off-protocol deal schedule")
        ticks = np.empty((2, n, 3, 8), dtype=np.int32)
        parity = (np.empty((n, 3), dtype="V32") if archive else None)
        support = np.zeros((2, 3, 3), dtype=np.int64)
        seen = np.zeros((2, n, 3), dtype=bool)
        for row in map(json.loads, stream):
            kind = row["type"]
            if kind == "model_integrity":
                check(not integrity and row["unchanged_after_evaluation"] and row["sha256"] == IDENTITY
                      and row["arm"] == header["models"][0], "invalid after-run model integrity")
                integrity = True
                continue
            if kind not in {"preflop_fallback", "cluster", "summary"}:
                continue
            arm = row["arm"]
            a = ARMS.index(arm)
            if kind == "summary":
                check(arm not in summaries and row["accepted"] and row["complete_hands"] == n * 24,
                      f"invalid summary for {arm}")
                summaries[arm] = True
                continue
            field = FIELDS.index(row["field"])
            c = row["cluster"]
            check(0 <= c < n, "cluster index out of range")
            if kind == "preflop_fallback":
                hero = row["hero"]
                src = SOURCES.index(row["query_source"])
                hand = (c, field, hero)
                check(0 <= hero < 8, "invalid hero at intervention")
                actual, uniform, price = (row[k] for k in ("action_index", "uniform_index", "price_index"))
                check(actual == (uniform, price)[a], "reported action not the assigned intervention")
                entry = (row["step"], row["query_key"], row["bucket"], src, uniform, price)
                events[arm].setdefault(hand, []).append(entry)
                continue
            check(not seen[a, c, field] and row["complete_hands"] == 8
                  and len(row["returns_ticks"]) == len(row["rake_ticks"]) == 8, "invalid cluster")
            check(row["illegal_count"] == row["conservation_failures"] == 0
                  and row["shape_mismatch_by_street"] == [0, 0, 0, 0], "illegal, settlement, or action shape error")
            seen[a, c, field] = True
            ticks[a, c, field] = row["returns_ticks"]
            decisions, missing, empty, hits = [row[k][0] for k in
                ("hero_decisions_by_street", "missing_by_street", "empty_export_weights_by_street", "matched_by_street")]
            check(decisions == hits + missing and 0 <= empty <= hits and missing >= 0, "invalid fallback counters")
            support[a, field] += [decisions, missing, empty]
            if parity is not None and a == 0:
                parity[c, field] = fingerprint(row)
    check(seen.all() and len(summaries) == 2 and integrity, "missing paired results or integrity")
    check(events[ARMS[0]].keys() == events[ARMS[1]].keys(), "first-trigger hands differ between arms")
    changed_hands = set()
    for hand, ev in events[ARMS[0]].items():
        other = events[ARMS[1]][hand]
        for left, right in zip(ev, other):
            check(left == right, "different state or price before first action divergence")
            if left[-2] != left[-1]:
                changed_hands.add(hand)
                break
        else:
            check(len(ev) == len(other), "unequal trajectories without divergent actions")
    differences = ticks[1] != ticks[0]
    changed_outcomes = set(zip(*map(list, np.where(differences)), strict=True))
    check(changed_outcomes <= changed_hands, "payouts differ on non-divergent hands")

    def compare(j=None):
        subset = ticks if j is None else ticks[:, :, j]
        result = matched(subset[0], subset[1])
        keys = {h for h in events[ARMS[0]] if j is None or h[1] == j}
        fb = {}
        for a, arm in enumerate(ARMS):
            counts = support[a].sum(axis=0) if j is None else support[a, j]
            found = Counter(e[3] for h in keys for e in events[arm][h])
            check([found[0], found[1]] == counts[1:].tolist(), f"event/cluster mismatch {arm}")
            fb[arm] = dict(hero_preflop_decisions=int(counts[0]), missing=int(counts[1]),
                           empty=int(counts[2]), trigger_pct=float(100 * counts[1:].sum() / counts[0]))
        gain_ticks = sum(int(ticks[(1, *h)]) - int(ticks[(0, *h)]) for h in keys)
        check(gain_ticks == int((subset[1].astype(np.int64) - subset[0]).sum()), "changed hand delta parity")
        return dict(paired_full_hands=result["full_hand_pairs"], clusters=n,
                    net_bb100_uniform=result["early_bb100"]["estimate"],
                    net_bb100_price=result["late_bb100"]["estimate"], gain_bb100=result["gain_bb100"],
                    worst10_bb_uniform=result["early_tail"]["cvar10_bb"],
                    worst10_bb_price=result["late_tail"]["cvar10_bb"],
                    worst10_gain_bb=result["cvar10_gain_bb"], worst10_gain_ci95=result["cvar10_gain_ci95_bb"],
                    worst_hand_bb_uniform=result["early_tail"]["worst_bb"], worst_hand_bb_price=result["late_tail"]["worst_bb"],
                    preflop=fb, any_triggered_hands=len(keys), changed_action_hands=len(changed_hands & keys),
                    changed_net_outcome_hands=len(changed_outcomes & keys),
                    conditional_gain_bb_per_triggered_hand=gain_ticks / (200 * len(keys)) if keys else None)

    old = None
    if archive:
        reference = json.loads((ORIGINAL / "comparison.json").read_bytes())
        old_arm = reference["identity"]["models"][-1]
        check(reference["identity"]["model_hashes"][-1] == IDENTITY, "original ledger model identity")
        with open_bytes(archive) as stream:
            expected = json.loads(next(stream))
            check(expected["deck_seed"] == deck and expected["clusters_per_field"] == n and
                  expected["model_sha256"][old_arm] == IDENTITY, "archive uses another schedule or model")
            validated = np.zeros((n, 3), dtype=bool)
            for row in map(json.loads, stream):
                if row["type"] != "cluster" or row["arm"] != old_arm:
                    continue
                c, field = row["cluster"], FIELDS.index(row["field"])
                check(not validated[c, field] and bytes(parity[c, field]) == fingerprint(row),
                      f"archive mismatch at {c}/{FIELDS[field]}")
                validated[c, field] = True
            check(validated.all(), "archive incomplete")
        old = dict(model_sha256=IDENTITY, matched_hands=n*24, matched_cluster_field_rows=n*3,
                   exact_int_columns=PARITY_FIELDS)
    return dict(deck_seed=deck, clusters=n, full_hand_pairs=n*24,
                cluster_unit="one independent deal, including 8 rotations and all 3 equally weighted fields",
                paired_metric="original frozen matched; two-sided 95% cluster normal; source intervals descriptive",
                overall=compare(), by_source={f:compare(i) for i,f in enumerate(FIELDS)}, archive_uniform_parity=old)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ledger", type=Path)
    p.add_argument("--archive", type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    outcome = score(args.ledger, args.archive)
    with args.output.open("x", encoding="utf-8") as w:
        json.dump(outcome, w, indent=2, allow_nan=False)
        w.write("\n")
    print(json.dumps(outcome["overall"], allow_nan=False))
