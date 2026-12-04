"""Score the frozen fixed-200BB long run on one independent set of paired deals."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "zoom8-fixed200-compact-validation-v1" / "score.py"
SPEC = importlib.util.spec_from_file_location("fixed_compact_score", PRIOR)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)
SEEDS = audit.SEEDS
FIELDS = audit.FIELDS
STAGES = (1000000, 25000000, 50000000, 100000000)
PROTOCOL = HERE / "protocol.json"
FROZEN_SHA = "f0356c88fd4efd4828416be04f32b90a70f2ec01ce82f5a0ba79fae2d7c3f32b"
DEFAULT_RAW = HERE.parent / "generated" / HERE.name / "raw"
require = audit.require


def read_arm(path, protocol_hash, evaluation, stage, seed, model_hash):
    n = evaluation["clusters"]
    net = np.empty((3, n, 8), dtype=np.int32)
    counts = np.zeros((3, n, 4, 3), dtype=np.int32)
    shoves = np.zeros((3, n, 2), dtype=np.int16)
    seen = np.zeros((3, n), dtype=bool)
    summary = None
    with path.open("rb") as stream:
        header = json.loads(next(stream))
        require(header["type"] == "header" and header["arm"] == path.stem and
                header["family"] == ("new" if stage else "fold") and
                header["model_sha256"] == model_hash and
                header["stage"] == stage and header["training_seed"] == seed and
                header["clusters"] == n and header["fields"] == FIELDS and
                header["protocol_sha256"] == protocol_hash and
                header["deck_seed"] == evaluation["deck_seed"], f"unexpected arm identity: {path}")
        require(header["game"] == {"players": 8, "stacks": [40000]*8, "sb": 100, "bb": 200,
                                   "rake_bps": 500, "cap_bb": 10, "rake_preflop": False},
                "unexpected game profile")
        for line in stream:
            row = json.loads(line)
            require(summary is None, "extra row after summary")
            if row["type"] == "summary":
                summary = row
                continue
            field, index = row["field"], row["cluster"]
            require(row["type"] == "cluster" and type(field) is int and type(index) is int and
                    0 <= field < 3 and 0 <= index < n and not seen[field, index], "invalid/duplicate deal")
            seen[field, index] = True
            net[field, index] = audit.integer_array(row["net"], (8,), -40000, 280000, "payoffs")
            audit.integer_array(row["rake"], (8,), 0, 2000, "rake")
            counts[field, index] = audit.integer_array(row["support"], (4, 3), 0, 1000, "policy sources")
            shove, optional = np.asarray(row["shoved"]), np.asarray(row["optional_shove"])
            require(shove.dtype.kind == optional.dtype.kind == "b" and shove.shape == optional.shape == (8,)
                    and not np.any(optional & ~shove), "invalid shove counts")
            shoves[field, index] = [shove.sum(), optional.sum()]
            if stage == 1000000 and field == 0:
                alternate = audit.integer_array(row["rank_arms"], (2,8), -40000, 280000, "alternate payoffs")
                rake = audit.integer_array(row["rank_rakes"], (2,8), 0, 2000, "alternate rake")
                edits = audit.integer_array(row["rank_changed"], (2,8), 0, 1000, "alternate decisions")
                require(np.array_equal(edits[0], optional) and
                        np.all((edits > 0) | (alternate == net[field,index])) and
                        np.all((edits > 0) | (rake == row["rake"])), "invalid 1M counterfactual ledger")
    require(seen.all() and summary is not None and summary["complete_hands"] == 24*n and
            summary["intervention_hands"] == (16*n if stage == 1000000 else 0) and
            summary["illegal"] == summary["settlement_errors"] == 0, "incomplete or invalid ledger")
    return net, counts, shoves, header["sizing"]


def coverage_at_stage(counts):
    # Pooled estimate weights each observed decision equally, retaining deals as clusters.
    def rates(per_deal):
        return {street: audit.hit_rate(per_deal[:,i])[0] for i,street in enumerate(audit.STREETS)}
    return {"overall": rates(counts.sum(axis=(0,1))),
            "by_source": {field: rates(counts[:,f].sum(axis=0)) for f,field in enumerate(FIELDS)}}


def load_trajectory(raw, protocol_hash, evaluation, judge, policy_hashes):
    fold_file = raw / "fold.jsonl"
    hashes = {"fold": audit.digest(fold_file)}
    fold, _, _, menu = read_arm(fold_file, protocol_hash, evaluation, 0, 0, None)
    payoffs, coverage, shove_counts = {}, {}, {}
    for stage in STAGES:
        nets, counts, flags = [], [], []
        for seed in SEEDS:
            arm = f"compact-{stage}-{seed}"
            path = raw / (arm+".jsonl")
            hashes[arm] = audit.digest(path)
            require(hashes[arm] == judge["raw_sha256"][arm], f"unverified result: {arm}")
            net, support, shoves, sizing = read_arm(path, protocol_hash, evaluation, stage, seed,
                                                   policy_hashes[arm])
            require(sizing == menu, "bet sizes differ across arms")
            nets.append(net)
            counts.append(support)
            flags.append(shoves)
        payoffs[stage] = np.stack(nets)
        coverage[stage] = coverage_at_stage(np.stack(counts))
        shove_counts[stage] = np.stack(flags)
    require(judge["raw_sha256"] == hashes, "published arm hashes differ from scored set")
    return fold, payoffs, coverage, shove_counts


def coverage_gate(rates):
    gates = {}
    for street in audit.STREETS[1:]:
        result = rates[street]
        if result["point"] >= .8:
            gates[street] = "PASS"
        elif result["ci95"][1] < .8:
            gates[street] = "FAIL"
        else:
            gates[street] = "INCONCLUSIVE"
    return gates


def score(raw):
    protocol_hash = audit.digest(PROTOCOL)
    require(protocol_hash == FROZEN_SHA, "frozen protocol checksum mismatch")
    protocol = json.loads(PROTOCOL.read_bytes())
    evaluation = protocol["evaluation"]
    judge_file = raw.parent / "judge-complete.json"
    judge = json.loads(judge_file.read_bytes())
    require(judge["accepted"] is True and judge["protocol_sha256"] == protocol_hash
            and judge["judge_sha256"] == protocol["judge_sha256"],
            "judge has not completed the frozen schedule")
    fold, payoffs, coverage, shove_counts = load_trajectory(raw, protocol_hash, evaluation,
                                                           judge, protocol["models"])
    endpoints = [(25000000,100000000), (1000000,100000000), (25000000,50000000), (50000000,100000000)]
    comparisons = {f"{a}_to_{b}": audit.legacy.compare(payoffs[a], payoffs[b], fold, 25)
                   for a,b in endpoints}
    risk = {f"{a}_to_{b}": audit.shove_rates(shove_counts[a], shove_counts[b]) for a,b in endpoints}
    gates = {"same_run_100m_minus_25m": comparisons["25000000_to_100000000"]["gate"]["conclusion"],
             "external_100m_minus_1m": comparisons["1000000_to_100000000"]["gate"]["conclusion"],
             **coverage_gate(coverage[100000000]["overall"])}
    verdict = "FAIL" if "FAIL" in gates.values() else "PASS" if set(gates.values()) == {"PASS"} else "INCONCLUSIVE"
    return {"protocol_sha256": protocol_hash, "judge_receipt_sha256": audit.digest(judge_file),
            "judge_sha256": judge["judge_sha256"], "raw_sha256": judge["raw_sha256"],
            "unique_deal_clusters": evaluation["clusters"], "complete_hands_per_arm": evaluation["clusters"]*24,
            "illegal": 0, "settlement_errors": 0, "comparisons": comparisons,
            "coverage": coverage, "preflop_shoves_per_100": risk,
            "gates": gates, "statistical_verdict": verdict}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output", type=Path, default=HERE / "result.json")
    args = parser.parse_args()
    result = score(args.raw)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(result["statistical_verdict"], result["gates"], flush=True)
