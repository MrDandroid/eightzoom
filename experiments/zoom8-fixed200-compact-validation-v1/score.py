"""Score the sealed fixed-stack comparison from deal-level integer payoffs."""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
PRIOR = HERE.parent / "zoom8-multiseed-payoff-v1" / "score.py"
spec = importlib.util.spec_from_file_location("fixed_multiseed_score", PRIOR)
legacy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)
PROTOCOL = HERE / "protocol.json"
FROZEN_SHA256 = "2cb3051dd14a27c35f80082b8ecbc6d50facbe2ab7227f1cf5eb42acdf028c48"
STREETS = ("preflop", "flop", "turn", "river")
SEEDS = (11, 22, 33)
FIELDS = legacy.FIELDS
DEFAULT_RAW = HERE.parent / "generated" / HERE.name / "raw"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer_array(value, shape, minimum, maximum, name):
    arr = np.asarray(value)
    require(arr.shape == shape and arr.dtype.kind in "iu" and
            arr.min() >= minimum and arr.max() <= maximum, f"invalid {name}")
    return arr


def arm_file(path, n, late=False, control=False):
    net = np.empty((3, n, 8), dtype=np.int32)
    support = np.zeros((3, n, 4, 3), dtype=np.int32)
    shove_counts = np.zeros((3,n,2), dtype=np.int16)
    seen = np.zeros((3, n), dtype=bool)
    alternatives = np.zeros((2, n, 8), dtype=np.int32) if late else None
    changed = np.zeros((2, n, 8), dtype=np.int16) if late else None
    header, summary = None, None
    with path.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            if row["type"] == "header":
                require(header is None and row["arm"] == path.stem and row["clusters"] == n
                        and row["protocol_sha256"].lower() == FROZEN_SHA256
                        and row["deck_seed"] == 1182754814960962566 and row["fields"] == FIELDS,
                        f"unbound protocol in {path}")
                game = row["game"]
                require(game["players"] == 8 and game["stacks"] == [40000]*8 and
                        (game["sb"], game["bb"], game["rake_bps"], game["cap_bb"], game["rake_preflop"])
                        == (100,200,500,10,False), "unexpected starting rules")
                header = row
                continue
            if row["type"] == "summary":
                require(summary is None, "duplicate summary")
                summary = row
                continue
            require(header and row["type"] == "cluster" and summary is None,
                    f"unbound or unexpected row in {path}")
            f = row["field"]
            f = FIELDS.index(f) if isinstance(f, str) else f
            c = row["cluster"]
            require(type(f) is int and 0 <= f < 3 and type(c) is int and
                    0 <= c < n and not seen[f, c], f"duplicate/invalid deal in {path}")
            seen[f,c] = True
            net[f,c] = integer_array(row["net"], (8,), -40000, 280000, "payoffs")
            integer_array(row["rake"], (8,), 0, 2000, "rake")
            if not control:
                support[f,c] = integer_array(row["support"], (4,3), 0, 1000, "policy sources")
                shove = np.asarray(row["shoved"])
                optional = np.asarray(row["optional_shove"])
                require(shove.dtype.kind == optional.dtype.kind == "b" and shove.shape == optional.shape == (8,)
                        and not np.any(optional & ~shove), "inconsistent preflop shove flags")
                shove_counts[f,c] = [shove.sum(),optional.sum()]
            if late and f == 0:
                alts = integer_array(row["rank_arms"], (2,8), -40000, 280000, "alternate payoffs")
                counts = np.asarray(row["rank_changed"], dtype=np.int64)
                require(counts.shape == (2,8) and counts.min() >= 0 and counts[0].max() <= 1,
                        "invalid intervention counters")
                require(np.array_equal(optional,counts[0]), "optional shove does not match intervention")
                integer_array(row["rank_rakes"], (2,8), 0, 2000, "alternate rake")
                require(np.all(alts[counts == 0] == np.broadcast_to(net[f,c], (2,8))[counts == 0]),
                        "unmodified trajectory returned different payoff")
                alternatives[:,c] = alts
                changed[:,c] = counts
    require(seen.all() and header and summary and
            summary["complete_hands"] == 24*n and summary["illegal"] == 0 and
            summary["settlement_errors"] == 0 and summary["intervention_hands"] == (16*n if late else 0),
            f"incomplete or invalid schedule in {path}")
    return net, support, alternatives, changed, shove_counts


def point_ci(point, influence):
    width = 1.96 * float(np.std(influence, ddof=1)) / math.sqrt(len(influence))
    return {"point":float(point), "ci95":[float(point-width),float(point+width)]}


def deal_mean(values):
    return point_ci(values.mean(), values)


def hit_rate(counts):
    # Unequal numbers of acting hands across deals require a ratio of totals.
    matched = counts[:,0].astype(float)
    visits = counts.sum(axis=1)
    require(visits.sum() > 0, "no observed decisions for street")
    ratio = matched.sum() / visits.sum()
    influence = (matched - ratio * visits) / visits.mean()
    observed = dict(zip(("matched","empty","missing"), map(int, counts.sum(axis=0))))
    return point_ci(ratio, influence) | {"counts":observed}, influence


def coverage(old, new):
    def compare(a, b):
        r = {}
        for t, street in enumerate(STREETS):
            older, x = hit_rate(a[:,t,:])
            newer, y = hit_rate(b[:,t,:])
            delta = point_ci(newer["point"] - older["point"], y-x)
            passed = newer["point"] >= .8 and delta["ci95"][0] > 0
            failed = newer["ci95"][1] < .8 or delta["ci95"][1] <= 0
            r[street] = dict(old=older, new=newer, improvement=delta,
                             gate="PASS" if passed else "FAIL" if failed else "INCONCLUSIVE")
        return r
    # [seed, field, cluster, street, status]
    return dict(all=compare(old.sum(axis=(0,1)),new.sum(axis=(0,1))),
                by_source={field:compare(old[:,i].sum(axis=0),new[:,i].sum(axis=0))
                           for i,field in enumerate(FIELDS)})


def rank_effects(net, alt, changed):
    measures = {}
    effects = []
    for index, label in enumerate(("first_optional_shove", "postflop_unsupported")):
        ticks = alt[:,index] - net[:,0]
        bb100 = ticks.mean(axis=(0,2)) * .5
        affected = (changed[:,index] > 0).mean(axis=(0,2)) * 100
        measures[label] = dict(bb100=deal_mean(bb100), hands_per100=deal_mean(affected),
                               affected_hands=int(np.count_nonzero(changed[:,index])),
                               by_seed={str(seed):deal_mean(ticks[i].mean(axis=1) * .5)
                                        for i,seed in enumerate(SEEDS)})
        effects.append(bb100)
    return measures, effects


def shove_rates(old, new):
    def rates(a, b):
        output = {}
        for i, name in enumerate(("all_preflop_shoves","optional_preflop_shoves")):
            before = a[...,i].reshape(-1,a.shape[-2]).mean(axis=0) * (100/8)
            after = b[...,i].reshape(-1,b.shape[-2]).mean(axis=0) * (100/8)
            output[name] = dict(old=deal_mean(before),new=deal_mean(after),delta_pp=deal_mean(after-before))
        return output
    return dict(all=rates(old,new),by_source={f:rates(old[:,i],new[:,i]) for i,f in enumerate(FIELDS)})


def summarize(raw):
    require(digest(PROTOCOL) == FROZEN_SHA256, "frozen protocol changed")
    protocol = json.loads(PROTOCOL.read_bytes())
    n = protocol["evaluation"]["clusters"]
    judge_file = raw.parent / "judge-complete.json"
    judge = json.loads(judge_file.read_bytes())
    require(judge["accepted"] and judge["protocol_sha256"] == FROZEN_SHA256 and
            judge["archived_parity_hand_pairs"] == len(SEEDS)*2*32*24 and
            judge["all_baseline_hands"] == 13*n*24 and judge["counterfactual_hands"] == 6*n*16,
            "not all scheduled native checks completed")
    hands, counts, effects, hashes, shoves = {}, {}, {}, {}, {}
    for version in ("old", "new"):
        for stage in (500000, 1000000):
            values, stats, arms, swaps, flags = [], [], [], [], []
            for seed in SEEDS:
                path = raw / f"{version}-{stage}-{seed}.jsonl"
                a, b, c, d, flags_per_deal = arm_file(path,n,late=stage == 1000000)
                values.append(a)
                stats.append(b)
                flags.append(flags_per_deal)
                if c is not None:
                    arms.append(c)
                    swaps.append(d)
                hashes[path.name] = digest(path)
            hands[version,stage] = np.stack(values)
            counts[version,stage] = np.stack(stats)
            shoves[version,stage] = np.stack(flags)
            if arms:
                effects[version] = rank_effects(hands[version,stage], np.stack(arms), np.stack(swaps))
    control = raw / "fold.jsonl"
    fold = arm_file(control,n,control=True)[0]
    hashes[control.name] = digest(control)
    require({p.removesuffix(".jsonl"):h for p,h in hashes.items()} == judge["raw_sha256"],
            "scored files do not match the guarded judge's published records")
    references = {
        "late_new_minus_old": (("old",1000000),("new",1000000)),
        "new_late_minus_early": (("new",500000),("new",1000000)),
        "early_new_minus_old": (("old",500000),("new",500000)),
        "old_late_minus_early": (("old",500000),("old",1000000)),
    }
    comparisons = {key:legacy.compare(hands[a],hands[b],fold,25) for key,(a,b) in references.items()}
    post = coverage(counts["old",1000000],counts["new",1000000])
    salvage_change = deal_mean(effects["new"][1][0] - effects["old"][1][0])
    threshold_difference = deal_mean(effects["new"][1][0] - .5 * effects["old"][1][0])
    old_lower = effects["old"][0]["first_optional_shove"]["bb100"]["ci95"][0]
    shove_pass = old_lower > 0 and threshold_difference["ci95"][1] < 0
    shove_gate = "PASS" if shove_pass else "FAIL" if threshold_difference["ci95"][0] > 0 else "INCONCLUSIVE"
    gates = {key:comparisons[key]["gate"]["conclusion"] for key in ("late_new_minus_old","new_late_minus_early")}
    gates.update({t:post["all"][t]["gate"] for t in STREETS[1:]}, first_optional_shove=shove_gate)
    decision = "FAIL" if "FAIL" in gates.values() else "PASS" if set(gates.values()) == {"PASS"} else "INCONCLUSIVE"
    return dict(protocol_sha256=FROZEN_SHA256, judge_receipt_sha256=digest(judge_file),
                raw_sha256=hashes, unique_deals=n,
                scheduled_base_hands_per_model=n*24, comparisons=comparisons,
                coverage_late=post, coverage_early=coverage(counts["old",500000],counts["new",500000]),
                late_preflop_rate_per100_hands=shove_rates(shoves["old",1000000],shoves["new",1000000]),
                rank_interventions={k:v[0] for k,v in effects.items()},
                rank_salvage_change=salvage_change, rank_salvage_minus_half_old=threshold_difference,
                gates=gates, statistical_verdict=decision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.raw)
    with args.output.open("x",encoding="utf-8",newline="\n") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(result["statistical_verdict"], result["gates"], flush=True)
