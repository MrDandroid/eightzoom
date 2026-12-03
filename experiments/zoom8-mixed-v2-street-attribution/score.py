"""Paired full-hand attribution for all 16 early/late policy street combinations."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

STREETS = ("preflop", "flop", "turn", "river")
FACTORS = ("shove_vs_nonallin_raise", "other_shove_difference", "other_both_matched", "other_with_unsupported")
SOURCES = ("learned", "empty", "missing")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def shapley_twelfths(values):
    """Return integer twelfths of ticks. Axis zero is the four-street late-policy mask."""
    values = np.asarray(values)
    check(values.shape[0] == 16 and values.dtype.kind == "i", "16 coalitions in signed integer ticks required")
    values = values.astype(np.int64, copy=False)
    weights = (3, 1, 1, 3)
    out = np.zeros((4, *values.shape[1:]), dtype=np.int64)
    for street in range(4):
        bit = 1 << street
        for mask in range(16):
            if not mask & bit:
                out[street] += weights[mask.bit_count()] * (values[mask | bit] - values[mask])
    check(np.array_equal(out.sum(axis=0), 12 * (values[15] - values[0])), "Shapley balance failed")
    return out


def cluster_interval(ticks):
    """First average over all paired seeds, fields and Hero seats within each independent deal."""
    ticks = np.asarray(ticks, dtype=np.float64)
    check(ticks.ndim and len(ticks) >= 2 and np.isfinite(ticks).all(), "two or more finite deal clusters required")
    per_deal = ticks.reshape(len(ticks), -1).mean(axis=1) * (100 / 200)
    mean = float(per_deal.mean())
    se = float(per_deal.std(ddof=1) / math.sqrt(len(per_deal)))
    return dict(bb100=mean, se_bb100=se, ci95=[mean - 1.96 * se, mean + 1.96 * se], deals=len(per_deal))


def pre_arm(mask, post):
    if mask in (0, 15):
        return f"street-{14 * post + int(mask == 15)}"
    return f"pre-{mask}-post-{post}"


ARMS = tuple([f"street-{i}" for i in range(16)]
             + [pre_arm(i, p) for p in (0, 1) for i in range(1, 15)] + ["first"])


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def bound_receipt(path, expected_exe):
    r = json.loads(path.with_suffix(".receipt.json").read_bytes())
    raw = sha(path)
    check(r["raw_sha256"] == raw, "raw file changed since native execution")
    exe = r["executable_sha256"]
    check(isinstance(exe, str) and len(exe) == 64 and all(i in "0123456789abcdef" for i in exe)
          and (expected_exe is None or expected_exe == exe), "native executable differs from binding")
    return raw, exe


def vector(raw, size=8):
    check(isinstance(raw, list) and len(raw) == size and all(type(x) is int for x in raw),
          "invalid integer vector")
    return np.array(raw, dtype=np.int64)


class FirstGroups:
    def __init__(self, deals, seeds, fields):
        shape = (deals, seeds, fields)
        self.data = defaultdict(lambda: np.zeros((2, *shape), dtype=np.int64))

    def add(self, deal, seed, field, event, delta):
        if event is None:
            check(delta == 0, "changed payoff without a first preflop action replacement")
            return
        context = event["context"]
        factor = event["factor"]
        check(type(factor) is int and 0 <= factor < 4 and context in ("unopened", "limped", "facing_raise"),
              "invalid first divergence factor or history")
        early, late = event["early_source"], event["late_source"]
        check(all(type(x) is int and 0 <= x < 3 for x in (early, late)), "invalid first divergence source")
        for name in ("from_paid", "to_paid", "price", "pot", "current_bet", "hero_stack"):
            check(type(event[name]) is int and event[name] >= 0, "invalid divergence price")
        before, after = event["from"], event["to"]
        labels = ("fold", "check", "call", "allin_call", "raise", "shove")
        check(before in labels and after in labels
              and (before != after or event["from_paid"] != event["to_paid"]), "same first action")
        expected = (0 if {before, after} == {"shove", "raise"} else 1 if "shove" in (before, after)
                    else 2 if early == late == 0 else 3)
        check(factor == expected, "first action assigned to incompatible factor")
        pair = f"{before} -> {after}"
        if before == after == "raise":
            pair += " (larger)" if event["to_paid"] > event["from_paid"] else " (smaller)"
        groups = {
            "by_factor": FACTORS[factor], "by_context": context, "by_action": pair,
            "by_context_action": f"{context}: {pair}", "by_source": f"{SOURCES[early]} -> {SOURCES[late]}",
        }
        for key in groups.items():
            values = self.data[key]
            values[0, deal, seed, field] += 1
            values[1, deal, seed, field] += delta

    def report(self, labels):
        result = {}
        for (group, key), vals in sorted(self.data.items()):
            def stat(x):
                # x[1] already sums all Hero seats; no selected seats contributes zero.
                row = cluster_interval(x[1] / 8)
                row.update(trials=int(x[0].sum()), opportunities=int(x[0].size * 8))
                return row
            result.setdefault(group, {})[key] = dict(all=stat(vals), by_field={
                field: stat(vals[:, :, :, f:f+1]) for f, field in enumerate(labels)
            })
        return result


def native_endpoints(path, model_id, phase_count, schedule, layout_sha, freeze, fields):
    net = np.empty((phase_count, fields, 8), dtype=np.int64)
    rake = np.empty_like(net)
    seen = set()
    ended = False
    with path.open("rb") as stream:
        header = json.loads(next(stream))
        check(header["type"] == "header" and header["arm"] == model_id and header["phase"] == "dev"
              and header["deals"] == phase_count and header["schedule_sha256"] == layout_sha
              and header["deck_seed"] == schedule["deck_seed"]
              and header["model_sha256"] == freeze["models"][model_id]["sha256"]
              and header["game"] == freeze["game"] and header["sizing"] == freeze["sizing"],
              "native control header mismatch")
        for line in stream:
            row = json.loads(line)
            check(not ended, "trailing native control data")
            if row["type"] == "summary":
                check(row["complete_hands"] == phase_count * fields * 8
                      and row["illegal"] == row["settlement_errors"] == 0, "invalid native control summary")
                ended = True
                continue
            d, f = row["cluster"], row["field"]
            check(row["type"] == "cluster" and type(d) is int and type(f) is int and
                  0 <= d < phase_count and 0 <= f < fields and (d,f) not in seen
                  and row["stacks"] == schedule["stacks"][d], "invalid native control deal")
            net[d, f] = vector(row["net"])
            rake[d, f] = vector(row["rake"])
            seen.add((d, f))
    check(ended and len(seen) == phase_count * fields, "incomplete native controls")
    return net, rake


def load(freeze_path, raw):
    freeze = json.loads(freeze_path.read_bytes())
    layout = freeze_path.parent / "dev.json"
    schedule = json.loads(layout.read_bytes())
    layout_sha = sha(layout)
    check(freeze["layouts_sha256"]["dev"] == layout_sha, "frozen layout hash mismatch")
    seeds, fields, deals = freeze["seeds"], freeze["fields"], freeze["dev_deals"]
    check(seeds == [11, 22, 33] and fields == ["rank_price_tree", "categorical_spend_budget", "synthetic_stochastic_lag"]
          and deals == 768 and freeze["street_factors"] == list(STREETS) and freeze["preflop_factors"] == list(FACTORS),
          "unregistered diagnostic comparison")
    check(schedule["phase"] == "dev" and schedule["stratum"] == "iid_original_BB_ticks_50_to_300"
          and schedule["deck_seed"] == freeze["deck_seed"] and len(schedule["stacks"]) == deals
          and freeze["game"]["bb"] == 200,
          "development deal count, phase or BB incorrect")
    values = {k: np.empty((deals, len(seeds), len(fields), 8), dtype=np.int64) for k in ARMS}
    groups = FirstGroups(deals, len(seeds), len(fields))
    proof = {}
    diagnostic_exe = None
    for s, seed in enumerate(seeds):
        controls = []
        for stage in ("early", "late"):
            model_id = f"{stage}-{seed}"
            official = raw / "official" / (model_id + ".jsonl")
            controls.append(native_endpoints(official, model_id, deals, schedule, layout_sha, freeze, len(fields)))
            proof["official/" + official.name], _ = bound_receipt(official, freeze["native_judge_sha256"])
        path = raw / f"seed-{seed}.jsonl"
        ended = False
        seen = set()
        with path.open("rb") as stream:
            h = json.loads(next(stream))
            check(h["type"] == "header" and h["seed"] == seed and h["clusters"] == deals
                  and h["training_layouts_scanned"] == freeze["late_iteration"]
                  and h["deck_seed"] == schedule["deck_seed"] and h["layout_sha256"] == layout_sha and
                  all(h[stage+"_sha256"] == freeze["models"][f"{stage}-{seed}"]["sha256"] for stage in ("early","late")),
                  "swapped arm header mismatch")
            for line in stream:
                row = json.loads(line)
                check(not ended, "trailing swap rows")
                if row["type"] == "summary":
                    check(row["clusters"] == deals and row["full_hands"] == deals * len(fields) * 8 * len(ARMS)
                          and row["illegal"] == row["settlement_errors"] == 0, "swap summary incomplete")
                    ended = True
                    continue
                d, f = row["cluster"], row["field"]
                check(row["type"] == "cluster" and type(d) is int and type(f) is int and
                      0 <= d < deals and 0 <= f < len(fields) and (d,f) not in seen and
                      row["stacks"] == schedule["stacks"][d] and row["arms"].keys() == values.keys(),
                      "invalid swap cluster, stacks or arms")
                stacks = vector(row["stacks"])
                check(all(10000 <= val <= 60000 for val in stacks), "stack outside 50–300BB")
                for arm, payoff in row["arms"].items():
                    result = vector(payoff)
                    check(np.all((result >= -stacks) & (result <= stacks.sum() - stacks)),
                          "terminal payoff out of bounds")
                    values[arm][d,s,f] = result
                for i, (a, stage) in enumerate(((0, "early"), (15, "late"))):
                    r = vector(row["rake_"+stage])
                    net, rake = controls[i]
                    check(np.all((r >= 0) & (r <= 2000)) and np.array_equal(r, rake[d,f])
                          and np.array_equal(values[f"street-{a}"][d,s,f], net[d,f]), "pure native endpoint mismatch")
                events = row["first_context"]
                check(len(events) == 8, "missing first-divergence seat")
                delta = values["first"][d,s,f] - values["street-14"][d,s,f]
                for seat, (ev, dif) in enumerate(zip(events, delta, strict=True)):
                    if ev is not None:
                        check(ev["initial_stack"] == stacks[seat] and 0 < ev["hero_stack"] <= stacks[seat]
                              and max(ev["from_paid"], ev["to_paid"]) <= ev["hero_stack"], "divergence stack mismatch")
                    groups.add(d,s,f,ev,dif)
                seen.add((d, f))
        check(ended and len(seen) == deals * len(fields), "incomplete swap rails")
        proof[path.name], diagnostic_exe = bound_receipt(path, diagnostic_exe)
    return freeze, schedule, values, groups, proof


def evaluate(freeze_path, raw):
    freeze, schedule, arms, groups, proof = load(freeze_path, raw)
    seeds, fields, n = freeze["seeds"], freeze["fields"], freeze["dev_deals"]
    street = shapley_twelfths(np.stack([arms[f"street-{i}"] for i in range(16)])) / 12
    pre = [shapley_twelfths(np.stack([arms[pre_arm(i, p)] for i in range(16)])) / 12 for p in (0, 1)]
    total = arms["street-15"] - arms["street-0"]
    first = arms["first"] - arms["street-14"]
    pre_late = arms["street-15"] - arms["street-14"]
    by_factor = sum((x[1] for (g, _), x in groups.data.items() if g == "by_factor"),
                    np.zeros_like(first.sum(axis=-1)))
    check(np.array_equal(first.sum(axis=-1), by_factor), "first divergence groups do not partition full payoff")
    family_z = NormalDist().inv_cdf(1 - .05 / (2 * 36))

    def section(select, simultaneous=False):
        def stats(v, family=False):
            stat = cluster_interval(v[select])
            if simultaneous and family:
                half = stat["se_bb100"] * family_z
                stat["bonferroni36_ci95"] = [stat["bb100"] - half, stat["bb100"] + half]
            return stat
        return {
            "net_early": stats(arms["street-0"]), "net_late": stats(arms["street-15"]),
            "full_change": stats(total),
            "street_shapley": {k:stats(street[j],True) for j,k in enumerate(STREETS)},
            "preflop_given_post": {name: {
                "change": stats(arms[pre_arm(15,p)] - arms[pre_arm(0,p)]),
                "factor_shapley": {k:stats(pre[p][j],True) for j,k in enumerate(FACTORS)},
            } for p,name in enumerate(("early", "late"))},
            "first_late_preflop_only_given_late_post": stats(first),
            "remaining_preflop_changes_after_first_given_late_post": stats(pre_late - first),
        }

    result = {
        "all": section(np.s_[:]),
        "by_field": {name:section(np.s_[:,:,i:i+1,:], True) for i,name in enumerate(fields)},
        "by_seed": {str(seed):section(np.s_[:,i:i+1,:,:]) for i,seed in enumerate(seeds)},
        "first_divergence": groups.report(fields),
    }
    return {
        "version":"zoom8-mixed-v2-street-attribution-v1", "status":"development diagnosis",
        "sources":{"freeze_sha256":sha(freeze_path), "raw_sha256":proof},
        "validated":{"deal_clusters":n, "stratum":schedule["stratum"], "seeds":seeds, "opponent_sources":fields,
                     "arms":len(arms), "evaluated_complete_hands":n*len(arms)*len(seeds)*len(fields)*8,
                     "pure_native_endpoints_compared_hand_for_hand":2*n*len(seeds)*len(fields)*8,
                     "endpoint_fields":["net_ticks","rake_ticks"], "illegal":0, "settlement_errors":0},
        "statistical_unit":"An independent deal; each deal averages its Hero seats, fields and frozen seeds. Intervals condition on these three policies and synthetic opponents. Group contribution divides by all seats, assigning zero on absence. First divergence is a single paired change with late postflop and early remaining preflop play.",
        "estimator":"Exact Shapley over all sixteen coalitions for streets and for each fixed postflop endpoint. All-hand integer twelfths are checked for additivity before averaging. A field's twelve Shapley intervals also have Bonferroni bounds across 36 field-specific effects. First-divergence slices overlap across grouping axes.",
        "results":result,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("freeze", type=Path)
    p.add_argument("raw", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = evaluate(args.freeze, args.raw)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result["validated"]))


if __name__ == "__main__":
    main()
