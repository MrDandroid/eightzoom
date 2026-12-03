"""Score the complete frozen eight-seat search pilot. Run with HANDS.jsonl RESULT.json."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from math import ceil, sqrt
from pathlib import Path
from statistics import mean, stdev

REPO = Path(__file__).resolve().parents[2]
PROTOCOL = REPO / "experiments/zoom8-local-search-v1/protocol.json"


def latency(values):
    if not values:
        return None
    s = sorted(values)
    return {name: s[ceil(len(s) * q) - 1] / 1000 for name, q in
            (("p50", .50), ("p95", .95), ("p99", .99), ("max", 1.))}


def tail(ticks):
    ranked = sorted(ticks)
    n, rem = divmod(len(ranked), 10)
    return (sum(ranked[:n]) + (rem / 10) * ranked[n]) / (len(ranked) / 10) / 200


def score(path):
    config = json.loads(PROTOCOL.read_bytes())
    arms, sources, clusters = config["arms"], config["sources"], config["independent_clusters"]
    rows = defaultdict(dict)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        engineering = json.loads(next(f))
        if engineering.get("type") != "engineering":
            raise ValueError("engineering gate missing")
        for line in f:
            r = json.loads(line)
            key = (r["cluster"], r["field"], r["hero"])
            if key in rows[r["mode"]]:
                raise ValueError(f"duplicate hand {key}")
            rows[r["mode"]][key] = r
    keys = {(c, f, h) for c in range(clusters) for f in sources for h in range(8)}
    if set(rows) != set(arms) or any(set(rows[a]) != keys for a in arms):
        raise ValueError("incomplete frozen comparison")
    for key in keys:
        actions = [[d["action"] for d in rows[a][key]["decisions"] if d["street"] == 0]
                   for a in arms]
        if any(v != actions[0] for v in actions[1:]):
            raise ValueError(f"arms differ before the search can run: {key}")
    summary = {}
    for arm in arms:
        hands = list(rows[arm].values())
        ticks = [r["ticks"] for r in hands]
        d = [d for r in hands for d in r["decisions"]]
        eligible = [x for x in d if x["eligible"]]
        solved = [x for x in d if x["searched"]]
        if any(x["us"] > 3_000_000 for x in d):
            raise ValueError("deadline violation")
        summary[arm] = dict(net_bb100=mean(ticks)/2, cvar10_bb=tail(ticks),
                            worst_hand_bb=min(ticks)/200, full_200bb_losses=ticks.count(-40_000),
                            hands=len(ticks), decisions=len(d),
                            decision_ms=latency([x["us"] for x in d]),
                            eligible=len(eligible), completed=len(solved), deadlines=sum(x["timeout"] for x in d),
                            eligible_ms=latency([x["us"] for x in eligible]),
                            mean_public_range_ess=mean(x["ess"] for x in solved) if solved else None,
                            baseline_source_at_search=dict(Counter(x["source"] for x in solved)),
                            solved_by_street=dict(Counter(x["street"] for x in solved)))
    contrasts = {}
    for a, b in config["contrasts"]:
        def delta(k):
            return (rows[a][k]["ticks"] - rows[b][k]["ticks"]) / 2

        def paired(fields):
            samples = [mean(delta((c, f, h)) for f in fields for h in range(8))
                       for c in range(clusters)]
            m = mean(samples)
            if clusters != 64:
                raise ValueError("unexpected degrees of freedom")
            w = 1.99834054252 * stdev(samples) / sqrt(clusters)
            return dict(bb100=m, ci95=[m-w, m+w])

        groups = defaultdict(list)
        for k in sorted(keys):
            post = [x for x in rows["Off"][k]["decisions"] if x["street"]]
            name = ("no_postflop_decision" if not post else
                    "any_empty_or_missing" if any(x["source"] != "matched" for x in post) else
                    "all_postflop_matched")
            groups[name].append(delta(k))
        contrasts[f"{a}-{b}"] = dict(overall=paired(sources),
              by_source={f: paired([f]) for f in sources},
              by_frozen_off_hand={g: dict(hands=len(v), bb100=mean(v)) for g, v in groups.items()})
    with opener(path, "rb") as f:
        raw_sha256 = hashlib.file_digest(f, "sha256").hexdigest()
    return dict(engineering=engineering, independent_deal_clusters=clusters, arms=summary,
                contrasts=contrasts, raw_sha256=raw_sha256,
                protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hands", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    result = score(args.hands)
    with args.result.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2)
    print(json.dumps({k: v["overall"] for k, v in result["contrasts"].items()}))
