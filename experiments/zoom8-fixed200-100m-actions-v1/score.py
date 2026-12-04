"""Attribute terminal net differences to on-path policy switches, paired by deal."""
import argparse
from collections import defaultdict
from hashlib import file_digest
import itertools
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np


HERE = Path(__file__).resolve().parent
GENERATED = HERE.parent / "generated"
FORMAL = GENERATED / "zoom8-fixed200-100m-validation-v1"
FORMAL_SOURCE = HERE.parent / FORMAL.name
FROZEN_SHA = "e1f23b205dca4ad348ae3909bb94246342f9c8ab41e009a145fb80aec545bf6b"
SEEDS = (11, 22, 33)
FIELDS = {1: "categorical_spend_budget", 2: "synthetic_stochastic_lag"}
STREETS = ("preflop", "flop", "turn", "river")
COARSE = ("fold", "passive", "raise")
ACTIONS = dict(fold="fold", check="passive", call="passive", raise_small="raise",
               raise_large="raise", all_in="raise")
BB_TICKS = 200


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def interval(x, z=1.96):
    point = float(x.mean())
    width = z * float(x.std(ddof=1)) / np.sqrt(len(x))
    return [float(point - width), float(point + width)]


class Group:
    """Accumulate ticks and action switches. Missing group/deal observations are zero."""
    def __init__(self, clusters):
        self.ticks = np.zeros(clusters, dtype=np.int64)
        self.count = 0
        self.by_seed = [0]*len(SEEDS)

    def add(self, cluster, seed_index, ticks):
        self.ticks[cluster] += ticks
        self.count += 1
        self.by_seed[seed_index] += ticks

    def bb100_by_deal(self):
        return self.ticks * (100 / (BB_TICKS * len(SEEDS) * 8))

    def summarize(self, family=None):
        x = self.bb100_by_deal()
        n = len(x)
        result = dict(bb100=float(x.mean()), ci95=interval(x), changes=self.count,
                      changes_per_100=100*self.count/(n*len(SEEDS)*8),
                      bb_per_change=sum(self.by_seed)/(BB_TICKS*self.count) if self.count else None,
                      by_seed_bb100={str(s): value*100/(n*8*BB_TICKS)
                                     for s, value in zip(SEEDS, self.by_seed)})
        if family:
            result["family95"] = interval(x, NormalDist().inv_cdf(1-.05/(2*family)))
        return result


def labels(e):
    street = STREETS[e["street"]]
    old, new = e["old"], e["new"]
    trans = f"{ACTIONS[old]}/{ACTIONS[new]}"
    facing = "priced" if e["facing"] else "free"
    source = ("learned" if e["old_src"] == 0 else "fallback") + "/" + (
        "learned" if e["new_src"] == 0 else "fallback")
    yield "total", "all"
    yield "street", street
    yield "transition", trans
    yield "street_transition", f"{street}/{trans}"
    yield "street_action", f"{street}/{old}/{new}"
    yield "street_facing_transition", f"{street}/{facing}/{trans}"
    yield "street_source", f"{street}/{source}"
    yield "order", str(e["k"]) if e["k"] <= 8 else "9+"


def check_seats(early, late, visits, events):
    require(len(early) == len(late) == len(visits) == 8, "seat count mismatch")
    calculated = list(early)
    seen = set()
    for e in events:
        h, k = e["hero"], e["k"]
        require(0 <= h < 8 and 1 <= k <= visits[h], "unreachable switch decision")
        require((h,k) not in seen, "duplicate switch for seat/decision")
        seen.add((h,k))
        require(e["street"] in range(4) and e["old_src"] in range(3) and e["new_src"] in range(3)
                and e["old"] in ACTIONS and e["new"] in ACTIONS, "invalid action, source or street")
        require(e["old"] != e["new"] or e["old_ticks"] != e["new_ticks"], "unchanged action logged")
        require(e["price_ticks"] >= 0 and e["facing"] == (e["price_ticks"] > 0), "invalid price")
        calculated[h] += e["delta"]
    require(calculated == late, "per-seat terminal payoff did not telescope exactly")


def archive_rows(stage, seed, n, official_hashes):
    name = f"compact-{stage}-{seed}"
    path = FORMAL / "raw" / f"{name}.jsonl"
    require(digest(path) == official_hashes[name], f"prior official ledger changed: {name}")
    with path.open("rb") as stream:
        header = json.loads(next(stream))
        require(header["clusters"] == n and header["stage"] == stage and header["training_seed"] == seed,
                "wrong prior arm")
        for line in stream:
            row = json.loads(line)
            if row["type"] == "cluster" and row["field"] in FIELDS:
                yield row


def analyze_direction(raw, n, deck, protocol_sha, official_hashes, raw_hashes, orientation, models):
    # Dimension -> category -> paired cluster values. Complete all registered coarse families.
    groups = {field: defaultdict(dict) for field in FIELDS}
    visits = dict.fromkeys(FIELDS, 0)
    zeros = Group(n)
    for field in FIELDS:
        base = groups[field]
        base["street"].update(dict.fromkeys(STREETS))
        base["transition"].update({f"{a}/{b}":None for a,b in itertools.product(COARSE, repeat=2)})
        base["street_transition"].update({f"{s}/{a}/{b}":None for s in STREETS
                                           for a,b in itertools.product(COARSE, repeat=2)})
    for seed_index, seed in enumerate(SEEDS):
        path = raw / f"seed-{seed}.jsonl"
        require(digest(path) == raw_hashes[f"seed-{seed}"], f"switch ledger changed: {path.name}")
        early = archive_rows(25000000, seed, n, official_hashes)
        late = archive_rows(100000000, seed, n, official_hashes)
        with path.open("rb") as stream:
            h = json.loads(next(stream))
            require(h["type"] == "header" and h["orientation"] == orientation and
                    h["early_sha256"] == models[f"compact-25000000-{seed}"] and
                    h["late_sha256"] == models[f"compact-100000000-{seed}"] and
                    h["training_seed"] == seed and h["clusters"] == n and
                    h["deck_seed"] == deck and h["protocol_sha256"] == protocol_sha, "wrong switch ledger")
            for i in range(n):
                for f in FIELDS:
                    row, e, l = json.loads(next(stream)), next(early), next(late)
                    require(all((r["type"], r["cluster"], r["field"]) == ("cluster",i,f) for r in (row,e,l)),
                            "missing or out-of-order cluster")
                    require((row["early"],row["late"],row["early_rake"],row["late_rake"]) ==
                            (e["net"],l["net"],e["rake"],l["rake"]), "pure hand disagrees with official ledger")
                    check_seats(row["early"],row["late"],row["visits"],row["events"])
                    visits[f] += sum(row["visits"])
                    for event in row["events"]:
                        for dim,name in labels(event):
                            by_name = groups[f][dim]
                            bucket = by_name.get(name)
                            if bucket is None:
                                bucket = by_name[name] = Group(n)
                            bucket.add(i, seed_index, event["delta"])
            summary = json.loads(next(stream))
            require(summary["type"] == "summary" and summary["hands"] == n*16 and
                    summary["illegal"] == summary["settlement_errors"] == 0, "bad ledger summary")
            require(next(stream,None) is next(early,None) is next(late,None) is None, "trailing rows")
    for dims in groups.values():
        for entries in dims.values():
            for name in entries:
                if entries[name] is None:
                    entries[name] = zeros
            require(np.array_equal(sum((g.ticks for g in entries.values()), start=np.zeros(n,dtype=np.int64)),
                                   dims["total"]["all"].ticks), "incomplete category partition")
    return groups, visits


def summarize_groups(groups, main):
    return {dim: {key: g.summarize(26 if main and dim in ("street", "transition") else None)
                  for key,g in sorted(entries.items())} for dim,entries in groups.items()}


def paired_directions(forward, reverse):
    result = {}
    for dim in ("street","transition","street_transition"):
        entries = {}
        for key, g in forward[dim].items():
            r = reverse[dim][key]
            d = g.bb100_by_deal() - r.bb100_by_deal()
            entries[key] = dict(forward_minus_reverse_bb100=float(d.mean()), ci95=interval(d))
        result[dim] = entries
    return result


def score(directory):
    protocol = HERE / "protocol.json"
    require(digest(protocol) == FROZEN_SHA, "frozen attribution protocol changed")
    plan = json.loads(protocol.read_bytes())
    design = plan["evaluation"]
    n, deck = design["clusters"], design["deck_seed"]
    original = FORMAL_SOURCE / "protocol.json"
    require(digest(original) == plan["source_protocol_sha256"], "original protocol changed")
    sealed = json.loads(original.read_bytes())
    require(sealed["evaluation"]["deck_seed"] == deck and sealed["evaluation"]["clusters"] == n,
            "different paired deal schedule")
    official = json.loads((FORMAL_SOURCE / "result.json").read_bytes())
    require(official["protocol_sha256"] == digest(original), "different original result")
    receipt_path = directory / "judge-complete.json"
    receipt = json.loads(receipt_path.read_bytes())
    require(receipt["accepted"] is True and receipt["protocol_sha256"] == FROZEN_SHA, "judge incomplete")
    out = {}
    for name, orientation, ledger, hashes in (
        ("forward","late_prefix","raw","raw_sha256"),
        ("reverse","early_prefix","raw-reverse","reverse_raw_sha256")
    ):
        groups, visits = analyze_direction(directory/ledger,n,deck,FROZEN_SHA,official["raw_sha256"],
                                           receipt[hashes],orientation,sealed["models"])
        for field,name_in_report in FIELDS.items():
            entry = out.setdefault(name_in_report, {})
            entry[name] = summarize_groups(groups[field], main=name=="forward")
            entry.setdefault("scope", {})[name] = {"hero_decisions_on_prefix_policy":visits[field],
                                                  "scheduled_seat_hands":n*len(SEEDS)*8}
            actual = entry[name]["total"]["all"]["bb100"]
            published = official["comparisons"]["25000000_to_100000000"]["by_source"][name_in_report]
            require(abs(actual - published["delta"]["net_bb100"]) < 1e-9, "unreconciled published total")
        if name == "forward":
            forward = groups
        else:
            for f, field in FIELDS.items():
                out[field]["order_sensitivity"] = paired_directions(forward[f], groups[f])
    return dict(protocol_sha256=FROZEN_SHA, judge_receipt_sha256=digest(receipt_path), clusters=n,
                conventions="Signed full terminal net BB/100, late minus early. Each dimension partitions the same delta. Ratios use switched decisions, counting zero-return differences. Conditional BB/change describes that order and its reachable states.",
                comparison="Forward Bonferroni intervals cover the 26 prespecified street and coarse-action contrasts across both fields. Remaining pointwise intervals are descriptive on the prior evaluation decks.",
                fields=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=GENERATED/HERE.name)
    parser.add_argument("--output",type=Path,default=HERE/"result.json")
    args = parser.parse_args()
    report = score(args.data)
    with args.output.open("x",encoding="utf-8",newline="\n") as stream:
        json.dump(report,stream,allow_nan=False,separators=(",",":"))
        stream.write("\n")
    for field, result in report["fields"].items():
        print(field, result["forward"]["total"]["all"]["bb100"], flush=True)
