"""Attribute the whole-hand difference to single-decision replacements on two policy paths."""
import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np


HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "generated" / HERE.name
STREETS = ("preflop", "flop", "turn", "river")
ACTIONS = {"fold", "check", "call", "call_allin", "bet", "raise", "allin"}
SEEDS = (11, 22, 33)
PATHS = ("late_path_switches", "early_path_switches")
SEATS = 8
BB = 200
NORMAL = NormalDist()


def interval(values, family=1):
    mean = float(values.mean())
    se = float(values.std(ddof=1)) / sqrt(len(values))
    radius = NORMAL.inv_cdf(1 - .025/family)*se
    return [mean-radius, mean+radius]


def label(event):
    a, b = event["early_action"], event["late_action"]
    if a not in ACTIONS or b not in ACTIONS:
        raise ValueError(f"undefined action: {a}/{b}")
    if a != b:
        return f"{a}->{b}"
    if a not in ("bet", "raise") or event["early_paid"] == event["late_paid"]:
        raise ValueError("change without a different legal action")
    direction = "smaller" if event["late_paid"] < event["early_paid"] else "larger"
    return f"{a}->{direction}_{b}"


class Cell:
    def __init__(self, clusters):
        self.deltas = np.zeros((2, clusters), dtype=np.int64)
        self.seed_ticks = np.zeros(3, dtype=np.int64)
        self.counts = [0, 0]

    def add(self, path, c, seed_index, ticks):
        self.deltas[path, c] += ticks
        self.seed_ticks[seed_index] += ticks
        self.counts[path] += 1

    def result(self, family):
        n = self.deltas.shape[1]
        pairs = n*SEATS*len(SEEDS)
        rate = 100/(BB*SEATS*len(SEEDS))
        by_path = self.deltas*rate
        effects = by_path.mean(axis=0)
        return dict(effect_bb100=float(effects.mean()), ci95=interval(effects),
                    simultaneous_ci95=interval(effects, family),
                    early_continuation_bb100=float(by_path[0].mean()),
                    late_continuation_bb100=float(by_path[1].mean()),
                    switches_per_100_hands=sum(self.counts)*50/pairs,
                    seed_effect_bb100=dict(zip(map(str,SEEDS),(self.seed_ticks*(50/(BB*n*SEATS))).tolist())))


def score(runs, n):
    if n < 2:
        raise ValueError("at least two independent clusters required")
    groups = {"by_street":{}, "by_street_and_action":{}, "preflop_by_prior_raises":{}}
    positive = np.zeros(n, dtype=np.int64)
    negative = np.zeros(n, dtype=np.int64)
    total = np.zeros(n, dtype=np.int64)
    hashes = {}
    for si, seed in enumerate(SEEDS):
        seen = bytearray(n*SEATS)
        sha = hashlib.sha256()
        with (runs / f"seed-{seed}" / "hands.jsonl").open("rb") as stream:
            for line in stream:
                sha.update(line)
                row = json.loads(line)
                c, h = row["cluster"], row["hero"]
                if not 0 <= c < n or not 0 <= h < SEATS or row["seed"] != seed or seen[c*SEATS+h]:
                    raise ValueError("unexpected or duplicate paired hand")
                seen[c*SEATS+h] = 1
                e, l = row["early_ticks"], row["late_ticks"]
                total[c] += l-e
                positive[c] += max(l, 0)-max(e, 0)
                negative[c] += min(l, 0)-min(e, 0)
                for direction, field in enumerate(PATHS):
                    events = row[field]
                    if sum(v["delta_ticks"] for v in events) != l-e:
                        raise ValueError("per-hand action replacements do not recover the original difference")
                    for event in events:
                        street = STREETS[event["street"]]
                        action = label(event)
                        keys = [("by_street", street), ("by_street_and_action", f"{street}/{action}")]
                        if street == "preflop":
                            pressure = min(event["raises_this_street"], 2)
                            keys.append(("preflop_by_prior_raises", f"{pressure}/{action}"))
                        for scope,key in keys:
                            cells = groups[scope]
                            if key not in cells:
                                cells[key] = Cell(n)
                            cells[key].add(direction, c, si, event["delta_ticks"])
        if not all(seen):
            raise ValueError("missing seat rotations")
        hashes[str(seed)] = sha.hexdigest()
    for name in ("by_street","by_street_and_action"):
        for direction in (0,1):
            parts = sum(cell.deltas[direction] for cell in groups[name].values())
            if not np.array_equal(parts, total):
                raise ValueError("incomplete action attribution")
    if not np.array_equal(total, positive+negative):
        raise ValueError("winning and losing components do not match")
    factor = 100/(BB*SEATS*len(SEEDS))
    parts = {}
    for label_, moments in (("all",total),("positive_net_part",positive),("negative_net_part",negative)):
        x = moments*factor
        parts[label_] = dict(bb100=float(x.mean()),ci95=interval(x))
    families = {"by_street":4,"by_street_and_action":4*7*8,"preflop_by_prior_raises":3*7*8}
    breakdown = {name:{key:cell.result(families[name]) for key,cell in sorted(cells.items())}
                 for name,cells in groups.items()}
    return dict(clusters=n,pairs=n*24,ledger_sha256=hashes,net_components=parts,**breakdown)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=OUT/"confirm-runs")
    p.add_argument("--clusters", type=int, default=65536)
    p.add_argument("--output", type=Path, default=OUT/"action-score.json")
    a = p.parse_args()
    data = score(a.runs, a.clusters)
    with a.output.open("x", encoding="utf8", newline="\n") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(data["net_components"]))
