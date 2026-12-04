"""Independently reconstruct action contributions and deal-cluster intervals with exact integer moments."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass, field
import hashlib
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import NormalDist


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "generated" / HERE.name
SEEDS = (11, 22, 33)
STREETS = ("preflop", "flop", "turn", "river")
FAMILIES = {"by_street": 4, "by_street_and_action": 224, "preflop_by_prior_raises": 168}
PATHS = ("late_path_switches", "early_path_switches")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare(wanted, actual, key):
    if isinstance(wanted, list):
        require(len(wanted) == len(actual), key)
        for a, b in zip(wanted, actual):
            compare(a, b, key)
    elif isinstance(wanted, dict):
        require(wanted.keys() == actual.keys(), key + " keys")
        for name, val in wanted.items():
            compare(val, actual[name], f"{key}/{name}")
    else:
        require(isclose(wanted, actual, rel_tol=2e-11, abs_tol=1e-9), f"{key}: {wanted} vs {actual}")


@dataclass
class Moments:
    total: int = 0
    squares: int = 0
    per_seed: Counter = field(default_factory=Counter)
    path_sums: Counter = field(default_factory=Counter)
    events: int = 0

    def add_cluster(self, value):
        self.total += value
        self.squares += value * value

    def estimate(self, clusters, denominator, family=1):
        mean = self.total / (clusters * denominator)
        # Implicit zeros for clusters without this action enter n in both terms.
        variance_numerator = clusters * self.squares - self.total**2
        stderr = sqrt(variance_numerator / (clusters - 1)) / (clusters * denominator)
        radius = NormalDist().inv_cdf(1 - 0.025 / family) * stderr
        return mean, [mean - radius, mean + radius]


def action_keys(e):
    old, new = e["early_action"], e["late_action"]
    if old == new:
        diff = e["late_paid"] - e["early_paid"]
        require(old in ("bet", "raise") and diff != 0, "identical actions labeled as a switch")
        new = ("larger_" if diff > 0 else "smaller_") + old
    pair = old + "->" + new
    street = STREETS[e["street"]]
    yield ("by_street", street)
    yield ("by_street_and_action", street + "/" + pair)
    if street == "preflop":
        yield ("preflop_by_prior_raises", str(min(2, e["raises_this_street"])) + "/" + pair)


def read_grid(runs, clusters):
    cells = defaultdict(Moments)
    net = {k: Moments() for k in ("all", "positive_net_part", "negative_net_part")}
    hashes = {s: hashlib.sha256() for s in SEEDS}
    counts = Counter()
    with ExitStack() as opened:
        files = {s: opened.enter_context((runs / f"seed-{s}" / "hands.jsonl").open("rb")) for s in SEEDS}
        for cluster in range(clusters):
            increments, endpoints = Counter(), Counter()
            for seed in SEEDS:
                for hero in range(8):
                    line = files[seed].readline()
                    hashes[seed].update(line)
                    row = json.loads(line)
                    require((row["cluster"], row["seed"], row["hero"], row["source"]) ==
                            (cluster, seed, hero, "initiative_pressure_mix"), "wrong replay coordinate")
                    old, new = row["early_ticks"], row["late_ticks"]
                    endpoints["all"] += new - old
                    endpoints["positive_net_part"] += max(0, new) - max(0, old)
                    endpoints["negative_net_part"] += min(0, new) - min(0, old)
                    net["all"].per_seed[seed] += new - old
                    for path in PATHS:
                        change, last_step = 0, -1
                        for event in row[path]:
                            ticks = event["delta_ticks"]
                            require(event["step"] > last_step, "unordered decision replacements")
                            last_step = event["step"]
                            change += ticks
                            counts[path] += 1
                            for key in action_keys(event):
                                increments[key] += ticks
                                cell = cells[key]
                                cell.per_seed[seed] += ticks
                                cell.path_sums[path] += ticks
                                cell.events += 1
                        require(change == new - old, f"{path} does not reconcile at {cluster}/{seed}/{hero}")
            require(endpoints["all"] == endpoints["positive_net_part"] + endpoints["negative_net_part"],
                    "positive/negative components do not reconcile")
            require(sum(v for (scope, _), v in increments.items() if scope == "by_street_and_action")
                    == 2 * endpoints["all"], "symmetric action effects do not conserve the deal payoff")
            for key, ticks in increments.items():
                cells[key].add_cluster(ticks)
            for key, ticks in endpoints.items():
                net[key].add_cluster(ticks)
        require(all(f.read(1) == b"" for f in files.values()), "sample size omits ledger records")
    return cells, net, {str(s): h.hexdigest() for s, h in hashes.items()}, dict(counts)


def verify(runs, score_path, clusters):
    cells, net, hashes, counts = read_grid(runs, clusters)
    score = json.loads(score_path.read_bytes())
    pairs = 24 * clusters
    require((score["clusters"], score["pairs"], score["ledger_sha256"]) == (clusters, pairs, hashes),
            "scored population or input ledger differs")
    grouped = {}
    for scope, multiplicity in FAMILIES.items():
        group = {}
        for (section, label), cell in cells.items():
            if section != scope:
                continue
            # 2 ticks per BB/100, 24 members per cluster, two path orders.
            mean, ci = cell.estimate(clusters, 96)
            group[label] = dict(effect_bb100=mean, ci95=ci,
                simultaneous_ci95=cell.estimate(clusters, 96, multiplicity)[1],
                early_continuation_bb100=cell.path_sums[PATHS[0]] / (2 * pairs),
                late_continuation_bb100=cell.path_sums[PATHS[1]] / (2 * pairs),
                switches_per_100_hands=50 * cell.events / pairs,
                seed_effect_bb100={str(s): cell.per_seed[s] / (32 * clusters) for s in SEEDS})
        compare(group, score[scope], scope)
        grouped[scope] = group
    net_parts = {}
    for key, m in net.items():
        mean, ci = m.estimate(clusters, 48)
        net_parts[key] = dict(bb100=mean, ci95=ci)
    compare(net_parts, score["net_components"], "net_components")
    seed_gains = {str(s): net["all"].per_seed[s] / (clusters * 16) for s in SEEDS}
    for s, gain in seed_gains.items():
        compare(gain, sum(v["seed_effect_bb100"][s] for v in score["by_street"].values()), s)
    actions = sorted(grouped["by_street_and_action"].items(), key=lambda p: p[1]["effect_bb100"])
    return dict(accepted=True, clusters=clusters, pairs=pairs, ledger_sha256=hashes,
                score_sha256=digest(score_path), verifier_sha256=digest(Path(__file__)),
                checked_cells={k:len(v) for k,v in grouped.items()}, checked_switches=counts,
                net_components=net_parts, seed_gains_bb100=seed_gains,
                largest_adverse_cells={k:v for k,v in actions[:8] if v["effect_bb100"] < 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=DATA / "confirm-runs")
    parser.add_argument("--score", type=Path, default=DATA / "action-score.json")
    parser.add_argument("--clusters", type=int, default=65536)
    parser.add_argument("--output", type=Path, default=DATA / "action-verification.json")
    args = parser.parse_args()
    if args.clusters < 2:
        parser.error("at least two clusters are required to verify intervals")
    result = verify(args.runs, args.score, args.clusters)
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k:result[k] for k in ("accepted", "pairs", "checked_cells", "checked_switches")}))
