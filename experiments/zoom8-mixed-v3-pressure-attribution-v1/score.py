"""Score the frozen early/late and 16 street-hybrid policies against the pressure field."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import NormalDist


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "generated" / HERE.name
ORIGINAL = HERE.parent / "zoom8-mixed-v3-direct-dose-transfer-v1/result.json"
PRESSURE = "initiative_pressure_mix"
N = 65536
SEEDS = (11, 22, 33)
STREETS = ("preflop", "flop", "turn", "river")
ACTIONS = {"fold", "check", "call", "call_allin", "bet", "raise", "allin"}
BB = 200
Z = NormalDist().inv_cdf(.975)
Z_FOUR = NormalDist().inv_cdf(1 - .05 / (2 * 4))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def shapley_twelfths(masks):
    """Twelve times each Shapley allocation. Weights in twelfths are 3, 1, 1, 3."""
    values = []
    for j in range(4):
        bit = 1 << j
        total = sum((3, 1, 1, 3)[s.bit_count()] * (masks[s | bit] - masks[s])
                    for s in range(16) if not s & bit)
        values.append(total)
    require(sum(values) == 12 * (masks[15] - masks[0]), "street allocation fails efficiency")
    return values


def ci(point, se):
    return dict(estimate=point, ci95=[point - Z * se, point + Z * se], se=se)


class Moments:
    """Integer totals across independent clusters. Absent clusters contribute zero."""

    def __init__(self):
        self.total = self.squares = 0

    def add(self, x):
        self.total += x
        self.squares += x * x

    def scaled_mean(self, n, scale):
        # sqrt(sample variance / n), computed from an exact integer numerator.
        se = sqrt((n * self.squares - self.total ** 2) / (n - 1)) / n
        return ci(self.total * scale / n, se * scale)


class Group:
    def __init__(self):
        self.count, self.early, self.late, self.gain = (Moments() for _ in range(4))
        self.count_early = self.count_late = 0

    def add(self, count, early, late):
        for moment, value in ((self.count, count), (self.early, early), (self.late, late),
                              (self.gain, late - early)):
            moment.add(value)
        self.count_early += count * early
        self.count_late += count * late

    def conditional(self, moment, count_times_ticks, n):
        """Ratio of total ticks to hands, with paired deal-level ratio influence SE."""
        k, t = self.count.total, moment.total
        if not k:
            return None
        residual_ss = k*k*moment.squares - 2*k*t*count_times_ticks + t*t*self.count.squares
        se = sqrt(n * residual_ss / (n - 1)) / (k*k*BB)
        return ci(t / (k*BB), se)

    def report(self, n, hands_per_cluster, lookup=False):
        result = dict(hands=self.count.total,
                      frequency_pct=self.count.scaled_mean(n, 100 / hands_per_cluster),
                      contribution_bb100=self.gain.scaled_mean(n, 100 / (BB * hands_per_cluster)),
                      conditional_gain_bb_per_hand=self.conditional(
                          self.gain, self.count_late - self.count_early, n))
        if lookup:
            result.update(conditional_early_bb_per_hand=self.conditional(self.early, self.count_early, n),
                          conditional_late_bb_per_hand=self.conditional(self.late, self.count_late, n))
        return result


def size_label(action, paid, to_call, pot):
    if action not in ("bet", "raise", "allin"):
        return action
    # Distinguish a shove used to call from one that increases the live bet.
    increment = paid - to_call
    if increment <= 0:
        return action + "(call)"
    base = pot + to_call
    for num, den, label in ((1, 3, "<=1/3"), (2, 3, "<=2/3"), (1, 1, "<=1"),
                            (2, 1, "<=2")):
        if increment * den <= base * num:
            return f"{action}({label})"
    return f"{action}(>2)"


def first_groups(first, masks, row):
    if first is None:
        require(row["early_rake_ticks"] == row["late_rake_ticks"] and all(v == masks[0] for v in masks),
                "different return or rake on the same path")
        return [("first_street", "same_path")]
    j = first["street"]
    a, b = first["early_action"], first["late_action"]
    paid_a, paid_b = first["early_paid"], first["late_paid"]
    pot, call = first["pot"], first["to_call"]
    require(type(j) is int and 0 <= j < 4 and a in ACTIONS and b in ACTIONS and
            all(type(v) is int and v >= 0 for v in (paid_a, paid_b, pot, call)) and
            (a, paid_a) != (b, paid_b), "invalid first divergent action")
    street, pair = STREETS[j], a + "->" + b
    keys = [("first_street", street), ("first_action", street, pair)]
    if a in ("bet", "raise", "allin") or b in ("bet", "raise", "allin"):
        size = size_label(a, paid_a, call, pot) + "->" + size_label(b, paid_b, call, pot)
        # Family and bucket can be identical for two legal sizes in a single bin.
        if a == b:
            size += " [late larger]" if paid_b > paid_a else " [late smaller]"
        keys.append(("first_size", street, pair, size))
    return keys


def endpoint_lookup(support):
    require(len(support) == 4 and all(len(street) == 3 for street in support), "invalid lookup support")
    fallback = any(street[1] or street[2] for street in support)
    return fallback, all(street == [0, 0, 0] for street in support)


class Deal:
    def __init__(self):
        self.masks = [0] * 16
        self.groups = defaultdict(lambda: [0, 0, 0])
        self.zero_lookup = [0, 0]

    def add(self, row):
        masks = row["mask_ticks"]
        require(len(masks) == 16 and all(type(v) is int for v in masks) and
                (masks[0], masks[15]) == (row["early_ticks"], row["late_ticks"]), "invalid mask endpoint")
        self.masks = [x + y for x, y in zip(self.masks, masks)]
        left, right = masks[0], masks[15]
        first = first_groups(row["first"], masks, row)
        ef, ez = endpoint_lookup(row["early_support"])
        lf, lz = endpoint_lookup(row["late_support"])
        self.zero_lookup[0] += ez
        self.zero_lookup[1] += lz
        keys = first + [("lookup_support", "any_fallback" if ef or lf else "both_all_hit"),
                        ("lookup_pattern", ("early_fallback" if ef else "early_all_hit") + "/" +
                         ("late_fallback" if lf else "late_all_hit"))]
        for key in keys:
            group = self.groups[key]
            group[0] += 1
            group[1] += left
            group[2] += right

    def merge(self, other):
        self.masks = [x + y for x, y in zip(self.masks, other.masks)]
        for k, (count, a, b) in other.groups.items():
            g = self.groups[k]
            g[0] += count
            g[1] += a
            g[2] += b
        self.zero_lookup = [x + y for x, y in zip(self.zero_lookup, other.zero_lookup)]


class Population:
    def __init__(self, rotations):
        self.rotations = rotations
        self.masks = [Moments() for _ in range(16)]
        self.gain = Moments()
        self.shapley = [Moments() for _ in range(4)]
        self.marginals = [{s: Moments() for s in range(16) if not s & (1 << j)} for j in range(4)]
        self.last_minus_first = [Moments() for _ in range(4)]
        self.groups = defaultdict(Group)
        self.zero_lookup = [0, 0]
        self.n = 0

    def add(self, deal):
        a, b = deal.masks[0], deal.masks[15]
        for name in ("first_street", "lookup_support", "lookup_pattern"):
            indices = [v for k,v in deal.groups.items() if k[0] == name]
            require([sum(values) for values in zip(*indices)] == [self.rotations, a, b],
                    f"{name} failed deal reconstruction")
        self.n += 1
        for moments, value in zip(self.masks, deal.masks):
            moments.add(value)
        self.gain.add(b - a)
        for moments, value in zip(self.shapley, shapley_twelfths(deal.masks)):
            moments.add(value)
        for j, contexts in enumerate(self.marginals):
            bit = 1 << j
            for mask, moments in contexts.items():
                moments.add(deal.masks[mask | bit] - deal.masks[mask])
            self.last_minus_first[j].add((b - deal.masks[15 ^ bit]) - (deal.masks[bit] - a))
        for key, values in deal.groups.items():
            self.groups[key].add(*values)
        self.zero_lookup = [x + y for x, y in zip(self.zero_lookup, deal.zero_lookup)]

    def report(self):
        n, r = self.n, self.rotations
        scale = 100 / (r * BB)
        shapley = {}
        for street, moments in zip(STREETS, self.shapley):
            entry = moments.scaled_mean(n, scale / 12)
            hw = Z_FOUR * entry["se"]
            entry["four_street_bonferroni_ci95"] = [entry["estimate"] - hw, entry["estimate"] + hw]
            shapley[street] = entry
        returns = [m.scaled_mean(n, scale) for m in self.masks]
        context = {
            street: dict(marginal_by_preceding_mask={str(s): m.scaled_mean(n, scale)
                                                      for s, m in self.marginals[j].items()},
                         last_minus_first_bb100=self.last_minus_first[j].scaled_mean(n, scale))
            for j, street in enumerate(STREETS)
        }
        result = dict(endpoints=dict(early_bb100=returns[0], late_bb100=returns[15],
                                     gain_bb100=self.gain.scaled_mean(n, scale)),
                      mask_return_bb100=returns, street_shapley=shapley, street_context=context,
                      zero_lookup_hands=dict(zip(("early","late"), self.zero_lookup)))
        for key in (("first_street", "same_path"), *(("first_street", s) for s in STREETS),
                    ("lookup_support", "both_all_hit"), ("lookup_support", "any_fallback")):
            self.groups[key]  # Emit zeros for empty, predefined classes.
        for key, group in sorted(self.groups.items()):
            dst = result
            for level in key[:-1]:
                dst = dst.setdefault(level, {})
            dst[key[-1]] = group.report(n, r, lookup=key[0].startswith("lookup"))
        return result


def summarize(cluster_records, n):
    require(n >= 2, "at least two independent clusters required")
    pool = Population(24)
    seeds = {s:Population(8) for s in SEEDS}
    for c, rows in enumerate(cluster_records):
        require(c < n and len(rows) == 24, "incomplete or extra deal")
        all_seeds = Deal()
        for i, seed in enumerate(SEEDS):
            block = Deal()
            for h, row in enumerate(rows[8*i : 8*i+8]):
                require((row["cluster"], row["hero"], row["seed"], row["source"]) ==
                        (c, h, seed, PRESSURE), "wrong ordered pressure hand coordinate")
                block.add(row)
            seeds[seed].add(block)
            all_seeds.merge(block)
        pool.add(all_seeds)
    require(pool.n == n, "missing deal clusters")
    return dict(clusters=n, pairs_per_cluster=pool.rotations, full_hand_pairs=n*pool.rotations,
                ticks_per_bb=BB, **pool.report(),
                by_seed={str(s):series.report() for s, series in seeds.items()})


def read_clusters(streams, digests, n):
    for _ in range(n):
        rows = []
        for stream, sha in zip(streams, digests):
            for _ in range(8):
                line = stream.readline()
                require(line, "truncated seed ledger")
                sha.update(line)
                rows.append(json.loads(line))
        yield rows
    require(not any(stream.readline() for stream in streams), "seed ledger has extra rows")


def score(runs, n):
    paths = [Path(runs) / f"seed-{seed}/hands.jsonl" for seed in SEEDS]
    digests = [hashlib.sha256() for _ in SEEDS]
    with ExitStack() as stack:
        streams = [stack.enter_context(path.open("rb")) for path in paths]
        result = summarize(read_clusters(streams, digests, n), n)
    result["ledger_sha256"] = {str(s):v.hexdigest() for s,v in zip(SEEDS, digests)}
    if n == N:
        prior = json.loads(ORIGINAL.read_bytes())["by_source"][PRESSURE]
        for label, entry in result["endpoints"].items():
            for actual, expected in zip([entry["estimate"], *entry["ci95"]],
                                       [prior[label]["estimate"], *prior[label]["ci95"]], strict=True):
                require(isclose(actual, expected, abs_tol=1e-8, rel_tol=0),
                        f"original pressure {label} or paired cluster CI does not reproduce")
        result["original_endpoint_intervals_verified"] = True
    result["methods"] = dict(
        inference="Two-sided pointwise normal 95% intervals across independent deal clusters. "
                  "Average 3 fixed seeds and all 8 seats within deal before calculating uncertainty. "
                  "Seed-specific tables use 8 rotations per deal. Conditional means use cluster ratio influence SEs.",
        street_shapley="After-rake BB/100 allocated to switching each street from early to late over all "
                       "24 street orders. Bit 0 is preflop, 1 flop, 2 turn, 3 river. "
                       "Each seed and pooled deal checked for exact efficiency in integer twelfths. "
                       "Additional Bonferroni intervals cover the four streets jointly within each population.",
        first_divergence="Each changed hand is labelled once by its first exact shared-prefix action difference. "
                         "Its complete endpoint difference includes subsequent policy and response changes. "
                         "All-hand contributions sum to the endpoint gap. The labels describe paths.",
        size="For an aggressive action, additional chips beyond the call divided by pot after the call. "
             "Upper-inclusive bins are 1/3, 2/3, 1 and 2 pot, followed by >2. Same-family changes include direction.",
        lookup_support="Both-all-HIT includes every paired hand with zero EMPTY/MISSING on both realized paths, "
                       "including paths with zero focal decisions. Lookup groups condition on realized actions.")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=DATA / "confirm-runs")
    p.add_argument("--clusters", type=int, default=N)
    p.add_argument("--output", type=Path, default=DATA / "score.json")
    args = p.parse_args()
    result = score(args.runs, args.clusters)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(dict(clusters=result["clusters"], endpoints=result["endpoints"],
                          street_shapley=result["street_shapley"])))
