"""Score the two frozen direct checkpoints on matched complete hands."""
import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np


HERE = Path(__file__).resolve().parent
SPECS = HERE.parent / "generated/mixed-v3-desktop-16m-review-v1/selfmatch"
SEEDS = (11, 22, 33)
SOURCES = ("sampled_equity_utility", "draw_potential_ladder", "initiative_pressure_mix")
SOURCE_INDEX = {name: i for i, name in enumerate(SOURCES)}
STAGES = {"early": 4_194_304, "late": 16_711_680}
STREETS = ("preflop", "flop", "turn", "river")
SUPPORT = ("HIT", "EMPTY", "MISSING")
BB = 200
Z = NormalDist().inv_cdf(.975)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bounds(point, se):
    return [point - Z * se, point + Z * se]


def interval(deal_rates):
    """Each input is already one equally weighted independent deal-cluster mean."""
    sd = float(deal_rates.std(ddof=1))
    se = sd / sqrt(len(deal_rates))
    point = float(deal_rates.mean())
    return dict(estimate=point, ci95=bounds(point, se), sd=sd, se=se, clusters=len(deal_rates))


def tails(ticks):
    """Exact empirical lower tail, including fractional mass at the CVaR cutoff."""
    flat = ticks.flatten()
    n = flat.size
    whole, remainder = divmod(n, 10)
    count = whole + bool(remainder)
    flat.partition((whole, count))
    q = int(flat[whole])
    # The first 'whole' slots contain precisely that many lowest observations.
    low_sum = int(flat[:whole].sum(dtype=np.int64))
    cvar = (10 * low_sum + remainder * q) / (n * BB)
    worst10 = (low_sum + bool(remainder) * q) / (count * BB)

    # The clipped-mean influence functions omit constants common to every deal.
    # The rounded tail has empirical mass ceil(n/10)/n and its own cutoff.
    def influence(cutoff, inverse_mass):
        return np.minimum(ticks, cutoff).mean(axis=1) * (inverse_mass / BB)

    cvar_inf = influence(q, 10)
    rounded_inf = influence(int(flat[count]), n / count) if remainder else cvar_inf
    result = dict(cvar10_bb=cvar, worst10_mean_bb=worst10, worst_bb=int(flat.min()) / BB,
                  quantile_bb=q / BB, worst10_count=count)
    for name, values in (("cvar10", cvar_inf), ("worst10_mean", rounded_inf)):
        se = float(values.std(ddof=1)) / sqrt(len(ticks))
        result[name + "_ci95_bb"] = bounds(result[name + "_bb"], se)
    return result, cvar_inf, rounded_inf


def matched(early, late):
    require(early.shape == late.shape and early.ndim >= 2 and len(early) >= 2
            and early.dtype.kind in "iu" and late.dtype.kind in "iu" and early.size > 0,
            "expected matching integer tick arrays over at least two deal clusters")
    a = early.reshape(len(early), -1)
    b = late.reshape(len(late), -1)
    a_rates = a.mean(axis=1) * (100 / BB)
    b_rates = b.mean(axis=1) * (100 / BB)
    ta, ai, ar = tails(a)
    tb, bi, br = tails(b)
    result = dict(early_bb100=interval(a_rates), late_bb100=interval(b_rates),
                  gain_bb100=interval(b_rates - a_rates), early_tail=ta, late_tail=tb,
                  worst_hand_gain_bb=tb["worst_bb"] - ta["worst_bb"],
                  pairs_per_cluster=a.shape[1], full_hand_pairs=int(a.size))
    for name, ra, rb in (("cvar10", ai, bi), ("worst10_mean", ar, br)):
        change = tb[name + "_bb"] - ta[name + "_bb"]
        se = float((rb - ra).std(ddof=1)) / sqrt(len(a))
        result[name + "_gain_bb"] = change
        result[name + "_gain_se_bb"] = se
        result[name + "_gain_ci95_bb"] = bounds(change, se)
    return result


def checked_summary(path, specs, seed, n, schedule_sha):
    data = json.loads(path.read_bytes())
    for key, expected in (("seed", seed), ("clusters", n), ("hands", n * 24), ("completed_arms", n * 48),
                          ("illegal", 0), ("settlement_errors", 0)):
        require(type(data[key]) is int and data[key] == expected, f"{path}: invalid {key}")
    require(data["schedule_sha256"] == schedule_sha, f"{path}: different schedule")
    exe = data["executable_sha256"]
    require(isinstance(exe, str) and len(exe) == 64 and all(c in "0123456789abcdef" for c in exe),
            f"{path}: invalid native executable digest")
    for stage, iteration in STAGES.items():
        file = specs / f"{stage}-{seed}.json"
        spec = json.loads(file.read_bytes())
        require(spec["seed"] == seed and spec["stage"] == iteration and spec["rules"] == "zoom8-mixed-depth-v3",
                f"{file}: wrong checkpoint")
        require(data[stage + "_model_spec_sha256"] == digest(file)
                and data[stage + "_model_sha256"] == spec["sha256"]
                and data[stage + "_export_sidecar_sha256"] == spec["export_sidecar_sha256"],
                f"{path}: wrong {stage} model or sidecar")
    return data


def reduce_support(batch, totals):
    # One conversion per block keeps the cost bounded for a multi-million-row ledger.
    for field, rows in enumerate(batch):
        if rows:
            counts = np.asarray(rows)
            require(counts.shape == (len(rows), 2, 4, 3) and counts.dtype.kind in "iu"
                    and counts.min() >= 0 and counts.max() < 2**32, "invalid street support counts")
            totals[field] += counts.sum(axis=0, dtype=np.int64)
            rows.clear()


def read_seed(path, seed, stacks, early, late):
    n = len(stacks)
    stack_totals = [sum(row) for row in stacks]
    seen = bytearray(n * 24)
    totals = np.zeros((3, 2, 4, 3), dtype=np.int64)
    batch = [[] for _ in SOURCES]
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for index, line in enumerate(stream, 1):
            sha.update(line)
            row = json.loads(line)
            c, h, field = row["cluster"], row["hero"], SOURCE_INDEX.get(row["source"])
            require(type(c) is int and 0 <= c < n and type(h) is int and 0 <= h < 8 and field is not None
                    and type(row["seed"]) is int and row["seed"] == seed, f"wrong coordinate in {path} row {index}")
            offset = 24 * c + 8 * field + h
            require(not seen[offset], f"duplicate paired hand in {path} row {index}")
            seen[offset] = 1
            start = stacks[c][h]
            for stage, target in (("early", early), ("late", late)):
                ticks, rake = row[stage + "_ticks"], row[stage + "_rake_ticks"]
                require(type(rake) is int and 0 <= rake <= 10 * BB and type(ticks) is int
                        and -start <= ticks <= stack_totals[c] - start - rake,
                        f"invalid {stage} payout or rake in {path} row {index}")
                target[c, field, h] = ticks
            batch[field].append((row["early_support"], row["late_support"]))
            if index % 8192 == 0:
                reduce_support(batch, totals)
    require(all(seen), f"missing seat, source or cluster in {path}")
    reduce_support(batch, totals)
    return sha.hexdigest(), totals


def robustness(early, late, fields, crossed):
    # Average over the other two complete fields within each deal before taking the SE.
    scale = 100 / BB
    field_rates = (late.mean(axis=(1, 3)) - early.mean(axis=(1, 3))) * scale
    return dict(
        positive_point_sources=[s for s in SOURCES if fields[s]["gain_bb100"]["estimate"] > 0],
        negative_point_sources=[s for s in SOURCES if fields[s]["gain_bb100"]["estimate"] < 0],
        lower95_above_zero_sources=[s for s in SOURCES if fields[s]["gain_bb100"]["ci95"][0] > 0],
        upper95_below_zero_sources=[s for s in SOURCES if fields[s]["gain_bb100"]["ci95"][1] < 0],
        positive_seed_counts_by_source={s:sum(v["gain_bb100"]["estimate"] > 0 for v in crossed[s].values())
                                        for s in SOURCES},
        leave_one_source_out_gain_bb100={s:interval((field_rates.sum(axis=1) - field_rates[:, f]) / 2)
                                         for f, s in enumerate(SOURCES)})


def score(runs, schedule, specs=SPECS):
    runs, schedule, specs = Path(runs), Path(schedule), Path(specs)
    schedule_bytes = schedule.read_bytes()
    layout = json.loads(schedule_bytes)
    schedule_sha = hashlib.sha256(schedule_bytes).hexdigest()
    stacks = layout["stacks"]
    n = len(stacks)
    require(n >= 2 and layout["stratum_cycle"] == ["iid"]
            and type(layout["deck_seed"]) is int and 0 <= layout["deck_seed"] < 2**64
            and all(len(row) == 8 and all(type(v) is int and 50 * BB <= v <= 300 * BB for v in row)
                    for row in stacks), "invalid independent mixed-stack schedule")
    shape = (n, len(SEEDS), len(SOURCES), 8)
    early = np.empty(shape, dtype=np.int32)
    late = np.empty(shape, dtype=np.int32)
    hashes, summaries = {}, {}
    support = np.zeros((len(SOURCES), 2, 4, 3), dtype=np.int64)
    for i, seed in enumerate(SEEDS):
        folder = runs / f"seed-{seed}"
        meta = folder / "summary.json"
        summary = checked_summary(meta, specs, seed, n, schedule_sha)
        summaries[str(seed)] = summary
        require(summary["executable_sha256"] == summaries[str(SEEDS[0])]["executable_sha256"],
                "different native executable across seeds")
        ledger = folder / "hands.jsonl"
        raw_sha, counts = read_seed(ledger, seed, stacks, early[:, i], late[:, i])
        require(type(summary["hero_decisions"]) is int and summary["hero_decisions"] == int(counts.sum()),
                f"{meta}: hero decision total differs from ledger")
        hashes[f"seed-{seed}/hands.jsonl"] = raw_sha
        hashes[f"seed-{seed}/summary.json"] = digest(meta)
        support += counts

    fields = {s:matched(early[:, :, j, :], late[:, :, j, :]) for j, s in enumerate(SOURCES)}
    seeds = {str(s):matched(early[:, i], late[:, i]) for i, s in enumerate(SEEDS)}
    crossed = {s:{str(seed):matched(early[:, i, j], late[:, i, j]) for i, seed in enumerate(SEEDS)}
               for j, s in enumerate(SOURCES)}
    worst = {}
    for stage, values in (("early", early), ("late", late)):
        c, i, f, h = map(int, np.unravel_index(values.argmin(), shape))
        worst[stage] = dict(cluster=c, seed=SEEDS[i], source=SOURCES[f], hero=h,
                            hero_stack_ticks=stacks[c][h], ticks=int(values[c, i, f, h]))
    coverage = {s:{stage:{street:dict(zip(SUPPORT, map(int, support[f, a, st]))) for st, street in enumerate(STREETS)}
                   for a, stage in enumerate(STAGES)} for f, s in enumerate(SOURCES)}
    return dict(clusters=n, full_hand_pairs=early.size, complete_hands=2 * early.size,
                ticks_per_bb=BB, overall=matched(early, late), by_source=fields, by_seed=seeds,
                by_source_seed=crossed, source_robustness=robustness(early, late, fields, crossed),
                worst_hands=worst, support_by_source=coverage, schedule_sha256=schedule_sha,
                raw_hashes=hashes, summaries=summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--schedule", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--specs", type=Path, default=SPECS)
    args = parser.parse_args()
    result = score(args.runs, args.schedule, args.specs)
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf8", newline="\n") as out:
        out.write(encoded)
    print(json.dumps(dict(clusters=result["clusters"], full_hand_pairs=result["full_hand_pairs"],
                          gain_bb100=result["overall"]["gain_bb100"])))
