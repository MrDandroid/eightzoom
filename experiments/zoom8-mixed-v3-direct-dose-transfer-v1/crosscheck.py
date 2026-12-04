"""Independently verify paired checkpoint effects from integer ledgers and payoff histograms."""
import argparse
from array import array
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import importlib.util
import json
from math import sqrt
from pathlib import Path
from statistics import stdev


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "generated" / HERE.name
REFERENCE = HERE.parent / "zoom8-mixed-v3-search-transfer-v1/verify_stats.py"
MODULE = importlib.util.spec_from_file_location("archive_verify", REFERENCE)
archive = importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(archive)
SOURCES = archive.FIELDS
SEEDS = archive.SEEDS
DOSES = ("early", "late")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_seed(stage, seed, n):
    """Pack both payouts by registered source, cluster and seat, independent of line order."""
    path = stage / f"seed-{seed}" / "hands.jsonl"
    rows = [[array("i", [0]) * (n * 8) for _ in DOSES] for _ in SOURCES]
    seen = bytearray(n * 24)
    digest = sha256()
    source_indices = {name: i for i, name in enumerate(SOURCES)}
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            hand = json.loads(line)
            c, f, h = hand["cluster"], source_indices[hand["source"]], hand["hero"]
            require(hand["seed"] == seed and 0 <= c < n and 0 <= h < 8, "unregistered hand")
            slot = 8 * c + h
            tag = f * n * 8 + slot
            require(not seen[tag], "duplicate cluster/source/seat for this seed")
            seen[tag] = 1
            for a, name in enumerate(DOSES):
                ticks = hand[name + "_ticks"]
                require(type(ticks) is int, "non-integer hand return")
                rows[f][a][slot] = ticks
    require(all(seen), "missing cluster/source/seat for this seed")
    return seed, digest.hexdigest(), rows


def cluster_interval(series):
    result = archive.interval(series)
    result["se"] = result["sd"] / sqrt(result["clusters"])
    return result


def order_stat(hist, index):
    for ticks, count in sorted(hist.items()):
        if index < count:
            return ticks
        index -= count
    raise ValueError("order statistic outside the empirical distribution")


def bounded(value, se):
    return [value - archive.Z * se, value + archive.Z * se]


def arm(ticks, per):
    hist = Counter(ticks)
    tails, rates, influences = archive.arm_summary(ticks, hist, per)
    n = len(ticks)
    cutoff, remainder = divmod(n, 10)
    count = cutoff + bool(remainder)
    tails["quantile_bb"] = order_stat(hist, cutoff) / 200
    tails["worst10_count"] = count
    rounded = influences
    if remainder:
        q = order_stat(hist, count)
        scale = n / (count * 200 * per)
        rounded = [
            sum(min(tick, q) for tick in ticks[i:i + per]) * scale for i in range(0, n, per)
        ]
    for name, inf in (("cvar10", influences), ("worst10_mean", rounded)):
        tails[name + "_ci95_bb"] = bounded(tails[name + "_bb"], stdev(inf) / sqrt(len(rates)))
    return tails, rates, influences, rounded


def pack(parts, n):
    if len(parts) == 1:
        return parts[0]
    ticks = array("i")
    for i in range(0, 8 * n, 8):
        for source_seed in parts:
            ticks.extend(source_seed[i:i + 8])
    return ticks


def report(grid, cells, n):
    per = 8 * len(cells)
    A, B = (arm(pack([grid[s][f][a] for s, f in cells], n), per) for a in range(2))
    ta, ra, ca, wa = A
    tb, rb, cb, wb = B
    gain_rates = [v - u for u, v in zip(ra, rb)]
    result = dict(early_bb100=cluster_interval(ra), late_bb100=cluster_interval(rb),
                  gain_bb100=cluster_interval(gain_rates), early_tail=ta, late_tail=tb,
                  pairs_per_cluster=per, full_hand_pairs=per * n,
                  worst_hand_gain_bb=tb["worst_bb"] - ta["worst_bb"])
    for name, aa, bb in (("cvar10", ca, cb), ("worst10_mean", wa, wb)):
        diff = tb[name + "_bb"] - ta[name + "_bb"]
        se = stdev(y - x for x, y in zip(aa, bb)) / sqrt(n)
        result[name + "_gain_bb"] = diff
        result[name + "_gain_ci95_bb"] = bounded(diff, se)
        result[name + "_gain_se_bb"] = se
    return result, gain_rates


def verify(phase):
    schedule = (DATA / (phase + ".json")).read_bytes()
    n = len(json.loads(schedule)["stacks"])
    stage = DATA / (phase + "-runs")
    cells = [(s, f) for s in SEEDS for f in range(len(SOURCES))]
    with ProcessPoolExecutor(max_workers=3) as pool:
        loads = [pool.submit(load_seed, stage, s, n) for s in SEEDS]
        parsed = [job.result() for job in loads]
    hashes = {f"seed-{s}/hands.jsonl": h for s, h, _ in parsed}
    grid = {s: payouts for s, _, payouts in parsed}
    overall, _ = report(grid, cells, n)
    by_source, by_seed, crossed, field_rates = {}, {}, {}, {}
    for f, source in enumerate(SOURCES):
        by_source[source], field_rates[source] = report(grid, [(s, f) for s in SEEDS], n)
        crossed[source] = {str(s): report(grid, [(s, f)], n)[0] for s in SEEDS}
    for s in SEEDS:
        by_seed[str(s)], _ = report(grid, [(s, f) for f in range(len(SOURCES))], n)
    leave_one = {}
    for source in SOURCES:
        a, b = [rates for name, rates in field_rates.items() if name != source]
        leave_one[source] = cluster_interval([(x + y) / 2 for x, y in zip(a, b)])
    independent = dict(clusters=n, full_hand_pairs=n * 72, complete_hands=n * 144,
                       overall=overall, by_source=by_source, by_seed=by_seed, by_source_seed=crossed,
                       source_robustness=dict(leave_one_source_out_gain_bb100=leave_one))
    # Only open the primary analysis after independent data reduction and statistic calculation.
    score_file = DATA / (phase + "-score.json")
    score_bytes = score_file.read_bytes()
    score = json.loads(score_bytes)
    archive.check(score, independent)
    require(score["schedule_sha256"] == sha256(schedule).hexdigest(), "schedule digest mismatch")
    require(all(score["raw_hashes"][path] == h for path, h in hashes.items()), "ledger digest mismatch")
    return dict(accepted=True, score_sha256=sha256(score_bytes).hexdigest(), ledger_sha256=hashes,
                schedule_sha256=sha256(schedule).hexdigest(), script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                archived_verifier_sha256=sha256(REFERENCE.read_bytes()).hexdigest(), **independent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("dev", "confirm"))
    phase = parser.parse_args().phase
    result = verify(phase)
    path = DATA / (phase + "-independent-stats.json")
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(path, result["clusters"], result["full_hand_pairs"], result["accepted"], flush=True)
