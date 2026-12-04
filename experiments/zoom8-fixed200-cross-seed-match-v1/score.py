"""Score the same focal seat against fixed opponents from other training seeds."""

import argparse
from dataclasses import dataclass
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "generated" / HERE.name
FROZEN_PROTOCOL = "ff78588f9c07dd587464451adf62201df7872f18167e2bca792172efd0145026"
SEEDS = (11, 22, 33)
STAGES = ("early", "late")
SEATS = 8
BB = 200
STACK = 40_000
Z = 1.959963984540054
AGE_FAMILY_Z = 2.241402727604947


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def interval(clusters):
    values = np.asarray(clusters, dtype=np.float64)
    require(values.ndim == 1 and len(values) >= 2 and np.isfinite(values).all(),
            "expected at least two independent cluster returns")
    mean = float(values.mean())
    se = float(values.std(ddof=1) / np.sqrt(len(values)))
    return {"bb100": mean, "paired95": [mean - Z * se, mean + Z * se], "se_bb100": se}


def tail10(counts):
    """Exact empirical lower 10% mean with fractional mass at the boundary, in BB/hand."""
    counts = np.asarray(counts)
    require(counts.shape == (SEATS * STACK + 1,) and counts.dtype.kind in "iu"
            and counts.min() >= 0 and counts.sum() > 0, "invalid hero payoff histogram")
    total = int(counts.sum())
    # Ten units of probability mass per whole observed hand. The lower decile
    # therefore contains exactly total units even when total isn't divisible by 10.
    cumulative = counts.cumsum(dtype=np.int64) * 10
    boundary = int(np.searchsorted(cumulative, total))
    mass_before = int(cumulative[boundary - 1]) if boundary else 0
    lower = np.flatnonzero(counts[:boundary])
    weighted = int((lower - STACK) @ counts[lower]) * 10
    weighted += (boundary - STACK) * (total - mass_before)
    return weighted / total / BB


@dataclass
class Cell:
    returns: np.ndarray  # one rotationally averaged hero net BB/100 per independent deal
    histogram: np.ndarray  # one hero payoff per actual complete hand; integer ticks


def load_cell(path, clusters):
    shape = (clusters, SEATS, SEATS + 1)
    require(path.stat().st_size == clusters * SEATS * (SEATS + 1) * 4,
            f"unexpected ledger size for {path.name}")
    records = np.memmap(path, dtype="<i4", mode="r", shape=shape)
    returns = np.empty(clusters, dtype=np.float64)
    counts = np.zeros(SEATS * STACK + 1, dtype=np.int64)
    rotations = np.arange(SEATS)
    for start in range(0, clusters, 8192):
        end = min(start + 8192, clusters)
        chunk = records[start:end]
        nets, rakes = chunk[:, :, :SEATS], chunk[:, :, -1]
        require(nets.min() >= -STACK and nets.max() <= (SEATS - 1) * STACK,
                f"impossible seat net in {path.name}")
        require(rakes.min() >= 0 and rakes.max() <= 10 * BB, f"impossible rake in {path.name}")
        require(np.all(nets.sum(axis=2, dtype=np.int64) == -rakes),
                f"chip conservation error in {path.name}")
        # Each rotation's singleton is the correspondingly numbered physical seat.
        heroes = nets[:, rotations, rotations]
        returns[start:end] = heroes.mean(axis=1) * (100 / BB)
        counts += np.bincount((heroes + STACK).ravel(), minlength=len(counts))
    require(counts.sum() == clusters * SEATS, "lost one or more singleton hands")
    return Cell(returns, counts)


def aggregate(cells, keys):
    """An encounter has one fixed focal seed, opposing seed and opposing training stage."""
    keys = list(keys)
    require(keys, "empty opponent or seed stratum")
    averages = {}
    tails = {}
    for stage in STAGES:
        group = [cells[(*key, stage)] for key in keys]
        averages[stage] = np.mean([cell.returns for cell in group], axis=0)
        tails[stage] = tail10(np.sum([cell.histogram for cell in group], axis=0, dtype=np.int64))
    return {
        "early": interval(averages["early"]), "late": interval(averages["late"]),
        "late_minus_early": interval(averages["late"] - averages["early"]),
        "worst10_mean_bb_per_hand": dict(**tails, late_minus_early=tails["late"] - tails["early"]),
    }


def breakdown(cells):
    keys = [(hero, opponent, stage) for hero in SEEDS for opponent in SEEDS
            if opponent != hero for stage in STAGES]
    require(set(cells) == {(*k, s) for k in keys for s in STAGES}, "missing or unexpected policy cell")
    result = {
        "overall": aggregate(cells, keys),
        "by_focal_seed": {str(s): aggregate(cells, [k for k in keys if k[0] == s]) for s in SEEDS},
        "by_opponent_seed": {str(s): aggregate(cells, [k for k in keys if k[1] == s]) for s in SEEDS},
        "by_opponent_stage": {s: aggregate(cells, [k for k in keys if k[2] == s]) for s in STAGES},
        "by_seed_pair": {f"seed{h}-vs{o}": aggregate(cells, [k for k in keys if k[:2] == (h, o)])
                         for h in SEEDS for o in SEEDS if h != o},
        "by_encounter": {f"seed{hero}-vs{opponent}-{stage}": aggregate(cells, [(hero, opponent, stage)])
                         for hero, opponent, stage in keys},
    }
    for age_stats in result["by_opponent_stage"].values():
        delta = age_stats["late_minus_early"]
        half_width = AGE_FAMILY_Z * delta["se_bb100"]
        delta["simultaneous95"] = [delta["bb100"] - half_width, delta["bb100"] + half_width]
    return result


def verdict(overall_ci, focal_deltas, age_cis):
    def direction(ci):
        return 1 if ci[0] > 0 else -1 if ci[1] < 0 else 0

    if {direction(ci) for ci in age_cis} == {1, -1}:
        return "OPPONENT_AGE_DEPENDENT"
    if direction(overall_ci) == 1 and sum(x > 0 for x in focal_deltas) >= 2:
        return "CROSS_SEED_LATE_ADVANTAGE"
    if direction(overall_ci) == -1 and sum(x < 0 for x in focal_deltas) >= 2:
        return "CROSS_SEED_EARLY_ADVANTAGE"
    return "INCONCLUSIVE"


def score(root):
    protocol_path = HERE / "protocol.json"
    protocol_hash = digest(protocol_path)
    require(protocol_hash == FROZEN_PROTOCOL, "frozen score protocol changed")
    design = json.loads(protocol_path.read_bytes())
    clusters = design["evaluation"]["clusters"]
    require(clusters == 131072, "unexpected number of independent deals")
    manifest = root / "judge-complete.json"
    receipt = json.loads(manifest.read_bytes())
    require(receipt["accepted"] and receipt["protocol_sha256"] == protocol_hash,
            "missing agreement on frozen experiment")
    stems = {(h, o, os, hs): f"seed{h}-vs{o}-{os}-{hs}"
             for h in SEEDS for o in SEEDS if o != h for os in STAGES for hs in STAGES}
    require(set(stems.values()) == set(receipt["raw_sha256"]), "receipt has incomplete or unexpected cells")
    cells = {}
    for key, name in stems.items():
        path = root / "raw" / (name + ".bin")
        require(digest(path) == receipt["raw_sha256"][name], f"ledger hash mismatch: {name}")
        cells[key] = load_cell(path, clusters)
    hands = len(cells) * clusters * SEATS
    require(receipt["complete_hands"] == hands, "complete hand count mismatch")
    result = breakdown(cells)
    result["verdict"] = verdict(
        result["overall"]["late_minus_early"]["paired95"],
        [v["late_minus_early"]["bb100"] for v in result["by_focal_seed"].values()],
        [v["late_minus_early"]["simultaneous95"] for v in result["by_opponent_stage"].values()],
    )
    result.update(independent_deal_clusters=clusters, complete_table_hands=hands,
                  seat_outcomes=hands * SEATS, protocol_sha256=protocol_hash,
                  judge_sha256=receipt["exe_sha256"], receipt_sha256=digest(manifest),
                  raw_sha256=receipt["raw_sha256"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=HERE / "result.json")
    args = parser.parse_args()
    result = score(args.data)
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output.exists():
        require(args.output.read_text(encoding="utf-8") == encoded, "existing score differs")
    else:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(encoded)
    print(result["verdict"], flush=True)
