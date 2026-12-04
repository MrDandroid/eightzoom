"""Score unchanged compact checkpoints at an eight-seat, fixed-depth table."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "zoom8-fixed200-100m-validation-v1/protocol.json"
DATA = HERE.parent / "generated" / HERE.name
FREEZE = "d7cb9c1b8bf0706b7168c8877e23fa78d5771cd23a45ab82c6ec995b12b49fbc"
SEEDS = (11, 22, 33)
FAMILY_Z = 2.241402727604947
BB_TICKS = 200


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def lineups(base):
    require(isinstance(base, int) and 0 <= base < 256 and base.bit_count() == 4, "invalid four-seat base")
    rotations = [((base << n) | (base >> (8-n))) & 255 for n in range(8)]
    single = [1 << n for n in range(8)]
    return rotations + [255 ^ x for x in rotations] + single + [255 ^ x for x in single]


VALID_MASKS = np.array([lineups(b) if b.bit_count() == 4 else [-1]*32 for b in range(256)])
LATE_SEAT = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(bool)


def ints(data, shape, lo, hi, name):
    a = np.asarray(data)
    require(a.dtype.kind in "ui" and a.shape == shape and a.min() >= lo and a.max() <= hi,
            f"invalid {name} array")
    return a


def cluster_values(rows):
    """Input is a small group of consecutive deals. Produce one row per independent deal."""
    n = len(rows)
    bases = ints([r["base"] for r in rows], (n,), 0, 255, "base")
    masks = ints([r["masks"] for r in rows], (n,32), 0, 255, "masks")
    require(np.array_equal(masks, VALID_MASKS[bases]), "rotation, swap or singleton mask mismatch")
    net = ints([r["net"] for r in rows], (n,32,8), -40000, 280000, "net")
    rake = ints([r["rake"] for r in rows], (n,32), 0, 2000, "rake")
    require(np.all(net.sum(axis=2) + rake == 0), "chip conservation or rake error")
    late = np.where(LATE_SEAT[masks], net, 0).sum(axis=2)
    early = -rake - late
    full, single_late, single_early = slice(0,16), slice(16,24), slice(24,32)
    # BB/100 per player in each lineup role. Rake is the value removed from the entire table.
    return 100/BB_TICKS * np.column_stack((
        late[:,full].mean(axis=1)/4, early[:,full].mean(axis=1)/4, rake[:,full].mean(axis=1),
        late[:,single_late].mean(axis=1), early[:,single_late].mean(axis=1)/7, rake[:,single_late].mean(axis=1),
        early[:,single_early].mean(axis=1), late[:,single_early].mean(axis=1)/7, rake[:,single_early].mean(axis=1)))


def load_seed(path, design, seed, identity):
    n = design["clusters"]
    output = np.empty((n,9), dtype=np.float64)
    checks = dict(type="header", seed=seed, protocol_sha256=FREEZE, clusters=n, deck_seed=design["deck_seed"],
                  early_sha256=identity[f"compact-25000000-{seed}"], late_sha256=identity[f"compact-100000000-{seed}"])
    with path.open("rb") as stream:
        header = json.loads(next(stream))
        require(all(header.get(k) == v for k,v in checks.items()), f"ledger identity mismatch in {path}")
        require(header["game"] == dict(players=8, stacks=[40000]*8,sb=100,bb=200,rake_bps=500,cap_bb=10,rake_preflop=False),
                "unexpected 200BB game")
        for start in range(0,n,256):
            stop = min(start + 256, n)
            rows = [json.loads(next(stream)) for _ in range(start,stop)]
            require(all(row["type"] == "cluster" and row["cluster"] == c for c,row in enumerate(rows,start)),
                    "missing, reordered or extra deal")
            output[start:stop] = cluster_values(rows)
        trailer = json.loads(next(stream))
        require(trailer["type"]=="summary" and trailer["illegal"]==trailer["settlement_errors"]==0 and
                trailer["complete_hands"]==n*32 and next(stream,None) is None, "invalid native completion")
    return output, trailer["support"]


def interval(x, primary=False):
    require(x.ndim==1 and len(x)>1, "at least two independent deals required")
    mean = float(x.mean())
    se = float(x.std(ddof=1)/np.sqrt(len(x)))
    data = {"bb100": mean, "paired95": [mean-1.96*se, mean+1.96*se], "se_bb100": se}
    if primary:
        data["simultaneous95"] = [mean - FAMILY_Z*se, mean + FAMILY_Z*se]
    return data


def summary(values):
    late, early, rake, late_one, early_seven, rake_late, early_one, late_seven, rake_early = values.T
    return {
        "four_four": dict(late=interval(late), early=interval(early), table_rake=interval(rake),
                          late_minus_early=interval(late-early, primary=True)),
        "one_seven": dict(late_singleton=interval(late_one), seven_early_each=interval(early_seven),
                          table_rake_late_singleton=interval(rake_late),
                          early_singleton=interval(early_one), seven_late_each=interval(late_seven),
                          table_rake_early_singleton=interval(rake_early),
                          late_singleton_minus_seven_early=interval(late_one-early_seven),
                          early_singleton_minus_seven_late=interval(early_one-late_seven),
                          reciprocal_singleton_delta=interval(late_one-early_one, primary=True))
    }


def verdict(cis, seed_points):
    signs = [1 if low > 0 else -1 if high < 0 else 0 for low,high in cis]
    if signs[0]*signs[1] == -1:
        return "FORMAT_DEPENDENT"
    if signs == [1,1] and all(sum(p>0 for p in points)>=2 for points in seed_points):
        return "LATE_WINS_BOTH"
    if signs == [-1,-1] and all(sum(p<0 for p in points)>=2 for points in seed_points):
        return "EARLY_WINS_BOTH"
    return "INCONCLUSIVE"


def score(root):
    rules = HERE / "protocol.json"
    require(digest(rules)==FREEZE, "protocol changed")
    protocol = json.loads(rules.read_bytes())
    require(digest(SOURCE)==protocol["source_protocol_sha256"], "training policy binding changed")
    identity = json.loads(SOURCE.read_bytes())["models"]
    receipt_file = root/"judge-complete.json"
    receipt = json.loads(receipt_file.read_bytes())
    require(receipt["accepted"] and receipt["protocol_sha256"]==FREEZE and
            set(receipt["raw_sha256"])=={f"seed-{s}" for s in SEEDS}, "incomplete judge receipt")
    design = protocol["evaluation"]
    by_seed, sources = {}, {}
    total = np.zeros((design["clusters"],9), dtype=np.float64)
    for seed in SEEDS:
        name = f"seed-{seed}"
        path = root/"raw"/(name+".jsonl")
        require(digest(path)==receipt["raw_sha256"][name], "ledger checksum mismatch")
        rows, sources[seed] = load_seed(path,design,seed,identity)
        total += rows
        by_seed[seed] = summary(rows)
    overall = summary(total/len(SEEDS))
    contrasts = [("four_four","late_minus_early"),("one_seven","reciprocal_singleton_delta")]
    cis = [overall[f][k]["simultaneous95"] for f,k in contrasts]
    points = [[by_seed[s][f][k]["bb100"] for s in SEEDS] for f,k in contrasts]
    return dict(protocol_sha256=FREEZE, judge_sha256=receipt["exe_sha256"],receipt_sha256=digest(receipt_file),
                raw_sha256=receipt["raw_sha256"], independent_deal_clusters=design["clusters"],
                complete_table_hands=32*len(SEEDS)*design["clusters"],
                total_seat_outcomes=8*32*len(SEEDS)*design["clusters"], illegal=0, settlement_errors=0,
                units="Net BB/100 per seat; table rake in BB per 100 complete table hands. 1 BB = 200 ticks.",
                by_seed=by_seed, overall=overall, verdict=verdict(cis,points), support=sources)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=HERE/"result.json")
    args = parser.parse_args()
    result = score(args.data)
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output.exists():
        require(args.output.read_text(encoding="utf-8")==encoded, "existing score differs")
    else:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(encoded)
    print(result["verdict"],flush=True)
