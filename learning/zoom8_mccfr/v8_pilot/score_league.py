"""Score fully paired V8 play by independent deck cluster, with no fitted parameters."""

import argparse
import hashlib
from io import StringIO
import json
from pathlib import Path

import numpy as np


COLUMNS = "cluster,field,seat,arm,bb,post,known,masked,miss,net,elapsed_ns"
COUNTERS = ("post", "known", "masked", "miss", "net")
DTYPE = np.dtype([(key, "u8" if key == "cluster" else "f8" if key == "bb" else "i8")
                  for key in COLUMNS.split(",")])
PAIRS = ((2, 1), (2, 0), (3, 0), (3, 2), (1, 0), (4, 0))
SEATS, FIELDS, ARMS = 8, 3, 5


def read_rows(stream, expected=None):
    """Reject any incomplete pairing. No averaging duplicate or missing cells."""
    if stream.readline().rstrip("\r\n") != COLUMNS:
        raise ValueError(f"expected {COLUMNS}")
    rows = np.loadtxt(stream, delimiter=",", comments=None, dtype=DTYPE, ndmin=1)
    n, left = divmod(len(rows), FIELDS * SEATS * ARMS)
    if left or n < 2 or (expected is not None and n != expected):
        raise ValueError(f"incomplete or unexpected number of clusters ({len(rows)} rows)")
    if not np.all(np.isfinite(rows["bb"])):
        raise ValueError("non-finite return")
    for key in (*COUNTERS, "elapsed_ns"):
        if np.any(rows[key] < 0):
            raise ValueError(f"negative {key}")
    if (np.any(rows["known"] > rows["post"]) or
            np.any(rows["miss"] != rows["post"] - rows["known"]) or
            np.any(rows["masked"] > rows["known"])):
        raise ValueError("invalid decision counts")
    # A one-dimensional sort of complete lexicographic keys also handles shuffled
    # output from parallel workers and arbitrary, non-contiguous deck IDs.
    order = np.lexsort((rows["arm"], rows["seat"], rows["field"], rows["cluster"]))
    rows = rows[order].reshape(n, FIELDS, SEATS, ARMS)
    ids = rows["cluster"][:, 0, 0, 0]
    if (np.any(ids[1:] <= ids[:-1]) or
            not np.all(rows["cluster"] == ids[:, None, None, None]) or
            not np.all(rows["field"] == np.arange(FIELDS)[:, None, None]) or
            not np.all(rows["seat"] == np.arange(SEATS)[:, None]) or
            not np.all(rows["arm"] == np.arange(ARMS))):
        raise ValueError("duplicate or missing (cluster, field, seat, arm)")
    if (np.any(rows["net"][..., :2]) or
            np.any(rows["net"][..., 2] != rows["masked"][..., 2]) or
            np.any(rows["net"][..., 3] != rows["masked"][..., 3] + rows["miss"][..., 3]) or
            np.any(rows["net"][..., 4] != rows["miss"][..., 4])):
        raise ValueError("network usage does not match routing")
    return rows


def tail_samples(returns):
    """Cluster-level lower-tail pseudo-outcomes. Their mean is exact empirical ES.

    With threshold q at the ceil(n/10)-th ordered value, each hand contributes
    q + 10 min(x - q, 0). This weights exactly 10% including a fractional tie.
    q is fitted independently in each arm, then retained across deck clusters.
    """
    x = returns.reshape(-1)
    k = (len(x) - 1) // 10
    q = float(np.partition(x, k)[k])
    scores = q + 10 * np.minimum(returns - q, 0.0).mean(axis=1)
    return scores, {"cut_bb": q, "below": int(np.sum(x < q)), "at_cut": int(np.sum(x == q))}


def interval(deltas):
    avg = float(np.mean(deltas))
    se = float(np.std(deltas, ddof=1) / np.sqrt(len(deltas)))
    return {"mean": avg, "se": se, "ci95": [avg - 1.95996398454 * se, avg + 1.95996398454 * se]}


def group_stats(rows):
    n = rows.shape[0]
    hands = rows.reshape(n, -1, ARMS)
    arms, net, tail = {}, {}, {}
    for i in range(ARMS):
        arm = hands[..., i]
        returns = np.ascontiguousarray(arm["bb"])
        net[i] = 100 * returns.mean(axis=1)
        tail[i], threshold = tail_samples(returns)
        times = arm["elapsed_ns"]
        timing = dict(zip(("p50", "p95", "p99"), np.percentile(times, [50, 95, 99]).tolist()))
        timing.update(mean=float(times.mean()), max=int(times.max()))
        arms[str(i)] = {
            "hands": int(arm.size), "net_bb100": float(net[i].mean()),
            "cvar10_bb": float(tail[i].mean()), "worst_hand_bb": float(returns.min()),
            "tail_threshold": threshold, "counts": {k: int(arm[k].sum()) for k in COUNTERS},
            "hands_masked": int(np.count_nonzero(arm["masked"])),
            "hands_missed": int(np.count_nonzero(arm["miss"])),
            "hands_network": int(np.count_nonzero(arm["net"])),
            "elapsed_ns": timing,
        }
    paired = {}
    for i, j in PAIRS:
        changed = hands["bb"][..., i] != hands["bb"][..., j]
        paired[f"{i}-{j}"] = {
            "net_bb100": interval(net[i] - net[j]),
            "cvar10_bb": interval(tail[i] - tail[j]),
            "hands_with_changed_returns": int(np.count_nonzero(changed)),
            "clusters_with_changed_returns": int(np.count_nonzero(changed.any(axis=1))),
        }
    return {"clusters": n, "arms": arms, "paired": paired}


def score(rows):
    return {
        "clusters": rows.shape[0], "total_rows": int(rows.size),
        "methods": {
            "pairing": "Matched deck clusters, pooled across all seats and fields before inference.",
            "cvar10_bb": "Worst 10% of hands in BB per hand, fractional ties. Higher is safer.",
            "ci95": ("Marginal two-sided normal intervals with paired deck-cluster standard errors. "
                     "Tail estimates use per-arm influence functions. Approximate near discontinuous "
                     "quantiles or with few changed clusters. No multiplicity correction."),
            "elapsed_ns": "Per-hand hero inference time, including hands with no postflop queries.",
        },
        "overall": group_stats(rows),
        "fields": {str(i): group_stats(rows[:, i]) for i in range(FIELDS)},
    }


def self_test():
    # Different cluster IDs that would collapse into one if parsed as float64.
    header = "cluster,field,seat,arm,bb,post,known,masked,miss,net,elapsed_ns\n"
    lines = []
    for c in range(3):
        for field in range(3):
            for seat in range(8):
                for a in range(5):
                    gain = [0, 0, c - 1, 0.25, -0.125][a]
                    bb = -seat + field / 10 + gain
                    miss = int(a != 4 or seat % 2 == 0)
                    net = [0, 0, 1, 2, miss][a]
                    lines.append(f"{2**63+c},{field},{seat},{a},{bb},{1+miss},1,1,{miss},{net},17\n")
    def check(data, n=3):
        return score(read_rows(StringIO(header + "".join(data)), n))
    result = check(lines[::-1])
    overall = result["overall"]
    assert result["clusters"] == 3
    assert overall["arms"]["0"]["hands"] == 72
    assert overall["arms"]["3"]["counts"]["net"] == 144
    assert overall["arms"]["4"]["counts"]["net"] == 36
    assert overall["arms"]["0"]["worst_hand_bb"] == -7.0
    np.testing.assert_allclose(overall["arms"]["0"]["net_bb100"], -340.0)
    # Exact lower tail of a tie across the fractional boundary.
    np.testing.assert_allclose(overall["arms"]["0"]["cvar10_bb"],
                               (-7 * 3 - 6.9 * 3 - 6.8 * 1.2) / 7.2)
    # Three independent observations, not 72.
    pair = overall["paired"]["2-1"]["net_bb100"]
    np.testing.assert_allclose(pair["mean"], 0, atol=1e-12)
    np.testing.assert_allclose(pair["se"], 100 / np.sqrt(3))
    for group in [overall, *result["fields"].values()]:
        np.testing.assert_allclose(group["paired"]["3-0"]["net_bb100"]["ci95"], [25, 25])
        np.testing.assert_allclose(group["paired"]["3-0"]["cvar10_bb"]["ci95"], [.25, .25])
        np.testing.assert_allclose(group["paired"]["4-0"]["net_bb100"]["ci95"], [-12.5, -12.5])
        np.testing.assert_allclose(group["paired"]["4-0"]["cvar10_bb"]["ci95"], [-.125, -.125])
        np.testing.assert_allclose(group["paired"]["1-0"]["net_bb100"]["ci95"], [0, 0])
        assert group["paired"]["1-0"]["hands_with_changed_returns"] == 0
    for n in (5, 10, 14, 32, 40, 51):
        values = np.random.default_rng(n).integers(-8, 8, size=n).astype(float)
        ordered = np.sort(values)
        whole, tenths = divmod(n, 10)
        exact = (10 * ordered[:whole].sum() + tenths * ordered[whole]) / n
        influence, _ = tail_samples(values.reshape(n, 1))
        np.testing.assert_allclose(influence.mean(), exact, atol=1e-12)
    for replacement in [lines[1], lines[0].replace(",0.0,", ",nan,", 1),
                        lines[0].replace(",0,0,0,", ",0,8,0,", 1),
                        lines[0].replace(",0,17\n", ",-1,17\n")]:
        assert replacement != lines[0]
        try:
            check([replacement] + lines[1:])
        except ValueError:
            continue
        raise AssertionError("accepted invalid row")
    for bad in [lines[1:], lines[:-120], lines[:120],
                lines[:4] + [lines[4].replace(",1,17\n", ",2,17\n")] + lines[5:]]:
        try:
            check(bad)
        except ValueError:
            continue
        raise AssertionError("accepted missing cells or clusters")
    print("PASS: paired clusters, fractional tail, confidence intervals, integrity checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outdir", nargs="?", type=Path)
    parser.add_argument("--expected-clusters", type=int)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.outdir is None:
        parser.error("pass OUTDIR or --self-test")
    else:
        source = args.outdir / "hands.csv"
        with source.open(encoding="utf-8-sig", newline="") as stream:
            report = score(read_rows(stream, args.expected_clusters))
        with source.open("rb") as raw:
            report["hands_sha256"] = hashlib.file_digest(raw, "sha256").hexdigest()
        output = args.outdir / "league.json"
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(output, report["clusters"], "clusters")
