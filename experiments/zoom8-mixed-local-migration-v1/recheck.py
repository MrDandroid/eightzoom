"""Second calculation of the decisive paired endpoints, directly from the original seat nets."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from judge import BASE, FIELDS, HERE, SEEDS, STRATA, check, publish, read, sha


def columns(table, n):
    data = np.empty((n, 3, 8), dtype=np.int32)
    with table.open("rb") as stream:
        header = json.loads(next(stream))
        check(header["arm"] == table.stem and header["deals"] == n, "wrong raw arm or deal count")
        for deal in range(n):
            for field in range(3):
                row = json.loads(next(stream))
                check(row["cluster"] == deal and row["field"] == field, "cluster alignment")
                data[deal, field] = row["net"]
        end = json.loads(next(stream))
        check(end["complete_hands"] == n*24 and end["illegal"] == end["settlement_errors"] == 0
              and next(stream, None) is None, "incomplete ledger")
    return data


def interval(cluster_rates):
    n = len(cluster_rates)
    average = math.fsum(cluster_rates) / n
    se = math.sqrt(math.fsum((x-average)**2 for x in cluster_rates) / (n*(n-1)))
    return average, [average-1.96*se, average+1.96*se]


def compare(measured, published):
    point, ci = interval(measured)
    check(abs(point - published["bb100"]) < 1e-9 and np.max(np.abs(np.asarray(ci)-published["ci95"])) < 1e-8,
          "independent score disagrees")
    return point


def tail(net):
    # Exact empirical ten percent with fractional mass at the cutoff.
    ordered = np.sort(net.ravel())
    whole, remainder = divmod(len(ordered), 10)
    total = ordered[:whole].sum(dtype=np.int64)*10 + remainder*int(ordered[whole])
    return float(total) / (len(ordered)*200)


def verify(base, scores):
    n = scores["independent_deals"]
    stages = {}
    for tag in ("short","early","late","v2"):
        cells = [columns(base / "confirm" / f"{tag}-{seed}.jsonl", n) for seed in SEEDS]
        stages[tag] = np.stack(cells, axis=1)
    tags = np.array([STRATA[i%4] for i in range(n)])
    summary = {}
    for tag, published in scores["results"].items():
        mask = tags == tag
        differences = {}
        for before, after, name in (("short","late","full_span"), ("early","late","second_increment"),
                                    ("short","early","first_increment"), ("v2","late","new_minus_old_at_equal_budget")):
            # One physical BB = 200 ticks, report 100 hands. Sum in integer ticks before division.
            delta = stages[after][mask] - stages[before][mask]
            grouped = delta.sum(axis=(1,2,3), dtype=np.int64) / (2*3*3*8)
            p = published["changes"][name]
            differences[name] = compare(grouped, p["gain"])
            for field, label in enumerate(FIELDS):
                compare(delta[:,:,field].sum(axis=(1,2), dtype=np.int64) / (2*3*8), p["fields"][label]["gain"])
        for stage, data in stages.items():
            actual = tail(data[mask])
            check(abs(actual-published["stages"][stage]["tail"]["cvar10_bb"]) < 1e-9,
                  "independent tail calculation disagrees")
        summary[tag] = differences
    return dict(accepted=True, table_hands_checked=n*24*12, deal_clusters=n,
                raw_stage_source_deltas_checked=48, cvar_checks=12, paired_bb100=summary,
                note="Independent of the original statistical scoring functions. Fold control and action replay are checked by judge_verify.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE)
    parser.add_argument("--result", type=Path, default=HERE/"result.json")
    parser.add_argument("--output", type=Path, default=HERE/"second-calculation.json")
    args = parser.parse_args()
    result = verify(args.data, read(args.result))
    result["result_sha256"] = sha(args.result)
    publish(args.output, result)
    print(result["accepted"], result["table_hands_checked"])
