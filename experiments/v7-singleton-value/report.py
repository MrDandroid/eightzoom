"""Summarize paired matches; the independent sampling unit is a deck, shared across fields."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

STREETS = ("preflop", "flop", "turn", "river")
COUNTS = ("decisions", "once", "repeat", "missing", "once_changed_counter", "once_nonuniform",
          "once_action_changed", "once_raw_nonuniform", "once_raw_action_changed", "hands_decision", "hands_once")
Z95 = 1.95996398454


def ratio(n, d):
    if d.sum() == 0:
        return {"count": int(n.sum()), "denom": 0, "percent": None}
    r = float(n.sum() / d.sum())
    se = float((n - r * d).std(ddof=1) / (math.sqrt(len(n)) * d.mean()))
    return {"count": int(n.sum()), "denom": int(d.sum()), "percent": 100 * r,
            "ci95_percent": [100 * max(0.0, r - Z95 * se), 100 * min(1.0, r + Z95 * se)]}


def paired(samples):
    center = float(samples.mean())
    margin = float(Z95 * samples.std(ddof=1) / math.sqrt(len(samples)))
    return {"mean": center, "ci95": [center - margin, center + margin]}


def tail(x):
    data = np.sort(x.ravel())
    k, rem = divmod(len(data), 10)
    return float((data[:k].sum() + rem / 10 * data[k]) / (len(data) / 10))


def analyze(path, protocol, mode):
    fields = protocol["fields"]
    n = protocol["clusters"]
    f = len(fields)
    counts = {k: np.zeros((n, f, 4), dtype=np.int64) for k in COUNTS}
    hands = {k: np.zeros((n, f), dtype=np.int64) for k in ("hands_postflop", "hands_once_postflop")}
    pay = {k: np.zeros((n, f, 8), dtype=np.int64) for k in ("full", "masked")}
    done = np.zeros((n, f), dtype=bool)
    distinct = {}
    summary = None
    digest = hashlib.sha256()
    with path.open("rb") as log:
        for i, line in enumerate(log):
            digest.update(line)
            x = json.loads(line)
            if i == 0:
                assert x["type"] == "protocol" and x["mode"] == mode and x["fields"] == fields
                assert x["deck_seed"] == protocol["matched_deal_seed"] and x["clusters"] == n
                assert x["iteration"] == protocol["checkpoint"] and x["training_iterations"] == 0
                continue
            if x["type"] == "summary":
                assert not summary
                summary = x
                continue
            if x["type"] == "distinct":
                assert x["field"] in fields and x["field"] not in distinct
                distinct[x["field"]] = x["distinct_singletons_by_street"]
                continue
            assert x["type"] == "cluster"
            c, j = x["cluster"], fields.index(x["field"])
            assert 0 <= c < n and not done[c, j]
            done[c, j] = True
            for arm in ("full", "masked"):
                assert len(x[arm + "_ticks"]) == len(x[arm + "_rake_ticks"]) == 8
                assert all(0 <= v <= 5 * protocol["bb_ticks"] for v in x[arm + "_rake_ticks"])
                for s in range(4):
                    a = x[arm]
                    assert a["decisions"][s] == a["once"][s] + a["missing"][s] + a["repeat"][s]
                    assert 0 <= a["hands_once"][s] <= a["hands_decision"][s] <= 8
                assert a["hands_once_postflop"] <= a["hands_postflop"] <= 8
                pay[arm][c, j] = x[arm + "_ticks"]
            if mode == "published":
                assert x["full_ticks"] == x["masked_ticks"] and x["full_rake_ticks"] == x["masked_rake_ticks"]
                assert x["full"] == x["masked"]
            for k in counts:
                counts[k][c, j] = x["full"][k]
            for k in hands:
                hands[k][c, j] = x["full"][k]
    assert done.all() and set(distinct) == set(fields)
    assert summary and summary["hands_per_arm"] == n * f * 8
    assert summary["training_iterations"] == summary["illegal_actions"] == summary["settlement_errors"] == 0
    distinct["all"] = summary["distinct_singletons_by_street"]
    group = {}
    for name, sel in [(name, [i]) for i, name in enumerate(fields)] + [("all", list(range(f)))]:
        st = {k: v[:, sel, :].sum(axis=1) for k, v in counts.items()}
        h = {k: v[:, sel].sum(axis=1) for k, v in hands.items()}
        dealt = np.full(n, 8 * len(sel))
        p, m = [pay[k][:, sel, :] / protocol["bb_ticks"] for k in ("full", "masked")]
        diff = (p - m).mean(axis=(1, 2)) * 100
        def reach(which):
            tot = {k: v[:, which].sum(axis=1) for k, v in st.items()}
            return {"once_per_decision": ratio(tot["once"], tot["decisions"]),
                    "missing_per_decision": ratio(tot["missing"], tot["decisions"]),
                    "repeat_per_decision": ratio(tot["repeat"], tot["decisions"]),
                    "counter_changed_per_once": ratio(tot["once_changed_counter"], tot["once"]),
                    "nonuniform_per_once": ratio(tot["once_nonuniform"], tot["once"]),
                    "action_changed_per_decision": ratio(tot["once_action_changed"], tot["decisions"]),
                    "different_raw_action_among_singleton_visits": ratio(tot["once_raw_action_changed"], tot["once"])}
        streets = {s: reach([j]) for j, s in enumerate(STREETS) if j > 0}
        group[name] = {"distinct_singletons_by_street": distinct[name], "streets": streets,
                       "all_postflop": reach([1, 2, 3]),
                       "hands_once_per_dealt": ratio(h["hands_once_postflop"], dealt),
                       "hands_once_per_postflop_hand": ratio(h["hands_once_postflop"], h["hands_postflop"]),
                       "full_net_bb100": float(p.mean() * 100), "masked_net_bb100": float(m.mean() * 100),
                       "keep_minus_mask_bb100": paired(diff), "different_outcome_hands": int((p != m).sum()),
                       "full_cvar10_bb_per_hand": tail(p), "masked_cvar10_bb_per_hand": tail(m),
                       "tail_difference_bb_per_hand": tail(p) - tail(m)}
    return {"mode": mode, "deck_clusters": n, "hands_per_arm": summary["hands_per_arm"], "fields": group,
            "illegal_actions": 0, "settlement_errors": 0, "raw_log_sha256": digest.hexdigest()}


def main(path):
    proto = json.loads((path / "protocol.json").read_bytes())
    stock = json.loads((path / "stock.json").read_bytes())
    revisit = json.loads((path / "revisits.json").read_bytes())
    assert stock["checkpoint_sha256"] == revisit["end_checkpoint"] == proto["source_sha256"]
    groups = [stock["postflop_groups"][k] for k in ("once_never_updated", "once_updated")]
    record_count = sum(g["rows"] for g in groups)
    assert record_count == sum(v["once"] for v in stock["distinct_by_street"].values())
    data = {"checkpoint": proto["checkpoint"], "training_iterations": 0, "stored_singletons": record_count,
            "compact_row_payload_gib": sum(g["compact_index_bytes"] + g["arena_bytes"] for g in groups) / 2**30,
            "old_cohort": revisit}
    for mode in ("published", "current-regret"):
        data[mode] = analyze(path / (mode + ".jsonl"), proto, mode)
    with (path / "result.json").open("x", encoding="utf8") as out:
        json.dump(data, out, indent=2, allow_nan=False)
    for mode in ("published", "current-regret"):
        for name, r in data[mode]["fields"].items():
            print(mode, name, r["all_postflop"]["once_per_decision"], r["hands_once_per_dealt"],
                  r["keep_minus_mask_bb100"], r["tail_difference_bb_per_hand"], r["distinct_singletons_by_street"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
