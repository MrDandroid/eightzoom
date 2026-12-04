"""Score the turn intervention with the frozen river experiment's independent paired estimators."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "zoom8-mixed-v3-river-search-5s-v1/score.py"
spec = importlib.util.spec_from_file_location("archived_river_score", OLD)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
SEEDS, SOURCES = base.SEEDS, base.SOURCES
require, rows = base.require, base.rows


def verify_rivers(files):
    source_counts = {source: Counter() for source in SOURCES}
    totals = Counter()
    maxima = Counter()
    for path in files:
        summary = json.loads(path.with_name("summary.json").read_bytes())
        per_seed = Counter()
        peak = Counter()
        for row in rows(path):
            item = {}
            for arm in ("a", "b"):
                count = row[f"{arm}_river_count"]
                switches = row[f"{arm}_river_switch"]
                timeouts = row[f"{arm}_river_timeout"]
                duration = row[f"{arm}_river_max_us"]
                require(type(count) is int and type(switches) is int and 0 <= switches <= count,
                        "invalid count of executed river searches or switches")
                require(type(timeouts) is int and 0 <= timeouts <= count and type(duration) is int and duration >= 0,
                        "invalid per-hand river timing")
                require(count > 0 or duration == 0, "timing for an ineligible river")
                item[f"{arm}_river_calls"] = count
                item[f"{arm}_river_switched"] = switches
                item[f"{arm}_river_hands"] = int(count > 0)
                item[f"{arm}_river_timeout"] = timeouts
                peak[arm] = max(peak[arm], duration)
            if not row["triggered"]:
                require(all(item["a_"+name] == item["b_"+name] for name in
                            ("river_calls", "river_switched","river_hands")), "untriggered river arms differ")
            per_seed.update(item)
            source_counts[row["source"]].update(item)
        for arm in ("a", "b"):
            key = f"{arm}_river_calls"
            require(summary[key] == per_seed[key], f"river hand/summary mismatch {path}: {key}")
            timeout = summary[f"{arm}_river_timeout"]
            maximum = summary[f"{arm}_river_max_us"]
            require(summary[f"{arm}_river_switch"] == per_seed[f"{arm}_river_switched"], "river switch totals differ")
            require(timeout == per_seed[f"{arm}_river_timeout"] and maximum == peak[arm], "river timing totals differ")
            maxima[f"{arm}_river_max_us"] = max(maxima[f"{arm}_river_max_us"],maximum)
        totals.update(per_seed)
    return dict(total={**totals, **maxima}, by_source=source_counts)


def compare_archived_control(files, archive):
    """The previous binary's B arm is exactly the present A arm, including river decisions."""
    require(archive.is_dir(), "missing archived river binary evaluation")
    keys = ("seed","source","cluster","hero")
    expected = {}
    coverage = set()
    for seed in SEEDS:
        directory = archive / f"seed-{seed}"
        switches = Counter()
        for row in rows(directory/"decisions.jsonl"):
            switches[tuple(row[k] for k in keys)] += row["chosen"] != row["direct"]
        for row in rows(directory/"hands.jsonl"):
            key = tuple(row[k] for k in keys)
            require(key not in coverage and key[0] == seed, "duplicate row in archived control")
            coverage.add(key)
            expected[key] = (row["b_ticks"],row["b_rake_ticks"],row["b_count"],switches.pop(key,0),row["b_support"])
        require(not switches, "unmatched archived river decision")
    require(coverage, "empty archived control")
    for path in files:
        for row in rows(path):
            key = tuple(row[k] for k in keys)
            if key not in coverage:
                continue
            observed = (row["a_ticks"],row["a_rake_ticks"],row["a_river_count"],row["a_river_switch"],row["a_support"])
            require(key in expected and observed == expected.pop(key), f"archived river intervention differs {key}")
    require(not expected, "unmatched archived control rows")
    return dict(complete_paired_hands=len(coverage), matched=["hero net","rake","river searches","river switches","four-street V3 support"])


def score(root, n, start=0, archive=None):
    a,b,trigger,first,sums,summaries,raw,files = base.load_ledgers(root, start, n)
    d = base.decisions(files, start, n, first, a, b)
    maximum = d["search_e2e_us"].get("maximum",0)
    d["deadline_breaches"] = (0 if maximum <= 10_000_000 else
                              sum(row["elapsed_us"] > 10_000_000 for p in files for row in rows(p.with_name("decisions.jsonl"))))
    rivers = verify_rivers(files)
    rc = rivers["total"]
    overall = base.matched(a,b)
    sources = {s:base.matched(a[:,:,i],b[:,:,i]) for i,s in enumerate(SOURCES)}
    seeds = {s:base.matched(a[:,i],b[:,i]) for i,s in enumerate(SEEDS)}
    rates = {s:base.interval(100*trigger[:,:,i].mean(axis=(1,2))) for i,s in enumerate(SOURCES)}
    gain = overall["gain_bb100"]
    lag = sources[SOURCES[-1]]["gain_bb100"]
    rules = dict(point_at_least_3=gain["estimate"] >= base.PRAGMATIC_GAIN, lower_above_zero=gain["ci95"][0] > 0,
                 lag_lower_at_least_minus15=lag["ci95"][0] >= -15,
                 cvar10_within_2bb=overall["cvar10_gain_bb"] >= -2, worst_hand_within_25bb=overall["worst_hand_gain_bb"] >= -25,
                 turn_10s=bool(first) and d["deadline_breaches"] == 0,
                 both_rivers_5s=all(rc[f"{s}_river_calls"] > 0 and rc[f"{s}_river_max_us"] <= 5_000_000 for s in ("a","b")),
                 legal_and_settled=all(row["illegal"] == row["settlement_errors"] == 0 for row in summaries))
    return dict(deal_clusters=n,whole_hand_pairs=a.size,trigger_hands=int(trigger.sum()),trigger_per_100=base.interval(100*trigger.mean(axis=(1,2,3))),
                triggers_by_source_per_100=rates, first_support=dict(Counter(first.values())),
                first_support_outcomes=base.first_support_outcomes(a,b,first), decisions=d,river_search=rivers,
                archived_direct_check=compare_archived_control(files,archive) if archive else None,
                overall=overall,by_source=sources,by_model_seed=seeds, ledger_ticks=dict(sums),
                gates=rules,observed_all_gates=all(rules.values()),judge_summaries=summaries,
                power=base.power_plan(gain["sd"],lag["sd"],n),raw=raw,archived_scorer_sha256=base.digest(OLD))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("--clusters",type=int,required=True)
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--legacy-dir",type=Path)
    p.add_argument("--output",type=Path)
    args = p.parse_args()
    report = score(args.raw,args.clusters,args.start,args.legacy_dir)
    text = json.dumps(report,indent=2,allow_nan=False)+"\n"
    if args.output:
        with args.output.open("x",encoding="utf8",newline="\n") as stream:
            stream.write(text)
    else:
        print(text,end="")
