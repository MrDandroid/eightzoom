"""Independently verify the paired mixed-stack ledger. Each deal is one sampling unit."""
import argparse
from collections import Counter
import hashlib
import json
from math import ceil, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np


SEEDS = (11, 22, 33)
SOURCES = ("rank_price_tree", "categorical_spend_budget", "synthetic_stochastic_lag")
BB_TICKS = 200
Z = NormalDist().inv_cdf(0.975)
Z80 = NormalDist().inv_cdf(0.80)
PRAGMATIC_GAIN = 3


def require(condition, message):
    if not condition:
        raise ValueError(message)


def interval(values):
    x = np.asarray(values, dtype=float)
    require(x.ndim == 1 and len(x) >= 2 and np.isfinite(x).all(), "invalid independent clusters")
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    radius = Z * sd / sqrt(len(x))
    return dict(estimate=mean, ci95=[mean - radius, mean + radius], sd=sd, clusters=len(x))


def tail(data):
    """Marginal expected shortfall with exact 10% mass; influence kept grouped by deal."""
    flat = data.ravel().copy()
    mass = len(flat) / 10
    k = int(mass)
    flat.partition(k)
    q = float(flat[k])
    lower_sum = float(flat[:k].sum())
    mean = (lower_sum + (mass - k) * q) / mass
    worst10 = (lower_sum + (ceil(mass) - k) * q) / ceil(mass)
    influence = 10 * np.minimum(data, q).reshape(len(data), -1).mean(axis=1)
    return dict(cvar10_bb=mean, worst10_mean_bb=worst10, worst_bb=float(flat.min())), influence


def matched(a, b):
    x = a.reshape(len(a), -1).astype(float) / BB_TICKS
    y = b.reshape(len(b), -1).astype(float) / BB_TICKS
    ta, ai = tail(x)
    tb, bi = tail(y)
    delta = tb["cvar10_bb"] - ta["cvar10_bb"]
    half = Z * float((bi - ai).std(ddof=1)) / sqrt(len(x))
    return dict(direct_bb100=interval(100*x.mean(axis=1)),
                search_bb100=interval(100*y.mean(axis=1)),
                gain_bb100=interval(100*(y - x).mean(axis=1)),
                direct_tail=ta, search_tail=tb, cvar10_gain_bb=delta,
                cvar10_gain_ci95_bb=[delta - half, delta + half],
                worst_hand_gain_bb=tb["worst_bb"] - ta["worst_bb"])


def rows(path):
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            try:
                yield json.loads(line)
            except ValueError as e:
                raise ValueError(f"{path}:{number}: invalid JSON") from e


def coordinate(row, start, n):
    c = row["cluster"] - start
    h = row["hero"]
    require(type(c) is int and 0 <= c < n and type(h) is int and 0 <= h < 8,
            f"out-of-schedule cluster or hero {c+start}/{h}")
    return c, SEEDS.index(row["seed"]), SOURCES.index(row["source"]), h


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def distribution(values):
    if not values:
        return dict(count=0)
    x = np.asarray(values, dtype=float)
    require(np.isfinite(x).all() and x.min() >= 0, "invalid timing or sample metric")
    p50, p95, p99 = np.quantile(x, [.50, .95, .99], method="inverted_cdf")
    return dict(count=len(x), p50=float(p50), p95=float(p95), p99=float(p99), maximum=float(x.max()))


def power_plan(gain_sd, lag_sd, n):
    """Normal planning approximation; scales measure BB/100 per independent deck."""
    sd, ls = 1.25 * gain_sd, 1.25 * lag_sd
    positive = ceil(((Z+Z80)*sd/PRAGMATIC_GAIN)**2)
    both_at_six = ceil(max(((Z+Z80)*sd/6)**2, (Z80*sd/(6-PRAGMATIC_GAIN))**2))
    lag = ceil(((Z+Z80)*ls/15)**2)
    planned = max(1024, positive, both_at_six, lag)
    se = sd / sqrt(planned)
    def pass_probability(effect):
        if se == 0:
            return None
        boundary = max(PRAGMATIC_GAIN, Z*se)
        return NormalDist().cdf((effect - boundary)/se)
    return dict(dev_clusters=n, padded_main_sd=sd, padded_lag_sd=ls,
                n_detect_true_3_against_zero=positive, n_pass_compound_at_true_6=both_at_six,
                n_lag_lower_above_minus15_at_true_zero=lag, recommended_clusters=planned,
                planned_main_pass_probability_at_true_3=pass_probability(3),
                planned_main_pass_probability_at_true_6=pass_probability(6),
                note="Normal approximations for marginal tests only, conditional on pilot variance; no joint power guarantee.")


def load_ledgers(root, start, n):
    files = sorted(root.rglob("hands.jsonl"))
    require(files and n >= 2, "missing hands.jsonl or too few deals")
    shape = (n, len(SEEDS), len(SOURCES), 8)
    seen = np.zeros(shape, dtype=bool)
    trigger = np.zeros(shape, dtype=bool)
    a = np.empty(shape, dtype=np.int32)
    b = np.empty(shape, dtype=np.int32)
    first = {}
    sums = Counter()
    manifests = []
    all_summaries = []
    for path in files:
        num = 0
        for row in rows(path):
            key = coordinate(row, start, n)
            require(not seen[key], f"duplicate hand {key}")
            seen[key] = True
            for name in ("a_ticks","b_ticks"):
                require(type(row[name]) is int and -60000 <= row[name] <= 420000, "invalid Hero net ticks")
            for name in ("a_rake_ticks","b_rake_ticks"):
                require(type(row[name]) is int and 0 <= row[name] <= 10*BB_TICKS, "invalid rake")
                sums[name] += row[name]
            a[key], b[key] = row["a_ticks"], row["b_ticks"]
            triggered = row["triggered"]
            require(type(triggered) is bool, "bad trigger flag")
            trigger[key] = triggered
            if triggered:
                require(row["first_source"] in {"HIT","EMPTY","MISSING"}, "invalid first support tag")
                first[key] = row["first_source"]
            else:
                require(row["first_source"] is None and row["a_ticks"] == row["b_ticks"] and
                        row["a_rake_ticks"] == row["b_rake_ticks"], f"untriggered arms differ {key}")
            num += 1
        summary_path = path.with_name("summary.json")
        summary = json.loads(summary_path.read_bytes())
        require(summary["hands"] == num and summary["illegal"] == 0 and summary["settlement_errors"] == 0,
                f"incomplete or invalid judge ledger {summary_path}")
        all_summaries.append(summary)
        for p in (path, summary_path, path.with_name("decisions.jsonl")):
            manifests.append(dict(path=p.relative_to(root).as_posix(), sha256=digest(p), bytes=p.stat().st_size))
    require(seen.all(), f"missing paired rotations: {int((~seen).sum())}")
    return a, b, trigger, first, sums, all_summaries, manifests, files


def decisions(files, start, n, first, a, b):
    ordinals = {}
    changed_hands = set()
    status, support, actions, first_actions = Counter(), Counter(), Counter(), Counter()
    elapsed, direct_elapsed, pairs, ess = [], [], [], []
    first_support = {}
    for path in files:
        for row in rows(path.with_name("decisions.jsonl")):
            key = coordinate(row, start, n)
            require(key in first, f"decision on non-triggered hand {key}")
            ordinal = row["ordinal"]
            visited = ordinals.setdefault(key, set())
            require(type(ordinal) is int and ordinal >= 0 and ordinal not in visited, f"duplicate/bad ordinal {key}")
            visited.add(ordinal)
            if key not in first_support or ordinal < first_support[key][0]:
                first_support[key] = (ordinal, row["base_source"], str(row["direct"]), str(row["chosen"]))
            require(row["base_source"] in {"HIT","EMPTY","MISSING"}, "bad decision support")
            status[row["status"]] += 1
            support[row["base_source"]] += 1
            menu = row["menu"]
            require(all(type(row[x]) is int and 0 <= row[x] < len(menu) for x in ("direct", "chosen")),
                    f"action outside the legal menu {key}")
            choice = f"{row['direct']} -> {row['chosen']}"
            actions[choice] += 1
            if row["direct"] != row["chosen"]:
                changed_hands.add(key)
            elapsed.append(row["elapsed_us"])
            direct_elapsed.append(row["direct_elapsed_us"])
            pairs.append(row["pairs"])
            if row.get("ess") is not None:
                ess.append(row["ess"])
    require(first.keys() == ordinals.keys(), "per-hand trigger ledger and decision ledger differ")
    for key, tag in first.items():
        _, found, direct, chosen = first_support[key]
        require(found == tag, f"first support mismatch {key}")
        require(key in changed_hands or a[key] == b[key], f"outcome changed with no action change {key}")
        first_actions[f"{direct} -> {chosen}"] += 1
    return dict(status=dict(status), support=dict(support), action_comparisons=dict(actions),
                first_action_comparisons=dict(first_actions), changed_hands=len(changed_hands),
                search_e2e_us=distribution(elapsed), direct_e2e_us=distribution(direct_elapsed),
                deadline_breaches=sum(v > 5_000_000 for v in elapsed),
                pairs=distribution(pairs), effective_samples=distribution(ess))


def first_support_outcomes(a, b, first):
    tags = ("HIT","EMPTY","MISSING")
    n, size = len(a), a[0].size
    ticks = np.zeros((len(tags), n, 2), dtype=np.int64)
    counts = np.zeros((len(tags), n), dtype=np.int64)
    for key, tag in first.items():
        slot, c = tags.index(tag), key[0]
        counts[slot,c] += 1
        ticks[slot,c] += [a[key], b[key]]
    report = {}
    for j, tag in enumerate(tags):
        freq = counts[j].sum()
        x, y = ticks[j].sum(axis=0) * (100.0 / BB_TICKS)
        report[tag] = dict(hands=int(freq),
                           direct_conditional_bb100=float(x/freq) if freq else None,
                           search_conditional_bb100=float(y/freq) if freq else None,
                           contribution_to_overall_gain_bb100=interval((ticks[j,:,1]-ticks[j,:,0])*(100.0/(BB_TICKS*size))))
    return report


def compare_archived_control(files, archive):
    """Direct arm vs already released binary: rotated focal net/rake and four-street support."""
    expected, coverage, identity = {}, {}, {}
    for seed in SEEDS:
        path = archive / f"seed-{seed}.jsonl"
        for row in rows(path):
            kind = row["type"]
            if kind == "header":
                identity[seed] = row
            elif kind == "cluster":
                c, f = row["cluster"], row["field"]
                sk = (c, seed, SOURCES[f])
                require(sk not in coverage, "duplicate archived block")
                coverage[sk] = np.asarray(row["support"])
                for h in range(8):
                    expected[(*sk,h)] = (row["net"][h],row["rake"][h])
            elif kind == "summary":
                require(row["illegal"] == row["settlement_errors"] == 0, "failed archived reference")
        require(sum(key[1] == seed for key in expected) == identity[seed]["deals"]*24,
                f"missing archived cluster, seed {seed}")
    count = len(expected)
    for path in files:
        ident = json.loads(path.with_name("summary.json").read_bytes())
        hdr = identity[ident["seed"]]
        require(all(hdr[k] == ident[k] for k in ("model_sha256","schedule_sha256")),
                "reference model or schedule identity differs")
        for r in rows(path):
            sk = (r["cluster"], r["seed"], r["source"])
            if sk not in coverage:
                continue
            key = (*sk, r["hero"])
            require(expected.pop(key) == (r["a_ticks"], r["a_rake_ticks"]), f"archived direct outcome differs {key}")
            coverage[sk] -= np.asarray(r["a_support"])
    require(not expected and all(np.all(v == 0) for v in coverage.values()), "reference comparison incomplete or support differs")
    return dict(whole_hand_payoff_and_rake_pairs=count, exact_support_blocks=len(coverage),
                archive_receipts={s:digest(archive/f"seed-{s}.jsonl") for s in SEEDS})


def score(root, n, start=0, archive=None):
    a, b, trig, first, sums, summaries, manifests, files = load_ledgers(root, start, n)
    d = decisions(files, start, n, first, a, b)
    overall = matched(a, b)
    sources = {s: matched(a[:,:,i], b[:,:,i]) for i,s in enumerate(SOURCES)}
    seeds = {s: matched(a[:,i], b[:,i]) for i,s in enumerate(SEEDS)}
    trigger_rates = {s: interval(100*trig[:,:,i].mean(axis=(1,2))) for i,s in enumerate(SOURCES)}
    lag_lower = sources[SOURCES[-1]]["gain_bb100"]["ci95"][0]
    gain = overall["gain_bb100"]
    rules = dict(point_at_least_3=gain["estimate"] >= PRAGMATIC_GAIN, lower_above_zero=gain["ci95"][0] > 0,
                 lag_lower_at_least_minus15=lag_lower >= -15, cvar10_within_2bb=overall["cvar10_gain_bb"] >= -2,
                 worst_hand_within_25bb=overall["worst_hand_gain_bb"] >= -25,
                 e2e_at_most_5s=d["deadline_breaches"] == 0 and len(first)>0)
    return dict(deal_clusters=n, whole_hand_pairs=a.size, trigger_hands=int(trig.sum()),
                trigger_per_100=interval(100*trig.mean(axis=(1,2,3))), triggers_by_source_per_100=trigger_rates,
                first_support=dict(Counter(first.values())), first_support_outcomes=first_support_outcomes(a,b,first),
                decisions=d, overall=overall, archived_direct_check=compare_archived_control(files,archive) if archive else None,
                by_source=sources, by_model_seed=seeds, ledger_ticks=dict(sums),
                gates=rules, observed_all_gates=all(rules.values()), judge_summaries=summaries,
                power=power_plan(gain["sd"], sources[SOURCES[-1]]["gain_bb100"]["sd"], n),
                raw=manifests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--clusters", required=True, type=int)
    parser.add_argument("--start", default=0, type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--legacy-dir", type=Path, help="archive's independent direct-arm development replay")
    args = parser.parse_args()
    result = score(args.raw, args.clusters, args.start, args.legacy_dir)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf8") as stream:
            stream.write(payload)
    else:
        print(payload, end="")
