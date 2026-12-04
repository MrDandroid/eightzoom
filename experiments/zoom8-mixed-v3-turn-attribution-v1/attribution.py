"""Reconcile the frozen hand ledger and compare first-switch conditional forecasts to realized payouts."""
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path
from statistics import NormalDist, stdev
import hashlib
import json

HERE = Path(__file__).resolve().parent
DATA = HERE.parent/"generated"/HERE.name
ORIGINAL = HERE.parent/"generated/zoom8-mixed-v3-turn-search-10s-v1"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def rows(path):
    with path.open("rb") as stream:
        for line in stream:
            yield json.loads(line)


def paired(values, seats):
    n = len(values)
    scale = 100/seats
    point = sum(values) * scale / n
    half = NormalDist().inv_cdf(.975) * stdev(values) * scale / sqrt(n)
    return dict(estimate=point,ci95=[point-half,point+half])


def estimate(switched, clusters, hands_per_cluster):
    actual, residual = [0.]*clusters, [0.]*clusters
    smaller, forecasts = 0., [0.,0.]
    for d in switched:
        if not d["is_first_divergence"]:
            raise ValueError("only one first change may receive each hand's payout")
        c = d["cluster"]
        gain = (d["b_ticks"]-d["a_ticks"])/200
        low = min(d["model_gain_bb"])
        smaller += low
        for m in (0,1):
            forecasts[m] += d["model_gain_bb"][m]
        actual[c] += gain
        residual[c] += low-gain
    n = len(switched)
    return dict(switched_hands=n, full_field_contribution_bb100=paired(actual,hands_per_cluster),
                realized_bb_per_changed_hand=sum(actual)/n if n else None,
                forecasts_bb_per_changed_hand=[f/n for f in forecasts] if n else None,
                smaller_forecast_bb_per_changed_hand=smaller/n if n else None,
                forecast_minus_realized_bb100=paired(residual,hands_per_cluster))


def report():
    exact = read(ORIGINAL/"confirm-score.json")
    registered = read(HERE.parent/"zoom8-mixed-v3-turn-search-10s-v1/result.json")
    if digest(ORIGINAL/"confirm-score.json")!=registered["formal_score_sha256"]:
        raise ValueError("formal score changed")
    for f in exact["raw"]:
        if digest(ORIGINAL/"confirm-runs"/f["path"])!=f["sha256"]:
            raise ValueError("original ledger changed")
    first = list(rows(DATA/"first-divergence.jsonl"))
    ids = {(d["seed"],d["cluster"],d["source"],d["hero"]) for d in first}
    if len(first)!=len(ids) or len(first)!=exact["decisions"]["changed_hands"]:
        raise ValueError("incorrect first-switch population")
    n = exact["deal_clusters"]
    fields = {}
    for source,core in exact["by_source"].items():
        changed = [r for r in first if r["source"]==source]
        all_changes = estimate(changed,n,24)
        groups = defaultdict(list)
        sizes = defaultdict(list)
        for r in changed:
            tag = r["direct_action"]+"->"+r["search_action"]
            groups[tag].append(r)
            if tag=="CHECK->BET":
                sizes[r["search_size"]].append(r)
        by_action = {k:estimate(v,n,24) for k,v in sorted(groups.items())}
        if abs(sum(d["full_field_contribution_bb100"]["estimate"] for d in by_action.values()) -
               core["gain_bb100"]["estimate"])>1e-10:
            raise ValueError("attributed groups do not reconstruct the original net")
        fields[source] = dict(all_first_changes=all_changes, by_action=by_action,
                              check_to_bet_by_size={k:estimate(v,n,24) for k,v in sorted(sizes.items())})
    out = dict(scope="Post-hoc analysis of frozen confirm run; no new evidence about out-of-sample strategy quality.",
               interpretation="Paired cluster intervals for realized complete-hand contributions and forecast minus realized are descriptive. Internal forecasts condition on selection and on assumed ranges, response policies and V3 continuations; actual river search runs in both arms. Whole-hand attribution groups downstream choices with the first divergence.",
               original_score_sha256=registered["formal_score_sha256"], clusters=n,
               total_complete_pairs=exact["whole_hand_pairs"],total_changed_nodes=exact["decisions"]["status"]["ROBUST_SWITCH"],
               total_first_changed_hands=len(first),by_source=fields)
    path = DATA/"attribution.json"
    path.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n",encoding="utf8",newline="\n")
    for f,g in fields.items():
        print(f, g["all_first_changes"],g["by_action"].get("CHECK->BET"))


if __name__=="__main__":
    report()
