"""Influence and between-field diagnostics on the original full-hand matched ledgers."""
import argparse
import hashlib
import json
from collections import Counter
from math import sqrt
from pathlib import Path
from statistics import NormalDist, stdev


FIELDS = ("rank_price_tree", "categorical_spend_budget", "synthetic_stochastic_lag")
SEEDS = (11, 22, 33)
N = 2809
TICKS_PER_BB = 200
Z95 = NormalDist().inv_cdf(.975)
HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "generated/zoom8-mixed-v3-turn-search-10s-v1"


def describe_clusters(signed_ticks, hands_per_cluster):
    n = len(signed_ticks)
    scale = 100 / (hands_per_cluster*TICKS_PER_BB)
    mean = sum(signed_ticks)*scale/n
    radius = Z95*stdev(signed_ticks)*scale/sqrt(n)
    ordered = sorted(range(n), key=lambda c: (-abs(signed_ticks[c]), c))
    drops = []
    for k in (1,5,10):
        if k >= n:
            continue
        used = ordered[:k]
        removed = sum(signed_ticks[c] for c in used)
        drops.append(dict(dropped=k, dropped_clusters=used,
                          signed_contribution_bb100=removed*scale/n,
                          remaining_gain_bb100=(sum(signed_ticks)-removed)*scale/(n-k)))
    return dict(gain_bb100=mean,ci95=[mean-radius,mean+radius],independent_clusters=n,
                total_hands=n*hands_per_cluster,
                positive_clusters=sum(x>0 for x in signed_ticks),negative_clusters=sum(x<0 for x in signed_ticks),
                nonzero_clusters=sum(x!=0 for x in signed_ticks),
                positive_cluster_contribution_bb100=sum(x for x in signed_ticks if x>0)*scale/n,
                negative_cluster_contribution_bb100=sum(x for x in signed_ticks if x<0)*scale/n,
                drop_largest_absolute=drops)


def cross_source(first, second, hands_per_source_cluster):
    differences = [x-y for x,y in zip(first,second,strict=True)]
    return describe_clusters(differences,hands_per_source_cluster)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def analyze(base):
    prior = json.loads((base/"confirm-score.json").read_bytes())
    original_registration = json.loads((HERE.parent/"zoom8-mixed-v3-turn-search-10s-v1/result.json").read_bytes())
    if digest(base/"confirm-score.json") != original_registration["formal_score_sha256"]:
        raise ValueError("archived score changed")
    hashes = {r["path"]:r["sha256"] for r in prior["raw"]}
    by_seed = {f:{s:[0]*N for s in SEEDS} for f in FIELDS}
    hands = {f:Counter() for f in FIELDS}
    seen = bytearray(N*len(SEEDS)*len(FIELDS)*8)
    for s,seed in enumerate(SEEDS):
        rel = f"seed-{seed}/hands.jsonl"
        path = base/"confirm-runs"/rel
        if digest(path) != hashes[rel]:
            raise ValueError("archived hand ledger changed")
        with path.open("rb") as stream:
            for line in stream:
                row = json.loads(line)
                c,f,h = row["cluster"],row["source"],row["hero"]
                if not (0 <= c < N and 0<=h<8 and row["seed"]==seed):
                    raise ValueError("invalid archived coordinate")
                i = FIELDS.index(f)
                coord = ((c*3+s)*3+i)*8+h
                if seen[coord]:
                    raise ValueError("duplicate paired hand")
                seen[coord]=1
                ticks = row["b_ticks"]-row["a_ticks"]
                by_seed[f][seed][c] += ticks
                counter = hands[f]
                sign = "positive" if ticks>0 else "negative" if ticks<0 else "zero"
                counter[sign+"_hands"] += 1
                counter[sign+"_ticks"] += ticks
                counter["triggered"] += int(row["triggered"])
    if not all(seen):
        raise ValueError("missing archived full-hand pair")
    pool = {f:[sum(x) for x in zip(*by_seed[f].values(),strict=True)] for f in FIELDS}
    report = dict(note="Exploratory conditional on these three fixed model seeds and opponent programs. "
                  "Intervals have nominal two-sided 95% normal coverage across deck/stack clusters. "
                  "Removing influential clusters describes sensitivity only. No deals are discarded in the primary.",
                  fields={},score_sha256=digest(base/"confirm-score.json"))
    for f in FIELDS:
        result = describe_clusters(pool[f],24)
        archive = prior["by_source"][f]["gain_bb100"]
        if abs(result["gain_bb100"]-archive["estimate"])>1e-9 or any(
                abs(x-y)>1e-9 for x,y in zip(result["ci95"],archive["ci95"],strict=True)):
            raise ValueError(f"independent interval does not match original result for {f}")
        result["by_fixed_seed"] = {s:describe_clusters(d,8) for s,d in by_seed[f].items()}
        result["paired_hand_breakdown"] = dict(hands[f])
        result["paired_hand_breakdown"].update(
            {sign+"_contribution_bb100":hands[f][sign+"_ticks"]*100/(N*24*TICKS_PER_BB)
             for sign in ("positive","negative")})
        report["fields"][f] = result
    rank,budget=FIELDS[:2]
    report["paired_budget_minus_rank_interaction"] = cross_source(pool[budget],pool[rank],24)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=BASE)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    report=analyze(args.base)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf8",newline="\n") as out:
        json.dump(report,out,indent=2,allow_nan=False)
        out.write("\n")
    for label,row in [*report["fields"].items(),("budget_minus_rank",report["paired_budget_minus_rank_interaction"])]:
        print(label,row["gain_bb100"],row["ci95"],[d["remaining_gain_bb100"] for d in row["drop_largest_absolute"]])
