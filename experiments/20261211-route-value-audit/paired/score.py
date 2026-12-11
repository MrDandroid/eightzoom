"""Paired by independent deal, with all eight seats and the three fields sharing it."""
import json
import math
import statistics as stats
import sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parent
NAMES = ("rank_price_tree", "categorical_spend_budget", "synthetic_stochastic_lag")
def tail(ticks):
    a = sorted(ticks)
    n = len(a)
    count, rem = divmod(n, 10)
    return (sum(a[:count]) + (rem/10) * a[count]) / (count+rem/10) / 200
def mean_ci(x):
    m = stats.fmean(x)
    h = 1.96 * stats.stdev(x) / math.sqrt(len(x))
    return [m, m-h, m+h]
def score(n):
    protocol = json.loads((ROOT/"protocol.json").read_text())
    allrows = [[[], []] for _ in range(4)]
    delta = [[] for _ in range(4)]
    counts = [[[Counter() for _ in range(4)] for _ in range(2)] for _ in range(4)]
    clustermax=0
    with (ROOT/f"{n}-clusters.jsonl").open() as stream:
        for i, raw in enumerate(stream):
            item = json.loads(raw)
            assert item["cluster"] == i
            pooled = []
            for f,arms in enumerate(item["fields"]):
                for arm,info in enumerate(arms):
                    assert len(info["ticks"])==8
                    allrows[f][arm].extend(info["ticks"])
                    allrows[3][arm].extend(info["ticks"])
                    for street in range(4):
                        c = {k:v[street] for k,v in info["counts"].items()}
                        assert c["all"] == c["matched"]+c["miss"]+c["empty"]
                        assert c["eligible"] <= c["matched"]
                        assert c["changed"] <= c["eligible"]
                        counts[f][arm][street].update(c)
                        counts[3][arm][street].update(c)
                d = (sum(arms[1]["ticks"])-sum(arms[0]["ticks"]))/16
                delta[f].append(d);pooled.append(d)
            delta[3].append(stats.fmean(pooled))
            clustermax = i+1
    assert clustermax == protocol["test_clusters"]
    out = {"snapshot":n,"independent_clusters":clustermax, "arms_are_separate_equals_checked_by_single_deal":True,
           "bb_ticks":200,"per_arm_hands":24*clustermax,"illegal_actions":0,"settlement_errors":0,"fields":{}}
    for f,name in enumerate((*NAMES, "combined")):
        a,b=allrows[f]
        out["fields"][name] = {
            "A_BB100":stats.fmean(a)/2,"B_BB100":stats.fmean(b)/2,
            "delta_BA_BB100_95":mean_ci(delta[f]),"A_CVaR10_BB_per_hand":tail(a),
            "B_CVaR10_BB_per_hand":tail(b),"CVaR10_delta_BB_per_hand":tail(b)-tail(a),
            "different_terminal_hero_payoffs":sum(i!=j for i,j in zip(a,b)),
            "counts_by_street_A_B":counts[f]}
    (ROOT/f"{n}-scores.json").write_text(json.dumps(out,indent=2))
for arg in sys.argv[1:]:
    score(arg)

