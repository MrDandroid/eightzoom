"""Recalculate the paired full-hand estimates from raw integer accounting. Standard library only."""
from array import array
import json
import math
from pathlib import Path
from statistics import stdev

ROOT = Path(__file__).resolve().parent
FIELDS = ("rank_price_tree", "categorical_spend_budget", "synthetic_stochastic_lag")
BB_TICKS = 200

def interval(value, clusters):
    half = 1.959963984540054 * stdev(clusters) / math.sqrt(len(clusters))
    return [value-half, value+half]

def quantile10(values):
    return sorted(values)[(len(values)+9)//10-1]

def score(values, width):
    a, b = values
    assert len(a) == len(b) and len(a) % width == 0
    n = len(a)//width
    qa, qb = quantile10(a), quantile10(b)
    tails = []
    delta = []
    for offset in range(0,len(a),width):
        av, bv = a[offset:offset+width], b[offset:offset+width]
        delta.append(100*(sum(bv)-sum(av))/(width*BB_TICKS))
        e_a = sum(min(0,x-qa) for x in av)
        e_b = sum(min(0,x-qb) for x in bv)
        tails.append(((qb-qa)+10*(e_b-e_a)/width)/BB_TICKS)
    da = sum(delta)/n
    dt = sum(tails)/n
    ta = (qa+10*sum(min(0,x-qa) for x in a)/len(a))/BB_TICKS
    tb = (qb+10*sum(min(0,x-qb) for x in b)/len(b))/BB_TICKS
    assert abs(dt-(tb-ta))<1e-7
    return dict(clusters=n, hands_per_arm=len(a), A_bb100=sum(a)/len(a)*100/BB_TICKS,
                B_bb100=sum(b)/len(b)*100/BB_TICKS, change_bb100=da, ci95_bb100=interval(da,delta),
                A_worst10_bb=ta, B_worst10_bb=tb, change_worst10_bb=dt, ci95_worst10_bb=interval(dt,tails),
                paired_hands_different_payout=sum(x!=y for x,y in zip(a,b)))

def check(model):
    src=ROOT/"paired"
    if model=="115200-neighbor":
        model="115200"
        src=src/"neighbor"
    prot=json.loads((src/"protocol.json").read_text())
    hands=[[array("i"),array("i")] for _ in range(4)]
    counts={name:[0]*4 for name in ("all","eligible","matched","changed","different")}
    changed_clusters=0
    deal_count=0
    with (src/f"{model}-clusters.jsonl").open() as f:
        for i,line in enumerate(f):
            x=json.loads(line)
            assert x["cluster"]==i and len(x["fields"])==3
            changes=0
            for j,(a,b) in enumerate(x["fields"]):
                stat=a["counts"]
                for s in range(4):
                    assert stat["all"][s]==stat["miss"][s]+stat["empty"][s]+stat["matched"][s]
                    assert stat["matched"][s]>=stat["eligible"][s]>=stat["different"][s]
                    for k in counts:counts[k][s]+=stat[k][s]
                    changes+=stat["changed"][s]
                for k,arm in enumerate((a,b)):
                    assert len(arm["ticks"])==8
                    hands[j][k].extend(arm["ticks"])
                    hands[3][k].extend(arm["ticks"])
            changed_clusters+=bool(changes)
            deal_count+=1
    assert deal_count==prot["test_clusters"]
    return dict(metrics={name:score(h,24 if name=="overall" else 8) for name,h in zip((*FIELDS,"overall"),hands)},
                baseline_counts_by_street=counts,clusters_with_a_changed_action=changed_clusters,
                se="Paired by whole deck across seats and sources; two-sided 95% normal. Tail uses the empirical expected-shortfall influence difference in BB/hand; an all-zero sample is descriptive only.")

if __name__=="__main__":
    import sys
    for model in sys.argv[1:]:
        result=check(model)
        (ROOT/f"verified-{model}.json").write_text(json.dumps(result,indent=2)+"\n")
        print(model, result["metrics"]["overall"],result["baseline_counts_by_street"])
