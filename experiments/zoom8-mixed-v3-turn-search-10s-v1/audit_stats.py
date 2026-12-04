"""Recompute the primary return and tail results using only integer ledgers and the standard library."""
import argparse
from array import array
from collections import Counter
import json
from math import sqrt
from pathlib import Path
from statistics import NormalDist, stdev


def lower_tenth(histogram):
    count = sum(histogram.values())
    remaining = count
    weighted_sum = 0
    for tick, frequency in sorted(histogram.items()):
        take = min(remaining,10*frequency)
        weighted_sum += tick*take
        remaining -= take
        if remaining == 0:
            return weighted_sum/count/200, tick
    raise ValueError("empty lower tail")


def independent(raw, clusters):
    a, b = (array("i",[0])*(clusters*72) for _ in range(2))
    seen = bytearray(len(a))
    ha, hb = Counter(), Counter()
    differences = [0]*clusters
    fields = ("rank_price_tree","categorical_spend_budget","synthetic_stochastic_lag")
    for path in sorted(raw.rglob("hands.jsonl")):
        with path.open("rb") as stream:
            for line in stream:
                r = json.loads(line)
                c,s,f,h = r["cluster"],(11,22,33).index(r["seed"]),fields.index(r["source"]),r["hero"]
                if not (0 <= c < clusters and 0 <= h < 8):
                    raise ValueError("out-of-schedule hand")
                key = ((c*3+s)*3+f)*8+h
                if seen[key]:
                    raise ValueError("duplicate hand")
                seen[key] = 1
                x,y = r["a_ticks"],r["b_ticks"]
                a[key],b[key] = x,y
                differences[c] += y-x
                ha[x] += 1
                hb[y] += 1
    if not all(seen):
        raise ValueError("incomplete paired ledgers")
    t0,q0 = lower_tenth(ha)
    t1,q1 = lower_tenth(hb)
    influence = [sum(max(q0-a[k],0)-max(q1-b[k],0) for k in range(c*72,(c+1)*72))*10/(200*72)
                 for c in range(clusters)]
    z = NormalDist().inv_cdf(.975)
    gain = sum(differences)*100/(len(a)*200)
    e = z*stdev(differences)/sqrt(clusters)*100/(72*200)
    t = z*stdev(influence)/sqrt(clusters)
    return dict(whole_hand_pairs=len(a),direct_bb100=sum(a)*100/(len(a)*200),
                search_bb100=sum(b)*100/(len(a)*200),gain_bb100=gain,ci95=[gain-e,gain+e],
                direct_cvar10_bb=t0,search_cvar10_bb=t1,cvar10_gain_ci95_bb=[t1-t0-t,t1-t0+t],
                worst_direct_bb=min(ha)/200,worst_search_bb=min(hb)/200)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("--clusters",type=int,required=True)
    p.add_argument("--verify",type=Path,required=True)
    p.add_argument("--output",type=Path)
    args = p.parse_args()
    report = independent(args.raw,args.clusters)
    main = json.loads(args.verify.read_bytes())
    v = main["overall"]
    expected = dict(whole_hand_pairs=main["whole_hand_pairs"],direct_bb100=v["direct_bb100"]["estimate"],
                    search_bb100=v["search_bb100"]["estimate"],gain_bb100=v["gain_bb100"]["estimate"],
                    ci95=v["gain_bb100"]["ci95"], direct_cvar10_bb=v["direct_tail"]["cvar10_bb"],
                    search_cvar10_bb=v["search_tail"]["cvar10_bb"],cvar10_gain_ci95_bb=v["cvar10_gain_ci95_bb"],
                    worst_direct_bb=v["direct_tail"]["worst_bb"],worst_search_bb=v["search_tail"]["worst_bb"])
    for name in expected:
        val, ref = report[name],expected[name]
        pairs = zip(val,ref,strict=True) if isinstance(val,list) else [(val,ref)]
        if any(abs(x-y)>1.e-8 for x,y in pairs):
            raise ValueError(f"independent computation disagrees for {name}")
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x",encoding="utf8",newline="\n") as stream:
            stream.write(text+"\n")
    print(text)
