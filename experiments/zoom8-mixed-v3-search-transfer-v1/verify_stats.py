"""Independent integer-ledger and histogram verification of the three frozen comparisons (stdlib only)."""
import argparse
from array import array
from collections import Counter
import hashlib
import json
from math import sqrt
from pathlib import Path
from statistics import NormalDist, stdev

FIELDS=("sampled_equity_utility","draw_potential_ladder","initiative_pressure_mix")
SEEDS=(11,22,33)
ARMS=("a","b","c")
Z=NormalDist().inv_cdf(.975)


def interval(series):
    n=len(series)
    sd=stdev(series)
    avg=sum(series)/n
    half=Z*sd/sqrt(n)
    return dict(estimate=avg,ci95=[avg-half,avg+half],sd=sd,clusters=n)


def tail(hist):
    n=sum(hist.values())
    cutoff,remainder=divmod(n,10)
    full_left=cutoff
    total=0
    # Quantile for the influence calculation includes the next observation on an exact decile boundary.
    for q,count in sorted(hist.items()):
        take=min(full_left,count)
        total+=take*q
        full_left-=take
        if take<count:
            break
    exact=(total*10+remainder*q)/(n*200)
    ceiling=(total+(q if remainder else 0))/((cutoff+bool(remainder))*200)
    return dict(cvar10_bb=exact,worst10_mean_bb=ceiling,worst_bb=min(hist)/200),q


def arm_summary(ticks,hist,per):
    shape=len(ticks)//per
    measures,q=tail(hist)
    returns=[]
    influence=[]
    for c in range(shape):
        values=ticks[c*per:(c+1)*per]
        returns.append(sum(values)/(per*2))
        influence.append(sum(min(v,q) for v in values)/(per*20))
    return measures,returns,influence


def check(expected,found,path=""):
    if isinstance(found,dict):
        for k,v in found.items():
            check(expected[k],v,f"{path}/{k}")
    elif isinstance(found,list):
        if len(expected)!=len(found):raise ValueError(f"length at {path}")
        for i,(a,b) in enumerate(zip(expected,found)):
            check(a,b,f"{path}/{i}")
    elif abs(found-expected)>1e-8:
        raise ValueError(f"{path}: independent {found} vs scored {expected}")


def verify(root,score_path):
    expected=json.loads(score_path.read_bytes())
    n=expected["clusters"]
    blocks=n*24
    raw=[[array("i",[0])*blocks for _ in ARMS] for _ in FIELDS]
    histories=[[Counter() for _ in ARMS] for _ in FIELDS]
    seen=bytearray(3*blocks)
    file_hashes={}
    for s,seed in enumerate(SEEDS):
        ledger=root/f"seed-{seed}"/"hands.jsonl"
        digest=hashlib.sha256()
        with ledger.open("rb") as stream:
            for line in stream:
                digest.update(line)
                r=json.loads(line)
                c,f,h=r["cluster"],FIELDS.index(r["source"]),r["hero"]
                if r["seed"]!=seed or not (0<=c<n and 0<=h<8):raise ValueError("unexpected hand")
                i=24*c+8*s+h
                tag=f*blocks+i
                if seen[tag]:raise ValueError("duplicate coordinate")
                seen[tag]=1
                for a,name in enumerate(ARMS):
                    v=r[name+"_ticks"]
                    if type(v) is not int:raise ValueError("non-integer payout")
                    raw[f][a][i]=v
                    histories[f][a][v]+=1
        file_hashes[str(seed)]=digest.hexdigest()
    if not all(seen) or sum(seen)!=expected["full_hand_triples"]:raise ValueError("incomplete hand coverage")
    # Build overall ticks in cluster-major order, pooling 3 x 24 seats/seed rotations.
    whole=[array("i") for _ in ARMS]
    combined=[Counter() for _ in ARMS]
    for a in range(3):
        for f in range(3):combined[a].update(histories[f][a])
        for c in range(n):
            for f in range(3):whole[a].extend(raw[f][a][24*c:24*(c+1)])
    reports={}
    for j,label in enumerate((*FIELDS,"overall")):
        ticks,hists,per=(whole,combined,72) if j==3 else (raw[j],histories[j],24)
        stats=[arm_summary(ticks[a],hists[a],per) for a in range(3)]
        comparisons={}
        for key,lo,hi in (("B-A",0,1),("C-B",1,2),("C-A",0,2)):
            ta,ra,xa=stats[lo]
            tb,rb,xb=stats[hi]
            diff=tb["cvar10_bb"]-ta["cvar10_bb"]
            half=Z*stdev(b-a for a,b in zip(xa,xb))/sqrt(n)
            desc=dict(direct_bb100=interval(ra),search_bb100=interval(rb),
                      gain_bb100=interval([b-a for a,b in zip(ra,rb)]),
                      direct_tail=ta,search_tail=tb,cvar10_gain_bb=diff,
                      cvar10_gain_ci95_bb=[diff-half,diff+half],
                      worst_hand_gain_bb=tb["worst_bb"]-ta["worst_bb"])
            candidate=expected["comparisons"][key]
            check(candidate["overall"] if j==3 else candidate["by_source"][label],desc,label+"/"+key)
            comparisons[key]=desc
        reports[label]=comparisons
    return dict(accepted=True,clusters=n,full_hand_triples=len(seen),score_sha256=hashlib.sha256(score_path.read_bytes()).hexdigest(),
                ledger_sha256=file_hashes,comparisons=reports)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("score",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    result=verify(a.raw,a.score)
    with a.output.open("x",encoding="utf8",newline="\n") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(result["accepted"],result["clusters"],result["full_hand_triples"])
