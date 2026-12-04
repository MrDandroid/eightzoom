"""Recompute scale effects directly from integer native records, using standard Python only."""
import argparse
import array
import hashlib
import json
import math
from pathlib import Path
import statistics


def read(p): return json.loads(p.read_bytes())


def require(ok,reason):
    if not ok: raise ValueError(reason)


def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def compare(xs,expected):
    avg=statistics.mean(xs)
    se=statistics.stdev(xs)/math.sqrt(len(xs))
    def span(z): return [avg-z*se,avg+z*se]
    require(abs(avg-expected["bb100"])<1e-8 and abs(se-expected["se_bb100"])<1e-8
            and max(abs(a-b) for a,b in zip(span(1.96),expected["ci95"]))<1e-8,"point estimate or cluster CI differs")
    out={"bb100":avg,"ci95":span(1.96)}
    if "simultaneous_ci95" in expected:
        z=statistics.NormalDist().inv_cdf(1-.025/expected["family_size"])
        adjusted=span(z)
        require(max(abs(a-b) for a,b in zip(adjusted,expected["simultaneous_ci95"]))<1e-8,"adjusted interval differs")
        out["simultaneous_ci95"]=adjusted
    return out


def run(base):
    f=read(base/"freeze.json")
    report=read(base/"scores.json")
    n=6144
    stages=("short","at262144","at1048576","at4194304")
    seeds=(11,22,33)
    forms=("fold",*(f"{stage}-{s}" for stage in stages for s in seeds))
    layout=read(base/"confirm.json")
    streams={}
    for arm in forms:
        path=base/"confirm"/(arm+".jsonl")
        receipt=read(Path(str(path)+".receipt.json"))
        require(sha(path)==receipt["raw_sha256"],"raw integrity")
        allrows=[None]*n*3
        with path.open("rb") as file:
            header=json.loads(next(file))
            require(header["arm"]==arm and header["deck_seed"]==layout["deck_seed"] and
                    header["deals"]==n and header["model_sha256"]==f["models"].get(arm,{}).get("sha256"),"arm metadata")
            ended=False
            for line in file:
                r=json.loads(line)
                require(not ended,"after summary")
                if r["type"]=="summary":
                    require(r["complete_hands"]==n*24 and r["illegal"]==r["settlement_errors"]==0,"invalid run")
                    ended=True
                    continue
                c,j=r["cluster"],r["field"]
                i=3*c+j
                require(0<=c<n and 0<=j<3 and allrows[i] is None and r["stacks"]==layout["stacks"][c] and
                        len(r["net"])==8 and all(type(x) is int for x in r["net"]),"bad deal record")
                allrows[i]=sum(r["net"])/16  # ticks to BB/100 (=1/2), then divide 8 seats.
        require(ended and None not in allrows,"incomplete raw")
        streams[arm]=array.array("d",allrows)
    bystage={a:[statistics.mean(vals) for vals in zip(*(streams[f"{a}-{s}"] for s in seeds))] for a in stages}
    bystage["fold"]=streams["fold"]
    official=report["results"]
    absvals={}
    for stage in stages:
        for j,name in enumerate(f["fields"]):
            m=official["models"][stage]["fields"][name]
            v=bystage[stage][j::3]
            compare([a-b for a,b in zip(v,bystage["fold"][j::3])],m["minus_fold"])
            absvals[f"{stage}/{name}"]=compare(v,m["net"])
    gains={}
    for name,a,b in (("horizon_control","short","at262144"),("first_increment","at262144","at1048576"),
                      ("second_increment","at1048576","at4194304"),("full_span","at262144","at4194304")):
        dif=[v-u for u,v in zip(bystage[a],bystage[b])]
        sources={}
        for j,field in enumerate(f["fields"]):
            sources[field]=compare(dif[j::3],official["contrasts"][name]["fields"][field]["gain"])
        sources["pooled"]=compare([sum(dif[i:i+3])/3 for i in range(0,n*3,3)],official["contrasts"][name]["gain"])
        gains[name]=sources
    return dict(accepted=True,complete_hands=13*n*3*8,clusters=n,arms=len(forms),scores_sha256=sha(base/"scores.json"),
                estimates=absvals,paired_changes=gains)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw_root",type=Path)
    p.add_argument("--receipt",type=Path)
    args=p.parse_args()
    data=run(args.raw_root)
    if args.receipt:
        with args.receipt.open("x",encoding="utf-8") as dest: json.dump(data,dest,indent=2)
    print(json.dumps({k:data[k] for k in ("accepted","complete_hands","clusters","arms","scores_sha256")}))
