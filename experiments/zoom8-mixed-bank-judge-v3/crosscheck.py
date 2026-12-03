"""Independently reproduce the stopped V3 development result using Python's standard library."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics as st


def check(ok,message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def capture(base):
    freeze=read(base/"freeze.json")
    official=read(base/"dev.scores.json")
    primary=official["results"]["iid"]
    verdict=read(base/"verdict.json")
    checks={}
    streams={}
    hands=0
    for path in sorted((base/"dev").glob("*.jsonl")):
        replicas=4 if path.stem.startswith("bank-") else 1
        sums={}
        individual=[]
        seen=set()
        ended=False
        with path.open("rb") as stream:
            check(json.loads(next(stream))["deals"]==768,"unexpected deal count")
            for line in stream:
                r=json.loads(line)
                check(not ended,"trailing rows")
                if r["type"]=="summary":
                    check(r==dict(type="summary",complete_hands=768*3*8*replicas,illegal=0,settlement_errors=0),
                          "incomplete or invalid arm")
                    hands+=r["complete_hands"]
                    ended=True
                    continue
                d,j=r["cluster"],r["field"]
                check(0<=d<768 and 0<=j<3 and (d,j) not in seen,"duplicate or invalid cluster")
                seen.add((d,j))
                if d%4>=2:
                    continue
                vals=[t for x in r["nets"] for t in x] if replicas==4 else r["net"]
                check(len(vals)==8*replicas,"incorrect nested sample count")
                sums[d,j]=sum(vals)/len(vals)
                individual.extend(vals)
        check(ended and len(seen)==768*3,"incomplete deal coverage")
        streams[path.stem]=(sums,individual)
    ids=[d for d in range(768) if d%4<2]
    fields=freeze["fields"]
    seeds=(11,22,33)
    def paired(early,late,field=None,seed=None):
        return [.5*st.mean(streams[f"{late}-{s}"][0][d,k]-streams[f"{early}-{s}"][0][d,k]
                            for s in ([seed] if seed else seeds)
                            for k in ([field] if field is not None else range(3))) for d in ids]
    norm=st.NormalDist()
    def matched_ci(vals,row,level):
        m=st.mean(vals)
        half=norm.inv_cdf((1+level)/2)*st.stdev(vals)/math.sqrt(len(vals))
        interval=[m,m-half,m+half]
        check(all(abs(x-row[k])<1e-8 for x,k in zip(interval,("bb100","lower","upper"))),"paired CI mismatch")
        return interval
    gain=paired("bank-early","bank-late")
    economic=paired("late","bank-late")
    budget=paired("late","bank-late",field=1)
    checks["gain"]=matched_ci(gain,primary["bank_gain"],.9875)
    checks["late_vs_legacy"]=matched_ci(economic,primary["late_bank_minus_legacy"],.99375)
    checks["late_vs_legacy_budget"]=matched_ci(budget,primary["late_budget_bank_minus_legacy"],.99375)
    checks["by_source"]={f:matched_ci(paired("bank-early","bank-late",field=i),primary["gain_by_field"][f],.95)
                         for i,f in enumerate(fields)}
    checks["by_seed"]={str(s):matched_ci(paired("bank-early","bank-late",seed=s),primary["gain_by_seed"][str(s)],.95)
                       for s in seeds}
    def cvar(stage):
        h=sorted(v for s in seeds for v in streams[f"bank-{stage}-{s}"][1])
        m,r=divmod(len(h),10)
        return (10*sum(h[:m])+r*h[m])/len(h)/200
    a,b=cvar("early"),cvar("late")
    checks["tail_bb"]=[a,b]
    check(abs((b-a)-primary["bank_risk"]["change_bb"])<1e-9,"CVaR discrepancy")
    sd,sd_pool,sd_budget=[st.stdev(x)*1.15 for x in (gain,economic,budget)]
    def feasible(n):
        scale=math.sqrt(n)
        zp=norm.inv_cdf((1+.9875)/2)
        zs=norm.inv_cdf((1+.99375)/2)
        primary_ok=min(norm.cdf(25*scale/sd),norm.cdf(50*scale/sd-zp))>=.8
        a=norm.cdf(50*scale/sd_pool-zs)>=.8
        b=min(norm.cdf(50*scale/sd_budget-zs),norm.cdf(25*scale/sd_pool-zs))>=.9
        return primary_ok and (a or b)
    n=next(n for n in range(1024,12289,32) if feasible(n))
    check(2*n==official["gate"]["total_blind_deals"],"power sample size mismatch")
    checks.update(iid_deals=len(ids),paired_inner_per_deal=288,all_dev_complete_hands=hands,arms=len(streams),
                  power_iid=n,confirm_outcomes=[str(p) for p in base.glob("confirm*") if p.name!="confirm.json"])
    check(len(streams)==14 and not checks["confirm_outcomes"] and verdict["blind_deals_played"]==0
          and not official["gate"]["eligible_for_blind"],"incorrect development-only decision")
    check(sum(v[0]>0 for v in checks["by_seed"].values())==3 and
          [k for k,v in checks["by_source"].items() if v[0]<0]==["categorical_spend_budget"] and b-a>=-2
          and primary["bank_risk"]["upper"]>=0,"wrong source or tail gate")
    checks["dev_scoring_sha256"]=hashlib.sha256((base/"dev.scores.json").read_bytes()).hexdigest()
    check(checks["dev_scoring_sha256"]==verdict["dev_scores_sha256"],"scoring file changed after verdict")
    return checks


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw_root",type=Path)
    ap.add_argument("--compare",type=Path)
    args=ap.parse_args()
    data=capture(args.raw_root)
    if args.compare:
        check(data==read(args.compare),"different archived crosscheck")
    print(json.dumps(data,indent=2))
