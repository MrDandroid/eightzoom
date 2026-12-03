"""Only the new development arm can qualify for the single blind confirmatory evaluation."""
from collections import Counter
import json
from math import ceil,sqrt
from pathlib import Path
from statistics import NormalDist
import struct

from design import SEEDS, STRATA, check, read, sha
import numpy as np
from score import decision, load_arm, summarize_support, interval
from reference import state_ref, menu, public_key, coarse_key, public

Z=NormalDist().inv_cdf(.9875)
STREETS=("preflop","flop","turn","river")


def common_states(raw, stage):
    """Use identical decision states from both paths in the initial audit sample of iid deals."""
    counts=Counter()
    for source_path in raw:
        with source_path.open("rb") as stream:
            header=json.loads(next(stream))
            for line in stream:
                r=json.loads(line)
                if r["type"]!="cluster" or r["cluster"]>=16:
                    break
                if STRATA[r["cluster"]%4]!="iid":
                    continue
                for hero,hand in enumerate(r["audit"]):
                    state=state_ref.State(r["deck"],7,r["stacks"])
                    witnesses={w["step"]:w for w in hand["hero"]}
                    for step,index in enumerate(hand["path"]):
                        actions=menu(state,header["sizing"])
                        if state.actor==hero:
                            w=witnesses[step]
                            bucket=w["bucket"]
                            key=public_key(state,actions,header["sizing"])
                            new=coarse_key(state,actions,header["sizing"])
                            join=lambda h:public.scramble(h^(((bucket+1)*public.GOLDEN)&public.MASK))|1
                            counts[state.street,join(key),join(new)]+=1
                        state.apply(actions[index])
    return counts


def table_support(path,requested):
    dtype=np.dtype([("key","<u8"),("offset","<u8"),("actions","u1"),("hasavg","u1")])
    wanted=np.array(sorted(requested),dtype="<u8")
    found={}
    with Path(path).open("rb") as f:
        magic,rows,slots=struct.unpack("<8sQQ",f.read(24))
        check(magic==b"PLBP4\0\0\0" and Path(path).stat().st_size==24+rows*18+slots*4,"invalid average export")
        for offset in range(0,rows,65536):
            chunk=np.fromfile(f,dtype,count=min(65536,rows-offset))
            for rec in chunk[np.isin(chunk["key"],wanted)]:
                key=int(rec["key"])
                check(key not in found,"duplicate slot")
                found[key]=(int(rec["offset"]),int(rec["actions"]))
        result={}
        for key,(i,n) in found.items():
            check(i+n<=slots,"export arena offset")
            f.seek(24+rows*18+4*i)
            weights=struct.unpack("<"+"i"*n,f.read(4*n))
            check(min(weights)>=0,"negative average weights")
            result[key]=any(weights)
    return result


def matched_comparison(out,f):
    n=f["dev_deals"]
    schedule=read(out/"dev.json")
    iid=np.array([STRATA[i%4]=="iid" for i in range(n)])
    hits={}
    returns={}
    proof={}
    common=Counter()
    for seed in SEEDS:
        raw=[]
        models=[]
        for version in ("v1","v2"):
            arm=f"matched-{version}-{seed}"
            net,visits,proof[arm]=load_arm(out,"dev",n,arm,f,schedule)
            hits[version,seed]=visits[iid]
            returns[version,seed]=net[iid]
            raw.append(out/"dev"/(arm+".jsonl"))
            models.append(f["models"][arm]["file"])
        states=common_states(raw,seed)
        old=table_support(models[0],{old for _,old,_ in states})
        new=table_support(models[1],{new for _,_,new in states})
        for (street,k1,k2),multiplicity in states.items():
            common[street,"states"]+=multiplicity
            common[street,"v1"]+=multiplicity*old.get(k1,False)
            common[street,"v2"]+=multiplicity*new.get(k2,False)
    coverage={v:summarize_support(np.stack([hits[v,s] for s in SEEDS],axis=1)) for v in ("v1","v2")}
    paired=np.stack([returns["v2",s]-returns["v1",s] for s in SEEDS],axis=1)
    fixed={name:dict(decisions=common[i,"states"],
                v1_fraction=common[i,"v1"]/common[i,"states"] if common[i,"states"] else None,
                v2_fraction=common[i,"v2"]/common[i,"states"] if common[i,"states"] else None) for i,name in enumerate(STREETS)}
    return dict(equal_horizon=f["matched_iteration"],iid_deals=int(iid.sum()),coverage=coverage,
        shared_state_trace_sample=fixed,sample="Both equal-budget policies queried on the same union of Hero-visible states from the first 16 clustered audit deals restricted to iid. Frequencies weight each paired arm's paths equally at hand sampling. This small diagnostic has no promotion threshold.",
        comparative_dev_payoff=interval(paired.mean(axis=(1,2,3))/200),proof=proof)


def gate(scores,ab,f):
    primary=scores["results"]["iid"]
    points={s:r["gain"]["bb100"] for s,r in primary["by_seed"].items()}
    rates=ab["coverage"]
    comparison={}
    for street in STREETS[1:]:
        a,b=(rates[v][street]["matched_fraction"] for v in ("v1","v2"))
        comparison[street]=dict(v1=a,v2=b,pass_gate=a is not None and b is not None and b>a)
    good_seeds=sum(x>0 for x in points.values())
    guard=good_seeds>=2 and all(x["pass_gate"] for x in comparison.values())
    sd=scores["iid_paired_cluster_sd_bb100"]*f["power_sd_inflation"]
    target=f["power_alternative_bb100"]
    useful=f["practical_gain_bb100"]
    z80=NormalDist().inv_cdf(f["power"])
    primary_n=max(f["minimum_confirm_iid_deals"],32*ceil(max(
        (sd*z80/(target-useful))**2,(sd*(Z+z80)/target)**2)/32))
    return dict(eligible_for_blind=bool(guard and 2*primary_n<=f["max_confirm_deals"]),
        positive_seeds=good_seeds,per_seed_dev_gain=points,three_street_guard=comparison,
        dev_guard_pass=bool(guard),power_feasible=2*primary_n<=f["max_confirm_deals"],
        primary_blind_deals=primary_n,total_blind_deals=2*primary_n,planning_sd_bb100=sd,
        primary_ci_level=.975,planned_primary_power=NormalDist().cdf((target-max(useful,Z*sd/sqrt(primary_n)))/
        (sd/sqrt(primary_n))) if sd else 1.)


def adjudicate(scores,practical):
    import copy
    subjects=copy.deepcopy(scores["results"])
    primary=subjects["iid"]["gain"]
    margin=Z*primary["se_bb100"]
    ci=[primary["bb100"]-margin,primary["bb100"]+margin]
    # Use the stricter interval for both promotion and exclusion of a useful effect.
    primary["ci95"]=ci
    result=decision(subjects,practical)
    result.update(primary_bb100=primary["bb100"],primary_ci975=ci)
    return result
