"""Apply the frozen paired full-hand rules to the three registered policies."""
import argparse
from collections import Counter, defaultdict
import importlib.util
import json
import numpy as np
from design import DATA, HERE, prior, old, SOURCES, SEEDS

spec=importlib.util.spec_from_file_location("frozen_river_statistics",prior.RIVER/"score.py")
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
compare=base.matched
PASSES=("b_river","c_turn","c_river")
COMPARISONS=(("B-A",0,1),("C-B",1,2),("C-A",0,2))


def gates(metrics,aggressive,engineering):
    gain=metrics["gain_bb100"]
    return dict(gain_at_least_3=gain["estimate"]>=3,lower_above_zero=gain["ci95"][0]>0,
                aggressive_lower_above_floor=aggressive["gain_bb100"]["ci95"][0]>=-15,
                worst_tenth_within_2bb=metrics["cvar10_gain_bb"]>=-2,
                worst_hand_within_25bb=metrics["worst_hand_gain_bb"]>=-25,engineering=engineering)


def select(passed):
    if passed["C-B"] and passed["C-A"]:
        return "C"
    return "B" if passed["B-A"] else "KEEP_CURRENT"


def scan(stage,n):
    values=np.empty((3,n,3,3,8),dtype=np.int32)
    taken=np.zeros(values.shape[1:],dtype=bool)
    totals={k:Counter() for k in PASSES}
    timing={k:[] for k in PASSES}
    group_counts=defaultdict(Counter)
    raw={}
    checks=[]
    for si,seed in enumerate(SEEDS):
        root=stage/f"seed-{seed}"
        meta=old.read(root/"summary.json")
        old.check(meta["seed"]==seed and meta["suite"]=="transfer" and meta["hands"]==n*24 and
                  meta["illegal"]==meta["settlement_errors"]==0,"incomplete or invalid hand ledger")
        checks.append(meta)
        recorded={}
        for d in base.rows(root/"decisions.jsonl"):
            k=f"{d['arm']}_{d['street']}"
            old.check(k in PASSES and d["seed"]==seed and d["source"] in SOURCES
                      and 0<=d["cluster"]<n and 0<=d["hero"]<8,"invalid decision coordinate")
            hand=d["cluster"],d["source"],d["hero"],k
            state=recorded.setdefault(hand,[0,0,0,0])
            switched=int(d["chosen"]!=d["direct"])
            timeout=int("TIMEOUT" in d["status"] or d["status"]=="DEADLINE_FALLBACK")
            us=d["elapsed_us"]
            old.check(d["ordinal"]==state[0]+1 and 0<=d["chosen"]<len(d["menu"])
                      and 0<=d["direct"]<len(d["menu"]) and us>=0,"invalid action/timing")
            state[0]+=1; state[1]+=switched; state[2]+=timeout; state[3]=max(state[3],us)
            timing[k].append(us)
            totals[k][d["base_source"]]+=1
        for r in base.rows(root/"hands.jsonl"):
            f=SOURCES.index(r["source"])
            c,h=r["cluster"],r["hero"]
            co=(c,si,f,h)
            old.check(r["seed"]==seed and 0<=c<n and 0<=h<8 and not taken[co],"duplicate/out-of-range hand")
            for ai,a in enumerate("abc"):
                x=r[a+"_ticks"]; rake=r[a+"_rake_ticks"]
                old.check(type(x)==int and -60000<=x<=420000 and type(rake)==int and 0<=rake<=2000,"invalid payout")
                values[(ai,*co)]=x
            for k in PASSES:
                observed=recorded.pop((c,r["source"],h,k),[0,0,0,0])
                old.check(observed==[r[f"{k}_{t}"] for t in ("count","switch","timeout","max_us")],
                          "hand/search logs disagree")
                for counter in (totals[k],group_counts[r["source"],k]):
                    counter.update(dict(calls=observed[0],switches=observed[1],timeouts=observed[2],hands=int(observed[0]>0)))
            old.check(r["a_turn_count"]==r["a_river_count"]==r["b_turn_count"]==0,"wrong arm searched")
            for a,b,k in (("a","b","b_river"),("b","c","c_turn")):
                if not r[k+"_switch"]:
                    old.check(r[a+"_ticks"]==r[b+"_ticks"] and r[a+"_rake_ticks"]==r[b+"_rake_ticks"],
                              "different payoffs with identical policy path")
            taken[co]=True
        old.check(not recorded,"search nodes lack hand ledger")
        for file in ("hands.jsonl","decisions.jsonl","summary.json"):
            raw[f"seed-{seed}/{file}"]=old.sha(root/file)
    old.check(taken.all(),"not every registered table rotation completed")
    evidence={k:dict(totals[k],latency_us=base.distribution(timing[k])) for k in PASSES}
    counts={s:{k:dict(group_counts[s,k]) for k in PASSES} for s in SOURCES}
    return values,evidence,counts,checks,raw


def analyze(stage,n,planning=False):
    values,searches,counts,summaries,raw=scan(stage,n)
    results={};power={};passed={}
    for label,a,b in COMPARISONS:
        metrics=compare(values[a],values[b])
        fields={s:compare(values[a,:,:,f,:],values[b,:,:,f,:]) for f,s in enumerate(SOURCES)}
        seeds={str(s):compare(values[a,:,i,:,:],values[b,:,i,:,:])["gain_bb100"] for i,s in enumerate(SEEDS)}
        needed=("b_river",) if label=="B-A" else PASSES
        engineering=all(searches[k]["latency_us"].get("count",0)>0
                        and searches[k]["latency_us"]["maximum"]<=(10_000_000 if k.endswith("turn") else 5_000_000)
                        for k in needed)
        gate=gates(metrics,fields[SOURCES[-1]],engineering)
        passed[label]=all(gate.values())
        gain=metrics["gain_bb100"]
        verdict=("PASS" if passed[label] else "FAIL"
                 if gain["ci95"][1]<3 or not engineering or not gate["worst_tenth_within_2bb"]
                 or not gate["worst_hand_within_25bb"] or fields[SOURCES[-1]]["gain_bb100"]["ci95"][1]<-15
                 else "INCONCLUSIVE")
        results[label]=dict(overall=metrics,by_source=fields,by_seed=seeds,gates=gate,verdict=verdict)
        if planning:
            power[label]=base.power_plan(gain["sd"],fields[SOURCES[-1]]["gain_bb100"]["sd"],n)
    return dict(clusters=n,full_hand_triples=n*72,arms_completed=n*216,comparisons=results,
                registered_choice=select(passed),searches=searches,search_by_field=counts,
                power_plans=power,required_clusters=max((v["recommended_clusters"] for v in power.values()),default=None),
                summaries=summaries,raw_hashes=raw)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("dev","confirm"))
    args=p.parse_args()
    n=len(old.read(DATA/f"{args.phase}.json")["stacks"])
    output=analyze(DATA/(args.phase+"-runs"),n,args.phase=="dev")
    old.publish(DATA/f"{args.phase}-score.json",output)
    print(json.dumps(dict(clusters=n,required_clusters=output["required_clusters"],gains={k:v["overall"]["gain_bb100"] for k,v in output["comparisons"].items()})))
