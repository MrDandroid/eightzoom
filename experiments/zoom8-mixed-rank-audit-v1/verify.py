"""Reconstruct rank-field reports, independent opponent mirrors and paired benchmark variants."""
from collections import Counter
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics as stats

from prepare import OUT,GENERATED,read,ref


def check(ok,message):
    if not ok:raise ValueError(message)


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def interval(values):
    m=stats.mean(values)
    se=stats.stdev(values)/math.sqrt(len(values))
    return dict(bb100=m,ci95=[m-1.96*se,m+1.96*se],clusters=len(values))


def calc_official():
    original=GENERATED/"zoom8-mixed-holdout-v2"
    official=read(original/"confirm.scores.json")
    native_n=official["total_deals"]
    arms=["fold","uniform",*(f"{t}-{s}" for t in ("early","late") for s in (11,22,33))]
    result={}
    allvalues={}
    support=[[0]*3 for _ in range(4)]
    for arm in arms:
        path=original/"confirm"/(arm+".jsonl")
        check(sha(path)==official["independent_audit"][arm]["raw_sha256"],"original raw differs")
        values={}
        with path.open("rb") as stream:
            h=json.loads(next(stream))
            check(h["game"]["bb"]==200 and h["game"]["rake_bps"]==500 and h["game"]["cap_bb"]==10 and
                  not h["game"]["rake_preflop"] and h["deals"]==native_n and h["arm"]==arm,"wrong original rules")
            for line in stream:
                row=json.loads(line)
                if row["type"]!="cluster" or row["field"]!=0 or row["cluster"]%4>=2:continue
                c=row["cluster"]
                check(c not in values and len(row["net"])==8,"invalid independent cluster")
                values[c]=sum(row["net"])/16
                if arm.startswith("late-"):
                    for i,counts in enumerate(row["support"]):
                        for j,count in enumerate(counts):support[i][j]+=count
        check(len(values)*2==native_n,"wrong IID subset")
        allvalues[arm]=[values[c] for c in sorted(values)]
        result[arm]=interval(allvalues[arm])
    for t in ("early","late"):
        vals=[sum(z)/3 for z in zip(*(allvalues[f"{t}-{s}"] for s in (11,22,33)))]
        allvalues[t]=vals
        result[t]=interval(vals)
        check(abs(result[t]["bb100"]-official["results"]["iid"]["by_source"]["rank_price_tree"][t]["bb100"])<1e-8,"pooled return")
    result["late_minus_fold"]=interval([x-y for x,y in zip(allvalues["late"],allvalues["fold"])])
    result["gain"]=interval([x-y for x,y in zip(allvalues["late"],allvalues["early"])])
    result["late_support_by_street_matched_empty_missing"]=support
    return result


def check_mirror():
    cfg=read(OUT/"mirror-config.json")
    sched=read(GENERATED/"zoom8-mixed-holdout-v2"/"confirm.json")
    fixtures={f["id"]:f for f in read(OUT/"fixtures.json")}
    seen=set()
    incomes=[]
    total_streets=Counter()
    cats=Counter()
    fresh_keys={}
    controls=Counter()
    for line in (OUT/"mirror.jsonl").open("rb"):
        row=json.loads(line)
        r=row["result"]
        if "fixture" in row:
            tag=row["fixture"]
            value=fixtures[tag]
            check(r["path"]==value["prefix"],"fixture path mismatch")
            if tag.startswith("pair_"):
                rank=int(tag[5:])
                check(r["actor"]==3 and r["bucket"]==rank and r["hole"]==[4*rank,4*rank+1],
                      "wrong pocket rank, class, card transport or actor")
                # 169-bucket native equal-rank classes must all be distinct.
                fresh_keys[tag]=(r["bucket"],r["rank_choice"])
                strength=.48+rank/24
                hurdle=.30+.60*400/1100+6*.018
                check(r["rank_choice"]==(0 if strength<hurdle else 2 if strength>.78 else 1),
                      "pair rank scale, forced-call price or first raise differs")
            else:
                s=ref.state_ref.State(value["deck"],7,value["stacks"])
                for a in value["prefix"]:s.apply(ref.menu(s,cfg["sizing"])[a])
                paid=min(s.to_call(),s.stacks[s.actor])
                max_commit=s.total[s.actor]+paid
                eligible=max_commit+sum(min(u,max_commit) for i,u in enumerate(s.total) if i!=s.actor)
                check(r["actor"]==s.actor==4 and r["street"]==1 and r["category"]==1 and r["rank_choice"]==0
                      and s.to_call()==r["call"]==31050 and paid==1050 and eligible==20700,"short call fixture")
                fresh_keys[tag]=r
            continue
        c=row["c"]
        require_deck=ref.deck(sched["deck_seed"],c)
        st=ref.state_ref.State(require_deck,7,sched["stacks"][c])
        last_street=None
        check(c not in seen and c%4<2 and len(r["path"])==len(r["categories"]),"wrong mirror case")
        seen.add(c)
        for a,kind in zip(r["path"],r["categories"]):
            street=st.street
            menu=ref.menu(st,cfg["sizing"])
            actor=st.actor
            expected=ref.opponent(0,st,menu,.37)
            category=ref.math_ref.rank_cards([*st.holes[actor],*st.board])[0] if street else None
            check(category==kind and a==expected,"native rank category or policy disagrees with oracle")
            if kind is not None: cats[str(kind)]+=1
            total_streets[str(street)]+=1
            st.apply(menu[a])
            last_street=street
        check(st.terminal,"incomplete mirrored path")
        paid=ref.math_ref.settle(st.total,st.folded,st.holes,require_deck[16:21],7,500,2000,False,
                                 len(st.live)>1 or last_street>0)
        check(r["rake"]==paid["rake"] and r["net"]==paid["utilities"] and
              sum(r["net"])==-r["rake"],"independent eight-seat settlement mismatch")
        controls["facing_price"]+=r["facing_price"]
        controls["above_remaining_stack"]+=r["over_stack"]
        incomes.append(sum(r["net"])/16)
    check(len(seen)==cfg["audit_confirm_count"]//2 and
          fresh_keys["eligible_sidepot_price"]==fresh_keys["hidden_and_future_permutation"],"hidden input changed key/action")
    check(len({v[0] for k,v in fresh_keys.items() if k.startswith("pair_")})==13,"pocket pairs merge")
    return dict(mirror_bb100=interval(incomes),seat_payoffs_checked=len(seen)*8,
                decisions_by_street=total_streets,rank_categories_checked=cats,mirror_short_calls=controls,
                two_equivalent_flop_price_inputs=fresh_keys["eligible_sidepot_price"],
                gross_to_call_price=31050/80700,cap_only_price=1050/50700,eligible_price=1050/20700,
                capped_opponent_action="call",unchanged_rank_action="fold",exact_pair_fixtures=13)


def check_price():
    raw={}
    by_seed={}
    totals=[[0]*7 for _ in range(3)]
    diff_net=[0]*3
    baseline_checked=0
    for s in (11,22,33):
        original={}
        with (OUT/f"gold-{s}.jsonl").open("rb") as gold:
            h=json.loads(next(gold))
            check(h["arm"]==f"late-{s}" and h["deals"]==4096,"wrong fresh model")
            for line in gold:
                row=json.loads(line)
                if row["type"]=="cluster" and row["field"]==0:original[row["cluster"]]=(row["net"],row["rake"])
        vals=[[],[],[]]
        with (OUT/f"price-{s}.jsonl").open("rb") as stream:
            for expected,line in enumerate(stream):
                r=json.loads(line)
                check(r["c"]==expected and len(r["arms"])==3,"fresh clusters out of order")
                for i,hands in enumerate(r["arms"]):
                    check(len(hands)==8,"missing seat")
                    if i==0:
                        check(([h[0] for h in hands],[h[1] for h in hands])==original[expected],"original native disagrees")
                        baseline_checked+=8
                    vals[i].append(sum(h[0] for h in hands)/16)
                    for seat,(pay,rake,counters) in enumerate(hands):
                        check(0<=rake<=2000 and len(counters)==7,"invalid counterfactual")
                        for j,n in enumerate(counters):totals[i][j]+=n
                        if pay!=r["arms"][0][seat][0]:diff_net[i]+=1
        check(all(len(v)==4096 for v in vals),"fresh case count")
        by_seed[str(s)]=interval([b-a for a,b in zip(vals[0],vals[2])])
        raw[s]=vals
    pool=[[sum(v)/3 for v in zip(*(raw[s][arm] for s in (11,22,33)))] for arm in range(3)]
    return dict(fresh_deals=4096,population="independent uniform 50–300BB ticks, paid blind unchanged",
                frozen_baseline_exact_net_and_rake_seat_hands=baseline_checked,native_three_arm_hands=3*baseline_checked,
                net_bb100=[interval(v) for v in pool],cap_only_gain=interval([b-a for a,b in zip(pool[0],pool[1])]),
                cap_and_eligible_gain=interval([b-a for a,b in zip(pool[0],pool[2])]),
                eligible_vs_cap_only=interval([b-a for a,b in zip(pool[1],pool[2])]),
                joint_change_by_seed=by_seed,net_changed_vs_baseline=diff_net,
                counts_by_arm=dict(zip(("gross","cap_only","cap_and_eligible"),totals)),
                counter_labels=["opponent_decisions","facing_price","uncapped_price_exceeds_stack",
                                "gross_vs_cap_only_action_change","gross_fold_to_eligible_call","gross_call_to_eligible_fold",
                                "cap_only_vs_cap_and_eligible_action_change"])


def make_report():
    result=dict(original_confirm_rank=calc_official(),rank_mirror=check_mirror(),fresh_price=check_price())
    for f in ("mirror-config.json","dev.json","fresh-freeze.json","fixtures.json","mirror.jsonl",
              *(f"{k}-{s}.jsonl" for k in ("gold","price") for s in (11,22,33))):
        result.setdefault("source_sha256",{})[f]=sha(OUT/f)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare",type=Path)
    args=parser.parse_args()
    result=make_report()
    if args.compare:
        check(result==read(args.compare),"recomputed values differ from archived receipt")
    else:
        with (OUT/"verified.json").open("x",encoding="utf-8") as dest:json.dump(result,dest,indent=2)
    print(json.dumps(result,indent=2))
