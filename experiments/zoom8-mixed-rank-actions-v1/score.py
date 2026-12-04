"""Paired deal-cluster action attribution. Positive intervention deltas mean replacing actions helped."""
from math import factorial
from pathlib import Path
from statistics import NormalDist
import json
import numpy as np
from run import COUNT,HERE,OUT,SEEDS,check,publish,read,sha

STREETS=("preflop","flop","turn","river")
ACTIONS=("fold","check","call","allin_call","raise","shove")


def rows(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def summary(x,qn=None):
    x=np.asarray(x,dtype=float)
    avg=float(x.mean())
    se=float(x.std(ddof=1)/np.sqrt(len(x)))
    res=dict(bb100=avg,ci95=[avg-1.96*se,avg+1.96*se])
    if qn:
        q=NormalDist().inv_cdf(1-.025/qn)
        res["family95"]=[avg-q*se,avg+q*se]
    return res


def main():
    f=read(OUT/"freeze.json")
    official={}
    for tag in ("fold",*(f"late-{s}" for s in SEEDS)):
        p=OUT/f"official-{tag}.jsonl"
        check(read(p.with_suffix(".receipt.json"))["raw_sha256"]==sha(p),"wrong original file")
        official[tag]={r["cluster"]:r for r in rows(p) if r["type"]=="cluster" and r["field"]==0}
        check(len(official[tag])==COUNT,"missing comparator")
    values=[]; triggered=[]; changed=[]; names=None; full=0; totals={}
    for seed in SEEDS:
        path=OUT/f"seed-{seed}.jsonl"
        check(read(path.with_suffix(".receipt.json"))["raw_sha256"]==sha(path),"diagnostic file digest")
        points=[];trigs=[];changes=[]
        for row in rows(path):
            if row["type"]=="header":
                check(row["seed"]==seed and row["model_sha256"]==f["models"][f"late-{seed}"]["sha256"],"policy hash")
                if names is None:names=row["names"]
                check(names==row["names"] and len(set(names))==len(names),"arms")
            elif row["type"]=="summary":
                check(row["clusters"]==COUNT and row["illegal"]==row["terminal_errors"]==0,"error counter")
                full+=row["hands"]
            else:
                c=row["c"]
                check(c==len(points) and len(row["arms"])==len(names),"cluster order")
                late=official[f"late-{seed}"][c];fold=official["fold"][c];ref=row["ledger"]
                check(row["arms"][0][0]==late["net"] and row["late_rake"]==late["rake"],"baseline parity")
                check(row["arms"][15][0]==fold["net"] and row["passive_rake"]==fold["rake"],"passive parity")
                visits=np.array(ref["act"]).sum(2)
                check(np.array_equal(visits,np.array(late["support"])),"per-street per-source visitation parity")
                net=sum(late["net"])
                check(net==ref["refund"]+ref["award"]-ref["forced"]-sum(ref["paid"])==sum(ref["ending"])==
                      sum(ref["fold_or_survive"]) and sum(ref["paid"])==np.sum(ref["by_action_paid"]),"exact ledger")
                for k,v in ref.items():
                    if k not in totals:totals[k]=np.zeros_like(np.array(v,dtype=np.int64))
                    totals[k]+=np.array(v,dtype=np.int64)
                points.append([sum(x[0])/16 for x in row["arms"]]) # 8 seats and 200 ticks/BB × 100.
                trigs.append([x[1]/8 for x in row["arms"]]);changes.append([x[2]/8 for x in row["arms"]])
        check(len(points)==COUNT,"incomplete cluster run")
        values.append(points);triggered.append(trigs);changed.append(changes)
    byseed=np.array(values)
    y=byseed.mean(0)
    trig=np.array(triggered).mean((0,1))
    changes=np.array(changed).mean((0,1))
    effects={}
    for j,name in enumerate(names):
        effects[name]=dict(net=summary(y[:,j]),delta=summary(y[:,j]-y[:,0],len(names)-1),
                           changed_hands_per100=float(100*trig[j]),actions_changed_per100=float(100*changes[j]),
                           seed_delta=[summary(q[:,j]-q[:,0]) for q in byseed])
    shapley={}
    for i,label in enumerate(STREETS):
        g=np.zeros(COUNT)
        for m in range(16):
            if m&(1<<i):continue
            n=m.bit_count()
            g+=(y[:,m|(1<<i)]-y[:,m])*factorial(n)*factorial(3-n)/factorial(4)
        shapley[label]=g
    check(np.allclose(sum(shapley.values()),y[:,15]-y[:,0]),"street efficiency")
    matched=y[:,names.index("matched-pass")];unsupported=y[:,names.index("unsupported-pass")]
    s1=(matched-y[:,0]+y[:,15]-unsupported)/2;s2=(unsupported-y[:,0]+y[:,15]-matched)/2
    check(np.allclose(s1+s2,y[:,15]-y[:,0]),"source efficiency")
    hands=COUNT*len(SEEDS)*8
    def money(a):return (a/(2*hands)).tolist()
    led=dict(forced=money(totals["forced"]),action_paid_by_street=money(totals["by_action_paid"]),
             paid_by_street=money(totals["paid"]),refund=money(totals["refund"]),pot_award_after_rake=money(totals["award"]),
             net_by_last_table_action=money(totals["ending"]),net_by_hero_fold_or_survive=money(totals["fold_or_survive"]),
             end_hands=totals["end_count"].tolist(),fold_or_survive_hands=totals["fold_count"].tolist(),
             action_source_counts=totals["act"].tolist())
    result=dict(freeze_sha256=sha(OUT/"freeze.json"),driver_sha256=sha(HERE/"driver.rs"),n_deal_clusters=COUNT,
                model_seeds=list(SEEDS),reference_hands=hands,pure_and_passive_identical_with_official=True,
                original_net_and_rake_values_checked=2*2*hands,checked_visited_sources=True,
                controlled_full_hands=full,illegal_actions=0,settlement_errors=0,
                source_order=["matched","empty","missing"],actions=list(ACTIONS),streets=list(STREETS),
                ledger=led,early_checkpoint_intervention=False,interventions=effects,
                passive_replacement_shapley_street={k:summary(v,4) for k,v in shapley.items()},
                passive_replacement_shapley_source={"matched":summary(s1,2),"unsupported":summary(s2,2)},
                raw_sha256={p.name:sha(p) for p in sorted(OUT.glob("*.jsonl"))})
    publish(HERE/"result.json",result)
    print("baseline",effects["late"]["net"],"passive",effects["pass-all"]["net"])
    print("Shapley source",result["passive_replacement_shapley_source"],"streets",result["passive_replacement_shapley_street"])
    for k in names[16:]:
        print(k,round(effects[k]["delta"]["bb100"],1),[round(x,1) for x in effects[k]["delta"]["ci95"]],
              round(effects[k]["changed_hands_per100"],2))


if __name__=="__main__":
    main()
