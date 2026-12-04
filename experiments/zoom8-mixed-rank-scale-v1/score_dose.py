"""Independent deal-cluster dose analysis with the frozen V2 reference for raw traces."""
from math import sqrt
from pathlib import Path
from statistics import NormalDist
import numpy as np
from design import FIELDS, N, SEEDS, STAGES, check, read, sha
from score import compare, depth_delta, interval, load_arm, summarize_support, tails

NORMAL=NormalDist()
STAGE_NAMES=("short",*(f"at{n}" for n in STAGES))
PAIRS=dict(horizon_control=("short","at262144"),first_increment=("at262144","at1048576"),
           second_increment=("at1048576","at4194304"),full_span=("at262144","at4194304"))


def net_stat(v):
    n=len(v)
    return interval(v.reshape(n,-1).mean(axis=1)/200)


def model_stats(v,fold):
    t,_=tails(v.reshape(len(v),-1)/200)
    return dict(net=net_stat(v),minus_fold=net_stat(v-fold),tail=t)


def ci95_family(stat,n_tests):
    z=NORMAL.inv_cdf(1-.05/(2*n_tests))
    m,s=stat["bb100"],stat["se_bb100"]
    return [m-z*s,m+z*s]


def model_report(v,fold,visits,stacks):
    summary=model_stats(v,fold)
    summary["fields"]={field:model_stats(v[:,:,k:k+1],fold[:,:,k:k+1]) for k,field in enumerate(FIELDS)}
    summary["seeds"]={str(seed):dict(pooled=net_stat(v[:,j]),by_field={f:net_stat(v[:,j,k])
                     for k,f in enumerate(FIELDS)}) for j,seed in enumerate(SEEDS)}
    summary["coverage"]=summarize_support(visits)
    summary["coverage_by_field"]={f:summarize_support(visits[:,:,k:k+1]) for k,f in enumerate(FIELDS)}
    summary["starting_stack_loss_pct"]=float(100*np.mean(v==-stacks[:,None,None,:]))
    return summary


def disp(before,after,fold,stacks,visits,name):
    def paired(a,b,z,m):
        val=compare(a,b,z,stacks)
        h=val["gain"]
        if name in ("first_increment","second_increment"):
            h["simultaneous_ci95"]=ci95_family(h,m)
            h["family_size"]=m
        return val
    out=paired(before,after,fold,6)
    out["fields"]={f:paired(before[:,:,k:k+1],after[:,:,k:k+1],fold[:,:,k:k+1],2 if k==0 else 6)
                   for k,f in enumerate(FIELDS)}
    out["seeds"]={str(seed):dict(pooled=net_stat(after[:,j]-before[:,j]),by_field={
        f:net_stat(after[:,j,k]-before[:,j,k]) for k,f in enumerate(FIELDS)})
        for j,seed in enumerate(SEEDS)}
    out["depths"]={label:depth_delta(before,after,mask) for label,mask in (
            ("50_to_under_100BB",stacks<20000),("100_to_under_200BB",(stacks>=20000)&(stacks<40000)),
            ("200_to_300BB",stacks>=40000))}
    return out


def adjudicate(models,deltas):
    a,b,full=(deltas[k] for k in ("first_increment","second_increment","full_span"))
    late=models["at4194304"]
    rank=FIELDS[0]
    # Local learning trend and conditional server research require different strengths of evidence.
    last=b["fields"][rank]["gain"]
    first=a["fields"][rank]["gain"]
    seeds=sum(x["by_field"][rank]["bb100"]>0 for x in b["seeds"].values())
    pooled_ci=ci95_family(full["gain"],2)
    by_source={k:v["gain"]["ci95"] for k,v in full["fields"].items()}
    requirements=dict(
        first_rank_improves_adjusted=first["simultaneous_ci95"][0]>0,
        final_rank_improves_adjusted=last["simultaneous_ci95"][0]>0,
        final_rank_useful=last["bb100"]>=25, final_rank_two_positive_seeds=seeds>=2,
        full_rank_increase=full["fields"][rank]["gain"]["ci95"][0]>0,
        latest_tail_no_credible_decline=b["tail"]["ci95"][1]>=0,
        budget_LAG_both_positive=all(late["fields"][f]["net"]["ci95"][0]>0 for f in FIELDS[1:]),
        budget_LAG_not_reliably_below_zero=all(late["fields"][f]["net"]["ci95"][1]>=0 for f in FIELDS[1:]),
        latest_rank_vs_fold_noninferior_25=late["fields"][rank]["minus_fold"]["ci95"][0]>-25,
        latest_rank_positive=late["fields"][rank]["net"]["ci95"][0]>0,
        latest_rank_beats_fold=late["fields"][rank]["minus_fold"]["ci95"][0]>0,
        full_pooled_practical=full["gain"]["bb100"]>=25 and pooled_ci[0]>0,
        full_pooled_repeat=2<=sum(x["pooled"]["bb100"]>0 for x in full["seeds"].values()),
        full_tail_no_credible_decline=full["tail"]["ci95"][1]>=0,
        full_tail_nondecreasing=full["tail"]["delta_cvar10_bb"]>=0,
        full_no_credible_source_decline=all(v[1]>=0 for v in by_source.values()),
        full_fold_control=full["late_minus_fold"]["ci95"][1]>=0,
        four_street_support=all(v["matched"]>0 for v in late["coverage"].values()))
    legacy=["full_pooled_practical","full_pooled_repeat","full_tail_no_credible_decline",
            "full_tail_nondecreasing","full_no_credible_source_decline","full_fold_control","four_street_support"]
    local=["final_rank_improves_adjusted","final_rank_useful","final_rank_two_positive_seeds","full_rank_increase",
           "latest_tail_no_credible_decline","budget_LAG_not_reliably_below_zero"]
    staged=list(dict.fromkeys([*local,"first_rank_improves_adjusted","latest_rank_vs_fold_noninferior_25",
                               "budget_LAG_both_positive",*legacy]))
    full_server=[*staged,"latest_rank_positive","latest_rank_beats_fold"]
    def gate(keys):
        return dict(passed=all(requirements[key] for key in keys),failed=[key for key in keys if not requirements[key]])
    return dict(criteria=requirements,latest_rank_positive_seeds=seeds,full_span_pooled_ci975=pooled_ci,
                iid_legacy_gate=gate(legacy),local_dose_evidence=gate(local),staged_hardware_evidence=gate(staged),
                full_hardware_evidence=gate(full_server),stress_supplement="not run for these long-horizon policies",
                server_economics="No off-machine sample, quotation or measured local infeasibility in this trial.",
                server_authorized=False)


def score(out,freeze):
    schedule=read(out/"confirm.json")
    n=freeze["deals"]
    check(n==N and len(schedule["stacks"])==n and sha(out/"confirm.json")==freeze["layouts_sha256"]["confirm"],"wrong dose domain")
    proof={}
    def verified(arm):
        raw=out/"confirm"/(arm+".jsonl")
        receipt=read(Path(str(raw)+".receipt.json"))
        net,visits,record=load_arm(out,"confirm",n,arm,freeze,schedule)
        check(receipt["raw_sha256"]==record["raw_sha256"],"wrong raw digest")
        proof[arm]=record
        return net,visits
    fold=verified("fold")[0][:,None,:,:]
    stacks=np.array(schedule["stacks"])
    mats={}
    rows={}
    for stage in STAGE_NAMES:
        arms=[verified(f"{stage}-{s}") for s in SEEDS]
        mats[stage]=np.stack([a[0] for a in arms],axis=1)
        rows[stage]=np.stack([a[1] for a in arms],axis=1)
    models={k:model_report(mats[k],fold,rows[k],stacks) for k in STAGE_NAMES}
    deltas={k:disp(mats[a],mats[b],fold,stacks,rows[b],k) for k,(a,b) in PAIRS.items()}
    return dict(phase="confirmation",iid_clusters=n,actual_complete_hands=n*3*8*len(proof),proof=proof,
                results=dict(models=models,contrasts=deltas,fold_by_source={f:net_stat(fold[:,:,k])
                    for k,f in enumerate(FIELDS)}),economic_gates=adjudicate(models,deltas))
