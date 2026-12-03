"""Paired V3 empirical policy mixture scoring. Replicate, seat, field and seed are nested in deal."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist
import sys

import numpy as np


HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"zoom8-mixed-holdout-v1"))
import reference

NORMAL=NormalDist()
PRIMARY=.9875
SECONDARY=.99375
SEEDS=(11,22,33)
FIELDS=("rank_price_tree","categorical_spend_budget","synthetic_stochastic_lag")


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def component(deck_seed,cluster,hero,rep,k):
    check(k in (16,64),"invalid component count")
    mix=reference.mix
    word=mix(deck_seed ^ 0xd69b50f7f56686d9 ^ mix(cluster+0x51) ^ mix(hero+0x71) ^ mix(rep+0x91))
    return (word*k)>>64


def interval(ticks,level=.95):
    deals=np.asarray(ticks,dtype=np.float64)
    check(len(deals)>=2 and np.isfinite(deals).all(),"independent finite deal clusters required")
    means=deals.reshape(len(deals),-1).mean(axis=1)*.5
    point=float(means.mean())
    sd=float(means.std(ddof=1))
    se=sd/math.sqrt(len(means))
    z=NORMAL.inv_cdf((1+level)/2)
    return dict(bb100=point,lower=point-z*se,upper=point+z*se,sd_deal_bb100=sd,se_bb100=se,level=level,
                deals=len(means))


def tails(ticks):
    # Exact empirical CVaR including fractional quantile mass; uncertainty from independent deals.
    hands=np.asarray(ticks).reshape(len(ticks),-1)/200
    x=hands.flatten()
    mass=len(x)/10
    m=int(mass)
    x.partition(m)
    q=float(x[m])
    head=float(x[:m].sum())
    influence=10*np.minimum(hands,q).mean(axis=1)
    return dict(cvar10_bb=(head+(mass-m)*q)/mass,quantile_bb=q,
                worst10_mean_bb=(head+(q if m<mass else 0))/math.ceil(mass),
                worst_hand_bb=float(x.min())),influence


def tail_change(early,late):
    a,x=tails(early)
    b,y=tails(late)
    shift=b["cvar10_bb"]-a["cvar10_bb"]
    se=float((y-x).std(ddof=1))/math.sqrt(len(x))
    half=NORMAL.inv_cdf(.975)*se
    return dict(early=a,late=b,change_bb=shift,lower=shift-half,upper=shift+half)


def power_plan(primary_sd,pooled_sd,budget_sd):
    primary_sd,pooled_sd,budget_sd=(1.15*sd for sd in (primary_sd,pooled_sd,budget_sd))
    z=NORMAL.inv_cdf((1+PRIMARY)/2)
    z2=NORMAL.inv_cdf((1+SECONDARY)/2)
    z80=NORMAL.inv_cdf(.8)
    z90=NORMAL.inv_cdf(.9)
    primary_n=max((primary_sd*z80/25)**2,(primary_sd*(z+z80)/50)**2)
    path_a=(pooled_sd*(z2+z80)/50)**2
    path_b=max((budget_sd*(z2+z90)/50)**2,(pooled_sd*(z2+z90)/25)**2)
    n=max(1024,32*math.ceil(max(primary_n,min(path_a,path_b))/32))
    def chance(sd,margin,critical_z):
        return NORMAL.cdf(margin*math.sqrt(n)/sd-critical_z) if sd else 1.
    primary=min(chance(primary_sd,25,0),chance(primary_sd,50,z))
    p_budget=chance(budget_sd,50,z2)
    p_ni=chance(pooled_sd,25,z2)
    return dict(primary_iid_deals=n,total_blind_deals=2*n,feasible=2*n<=24576,
        primary_probability=primary, path_A_probability=chance(pooled_sd,50,z2),
        path_B_budget_probability=p_budget,path_B_pooled_NI_probability=p_ni,
        path_B_joint_lower_bound=max(0.,p_budget+p_ni-1),
        inflated_sd=dict(primary=primary_sd,pooled=pooled_sd,budget=budget_sd),
        note="Primary and economic paths powered separately. Combined probability of every promotion gate is not 80%.")


def subset_report(arms,sel,fields=FIELDS,seeds=SEEDS):
    a,b,c,d,fold=(arms[k][sel] for k in ("bank_early","bank_late","legacy_early","legacy_late","fold"))
    gain=b-a
    late_economic=b-d
    def by_field(matrix):
        return {f:interval(matrix[:,:,j]) for j,f in enumerate(fields)}
    return dict(bank_early=interval(a),bank_late=interval(b),legacy_early=interval(c),legacy_late=interval(d),
        bank_gain=interval(gain,PRIMARY),legacy_gain=interval(d-c),late_bank_minus_legacy=interval(late_economic,SECONDARY),
        late_budget_bank_minus_legacy=interval(late_economic[:,:,1],SECONDARY),
        late_bank_minus_fold=interval(b-fold),fold=interval(fold),gain_by_field=by_field(gain),
        late_vs_legacy_by_field=by_field(late_economic),legacy_gain_by_field=by_field(d-c),
        gain_by_seed={str(seed):interval(gain[:,s]) for s,seed in enumerate(seeds)},
        bank_risk=tail_change(a,b),legacy_risk=tail_change(c,d))


def gate(parts,phase,late_support):
    main=parts["iid"]
    gain=main["bank_gain"]
    e=main["late_bank_minus_legacy"]
    b=main["late_budget_bank_minus_legacy"]
    tail=main["bank_risk"]
    period=main["gain_by_field"]
    positive=sum(v["bb100"]>0 for v in main["gain_by_seed"].values())
    plan=power_plan(gain["sd_deal_bb100"],e["sd_deal_bb100"],b["sd_deal_bb100"])
    reasons=[]
    if phase=="dev":
        if positive<2: reasons.append("fewer than two positive seed gains")
        reasons.extend(f"negative {f} stage gain" for f,v in period.items() if v["bb100"]<0)
        if tail["change_bb"] < -2 or tail["upper"] < 0: reasons.append("development lower-tail gate")
        if not plan["feasible"]: reasons.append("required clusters exceed ceiling")
        return dict(eligible_for_blind=not reasons,reasons=reasons,positive_seeds=positive,planning=plan,
                    primary_iid_deals=plan["primary_iid_deals"],total_blind_deals=plan["total_blind_deals"])
    failed=[]
    if gain["upper"]<25: failed.append("practical stage gain excluded")
    if main["late_bank_minus_fold"]["upper"]<0: failed.append("below fold/free-check")
    if tail["upper"]<0: failed.append("lower-tail regression")
    for f,v in period.items():
        if v["upper"]<0: failed.append("reliable source regression: "+f)
    for f in ("interior","boundary"):
        if parts[f]["bank_gain"]["upper"]<0: failed.append("reliable stress regression: "+f)
    if gain["bb100"]<25 or gain["lower"]<=0 or positive<2: reasons.append("primary practical gain not established")
    if tail["change_bb"]<0: reasons.append("adverse CVaR10 estimate")
    if min(late_support)<=0: reasons.append("a street has no positive-regret decisions")
    path_a=e["lower"]>0
    path_b=b["lower"]>0 and e["lower"]>-25
    if not path_a and not path_b: reasons.append("economic route not established")
    return dict(verdict="FAIL" if failed else "INCONCLUSIVE" if reasons else "PASS",
                failures=failed,reasons=reasons,positive_seeds=positive,path_A=path_a,path_B=path_b)


def integers(data,shape):
    a=np.asarray(data)
    check(a.shape==shape and a.dtype.kind in "iu","bad integer array shape or type")
    return a


def load_arm(root,arm,stage,phase,n,freeze,sched,layout_hash,draws):
    bank=arm.startswith("bank-")
    meta=freeze["models"].get(arm,{})
    replicas=4 if bank else 1
    k=(16 if stage=="early" else 64) if bank else 0
    net=np.empty((n,3,8,replicas),dtype=np.int32)
    support=np.empty((n,3,4,3),dtype=np.int32)
    uses=np.zeros(k,dtype=np.int64)
    seen=np.zeros((n,3),dtype=bool)
    ended=False
    wanted={}
    replayed=0
    file=root/(arm+".jsonl")
    rec=read(Path(str(file)+".receipt.json"))
    check(sha(file)==rec["raw_sha256"],"native output digest changed")
    if bank:
        import raw_witness
        manifest=Path(meta["file"])
        check(sha(manifest)==meta["sha256"],"component set changed")
    with file.open("rb") as stream:
        h=json.loads(next(stream))
        expected=dict(type="header",arm=arm,model_sha256=meta.get("sha256"),phase=phase,deals=n,
                      deck_seed=sched["deck_seed"],schedule_sha256=layout_hash,game=freeze["game"],sizing=freeze["sizing"])
        if bank: expected.update(replicates=4,bank_size=k)
        check(h==expected,"wrong native header or model")
        for line in stream:
            r=json.loads(line)
            check(not ended,"trailing outcome")
            if r["type"]=="summary":
                check(r==dict(type="summary",complete_hands=n*3*8*replicas,illegal=0,settlement_errors=0),"bad native summary")
                ended=True
                continue
            c,f=r["cluster"],r["field"]
            check(r["type"]=="cluster" and type(c) is int and type(f) is int and 0<=c<n and 0<=f<3
                  and not seen[c,f] and r["stacks"]==sched["stacks"][c],"repeated or wrong matched deal")
            stacks=integers(r["stacks"],(8,))
            if bank:
                v=integers(r["nets"],(4,8))
                rake=integers(r["rakes"],(4,8))
                ticket=integers(r["components"],(4,8))
                check(np.array_equal(ticket,draws[c]),"component changed with opponent, model, seat or stage")
                uses+=np.bincount(ticket.ravel().astype(np.int64),minlength=k)
            else:
                v=integers(r["net"],(8,))[None,:]
                rake=integers(r["rake"],(8,))[None,:]
            check(np.all(v>=-stacks) and np.all(v<=sum(stacks)-stacks) and
                  np.all((rake>=0)&(rake<=2000)),"rake or net ticks out of bounds")
            if arm=="fold":
                check(np.all(v>=-np.array([100,200,400,0,0,0,0,0])),"fold control paid voluntarily")
            visits=integers(r["support"],(4,3))
            check(np.all(visits>=0) and visits.max()<2**31,"invalid source counts")
            if c<16:
                check(tuple(r["deck"])==reference.deck(sched["deck_seed"],c),"audit deck mismatch")
                if bank:
                    measured=raw_witness.audit_row(r,h,wanted,manifest)
                else:
                    measured=np.zeros((4,3),dtype=np.int64)
                    check(len(r["audit"])==8,"missing audit seats")
                    for seat,hand in enumerate(r["audit"]):
                        measured+=reference.trace(hand,sched["deck_seed"],c,f,seat,arm,r["stacks"],h["sizing"],
                                                   v[0,seat],rake[0,seat],wanted,"zoom8-mixed-depth-v2")
                check(np.array_equal(measured,visits),"independent support mismatch")
                replayed+=8*replicas
            seen[c,f]=True
            net[c,f]=v.T
            support[c,f]=visits
    check(ended and seen.all(),"incomplete paired deal grid")
    if bank:
        keys=raw_witness.finish(manifest,wanted)
    elif meta:
        keys=reference.disk_witnesses(meta["file"],wanted)
    else:
        keys=0
    return net,support,dict(sha256=rec["raw_sha256"],exe_sha256=rec["exe_sha256"],
        independently_replayed_hands=replayed,export_key_audit=keys,component_uses=uses.tolist())


def score(freeze_path,raw,phase,n):
    freeze=read(freeze_path)
    layout=freeze_path.parent/(phase+".json")
    layout_hash=sha(layout)
    sched=read(layout)
    check(freeze["layouts_sha256"][phase]==layout_hash and sched["phase"]==phase,"schedule binding changed")
    check(tuple(freeze["seeds"])==SEEDS and tuple(freeze["fields"])==FIELDS,"wrong seeds or opponent sources")
    check(phase in ("dev","confirm") and (n==freeze["dev_deals"] if phase=="dev" else 0<n<=freeze["max_confirm_deals"]),
          "wrong development size or excessive confirm sample")
    check(n<=len(sched["stacks"]) and sched["stratum_cycle"]==["iid","iid","interior","boundary"],"wrong test population")
    check(freeze["primary_ci_level"]==PRIMARY and freeze["practical_gain_bb100"]==25
          and freeze["design_sd_inflation"]==1.15 and freeze["true_gain_for_power"]==50
          and freeze["primary_power"]==.8 and freeze["max_confirm_deals"]==24576,"frozen thresholds changed")
    if phase=="confirm":
        check(n%4==0,"confirm layout cycle incomplete")
    net={}
    proof={}
    coverage={}
    draws=np.array([[[component(sched["deck_seed"],c,h,r,64) for h in range(8)]
                      for r in range(4)] for c in range(n)],dtype=np.uint8)
    for family in ("bank","legacy"):
        for stage in ("early","late"):
            batches=[]
            supports=[]
            for seed in SEEDS:
                arm=("bank-" if family=="bank" else "")+stage+"-"+str(seed)
                outcomes,visits,proof[arm]=load_arm(raw,arm,stage,phase,n,freeze,sched,layout_hash,
                                                   draws//4 if stage=="early" and family=="bank" else draws)
                batches.append(outcomes)
                supports.append(visits)
            net[family+"_"+stage]=np.stack(batches,axis=1)
            coverage[family+"_"+stage]=np.stack(supports,axis=1)
    fold,_,proof["fold"]=load_arm(raw,"fold","",phase,n,freeze,sched,layout_hash,None)
    net["fold"]=fold[:,None,...]
    strata=np.array(sched["stratum_cycle"]*(n//4+1))[:n]
    results={name:subset_report(net,strata==name) for name in ("iid","interior","boundary")}
    iid=strata=="iid"
    support={k:v[iid].sum(axis=(0,1,2)).tolist() for k,v in coverage.items()}
    main=gate(results,phase,[r[0] for r in support["bank_late"]])
    return dict(version="zoom8-per-hand-policy-bank-score-v1",phase=phase,deal_clusters=n,freeze_sha256=sha(freeze_path),
                iid_coverage_by_street_source=support,results=results,proofs=proof,gate=main)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("freeze",type=Path)
    p.add_argument("raw",type=Path)
    p.add_argument("phase",choices=("dev","confirm"))
    p.add_argument("clusters",type=int)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    data=score(a.freeze,a.raw,a.phase,a.clusters)
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps(data["gate"]))


if __name__=="__main__":
    main()
