"""Verify mixed-stack raw integer outcomes and compare frozen policies by paired deal."""
from collections import Counter
from math import ceil, sqrt
from statistics import NormalDist
import numpy as np

from protocol import FIELDS, SEEDS, STRATA, check, read, sha
import reference


def interval(bb_per_deal):
    v=np.asarray(bb_per_deal,dtype=float)
    check(v.ndim==1 and len(v)>=2,"paired deal clusters required")
    point=float(100*v.mean())
    se=float(100*v.std(ddof=1)/sqrt(len(v)))
    return dict(bb100=point,ci95=[point-1.96*se,point+1.96*se],se_bb100=se,deals=len(v))


def tails(x):
    data=np.asarray(x,dtype=float)
    check(data.ndim==2,"deal rows are needed for lower-tail uncertainty")
    n=data.size
    mass=n/10
    idx=int(mass)
    flat=data.ravel().copy()
    flat.partition(idx)
    cut=float(flat[idx])
    cvar=float((flat[:idx].sum()+(mass-idx)*cut)/mass)
    # Lower expected shortfall's influence with the marginal cut held fixed.
    influence=10*np.minimum(cut,data).mean(axis=1)
    return dict(cvar10_bb=cvar,worst10_mean_bb=float((flat[:idx].sum()+(0 if mass==idx else cut))/ceil(mass)),
                worst_hand_bb=float(flat.min()),quantile_bb=cut),influence


def compare(early,late,fold,stacks):
    # Each array has shape (deal, seed, opponent source, Hero seat).
    n,width=early.shape[0],early[0].size
    a=early.reshape(n,width)/200
    b=late.reshape(n,width)/200
    control=np.broadcast_to(fold,early.shape).reshape(n,width)/200
    start=np.broadcast_to(stacks[:,None,None,:],early.shape).reshape(n,width)
    ea,x=tails(a)
    eb,y=tails(b)
    tail_delta=eb["cvar10_bb"]-ea["cvar10_bb"]
    half=1.96*(y-x).std(ddof=1)/sqrt(n)
    bust_a=(early.reshape(n,width)==-start).mean(axis=1)
    bust_b=(late.reshape(n,width)==-start).mean(axis=1)
    return dict(early=interval(a.mean(axis=1)),late=interval(b.mean(axis=1)),
        gain=interval((b-a).mean(axis=1)),late_minus_fold=interval((b-control).mean(axis=1)),
        tail=dict(early=ea,late=eb,delta_cvar10_bb=tail_delta,ci95=[float(tail_delta-half),float(tail_delta+half)]),
        whole_stack_loss=dict(early_pct=float(100*bust_a.mean()),late_pct=float(100*bust_b.mean()),
            change_pp=interval(bust_b-bust_a)))


def depth_delta(early,late,mask):
    # A seat-depth bin has a variable count per layout; compute a cluster ratio interval.
    x=(late-early).mean(axis=(1,2))/200
    n=len(x)
    count=mask.sum(axis=1)
    check(count.sum()>0,"empty Hero depth bin")
    total=(x*mask).sum(axis=1)
    mean=float(total.sum()/count.sum())
    influence=(total-mean*count)/count.mean()
    half=float(196*influence.std(ddof=1)/sqrt(n))
    return dict(hero_seat_layouts=int(count.sum()),gain_bb100=100*mean,ci95=[100*mean-half,100*mean+half])


def load_arm(base,phase,n,arm,freeze,schedule):
    import json
    raw=base/phase/(arm+".jsonl")
    net=np.zeros((n,3,8),dtype=np.int64)
    visits=np.zeros((n,3,4,3),dtype=np.int64)
    seen=np.zeros((n,3),dtype=bool)
    audits=0
    wanted={}
    ended=False
    with raw.open("rb") as stream:
        header=json.loads(next(stream))
        check(header==dict(type="header",arm=arm,model_sha256=freeze["models"].get(arm,{}).get("sha256"),
            phase=phase,deals=n,deck_seed=schedule["deck_seed"],schedule_sha256=freeze["layouts_sha256"][phase],
            game=freeze["game"],sizing=freeze["sizing"]),"unregistered arm, size, rules or schedule")
        for line in stream:
            row=json.loads(line)
            check(not ended,"rows after terminal summary")
            if row["type"]=="summary":
                check(row==dict(type="summary",complete_hands=n*24,illegal=0,settlement_errors=0),"invalid summary")
                ended=True
                continue
            c,j=row["cluster"],row["field"]
            check(row["type"]=="cluster" and type(c) is int and 0<=c<n and type(j) is int and 0<=j<3
                  and not seen[c,j] and row["stacks"]==schedule["stacks"][c],"duplicate cluster or mismatched starting stacks")
            s=row["stacks"]
            vals=np.asarray(row["net"])
            rake=np.asarray(row["rake"])
            counters=np.asarray(row["support"])
            check(vals.shape==rake.shape==(8,) and vals.dtype.kind==rake.dtype.kind=="i"
                and np.all(vals>=-np.array(s)) and np.all(vals<=sum(s)-np.array(s))
                and np.all((rake>=0)&(rake<=2000)) and counters.shape==(4,3) and counters.dtype.kind=="i"
                and np.all(counters>=0),"invalid unit, shape or terminal range")
            if arm=="fold":
                check(np.all(vals>=-np.array([100,200,400,0,0,0,0,0])),"fold control made a voluntary commitment")
            if c<16:
                check(tuple(row["deck"])==reference.deck(schedule["deck_seed"],c) and len(row["audit"])==8,
                      "wrong deal source or audit seats")
                actual=np.zeros((4,3),dtype=int)
                for hero,h in enumerate(row["audit"]):
                    version=freeze["models"].get(arm,{}).get("rules","zoom8-mixed-depth-v1")
                    actual+=reference.trace(h,schedule["deck_seed"],c,j,hero,arm,s,freeze["sizing"],vals[hero],rake[hero],wanted,version)
                    audits+=1
                check(np.array_equal(actual,counters),"sampled lookup source counts differ")
            net[c,j]=vals
            visits[c,j]=counters
            seen[c,j]=True
    check(seen.all() and ended,"incomplete raw data")
    checked=reference.disk_witnesses(freeze["models"][arm]["file"],wanted) if arm in freeze["models"] else 0
    return net,visits,dict(raw_sha256=sha(raw),independently_replayed_hands=audits,independent_export_keys=checked)


def summarize_support(arr):
    total=arr.sum(axis=(0,1,2))   # sum over deals/seeds/sources
    return {s:dict(matched=int(v[0]),empty=int(v[1]),missing=int(v[2]),
              matched_fraction=float(v[0]/v.sum()) if v.sum() else None)
              for s,v in zip(("preflop","flop","turn","river"),total,strict=True)}


def score_phase(base,phase,n,freeze):
    fold,_,fproof=load_arm(base,phase,n,"fold",freeze,schedule:=read(base/(phase+".json")))
    uniform,_,uproof=load_arm(base,phase,n,"uniform",freeze,schedule)
    net={}
    supports={}
    proof={"fold":fproof,"uniform":uproof}
    primary_keys=[f"{stage}-{seed}" for stage in ("early","late") for seed in SEEDS]
    for key in primary_keys:
        net[key],supports[key],proof[key]=load_arm(base,phase,n,key,freeze,schedule)
    stacks=np.asarray(schedule["stacks"][:n])
    kinds=np.array([STRATA[i%4] for i in range(n)])
    early,late=[np.stack([net[f"{stage}-{s}"] for s in SEEDS],axis=1) for stage in ("early","late")]
    support={stage:np.stack([supports[f"{stage}-{s}"] for s in SEEDS],axis=1) for stage in ("early","late")}
    controls=fold[:,None,:,:]
    parts={}
    for name in ("iid","interior","boundary"):
        mask=kinds==name
        a,b,q,depth=early[mask],late[mask],controls[mask],stacks[mask]
        section=compare(a,b,q,depth)
        section["by_source"]={label:compare(a[:,:,i:i+1],b[:,:,i:i+1],q[:,:,i:i+1],depth)
                              for i,label in enumerate(FIELDS)}
        section["by_seed"]={str(s):compare(a[:,i:i+1],b[:,i:i+1],q,depth) for i,s in enumerate(SEEDS)}
        section["depth_groups"]={label:depth_delta(a,b,subset) for label,subset in (
            ("50_to_under_100BB",depth<20000),("100_to_under_200BB",(depth>=20000)&(depth<40000)),
            ("200_to_300BB",depth>=40000))}
        section["coverage"]={stage:summarize_support(values[mask]) for stage,values in support.items()}
        section["late_minus_random"]=interval((b-uniform[mask,None,:,:]).mean(axis=(1,2,3))/200)
        section["fold"]=interval(q.mean(axis=(1,2,3))/200)
        section["uniform"]=interval(uniform[mask].mean(axis=(1,2))/200)
        parts[name]=section
    steps=parts["iid"]["gain"]
    sd=steps["se_bb100"]*sqrt(steps["deals"])
    return dict(phase=phase,total_deals=n,all_completed_hands=n*len(FIELDS)*8*len(proof),
                independent_audit=proof,results=parts,iid_paired_cluster_sd_bb100=sd)


def power_plan(sd,design):
    inflation=design["power_sd_inflation"]
    sigma=sd*inflation
    effect=design["power_alternative_bb100"]
    threshold=design["practical_gain_bb100"]
    z80=NormalDist().inv_cdf(design["power"])
    # Success requires both estimate>=25 and estimate-1.96*SE>0.
    need=ceil(max((sigma*z80/(effect-threshold))**2,(sigma*(1.96+z80)/effect)**2))
    primary=max(design["minimum_confirm_iid_deals"],32*ceil(need/32))
    return dict(primary_iid_deals=primary,total_deals=2*primary,feasible=2*primary<=design["max_confirm_deals"],
        development_sd_bb100=sd,design_sd_bb100=sigma,alternative_bb100=effect,
        expected_primary_pass_probability=NormalDist().cdf((effect-max(threshold,1.96*sigma/sqrt(primary)))/(sigma/sqrt(primary))) if sigma else 1.,
        note="Power targets the primary gain only at the specified true effect, not every subgroup or safety gate.")


def decision(results,practical):
    primary=results["iid"]
    gain=primary["gain"]
    risk=primary["tail"]
    positives=sum(v["gain"]["bb100"]>0 for v in primary["by_seed"].values())
    failures=[]
    if gain["ci95"][1]<practical:
        failures.append("practical overall gain excluded")
    if primary["late_minus_fold"]["ci95"][1]<0:
        failures.append("late strategy demonstrably below fold/free-check")
    if risk["ci95"][1]<0:
        failures.append("lower-tail regression")
    for name,row in {**primary["by_source"],**{k:v for k,v in results.items() if k!="iid"}}.items():
        if row["gain"]["ci95"][1]<0:
            failures.append("credible decline: "+name)
    pending=[]
    if gain["bb100"]<practical or gain["ci95"][0]<=0 or positives<2:
        pending.append("repeatable useful gain unproved")
    if risk["delta_cvar10_bb"]<0:
        pending.append("adverse CVaR10 estimate")
    if any(v["matched"]==0 for v in primary["coverage"]["late"].values()):
        pending.append("a street lacks learned-policy hits on unseen layouts")
    return dict(verdict="FAIL" if failures else "INCONCLUSIVE" if pending else "PASS",
                positive_seeds=positives,failures=failures,unresolved=pending)
