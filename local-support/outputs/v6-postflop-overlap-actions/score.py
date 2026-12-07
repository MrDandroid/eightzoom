"""Attribute LL-LC to observed decisions and enforce paired hand and archive identities."""
import argparse
from array import array
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
PREV = OUT.parent / "v6-overlap-attribution-100m" / "historical"
SEEDS = (11,22,33)
FIELDS = ("rank_price_tree","categorical_spend_budget","synthetic_stochastic_lag")
STREETS = ("preflop","flop","turn","river")
PRESSURE = ("free","bet","raise")
ACTIONS = ("fold","check","call","call_allin","bet","bet_allin","raise","raise_allin")
BINS = ("free","<=40%","40-60%","60-100%",">100%")
PRICES = ("free","<=15%","15-25%","25-35%",">35%")
STATUS = ("free","nonallin","allin")
Z = 1.959963984540054
BB = 200
# All partition codes refer to the same number of complete, dealt hands.
COLS = "seed cluster field hero first street facing size aggr_allin price_bin old new oldsize newsize marginal whole old_to new_to".split()
C = {name:i for i,name in enumerate(COLS)}

def check(test, message):
    if not test:
        raise ValueError(message)

def deck_open(p):
    return gzip.open(p,'rb') if p.suffix=='.gz' else p.open('rb')

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def pot_bin(num,den):
    check(num>0 and den>0, "nonpositive bet increment or price basis")
    return next((i+1 for i,p in enumerate((40,60,100)) if 100*num<=p*den),4)

def price_bin(price,pot):
    if price==0:
        return 0
    return next((i+1 for i,p in enumerate((15,25,35)) if 100*price<=p*(pot+price)),4)

def sample(weights,u):
    # The original Rust exported probabilities are f32, the cumulative arithmetic is f64.
    total=sum(weights)
    v=u*total
    for i,w in enumerate(weights):
        v-=w
        if v<0:
            return i
    return len(weights)-1

def sampled_action(e,which):
    probs = e[which+"_probs"]
    menu=e["menu"]
    i=e[which+"_index"]
    check(0<=i<len(menu)==len(probs) and 0<=e["u"]<1 and all(math.isfinite(v) and v>=0 for v in probs)
          and abs(sum(probs)-1)<2e-6 and probs[i]>0, "unusable probability or action index")
    exact=[float(np.float32(w)) for w in probs]
    check(sample(exact,e["u"])==i, "RNG-selected action differs from trace")
    a=menu[i]
    typ=e[which]
    to=e[which+"_to"]
    stack,commit,price=e["stack"],e["commit"],e["price"]
    if a=="Fold":
        check(price>0 and typ=="fold" and to==commit, "mapped fold mismatch")
        return ACTIONS.index(typ),0
    if a=="CheckCall":
        expected="check" if price==0 else ("call_allin" if stack==price else "call")
        check(typ==expected and to==commit+price, "mapped check/call mismatch")
        return ACTIONS.index(typ),0
    check(isinstance(a,dict) and a.get("RaiseTo")==to and to>e["wager"] and 0<to-commit<=stack, "mapped wager mismatch")
    expected="raise" if e["wager"]>0 else "bet"
    if to-commit==stack:
        expected+="_allin"
    check(typ==expected, "mapped wager/all-in class mismatch")
    return ACTIONS.index(typ),pot_bin(to-e["wager"],e["pot"]+price)

def archived(seed,n,deck):
    p=PREV/f'seed-{seed}.jsonl.gz'
    meta=json.loads((PREV/f'seed-{seed}-run.json').read_bytes())
    check(meta["compressed_sha256"]==digest(p) and deck==meta["deck_seed"] and n<=meta["clusters"],"archived identity")
    values=np.empty((n,3,2,2,8),dtype=np.int32)  # cluster,field,arm, (payoff,rake),hero
    seen=np.zeros(values.shape[:3],dtype=bool)
    with deck_open(p) as f:
        header=json.loads(next(f))
        for raw in f:
            if b'"type":"cluster"' not in raw or (b'"arm":"LL"' not in raw and b'"arm":"LC"' not in raw):
                continue
            r=json.loads(raw)
            ci=r["cluster"]
            if ci>=n:
                continue
            fi=FIELDS.index(r["field"])
            ai=("LC","LL").index(r["arm"])
            check(not seen[ci,fi,ai] and r["illegal_count"]==r["conservation_failures"]==0,"archive row")
            seen[ci,fi,ai]=True
            values[ci,fi,ai]=[r["returns_ticks"],r["rake_ticks"]]
    check(seen.all(),"archive missing rows")
    return header,values

def read_seed(p,seed,n,deck,archive):
    reference, old = archived(seed,n,deck) if archive else (None,None)
    seed_binding=json.loads((PREV/f'seed-{seed}-run.json').read_bytes())
    require_ids=set()
    seen=np.zeros((n,3),dtype=bool)
    events=array('q')
    diffs=check_hands=0
    gross=np.zeros((2,n,3),dtype=np.int64)
    with deck_open(p) as f:
        header=json.loads(next(f))
        check(header["type"]=="protocol" and header["clusters_per_field"]==n and header["deck_seed"]==deck
            and header["configuration"]["seed"]==seed and header["fields"]==3 and header["hero_rotations"]==8
            and header["original_bb_ticks"]==BB and header["models"]==seed_binding["models"]
            and header["model_sha256"]==dict(zip(seed_binding["models"],seed_binding["hashes"],strict=True)),
            "unexpected schedule, model or units")
        if reference:
            check(reference["configuration"]==header["configuration"] and reference["model_sha256"]==header["model_sha256"],"replay config/weights")
        summary=None
        for r in map(json.loads,f):
            kind=r["type"]
            if kind=="model_integrity":
                model=r["arm"]
                check(model in header["models"] and model not in require_ids and r["unchanged_after_evaluation"] and r["sha256"]==header["model_sha256"][model],"integrity mismatch")
                require_ids.add(model)
                continue
            if kind=="summary":
                check(summary is None,"duplicate summary")
                summary=r
                continue
            check(kind=="cluster","unknown trace row")
            ci,fi=r["cluster"],FIELDS.index(r["field"])
            check(0<=ci<n and not seen[ci,fi] and r["illegal_count"]==r["conservation_failures"]==0,"invalid cluster")
            seen[ci,fi]=True
            lc,ll,rc,rl=(r[k] for k in ("lc_ticks","ll_ticks","lc_rake","ll_rake"))
            check(all(len(v)==8 for v in (lc,ll,rc,rl)) and all(0<=x<=1000 for x in (*rc,*rl)), "invalid return/rake")
            gross[:,ci,fi] = (sum(lc),sum(ll))
            if old is not None:
                check(old[ci,fi].tolist()==[[lc,rc],[ll,rl]],f"payoff or rake differs from old archive seed {seed}, {ci}/{fi}")
            check_hands+=8
            previous={}
            for e in r["events"]:
                h=e["hero"]
                check(0<=h<8 and e["street"] in (1,2,3) and e["old_index"]!=e["new_index"],"invalid divergence")
                prior_y,prior_r,prior_step,prior_street=previous.get(h,(lc[h],rc[h],0,0))
                first=h not in previous
                check((e["old_cf_ticks"],e["old_cf_rake"])==(prior_y,prior_r) and e["step"]>prior_step and e["street"]>=prior_street,
                      "counterfactual payoff/rake chain broken")
                previous[h]=e["new_cf_ticks"],e["new_cf_rake"],e["step"],e["street"]
                marginal=e["new_cf_ticks"]-e["old_cf_ticks"]
                price,uncapped,stack,pot=e["price"],e["uncapped_price"],e["stack"],e["pot"]
                check(price==min(uncapped,stack) and uncapped==max(e["wager"]-e["commit"],0) and pot>0,"invalid price")
                facing=PRESSURE.index(e["facing"])
                pa=e["pressure"]
                if not facing:
                    check(price==0 and pa is None,"free state with pressure")
                    sz=0
                    ai=0
                else:
                    check(price>0 and pa and pa["increment"]==pa["to"]-pa["previous"] and pa["to"]==e["wager"]
                          and pa["pot"]>0 and pa["call"]>=0 and ((facing==1)==(pa["previous"]==0)), "faced action history mismatch")
                    sz=pot_bin(pa["increment"],pa["pot"]+pa["call"])
                    ai=2 if pa["allin"] else 1
                a,sa=sampled_action(e,"old"); b,sb=sampled_action(e,"new")
                # Target in chips distinguishes changing bet amounts within a common action category.
                check((a,e["old_to"])!=(b,e["new_to"]), "branch differs only by duplicate physical action")
                events.extend((SEEDS.index(seed),ci,fi,h,int(first),e["street"],facing,sz,ai,price_bin(price,pot),a,b,sa,sb,marginal,
                               (ll[h]-lc[h]) if first else 0,e["old_to"],e["new_to"]))
            for h in range(8):
                last=previous.get(h,(lc[h],rc[h],0,0))[:2]
                check(last==(ll[h],rl[h]),"unchanged hand differs or last CF not LL")
            diffs+=len(previous)
        check(seen.all() and summary and summary["accepted"] and summary["illegal_count"]==summary["conservation_failures"]==0
              and summary["complete_hand_pairs"]==n*24 and summary["decision_events"]==len(events)//len(COLS)
              and require_ids==set(header["models"]), "missing or invalid summary")
    m=np.frombuffer(events,dtype=np.int64).reshape(-1,len(COLS))
    dtotal=int((gross[1]-gross[0]).sum())
    check(int(m[:,C["whole"]].sum())==int(m[:,C["marginal"]].sum())==dtotal and int(m[:,C["first"]].sum())==diffs,"block additivity")
    return m,gross,dict(seed=seed,complete_hand_pairs=check_hands,whole_changed_action_hands=diffs,
                         visited_action_divergences=len(m),archived_payoffs_and_rakes_exact=bool(archive),sha256=digest(p))

LABELS={"street":STREETS,"facing":PRESSURE,"size":BINS,"aggr_allin":STATUS,"price_bin":PRICES,"field":FIELDS,"old":ACTIONS,"new":ACTIONS,
        "oldsize":BINS,"newsize":BINS}
PARTS={
    "overall":(),"street":("street",),"facing":("facing",),"by_field":("field",),
    "facing_size":("facing","size"),"facing_allin":("facing","aggr_allin"),"price_bin":("price_bin",),
    "old_new":("old","new"),"street_facing":("street","facing"),"street_facing_size":("street","facing","size"),
    "pressure_to_action":("facing","old","new"),"street_old_new":("street","old","new"),
    "size_to_action":("facing","size","old","new"),"street_pressure_action":("street","facing","old","new"),
    "size_switch":("old","oldsize","new","newsize"),
    "source_street":("field","street"),"source_actions":("field","old","new"),
    "street_aggr_allin":("street","facing","aggr_allin"),"aggr_allin_actions":("facing","aggr_allin","old","new"),
    "street_size_action":("street","facing","size","old","new")
}

def partition(m,delta,cols,n,total_hands,hand):
    group=np.zeros(len(m),dtype=np.int64)
    for k in cols:
        group=group*len(LABELS[k])+m[:,C[k]]
    keys,inv=np.unique(group,return_inverse=True)
    if not len(keys):
        return []
    ci=m[:,C["cluster"]]
    cell,cell_inv=np.unique(inv*n+ci,return_inverse=True)
    scaled=np.bincount(cell_inv,weights=delta)
    sums=np.bincount(cell//n,weights=scaled,minlength=len(keys))
    counts=np.bincount(inv,minlength=len(keys))
    assert int(np.sum(sums))==int(delta.sum())
    sumsqs=np.bincount(cell//n,weights=scaled*scaled,minlength=len(keys))
    # Hand ID space covers all 3 seed codes, including a single seed subset.
    hand_span=n*72
    hand_counts=np.bincount(np.unique(inv*hand_span+hand)//hand_span,minlength=len(keys))
    oldto=np.bincount(inv,weights=m[:,C["old_to"]],minlength=len(keys))
    newto=np.bincount(inv,weights=m[:,C["new_to"]],minlength=len(keys))
    denom=total_hands*BB/100
    estimate=sums/denom
    se=np.sqrt(np.maximum(0, (sumsqs-sums*sums/n)*n/(n-1)))/denom
    rows=[]
    for i,key in enumerate(keys):
        vals=[]
        for k in reversed(cols):
            key,j=divmod(key,len(LABELS[k]))
            vals.append(LABELS[k][j])
        rows.append(dict(group=list(reversed(vals)),events=int(counts[i]),affected_hands=int(hand_counts[i]),
                         net_ticks=int(sums[i]),bb100=float(estimate[i]),
                         ci95=[float(estimate[i]-Z*se[i]),float(estimate[i]+Z*se[i])],
                         bb_per_affected_hand=float(sums[i]/(BB*hand_counts[i])),
                         mean_old_to_bb=float(oldto[i]/(BB*counts[i])),mean_new_to_bb=float(newto[i]/(BB*counts[i]))))
    return sorted(rows,key=lambda v:v["bb100"])

def calculate(m,n,seeds):
    total=n*24*seeds
    m=np.ascontiguousarray(m)
    result={}
    # Whole hand grouped by first divergence, or exact within-hand sequential marginal value.
    for mode in ('marginal','first_divergence'):
        data=m if mode=='marginal' else m[m[:,C['first']]==1]
        delta=data[:,C['marginal' if mode=='marginal' else 'whole']]
        h=((data[:,C['seed']]*n+data[:,C['cluster']])*3+data[:,C['field']])*8+data[:,C['hero']]
        selected=PARTS if mode=='marginal' else {k:PARTS[k] for k in ('overall','street','facing','facing_size','old_new','street_facing','street_pressure_action')}
        parts={k:partition(data,delta,cols,n,total,h) for k,cols in selected.items()}
        if len(data):
            overall=parts['overall'][0]['net_ticks']
            for rows in parts.values():
                check(sum(v['net_ticks'] for v in rows)==overall,'partition not exhaustive')
        result[mode]=parts
    return result

def test():
    # Three clusters with two co-moving seeds. Both seeds see swings at same deal, SE must not shrink.
    def row(seed,c,delta):
        vals=dict(seed=seed,cluster=c,field=0,hero=0,first=1,street=1,facing=0,size=0,aggr_allin=0,
                  price_bin=0,old=1,new=4,oldsize=0,newsize=2,marginal=delta,whole=delta,old_to=0,new_to=500)
        return [vals[k] for k in COLS]
    a=np.array([row(0,0,-200),row(0,2,800)],dtype=np.int64)
    b=a.copy();b[:,C['seed']]=1
    aa=calculate(a,3,1)['marginal']['overall'][0]
    ab=calculate(np.concatenate((a,b)),3,2)['marginal']['overall'][0]
    e=np.asarray([-1,0,4])*100/24
    assert np.isclose(aa['bb100'],float(e.mean())) and np.isclose(aa['ci95'][0],e.mean()-Z*e.std(ddof=1)/np.sqrt(3))
    assert np.allclose(aa['ci95'],ab['ci95'])
    assert pot_bin(40,100)==1 and pot_bin(60,100)==2 and pot_bin(100,100)==3 and pot_bin(101,100)==4
    print('Passed cluster covariance, exact telescoping total, categories and full-hand normalization.')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for s in SEEDS: ap.add_argument(f'--seed{s}',type=Path)
    ap.add_argument('--clusters',type=int)
    ap.add_argument('--deck-seed',type=int)
    ap.add_argument('--archive',action='store_true')
    ap.add_argument('--output',type=Path)
    ap.add_argument('--self-test',action='store_true')
    a=ap.parse_args()
    if a.self_test: test();return
    check(a.clusters and a.clusters>1 and a.deck_seed and a.output and not a.output.exists(),"nonempty schedule and fresh output required")
    group=[]; meta={}; byseeds={}; arm={}
    for s in SEEDS:
        m,g,meta[s]=read_seed(getattr(a,f"seed{s}"),s,a.clusters,a.deck_seed,a.archive)
        group.append(m)
        byseeds[s]=calculate(m,a.clusters,1)
        arm[s]={"LC_bb100":float(g[0].sum()*100/(BB*(a.clusters*24))),"LL_bb100":float(g[1].sum()*100/(BB*(a.clusters*24)))}
    pooled=calculate(np.concatenate(group),a.clusters,len(SEEDS))
    result=dict(deck_seed=a.deck_seed,clusters=a.clusters,seed_values=SEEDS,paired_hands_per_seed=a.clusters*24,
                units='Every subgroup contribution has the entire parent hand sample as denominator; sums exactly to LL-LC. Fixed fields and training seeds remain together in independent-deal cluster intervals.',
                caveat='Marginals change decisions in chronological order along LL play, holding subsequent choices to LC; signed counterfactual acting differences are not absolute EV/regret. First divergence assigns the complete hand difference to its first split.',
                facing_size='Facing opening bet or raise. Ratio of the last aggressor increment to pot immediately before their action + capped amount they must call; size bands boundaries inclusive on right, separately flag opponent all-in. Price is hero capped call divided by current pot plus call.',
                dimensions=PARTS, receipts=meta, arm_returns=arm,by_seed=byseeds,pooled=pooled)
    tmp=a.output.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf8')
    tmp.replace(a.output)
    print(a.output,'pooled net',pooled['marginal']['overall'])
if __name__=='__main__':
    main()
