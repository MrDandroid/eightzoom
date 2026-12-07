"""Offline estimates for frozen full-history vs V6-key call/fold decision rules."""
import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

import numpy as np

SEEDS = (11,)
SOURCES = ("rank_price", "budget", "aggressive", "foreign")
W = np.array([2., 2., 2., 1., 1.])
Z, BB = 1.959963984540054, 200
NODE = np.dtype([("deck","<u8"),("key","<u8"),("hi","<u8"),("lo","<u8"),("bucket","<u4"),
                 ("steps","<u2"),("seed","u1"),("field","u1"),("seat","u1"),("street","u1"),
                 ("base","u1"),("pad","u1"),("v6","<i4"),("fold","<i4"),("call","<i4"),("cost","<i4")])
PKEY = np.dtype([("key","<u8"),("bucket","<u4")])
CKEY = np.dtype(PKEY.descr + [("hi","<u8"),("lo","<u8")])

def jread(p):
    return json.loads(p.read_bytes())

def dump(p, obj):
    with p.open("x",encoding="utf8") as stream:
        json.dump(obj,stream,indent=2,allow_nan=False)
        stream.write("\n")

def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def compact(x, kind):
    out = np.empty(len(x), kind)
    for k in kind.names: out[k] = x[k]
    return out

def locate(sorted_keys, queries):
    if not len(sorted_keys): return np.full(len(queries),-1,np.int64)
    i=np.searchsorted(sorted_keys,queries)
    i=np.minimum(i,len(sorted_keys)-1)
    return np.where(sorted_keys[i]==queries,i,-1)

def get_nodes(path):
    meta=jread(path.parent/"run.json")
    assert NODE.itemsize==60 and path.stat().st_size%NODE.itemsize==0
    if path.stat().st_size:
        x=np.memmap(path,mode="r",dtype=NODE)
    else: x=np.empty(0,dtype=NODE)
    for i in range(0,len(x),200000):
        y=x[i:i+200000]
        assert y["deck"].max()<meta["clusters"] and (y["seed"]==0).all() and y["field"].max()<5 and y["seat"].max()<8
        assert y["street"].min()>=1 and y["street"].max()<=3
        assert (y["cost"]>0).all() and (y["fold"]<=0).all() and (y["pad"]==0).all() and (y["base"]<=2).all()
        for a,col in enumerate(["fold","call"]):
            m=y["base"]==a
            assert np.array_equal(y["v6"][m],y[col][m])
    return x,meta

def get_replay(path):
    meta=jread(path.parent/"run.json")
    n=meta["clusters"]
    assert path.stat().st_size==n*len(SEEDS)*5*8*14*4
    x=np.memmap(path,dtype="<i4",mode="r",shape=(n,len(SEEDS),5,8,14))
    for start in range(0,n,1024):
        y=x[start:start+1024]
        assert ((0<=y[...,3:6])&(y[...,3:6]<=1000)).all()
        assert (y[...,6:]>=0).all() and (y[...,13]<=3).all()
        assert (y[...,9]<=y[...,7]).all() and (y[...,11]<=y[...,10]).all() and (y[...,10]<=y[...,8]).all()
        assert np.array_equal(y[...,13]>0,y[...,12]>0)
        eq=y[...,13]==0
        assert np.array_equal(y[...,1][eq],y[...,2][eq]) and np.array_equal(y[...,4][eq],y[...,5][eq])
    return x,meta

def ci(v):
    k=len(v)
    assert k>=2
    mean=float(np.mean(v)); half=float(Z*np.std(v,ddof=1)/math.sqrt(k))
    return [mean,mean-half,mean+half]

def by_index(index,deck,w,outcome,groups,n_decks):
    u=np.unique(index*n_decks+deck)
    n=np.bincount(u//n_decks,minlength=groups)
    weight=np.bincount(index,weights=w,minlength=groups)
    value=np.bincount(index,weights=w*outcome,minlength=groups)
    return n,weight,np.divide(value,weight,out=np.zeros(groups),where=weight>0)

def fit_seed(x,n_decks):
    pk,p=np.unique(compact(x,PKEY),return_inverse=True)
    ck,c=np.unique(compact(x,CKEY),return_inverse=True)
    cp=locate(pk,compact(ck,PKEY))
    assert np.all(cp>=0)
    deck=x["deck"].astype(np.int64); w=W[x["field"]]
    d=x["call"].astype(np.int64)-x["fold"]
    pn,pw,pm=by_index(p,deck,w,d,len(pk),n_decks)
    cn,cw,cm=by_index(c,deck,w,d,len(ck),n_decks)
    nh=np.bincount(cp,minlength=len(pk))
    a=np.where((pn>=24)&(nh>=2),pm>0,-1).astype(np.int8)
    supported=(a[cp]>=0)&(cn>=12)
    b=np.where(supported,(cn*cm+16*pm[cp])>0,-1).astype(np.int8)
    # Store all parental rows but only estimable children. Unseen or sparse children inherit A.
    return dict(pk=pk,a=a,pn=pn,nh=nh,ck=ck[supported],cp=cp[supported],b=b[supported],
                cn=cn[supported],cw=cw[supported],all_children=np.int64(len(ck)))

def fit_bounded(rows,n_decks,target_rows=1_000_000):
    """Partition on whole public keys; a parent and every child always stay together."""
    if len(rows)<=target_rows: return fit_seed(rows,n_decks)
    parts=(len(rows)+target_rows-1)//target_rows
    sample=np.sort(rows['key'][::max(1,len(rows)//65536)].copy())
    cuts=np.unique(sample[(len(sample)*np.arange(1,parts))//parts]).tolist()
    groups=[]; offset=0
    for lo,hi in zip([None]+cuts,cuts+[None]):
        blocks=[]; size=0
        for i in range(0,len(rows),250000):
            block=rows[i:i+250000]; key=block['key']
            keep=np.ones(len(key),dtype=bool)
            if lo is not None: keep &= key>=np.uint64(lo)
            if hi is not None: keep &= key<np.uint64(hi)
            if keep.any():
                size+=int(keep.sum())
                if size>9_000_000:
                    raise MemoryError('One public-key partition exceeds 9M opportunities; inspect hot key count before using this machine.')
                blocks.append(block[keep])
        if not size: continue
        partition=np.concatenate(blocks); del blocks
        q=fit_seed(partition,n_decks); del partition
        q['cp']+=offset; offset+=len(q['pk']); groups.append(q)
    return {k:sum(g[k] for g in groups) if k=='all_children' else np.concatenate([g[k] for g in groups]) for k in groups[0]}

def bag_dict(path,required):
    """Unordered publicly observed token multiset for supported paths, with SHA validation."""
    out={}
    with path.open("rb") as f:
        while head:=f.read(18):
            hi,lo,n=struct.unpack("<QQH",head)
            tokens=f.read(5*n)
            assert len(tokens)==5*n
            if (hi,lo) in required:
                assert struct.unpack(">QQ",hashlib.sha256(tokens).digest()[:16])==(hi,lo)
                bag=b"".join(sorted(tokens[i:i+5] for i in range(0,len(tokens),5)))
                out[hi,lo]=bag
    assert set(out)==required
    return out

def pairing(q,bag=None):
    """One pre-specified highest-development-mass negative and positive child per group."""
    groups={}
    for i,(p,a,k) in enumerate(zip(q["cp"],q["b"],q["ck"])):
        key=int(p) if bag is None else (int(p),bag[int(k["hi"]),int(k["lo"])])
        best=groups.setdefault(key,[-1,-1])
        if best[a]<0 or q["cw"][i]>q["cw"][best[a]]:best[a]=i
    pairs=np.array([v for v in groups.values() if min(v)>=0],dtype=np.int64).reshape(-1,2)
    return pairs

def fit(path,out):
    x,meta=get_nodes(path); n=meta["clusters"]
    out.mkdir(parents=True,exist_ok=True)
    params=[fit_bounded(x,n)]
    needed=set((int(v["hi"]),int(v["lo"])) for q in params for v in q["ck"])
    bags=bag_dict(path.parent/"histories.bin",needed)
    data={}; summary=[]
    with (out/"rules.tsv").open("x",encoding="ascii",newline="\n") as f:
        f.write("seed\tkey\tbucket\thistory\taction\n")
        for seed,q in zip(SEEDS,params):
            for k,a in zip(q["pk"],q["a"]):
                if a>=0: f.write(f"{seed}\t{k['key']}\t{k['bucket']}\t*\t{a}\n")
            for k,a in zip(q["ck"],q["b"]):
                f.write(f"{seed}\t{k['key']}\t{k['bucket']}\t{k['hi']:016x}{k['lo']:016x}\t{a}\n")
            q["pairs"]=pairing(q); q["bagpairs"]=pairing(q,bags)
            data.update({f"s{seed}_{k}":v for k,v in q.items()})
            summary.append({"seed":seed,"seen_v6_rows":len(q["pk"]),"usable_v6_rows":int((q["a"]>=0).sum()),
                        "distinct_key_history_combinations":int(q["all_children"]),"supported_exact_histories":len(q["ck"]),
                        "opposing_parents":len(q["pairs"]),"opposing_parent_and_same_multisets":len(q["bagpairs"])})
    np.savez_compressed(out/"rules.npz",**data)
    dump(out/"fit.json",dict(seeds=summary,deck=meta["deck_seed"],clusters=n,tsv_sha256=sha(out/"rules.tsv"),
                             npz_sha256=sha(out/"rules.npz"),dev_ledger_sha256=sha(path)))

def estimate_reversals(y,q,pairs,n):
    """Estimate both branch EV contrasts on different frozen histories in the same parents.

    Standardize both sides to identical development parent masses (harmonic opportunity
    mass of the two exact histories). The common subset with >=24 blind decks per side
    uses only observed frequencies, never outcomes. Returned scores are deck influences.
    """
    nr=len(pairs)
    if not nr:return None,[],[],[]
    lookup=np.full(len(q["ck"]),-1,np.int64)
    lookup[pairs.ravel()]=np.arange(2*nr)
    # Retain only columns used by this test. Full-history joins run in short batches.
    chunks=[[],[],[],[]]
    for offset in range(0,len(y),250000):
        block=y[offset:offset+250000]; ids=locate(q['ck'],compact(block,CKEY))
        side=np.where(ids>=0,lookup[np.maximum(ids,0)],-1); keep=side>=0
        for array,part in zip(chunks,(side[keep],block['deck'][keep].astype(np.int64),W[block['field'][keep]],
                           (block['call'][keep].astype(np.int64)-block['fold'][keep])/BB)):
            array.append(part)
    merged=[]
    for values,dtype in zip(chunks,(np.int64,np.int64,np.float64,np.float64)):
        merged.append(np.concatenate(values) if values else np.empty(0,dtype)); values.clear()
    side,deck,w,delta=merged
    cnt,den,avg=by_index(side,deck,w,delta,2*nr,n)
    support=cnt.reshape(-1,2).min(axis=1)>=24
    freq=q["cw"][pairs]
    mass=2/(1/freq[:,0]+1/freq[:,1]); kept=mass*support
    # Per-side sandwich variance, with multiple seats/decisions of the same deck kept together.
    residual=w*(delta-avg[side])/den[side]
    comb,ix=np.unique(side*n+deck,return_inverse=True)
    bydeck=np.bincount(ix,weights=residual)
    se=np.sqrt(np.bincount(comb//n,weights=bydeck**2,minlength=2*nr)*n/(n-1))
    pv=np.ones(nr)
    def oneside(value,err):
        if err>0: return .5*math.erfc(value/(math.sqrt(2)*err))
        # Finite sampling of deterministic-looking outcomes is not proof of zero population variance.
        return 1.
    detailed=[]
    for i in range(nr):
        if support[i]:
            pv[i]=max(oneside(-avg[2*i],se[2*i]),oneside(avg[2*i+1],se[2*i+1]))
        detailed.append({"parent":int(q["cp"][pairs[i,0]]),"key":str(q["ck"][pairs[i,0]]["key"]),
            "bucket":int(q["ck"][pairs[i,0]]["bucket"]),"histories":[f"{q['ck'][j]['hi']:016x}{q['ck'][j]['lo']:016x}" for j in pairs[i]],
            "test_decks":cnt[2*i:2*i+2].tolist(),"paired_call_minus_fold_bb_per_node":avg[2*i:2*i+2].tolist() if support[i] else None,
            "intersection_union_p":float(pv[i])})
    # Combine unnormalized numerator/IF across seeds before calculating one paired cluster interval.
    series=[]
    for a in (0,1):
        m=(side%2)==a
        fixed=float(kept@avg[a::2]); influence=np.bincount(deck[m],weights=residual[m]*kept[side[m]//2],minlength=n)
        series.append(fixed+n*influence)
    return dict(frozen_pairs=nr,tested=int(support.sum()),dev_weight_fraction=float(kept.sum()/mass.sum()),
                dev_weight=float(kept.sum())),series,pv.tolist(),detailed

def holm(pvalues):
    p=np.asarray(pvalues); order=p.argsort(); rejected=[]
    for j,k in enumerate(order):
        if p[k]>.05/(len(p)-j):break
        rejected.append(int(k))
    return rejected

def reversal_family(rows,qs,n,kind):
    den=0.; series=np.zeros((2,n)); all_p=[]; pairs=[]; counts=[]
    for s,q in enumerate(qs):
        r,val,p,details=estimate_reversals(rows,q,q[kind],n)
        if r is None:
            counts.append({"seed":SEEDS[s],"frozen_pairs":0,"tested":0});continue
        counts.append({"seed":SEEDS[s],**r})
        den+=r["dev_weight"]; series+=val; all_p.extend(p)
        pairs.extend({"seed":SEEDS[s],**row} for row in details)
    rejected=holm(all_p)
    estimates=[ci(x/den) for x in series] if den else [None,None]
    return {"counts":counts,"pooled_common_parent_fold_histories_call_minus_fold_bb_per_node":estimates[0],
            "pooled_common_parent_call_histories_call_minus_fold_bb_per_node":estimates[1],
            "opposing_signs_confirmed_in_aggregate":bool(den and estimates[0][2]<0 and estimates[1][1]>0),
            "holm_confirmed_exact_pairs":len(rejected),"total_predeclared_pairs":len(pairs)},pairs,rejected

def tail_series(x,w):
    lo,hi=int(x.min()),int(x.max())
    hist=np.zeros(hi-lo+1)
    for f,wf in enumerate(w):
        hist+=wf*np.bincount((x[:,:,f,:]-lo).ravel(),minlength=len(hist))
    cut=np.searchsorted(hist.cumsum(),hist.sum()/10)+lo
    deficit=np.zeros(len(x))
    for f,wf in enumerate(w):
        deficit+=wf*np.maximum(cut-x[:,:,f,:],0).mean(axis=(1,2))
    return (cut-10*deficit/w.sum())/BB

def natural_coverage(rows, qs, n):
    """Source-standardized heldout opportunities on unchanged V6 trajectories."""
    summary={}
    for s,q in enumerate(qs):
        lookups=[]
        for name in ('pairs','bagpairs'):
            lookup=np.zeros(len(q['ck']),bool); lookup[q[name].ravel()]=True; lookups.append(lookup)
        count=np.zeros((4,6))
        for i in range(0,len(rows),250000):
            y=rows[i:i+250000]; st=y['street']; w=W[y['field']]
            p=locate(q['pk'],compact(y,PKEY)); c=locate(q['ck'],compact(y,CKEY))
            parent=np.zeros(len(y),bool); parent[p>=0]=q['a'][p[p>=0]]>=0
            child=c>=0; frozen=[]
            for lookup in lookups:
                match=np.zeros(len(y),bool); match[child]=lookup[c[child]]; frozen.append(match)
            count[:,0]+=np.bincount(st,minlength=4); count[:,1]+=np.bincount(st,weights=w,minlength=4)
            for j,mask in enumerate((parent,child,*frozen),2): count[:,j]+=np.bincount(st[mask],weights=w[mask],minlength=4)
        count[0]=count.sum(axis=0); counts={}
        for street,(size,weight,*subcounts) in enumerate(count):
            counts[str(street)]={'observed_nodes':int(size),'weighted_nodes_per_100_hands':float(100*weight/(n*8*W.sum())),
                'weighted_fraction_of_nodes':{k:(float(v/weight) if weight else None) for k,v in zip(
                    ('supported_parent','supported_child','in_frozen_opposing_pair','same_multiset_opposing_pair'),subcounts)}}
        summary[str(SEEDS[s])]=counts
    return summary

def hand_summary(x,ss,ff):
    y=x[:,ss[0]:ss[-1]+1,ff[0]:ff[-1]+1]; n=len(y); w=W[ff]
    def per_deck(value):
        return np.einsum("dsfp,f->d",value,w,dtype=np.float64,optimize=False)/(len(ss)*8*w.sum())
    values=[per_deck(y[...,k])/BB for k in (0,1,2)]
    tails=[tail_series(y[...,k],w) for k in (0,1,2)]
    delta=y[...,2]-y[...,1]
    return {"clusters":n,"full_hands":y[...,0].size,"net_bb100_V6_A_B":[ci(v*100) for v in values],
      "B-A_bb100":ci(100*(values[2]-values[1])),"B-V6_bb100":ci(100*(values[2]-values[0])),
      "A-V6_bb100":ci(100*(values[1]-values[0])),"tail_bb_per_hand_V6_A_B":[ci(v) for v in tails],
      "tail_B-A_bb_per_hand":ci(tails[2]-tails[1]),"tail_B-V6_bb_per_hand":ci(tails[2]-tails[0]),
      "first_divergence_street_additive_bb100":{k:ci(per_deck(np.where(y[...,13]==j,delta,0))*100/BB)
          for j,k in enumerate(["none","flop","turn","river"])},
      "changed_hand_rate":float(per_deck(y[...,13]!=0).mean()),
      "B_path_mean_nodes_per_hand_eligible_parent_child_changed":[float(per_deck(y[...,k]).mean()) for k in [8,10,11,12]]}

def score(path,replay,fitdir,out):
    out.mkdir(parents=True,exist_ok=True)
    fitmeta=jread(fitdir/"fit.json")
    nodes,m=get_nodes(path)
    hands,rm=get_replay(replay)
    assert m["deck_seed"]==rm["deck_seed"]!=fitmeta["deck"] and m["clusters"]==rm["clusters"]
    assert len(nodes)==hands[...,6].sum(), "pure V6 history replay and opportunity census differ"
    counts=np.zeros((len(hands),5,8),dtype=np.int32)
    for start in range(0,len(nodes),250000):
        y=nodes[start:start+250000]; ix=(y['deck'],y['field'],y['seat'])
        assert np.array_equal(hands[:,0,...,0][ix],y['v6']), 'natural ledger and pure replay payoff differ on same hand'
        np.add.at(counts,ix,1)
    assert np.array_equal(counts,hands[:,0,...,6]), 'natural opportunity ledger and pure replay disagree on individual hands'
    del counts
    assert sha(fitdir/"rules.tsv")==fitmeta["tsv_sha256"] and sha(fitdir/"rules.npz")==fitmeta["npz_sha256"]
    with np.load(fitdir/"rules.npz",allow_pickle=False) as ar:
        qs=[{k.split("_",1)[1]:ar[k] for k in ar.files if k.startswith(f"s{s}_")} for s in SEEDS]
    reversals={}
    for family in ("pairs","bagpairs"):
        rev,allpairs,idx=reversal_family(nodes,qs,m["clusters"],family)
        reversals[family]=rev
        selected=set(idx)
        with (out/(family+"-heldout.jsonl")).open("x",encoding="utf8") as f:
            for j,row in enumerate(allpairs):
                f.write(json.dumps({**row,"holm_confirmed":j in selected},allow_nan=False)+"\n")
    seed_summary={key:hand_summary(hands,[0],ff) for key,ff in {"all":[0,1,2,3,4],"synthetic":[0,1,2],
                    **dict(zip(SOURCES,[[0],[1],[2],[3,4]]))}.items()}
    groups={'all':seed_summary,'11':seed_summary}
    pooled=groups["all"]; primary=pooled["all"]
    criteria={"paired_history_signs":reversals["pairs"]["opposing_signs_confirmed_in_aggregate"],
              "full_game_positive":primary["B-A_bb100"][1]>0,"seed_replication":None,
              "both_opponent_families_positive":all(pooled[k]["B-A_bb100"][0]>0 for k in ["foreign","synthetic"]),
              "no_confirmed_adverse_source":all(pooled[k]["B-A_bb100"][2]>=0 for k in SOURCES),
              "tail_lower_gt_minus_half_BB":primary["tail_B-A_bb_per_hand"][1]>-.5}
    dump(out/"results.json",{"groups":groups,"reversals":reversals,"natural_v6_history_coverage":natural_coverage(nodes,qs,m['clusters']),"criteria":criteria,
      "hero_seeds":list(SEEDS),"three_seed_replication_status":"NOT_EVALUABLE_SINGLE_HERO_SEED",
      "all_single_seed_assessable_criteria_pass":all(v for v in criteria.values() if v is not None),
      "recommend_separate_capped_abstraction_training_pilot":False,
      "estimator":"Two-sided paired 95% deck-cluster normal intervals, lower ES10 with quantile influence. First divergence splits descriptive full-game delta by first divergence street. Blind conditional estimates cover exact repeated histories at natural baseline V6 nodes; all-hole-card/board/future randomness integrated by independent deals. No history reversal inference on unseen/sparse histories or strategic causal effect of opponent action order.",
      "deck_seed":m["deck_seed"],"fit":fitmeta,"replay_sha256":sha(replay),"holdout_nodes_sha256":sha(path)})

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=["fit","score"]); cli.add_argument("--nodes",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True); cli.add_argument("--fit",type=Path);cli.add_argument("--replay",type=Path)
    opt=cli.parse_args()
    if opt.mode=="fit":fit(opt.nodes,opt.out)
    elif opt.fit and opt.replay:score(opt.nodes,opt.replay,opt.fit,opt.out)
    else:cli.error("score needs --fit and --replay")
