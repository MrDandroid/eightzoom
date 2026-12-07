"""Frozen one-intervention analysis. Inputs contain whole-hand returns in engine ticks."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

SEEDS = [11, 22, 33]
FIELDS = ["rank_price", "categorical_budget", "aggressive", "cross_seed"]
NATIVE_WEIGHT = np.array([1, 1, 1, .5, .5], dtype=np.float64)
BB = 200
Z = 1.959963984540054
DT = np.dtype([("key","<u8"),("bucket","<u4"),("raiser","u1"),("base","u1"),("positive","u1"),("pad","u1"),("v6","<i4"),("check","<i4"),("bet","<i4")])
KEY = np.dtype([("key","<u8"),("bucket","<u4")])
PROCEDURE = {"method": "first eligible free flop check or exact half-pot only; remainder V6; whole-hand denominator",
             "distinct_parent_decks": 24, "distinct_child_decks": 12, "shrink_parent_pseudodecks": 16,
             "seeds": SEEDS, "weights_by_native_field": NATIVE_WEIGHT.tolist(), "tie": "check", "sparse_child": "use A",
             "sparse_parent": "use V6", "parent_key": "hero seed, exact V6 public key, private bucket",
             "child_key": "parent plus last preflop voluntary raiser seat clockwise relative to hero; 8=none"}
def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def savej(path, d):
    path.write_text(json.dumps(d, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")

def open_rows(path):
    if DT.itemsize != 28 or path.stat().st_size % (120 * DT.itemsize) or not path.stat().st_size:
        raise ValueError("unrecognized whole-cluster byte length")
    arr = np.memmap(path, mode="r", dtype=DT).reshape(-1, 3, 5, 8)
    for start in range(0, len(arr), 2048):
        x = arr[start:start+2048]
        e = x["base"] != 255
        assert np.all(x["pad"] == 0) and np.all(x["positive"] == e)
        assert np.all(x["raiser"][e] <= 8) and np.all(x["raiser"][~e] == 255)
        assert np.all(x["base"][e] <= 2)
        for branch in ["check","bet"]:
            match = (~e) | (x["base"] == ["check","bet"].index(branch))
            assert np.array_equal(x["v6"][match], x[branch][match]), "base and paired branch not identical on same action"
    return arr

def keys(rec):
    k = np.empty(len(rec), KEY)
    k["key"], k["bucket"] = rec["key"], rec["bucket"]
    return k

def groups(index, decks, w, values, count):
    if len(index):
        pairs = np.unique(index.astype(np.int64) * (int(decks.max()) + 1) + decks)
        distinct = np.bincount(pairs // (int(decks.max())+1), minlength=count)
    else:
        distinct = np.zeros(count, np.int64)
    den = np.bincount(index, weights=w, minlength=count)
    num = np.bincount(index, weights=w*values, minlength=count)
    mean = np.divide(num, den, out=np.zeros(count), where=den>0)
    return distinct, mean

def fit_one(x):
    deck, field, seat = np.nonzero(x["base"] != 255)
    rec = x[deck,field,seat]
    parents, g = np.unique(keys(rec), return_inverse=True)
    n = len(parents)
    values = (rec["bet"].astype(np.float64)-rec["check"])/BB
    w = NATIVE_WEIGHT[field]
    pn, pm = groups(g, deck, w, values, n)
    cn, cm = groups(g*9+rec["raiser"], deck, w, values, n*9)
    cn, cm = cn.reshape(-1,9), cm.reshape(-1,9)
    pm_s = (cn*cm+16*pm[:,None])/(cn+16)
    use = (pn>=24)
    a = np.where(use, pm>0, -1).astype(np.int8)
    child_ok = use[:,None] & (cn>=12) & ((cn>0).sum(axis=1)[:,None]>=2)
    b = np.where(child_ok, pm_s>0, a[:,None]).astype(np.int8)
    return dict(keys=parents, parent_decks=pn, parent_ev=pm, child_decks=cn, child_ev=cm, a=a, b=b, child_ok=child_ok), {
        "eligible_rows":len(rec),"parents_observed":n,"parents_usable":int(use.sum()),
        "children_with_evidence":int(child_ok.sum()),"children_overriding_A":int((b!=a[:,None]).sum())}

def fit(data, out):
    out.mkdir(parents=True, exist_ok=True)
    if (out/"rules.npz").exists(): raise ValueError("refusing to overwrite frozen rules")
    arr = open_rows(data)
    arrays, byseed = {}, {}
    for s, seed in enumerate(SEEDS):
        params, byseed[seed] = fit_one(arr[:,s])
        arrays.update({f"s{seed}_{k}":v for k,v in params.items()})
    rules = out/"rules.npz"
    np.savez_compressed(rules, **arrays)
    savej(out/"fit.json", {"method":PROCEDURE, "rows":arr.size, "clusters":len(arr),"by_seed":byseed,"data_sha256":digest(data),"rules_sha256":digest(rules)})

def choose(x, params):
    e = x["base"] != 255
    # Unknown parent, sparse parent, or noneligible opportunity gets the frozen pure action.
    a = x["base"].copy()
    b = a.copy()
    parent = np.zeros(x.shape,bool)
    child = parent.copy()
    if np.any(e) and len(params["keys"]):
        k = keys(x[e])
        ix = np.searchsorted(params["keys"], k)
        j = np.minimum(ix,len(params["keys"])-1)
        known = (ix==j)&(params["keys"][j]==k)
        raiser = x["raiser"][e]
        use = known & (params["a"][j]>=0)
        ea, eb = a[e], b[e]
        ea[use] = params["a"][j[use]]
        eb[use] = params["b"][j[use],raiser[use]]
        a[e], b[e] = ea, eb
        parent[e] = use
        child[e] = use & params["child_ok"][j,raiser]
    def ret(action):
        return np.where(action==0,x["check"],np.where(action==1,x["bet"],x["v6"]))
    return ret(a), ret(b), parent, child, (a!=b), (a!=x["base"]), (b!=x["base"])

def ci(per_cluster, scale=1.0):
    per_cluster = np.asarray(per_cluster, dtype=np.float64)
    mean = per_cluster.mean()*scale
    sd = per_cluster.std(ddof=1)*scale / math.sqrt(len(per_cluster)) if len(per_cluster)>1 else 0.
    return [float(mean), float(mean-Z*sd), float(mean+Z*sd)]

def tail(x, w):
    # Discrete empirical lower CVaR using a fractional allocation of tied quantile outcomes.
    xlo, xhi = int(x.min()), int(x.max())
    hist = np.zeros(xhi-xlo+1)
    for i, weight in enumerate(w):
        hist += weight * np.bincount((x[:,:,i,:]-xlo).ravel(),minlength=len(hist))
    k = np.searchsorted(hist.cumsum(),hist.sum()*.1)
    cut = int(k)+xlo
    # q - E[(q-X)+]/0.1 is the lower CVaR; this expression also gives the paired
    # deck influence-function estimate conditional on the empirical quantile.
    series = np.zeros(x.shape[0])
    for i, weight in enumerate(w):
        series += weight * np.maximum(cut-x[:,:,i,:],0).mean(axis=(1,2))
    return (cut-series/(.1*w.sum()))/BB, cut

def summarize(arr, arms, ss, ff):
    # All actions/rotations of a deck remain one statistical observation.
    w = NATIVE_WEIGHT[ff]
    def take(x):
        return x[:,ss[0]:ss[-1]+1,ff[0]:ff[-1]+1,:]
    def each_deck(x):
        return np.einsum("dsfp,f->d",x,w,dtype=np.float64,optimize=False)/(len(ss)*8*w.sum())
    base = take(arr["v6"]); a,b,parent,child,diff,av,bv = [take(x) for x in arms]
    e = take(arr["positive"])
    ra = take(arr["raiser"])
    def rate(x): return float(each_deck(x).mean())
    d = each_deck(b-a)/BB
    def contrib(mask): return ci(each_deck(np.where(mask,b-a,0)),100/BB)
    tail_a, qa = tail(a,w); tail_b,qb = tail(b,w)
    tail_v,qv = tail(base,w)
    return {
        "independent_decks":len(arr), "raw_full_hands":int(base.size), "eligible_rows":int(e.sum()),
        "A_net_BB100":rate(a)*100/BB,"B_net_BB100":rate(b)*100/BB,"V6_net_BB100":rate(base)*100/BB,
        "B_minus_A_BB100":ci(d,100),"A_minus_V6_BB100":ci(each_deck(a-base),100/BB),
        "B_minus_V6_BB100":ci(each_deck(b-base),100/BB),
        "CVaR10_BB_per_hand_A_B_V6":[float(x.mean()) for x in (tail_a,tail_b,tail_v)],
        "tail_B_minus_A_BB_per_hand_IF95":ci(tail_b-tail_a),
        "tail_B_minus_V6_BB_per_hand_IF95":ci(tail_b-tail_v),"q10_ticks_A_B_V6":[qa,qb,qv],
        "eligible_hand_rate":rate(e),"supported_parent_hand_rate":rate(parent),
        "supported_child_hand_rate":rate(child),"A_B_different_hand_rate":rate(diff),
        "A_V6_different_hand_rate":rate(av),"B_V6_different_hand_rate":rate(bv),
        "A_B_different_raw_hands":int(diff.sum()),
        "B_minus_A_BB100_by_last_raiser_additive":{
            "unraised":contrib(ra==8),"hero":contrib(ra==0),"other_player":contrib((ra>=1)&(ra<=7))}}

def score(data, fitdir, out):
    out.mkdir(parents=True,exist_ok=True)
    if (out/"results.json").exists(): raise ValueError("refusing to overwrite scored holdout")
    m = json.loads((fitdir/"fit.json").read_text(encoding="utf-8"))
    rules_file = fitdir/"rules.npz"
    assert m["rules_sha256"] == digest(rules_file)
    data_hash = digest(data)
    if data_hash == m["data_sha256"]: raise ValueError("development and holdout must be disjoint")
    arr = open_rows(data)
    arms = [np.empty(arr.shape, dt) for dt in [np.int32,np.int32,bool,bool,bool,bool,bool]]
    with np.load(rules_file,allow_pickle=False) as rulebook:
        for s,seed in enumerate(SEEDS):
            p = {key.split("_",1)[1]:rulebook[key] for key in rulebook.files if key.startswith(f"s{seed}_")}
            for i in range(0,len(arr),2048):
                evaluated = choose(arr[i:i+2048,s],p)
                for target, values in zip(arms,evaluated):
                    target[i:i+2048,s] = values
    summs = {}
    sf = {"all":[0,1,2], **{str(x):[j] for j,x in enumerate(SEEDS)}}
    ff = {"all":[0,1,2,3,4], **dict(zip(FIELDS,[[0],[1],[2],[3,4]]))}
    for name,ss in sf.items():
        summs[name] = {name2:summarize(arr,arms,ss,field) for name2,field in ff.items()}
    savej(out/"results.json", {"method":PROCEDURE,"fit_rules_sha256":m["rules_sha256"],"development_data_sha256":m["data_sha256"],
        "holdout_data_sha256":data_hash,"summary":summs,"interval_method":"normal 95%, paired by entire independent deal cluster; CVaR interval uses paired empirical quantile influence function"})

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("op",choices=["fit","score"])
    parser.add_argument("--data",type=Path,required=True); parser.add_argument("--out",type=Path,required=True); parser.add_argument("--fit",type=Path)
    opt=parser.parse_args()
    if opt.op=="fit": fit(opt.data,opt.out)
    elif opt.fit: score(opt.data,opt.fit,opt.out)
    else: parser.error("score requires --fit")
