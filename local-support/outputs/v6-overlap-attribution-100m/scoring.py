"""Paired crossover return attribution; sampling unit is the complete matched deal cluster."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


SEEDS = (11, 22, 33)
FIELDS = ("rank_price_tree", "categorical_spend_budget", "synthetic_stochastic_lag")
ARMS = ("EE", "LL", "LE", "EL", "PR", "LC")
SUPPORT = ("both", "early_only", "late_only", "neither")
STREETS = ("preflop", "flop", "turn", "river")
BB = 200
Z = 1.959963984540054
ARCHIVE = Path(__file__).resolve().parents[1] / "v6-seeds-22-33-100m/evaluation"

# In the four factorial arms, letter 1 switches on BOTH and letter 2 elsewhere.
CONTRASTS = {
    "full_L_minus_E": {"LL": 1, "EE": -1},
    "both_with_late_outside": {"LL": 1, "EL": -1},
    "both_with_early_outside": {"LE": 1, "EE": -1},
    "outside_with_early_both": {"EL": 1, "EE": -1},
    "outside_with_late_both": {"LL": 1, "LE": -1},
    "both_context_interaction": {"LL": 1, "EL": -1, "LE": -1, "EE": 1},
    "both_symmetric_attribution": {"LL": .5, "EL": -.5, "LE": .5, "EE": -.5},
    "outside_symmetric_attribution": {"LL": .5, "LE": -.5, "EL": .5, "EE": -.5},
    "preflop_new_coverage_alone_on_early": {"PR": 1, "EE": -1},
    "remainder_after_preflop_new_coverage": {"LL": 1, "PR": -1},
    "both_postflop_with_late_preflop_and_outside": {"LL": 1, "LC": -1},
    "both_preflop_with_early_postflop_and_late_outside": {"LC": 1, "EL": -1},
}
PARITY_KEYS = ("returns_ticks", "rake_ticks", "hero_decisions_by_street", "matched_by_street",
               "missing_by_street", "shape_mismatch_by_street", "empty_export_weights_by_street")
PACK = struct.Struct("<36i")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_file(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def open_ledger(path):
    return gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")


def fingerprint(row):
    return hashlib.sha256(PACK.pack(*(x for key in PARITY_KEYS for x in row[key]))).digest()


def archive_compare(seed, header, count, signatures, metadata):
    prior = ARCHIVE / f"seed-{seed}-paired.jsonl.gz"
    require(digest(prior) == metadata["archive_sha256"], "prior archive changed")
    checked = np.zeros((2, count, 3), dtype=bool)
    with open_ledger(prior) as stream:
        prev = json.loads(next(stream))
        require(prev["deck_seed"] == header["deck_seed"] and count <= prev["clusters_per_field"]
                and prev["model_sha256"] == header["model_sha256"]
                and prev["configuration"] == header["configuration"], "old and new ledgers incompatible")
        models = prev["models"]
        for line in stream:
            if b'"type":"cluster"' not in line:
                continue
            row = json.loads(line)
            if row["arm"] not in models or row["cluster"] >= count:
                continue
            k = (models.index(row["arm"]), row["cluster"], FIELDS.index(row["field"]))
            require(not checked[k] and bytes(signatures[k]) == fingerprint(row), f"old parity failed {seed}/{k}")
            checked[k] = True
    require(checked.all(), "old archive missing reference cluster")
    return {"verified_pure_hand_pairs": int(count * 24), "integer_columns": PARITY_KEYS}


def read_ledger(path, seed, deck, n, compare_old, early_iteration):
    meta = json_file(ARCHIVE / f"seed-{seed}-score.json")
    binding = meta["binding"]
    pay = np.empty((len(ARMS), n, 3, 8), dtype=np.int32)
    seen = np.zeros((len(ARMS), n, 3), dtype=bool)
    checks = np.empty((2, n, 3), dtype="V32") if compare_old else None
    counters = np.zeros((len(ARMS), 3, 4, 4), dtype=np.int64)
    summaries = {}
    identities = set()
    with open_ledger(path) as stream:
        head = json.loads(next(stream))
        require(head["type"] == "protocol" and head["configuration"]["seed"] == seed
                and head["deck_seed"] == deck and head["clusters_per_field"] == n
                and head["fields"] == 3 and head["hero_rotations"] == 8 and head["original_bb_ticks"] == BB
                and head["unknown_policy"] == "uniform" and set(head["arms"]) == set(ARMS)
                and tuple(head["support_order"]) == SUPPORT,
                f"wrong frozen protocol on {path}")
        paths = head["models"]
        hashes = head["model_sha256"]
        require(len(paths) == 2 and len(hashes)==2 and hashes[paths[1]]==binding["exports_sha256"][1],
                "wrong final model or order")
        require(not compare_old or early_iteration==7_000_000, "previous archive contains early 7M only")
        if early_iteration==7_000_000:
            require(hashes[paths[0]]==binding["exports_sha256"][0], "wrong early 7M model")
        for model,it in zip(paths,(early_iteration,100_000_000),strict=True):
            side = json_file(Path(str(model)+".export.json"))
            require(side["seed"]==seed and side["iteration"]==it and side["mode"]=="average_or_uniform"
                    and side["rules"]=="zoom8-mixed-depth-v6" and side["config_sha256"]==binding["setup_sha256"]
                    and side["policy_sha256"]==hashes[model]==digest(Path(model)), "wrong stage or file identity")
        for line in stream:
            if b'"type":"source_query"' in line:
                continue
            row = json.loads(line)
            kind = row["type"]
            if kind == "model_integrity":
                model = row["arm"]
                require(model in paths and model not in identities and row["unchanged_after_evaluation"]
                        and row["sha256"] == hashes[model], "model check failed")
                identities.add(model)
                continue
            if kind not in ("cluster", "summary"):
                continue
            a = ARMS.index(row["arm"])
            require(row["illegal_count"] == row["conservation_failures"] == 0, "illegal action or settlement")
            require(row["shape_mismatch_by_street"] == [0]*4, "action shape mismatch")
            if kind == "summary":
                require(row["arm"] not in summaries and row["accepted"] and row["complete_hands"] == 24*n,
                        "invalid run summary")
                summaries[row["arm"]] = row
                continue
            f, c = FIELDS.index(row["field"]), row["cluster"]
            require(type(c) is int and 0 <= c < n and not seen[a,c,f], "invalid or duplicate paired cluster")
            require(row["complete_hands"] == 8 and len(row["returns_ticks"]) == len(row["rake_ticks"]) == 8,
                    "incomplete hand records")
            seen[a,c,f] = True
            pay[a,c,f] = row["returns_ticks"]
            for k, key in enumerate(("hero_decisions_by_street","matched_by_street",
                                     "missing_by_street","empty_export_weights_by_street")):
                counters[a,f,:,k] += row[key]
            if compare_old and row["arm"] in ("EE","LL"):
                checks[("EE","LL").index(row["arm"]),c,f] = fingerprint(row)
    require(seen.all() and set(summaries)==set(ARMS) and identities == set(paths), "missing results")
    diagnostics = {}
    for a, arm in enumerate(ARMS):
        row = summaries[arm]
        joint = np.asarray(row["support_by_field_street"], dtype=np.int64)
        changed = np.asarray(row["both_different_sampled_actions_by_field_street"], dtype=np.int64)
        observed = counters[a]
        require(joint.shape==(3,4,4) and changed.shape==(3,4) and (joint>=0).all()
                and (changed>=0).all() and (changed<=joint[:,:,0]).all(), "invalid joint support")
        require(np.array_equal(joint.sum(axis=2),observed[:,:,0])
                and np.array_equal(observed[:,:,1]+observed[:,:,2],observed[:,:,0]), "decision count mismatch")
        require((observed[:,:,3] <= observed[:,:,1]).all(), "invalid empty count")
        valid = observed[:,:,1] - observed[:,:,3]
        if arm in ("EE","LE"):
            expected = joint[:,:,0]+joint[:,:,1]
        elif arm == "PR":
            expected = joint[:,:,0]+joint[:,:,1]
            expected[:,0] += joint[:,0,2]
        else:
            expected = joint[:,:,0]+joint[:,:,2]
        require(np.array_equal(expected,valid), f"selected validity disagrees with joint support in arm {arm}")
        # Validate the actual policy selection, independently of whether it happened to
        # yield the same action or coverage. Axes are field / street / support class.
        route = np.zeros_like(joint)
        if arm=="LL":
            route[:]=joint
        elif arm=="LE":
            route[:,:,0]=joint[:,:,0]
        elif arm in ("EL","LC"):
            route[:,:,1:]=joint[:,:,1:]
            if arm=="LC":
                route[:,0,0]=joint[:,0,0]
        elif arm=="PR":
            route[:,0,2]=joint[:,0,2]
        require(np.array_equal(route,row["late_used_by_field_street"]),f"treatment routing mismatch {arm}")
        l1=np.asarray(row["both_l1_distance_sum_by_field_street"],dtype=float)
        require(l1.shape==(3,4) and np.isfinite(l1).all() and (l1>=0).all()
                and (l1<=(2.000001*joint[:,:,0])).all(), "invalid distribution distance")
        diagnostics[arm] = {"support_by_field_street":joint.tolist(),
                            "both_l1_distance_sum_by_field_street":l1.tolist(),
                            "both_different_sampled_actions_by_field_street":changed.tolist()}
    parity = archive_compare(seed,head,n,checks,meta) if compare_old else None
    return pay, {"models":hashes,"diagnostics":diagnostics,"archive_validation":parity}

def ci(point, influences):
    se = float(influences.std(ddof=1)/np.sqrt(influences.size))
    return {"estimate":float(point),"ci95":[float(point-Z*se),float(point+Z*se)],"se":se}


def metrics(ticks):
    """Use the lowest exactly 10% of probability mass; one influence observation per deck."""
    n = len(ticks)
    hands = ticks.reshape(n,-1)
    cluster_returns = hands.mean(axis=1)*(100/BB)
    flat = hands.flatten()
    whole, rem = divmod(flat.size,10)
    flat.partition(whole)
    cutoff = int(flat[whole])
    lower10 = (10*int(flat[:whole].sum(dtype=np.int64)) + rem*cutoff)/(BB*flat.size)
    tail_inf = np.minimum(hands,cutoff).mean(axis=1)*(10/BB)
    return cluster_returns, float(lower10), tail_inf


def summarize(arms):
    """Each arm array has the shared deal as axis 0, all other axes are paired observations."""
    metrics_by_arm = {a:metrics(arms[a]) for a in ARMS}
    out = {}
    for key, factors in CONTRASTS.items():
        paired_return = sum(weight*metrics_by_arm[a][0] for a,weight in factors.items())
        tail = sum(weight*metrics_by_arm[a][1] for a,weight in factors.items())
        tail_influence = sum(weight*metrics_by_arm[a][2] for a,weight in factors.items())
        out[key] = {"net_bb100":ci(paired_return.mean(),paired_return),
                    "worst10_bb_per_hand":ci(tail,tail_influence)}
    def gain(key):
        return out[key]["net_bb100"]["estimate"]
    require(abs(gain("both_symmetric_attribution")+gain("outside_symmetric_attribution")-
                gain("full_L_minus_E"))<1e-7, "factorial attribution mismatch")
    require(abs(gain("both_postflop_with_late_preflop_and_outside")+
                gain("both_preflop_with_early_postflop_and_late_outside")-
                gain("both_with_late_outside"))<1e-7,"street attribution mismatch")
    return {"by_arm":{a:{"net_bb100":float(m[0].mean()),"worst10_bb_per_hand":m[1]}
                       for a,m in metrics_by_arm.items()},"contrasts":out}


def report_group(seed_arrays):
    # In the combined summary, use one cluster for a given deck, including all three *fixed*
    # seeds. Common deals cannot be counted three times as independent observations.
    # Pool the worst 10% of the combined hand sample, not the mean of three tail quantiles.
    def view(field=None):
        arms = {}
        for i,a in enumerate(ARMS):
            matched = [data[i] if field is None else data[i,:,field,:] for data in seed_arrays]
            arms[a] = matched[0] if len(matched)==1 else np.concatenate(
                [one.reshape(len(one),-1) for one in matched],axis=1)
        return summarize(arms)
    return {"equally_weighted_fields":view(),"by_field":{f:view(i) for i,f in enumerate(FIELDS)}}


def self_test():
    data = np.array([[200,-400],[-200,600],[800,-1000]],dtype=np.int32)
    # Integer constants per arm yield the same exact known mean and tail contrasts.
    shifts = dict(EE=0,LL=12,LE=10,EL=5,PR=2,LC=7)
    sample = {a:data+s*BB for a,s in shifts.items()}
    r = summarize(sample)["contrasts"]
    for name,weights in CONTRASTS.items():
        delta = sum(shifts[a]*w for a,w in weights.items())
        for metric,ex in [("net_bb100",100*delta),("worst10_bb_per_hand",delta)]:
            assert np.allclose([r[name][metric]["estimate"],*r[name][metric]["ci95"]],ex)
    # Heterogeneous effects; pooled SE keeps perfect cross-seed deal correlation.
    sample = {a:data * (1+(a=="LL")) for a in ARMS}
    a = summarize(sample)["contrasts"]["full_L_minus_E"]["net_bb100"]
    b = summarize({arm:np.tile(x,(1,3)) for arm,x in sample.items()})["contrasts"]["full_L_minus_E"]["net_bb100"]
    assert np.allclose(a["ci95"],b["ci95"]) and a["se"]>0
    print("PASS exact treatment contrasts, tail, and correlated-seed pooling")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for seed in SEEDS:
        ap.add_argument(f"--seed{seed}",type=Path)
    ap.add_argument("--early-iteration",type=int,choices=(7_000_000,98_952_000),default=7_000_000)
    ap.add_argument("--deck-seed",type=int)
    ap.add_argument("--clusters",type=int)
    ap.add_argument("--output",type=Path)
    ap.add_argument("--archive-prefix",action="store_true",
                    help="verify pure-arm results and support against original archive on same deck")
    ap.add_argument("--self-test",action="store_true")
    args=ap.parse_args()
    if args.self_test:
        return self_test()
    require(args.clusters and args.clusters>=2 and args.deck_seed and args.output, "schedule required")
    require(not args.output.exists(),"refusing to overwrite previous score")
    group = []
    meta, per_seed = {}, {}
    for seed in SEEDS:
        path = getattr(args,f"seed{seed}")
        require(path is not None, f"seed {seed} input missing")
        values, receipt = read_ledger(path,seed,args.deck_seed,args.clusters,args.archive_prefix,args.early_iteration)
        group.append(values)
        meta[seed]=receipt
        per_seed[seed]=report_group([values])
    result = dict(early_iteration=args.early_iteration,late_iteration=100_000_000,deck_seed=args.deck_seed,clusters=args.clusters,hands_per_arm_per_seed=args.clusters*24,
                  ci_unit="one deck, keeping eight hero rotations, evaluated sources, and fixed seeds together",
                  tail_units="exact worst 10% full-hand net BB/hand, paired by cluster, pooled across hands",
                  support_order=SUPPORT,streets=STREETS,fields=FIELDS,contrasts=CONTRASTS,
                  ledgers=meta,per_seed=per_seed,pooled_fixed_seeds=report_group(group))
    tmp = args.output.with_suffix(args.output.suffix+".tmp")
    tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(args.output)
    print("Verified",args.clusters,"deal clusters per seed, each arm",args.clusters*24,"complete hands per seed")
    for label, item in [*per_seed.items(), ("pooled",result["pooled_fixed_seeds"])]:
        c=item["equally_weighted_fields"]["contrasts"]["both_with_late_outside"]
        print(label,"LL-EL",c["net_bb100"],"tail",c["worst10_bb_per_hand"])
if __name__=="__main__":
    main()
