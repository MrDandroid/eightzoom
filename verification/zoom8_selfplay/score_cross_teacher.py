"""Pair sequential native evaluations with one small-model Teacher bridge.

python -m verification.zoom8_selfplay.score_cross_teacher OUT.json BRIDGE.jsonl NATIVE.jsonl [...]
Old development exports require --allow-unbound-development. No model is opened.
"""
import argparse
import collections
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import sqlite3
import tempfile
import time

from .score_teacher import (Moments, canonical, ingest, number_vector,
                            require, tail_report)

FIELDS = ["rank_price_tree", "categorical_spend_budget", "synthetic_stochastic_lag"]
DIAGNOSTICS = {"hero_decisions_by_street":"decisions", "matched_by_street":"matched",
               "missing_by_street":"missing", "shape_mismatch_by_street":"shape_mismatch",
               "empty_export_weights_by_street":"empty_weights"}
BASELINES = {"uniform", "fold_free_check"}


def identity(arm):
    return arm.replace("\\", "/").casefold()


def sha_valid(sha):
    return isinstance(sha,str) and re.fullmatch(r"[0-9a-f]{64}",sha) is not None


def mix(value):
    mask = (1 << 64)-1
    value = (value+0x9e3779b97f4a7c15) & mask
    value = ((value ^ (value >> 30))*0xbf58476d1ce4e5b9) & mask
    value = ((value ^ (value >> 27))*0x94d049bb133111eb) & mask
    return value ^ (value >> 31)


def shared_protocol(native, bridge):
    require(native["version"] == "zoom8-independent-synthetic-v1", "unsupported native version")
    require(native.get("opponent_price") == bridge.get("opponent_price"), "cross opponent price mismatch")
    for key in ("deck_seed", "clusters_per_field", "hero_rotations", "original_bb_ticks"):
        require(native[key] == bridge[key], f"cross protocol mismatch: {key}")
    require(native["fields"] == 3 or native["fields"] == bridge["fields"], "cross field mismatch")
    require(bridge["fields"] == FIELDS, "unsupported bridge fields/order")
    for key in ("game", "sizing"):
        require(native["configuration"][key] == bridge["configuration"][key], f"cross configuration mismatch: {key}")
    require(native["configuration"].get("bucket_hashes") == bridge["bucket_hashes"], "cross bucket hash mismatch")
    require(bridge.get("button",7) == 7, "unsupported seat/button mapping")


def ingest_native(db, paths, bridge, bridge_hashes, allow_unbound):
    bridge_arms = {identity(row[0]):row[0] for row in db.execute("SELECT DISTINCT arm FROM rows")}
    require(len(bridge_arms) == db.execute("SELECT count(DISTINCT arm) FROM rows").fetchone()[0], "ambiguous bridge path labels")
    hashes = {identity(a):sha for a,sha in bridge_hashes.items()}
    sources = []
    native_arms = set()
    overlap = set()
    checked = 0
    db.execute("CREATE TABLE native_seen(arm TEXT,cluster INTEGER,field INTEGER,PRIMARY KEY(arm,cluster,field))")
    for path in paths:
        protocol = None
        db.execute("DELETE FROM native_seen")
        sums = collections.defaultdict(lambda:collections.Counter())
        summaries, integrity = {}, {}
        model_hashes = {}
        file_arms = set()
        digest = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for line,raw in enumerate(stream,1):
                digest.update(raw)
                row = json.loads(raw)
                kind = row["type"]
                if kind == "protocol":
                    require(protocol is None and line == 1, "one leading native protocol required")
                    protocol = row
                    shared_protocol(row,bridge)
                    models = row["models"]
                    require(len({identity(a) for a in models}) == len(models), "duplicate native model labels")
                    raw_hashes = row.get("model_sha256",{})
                    require(not set(raw_hashes)-set(models), "hash ledger names an unknown model")
                    model_hashes = {identity(a):v for a,v in raw_hashes.items()}
                    for arm,sha in model_hashes.items():
                        require(sha_valid(sha), "invalid native model hash")
                        require(arm not in hashes or hashes[arm] == sha, "model hash differs across native/bridge inputs")
                        hashes[arm] = sha
                    file_arms = {identity(a) for a in models} | BASELINES
                    native_arms.update(file_arms)
                    continue
                require(protocol is not None, "native record before protocol")
                if kind == "cluster":
                    arm = identity(row["arm"])
                    require(arm in file_arms, "native cluster arm absent from protocol")
                    cluster = row["cluster"]
                    require(type(cluster) is int and 0 <= cluster < bridge["clusters_per_field"], "invalid native cluster")
                    require(row["field"] in FIELDS, "invalid native field")
                    field = FIELDS.index(row["field"])
                    try:
                        db.execute("INSERT INTO native_seen VALUES (?,?,?)",(arm,cluster,field))
                    except sqlite3.IntegrityError:
                        raise ValueError("duplicate native cluster within input") from None
                    require(row["complete_hands"] == 8, "incomplete native rotations")
                    require(row["illegal_count"] == 0 and row["conservation_failures"] == 0, "native execution integrity failure")
                    recorded_deck = db.execute("SELECT seed FROM decks WHERE cluster=?",(cluster,)).fetchone()[0]
                    require(recorded_deck == str(mix(bridge["deck_seed"] ^ mix(cluster))), "native/bridge deck derivation mismatch")
                    ticks,rake = row["returns_ticks"],row["rake_ticks"]
                    number_vector(ticks,8,"native returns")
                    number_vector(rake,8,"native rake",True)
                    if "returns_original_bb" in row:
                        require(len(row["returns_original_bb"]) == 8 and all(math.isclose(a/200,b,abs_tol=1e-10) for a,b in zip(ticks,row["returns_original_bb"])), "native BB conversion mismatch")
                    diagnostics = {}
                    for key,target in DIAGNOSTICS.items():
                        number_vector(row[key],4,key,True)
                        diagnostics[target] = row[key]
                        for s,value in enumerate(row[key]):
                            sums[arm][(target,s)] += value
                    sums[arm]["hands"] += 8
                    sums[arm]["rake"] += sum(rake)
                    label = bridge_arms.get(arm,arm)
                    old = db.execute("SELECT payload FROM rows WHERE arm=? AND cluster=? AND field=?",(label,cluster,field)).fetchone()
                    if old:
                        payload = json.loads(old[0])
                        require(payload[:2] == [ticks,rake], f"cross/duplicate returns or rake mismatch: {arm}/{cluster}/{field}")
                        require({key:payload[4][key] for key in diagnostics} == diagnostics,
                                f"cross/duplicate diagnostics mismatch: {arm}/{cluster}/{field}")
                        if arm in bridge_arms:
                            overlap.add(arm)
                            checked += 1
                    else:
                        db.execute("INSERT INTO rows VALUES (?,?,?,?)",(label,cluster,field,canonical([ticks,rake,None,None,diagnostics])))
                        db.executemany("INSERT INTO hands VALUES (?,?,?,?,?,?)",[(label,cluster,field,s,ticks[s],0) for s in range(8)])
                elif kind == "summary":
                    arm = identity(row["arm"])
                    require(arm in file_arms and arm not in summaries, "unexpected/duplicate native summary")
                    summaries[arm] = row
                elif kind == "model_integrity":
                    arm = identity(row["arm"])
                    require(arm in file_arms-BASELINES and arm not in integrity, "unexpected/duplicate model integrity")
                    require(row["unchanged_after_evaluation"] is True, "model changed during evaluation")
                    require(arm in model_hashes and row["sha256"] == model_hashes[arm], "model integrity/hash ledger mismatch")
                    integrity[arm] = row
                elif kind != "source_query":
                    raise ValueError(f"unsupported native record type: {kind}")
        require(protocol is not None, "empty native input")
        require(set(summaries) == file_arms, "missing native summaries")
        n = bridge["clusters_per_field"]
        for arm in file_arms:
            count = db.execute("SELECT count(*) FROM native_seen WHERE arm=?",(arm,)).fetchone()[0]
            require(count == n*3, f"incomplete native clusters: {arm}")
            summary = summaries[arm]
            require(summary["complete_hands"] == n*24 == sums[arm]["hands"], "native hand summary mismatch")
            require(summary["total_rake_ticks"] == sums[arm]["rake"], "native rake summary mismatch")
            require(summary["illegal_count"] == 0 and summary["conservation_failures"] == 0, "native summary integrity failure")
            for key,target in DIAGNOSTICS.items():
                require(summary[key] == [sums[arm][(target,s)] for s in range(4)], "native diagnostic summary mismatch")
        unbound = sorted((file_arms-BASELINES)- (set(model_hashes) & set(integrity)))
        require(not unbound or allow_unbound, "native hash binding missing; old data requires --allow-unbound-development")
        sources.append({"path":str(path),"sha256":digest.hexdigest(),"unbound_models":unbound,
                        "summaries":summaries,"model_integrity":integrity})
        db.commit()
    require(BASELINES <= overlap and bool((overlap-BASELINES) & set(hashes)), "need common real model plus uniform and fold baselines")
    return native_arms,bridge_arms,hashes,sources,checked


def power(interval, effects=(3,10,25,50,100)):
    n = interval["independent_deal_clusters"]
    se = interval["se_bb100"]
    if se is None:
        return None
    factor = 1.959963984540054 + 0.8416212335729143
    variance = se*se*n
    return {"approx_mde80_bb100_at_current_n":factor*se,
            "required_total_deck_clusters_80pct_power":{str(effect):max(2,math.ceil(factor*factor*variance/effect**2)) for effect in effects},
            "method":"two-sided alpha .05 significance-detection power only, normal approximation, paired deck variance estimated on these development data; no multiplicity/sequential correction, no coverage or future-variance guarantee",
            "threshold_caution":"Does not give joint promotion probability for a minimum point-estimate gate. If true gain equals a required point-estimate threshold, passing that point gate alone is approximately50%, not80%."}


def model_coordinate(arm):
    """Filename grouping labels only; export semantics require the source sidecar audit."""
    match = re.search(r"(?:^|/)seed-(\d+)/(policy|average(?:-base|-dense)?)-(\d+)\.bin$",identity(arm))
    return (match.group(2),int(match.group(3)),int(match.group(1))) if match else None


def score_cross(bridge_path,native_paths,allow_unbound=False):
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="zoom8-cross-score-") as directory:
        db = sqlite3.connect(str(Path(directory)/"scores.sqlite"))
        try:
            db.execute("PRAGMA cache_size=-8192")
            db.execute("PRAGMA temp_store=FILE")
            bridge,bridge_hashes,bridge_sources,_ = ingest(db,[bridge_path])
            require(all(bridge_sources[0]["complete"][k] == 0 for k in ("illegal_count","conservation_failures","state_parity_failures")), "bridge execution integrity failure")
            native,bridge_labels,hashes,sources,checked = ingest_native(db,native_paths,bridge,bridge_hashes,allow_unbound)
            labels = {a:bridge_labels.get(a,a) for a in native}
            teacher = bridge_labels["teacher"]
            iterations = collections.defaultdict(dict)
            seeds = collections.defaultdict(dict)
            for arm in sorted(native-BASELINES):
                coordinate = model_coordinate(arm)
                if coordinate:
                    mode,iteration,seed = coordinate
                    require(seed not in iterations[(mode,iteration)], "duplicate mode/seed/checkpoint identities")
                    iterations[(mode,iteration)][seed] = arm
                    seeds[(mode,seed)][iteration] = arm
            mixtures = {f"equal_seed_mixture:{mode}-{iteration}":sorted(group.values())
                        for (mode,iteration),group in sorted(iterations.items()) if len(group)>1}
            early_late = [(f"seed-{seed}:{mode}-{max(group)} minus {mode}-{min(group)}",group[max(group)],group[min(group)])
                          for (mode,seed),group in sorted(seeds.items()) if len(group)>1]
            # A matched-seed mixture early/late contrast only uses identical seed membership.
            for mode in sorted({mode for mode,_ in iterations}):
                mixture_iterations = sorted(i for (m,i),g in iterations.items() if m == mode and len(g)>1)
                if len(mixture_iterations)>1:
                    early,late = mixture_iterations[0],mixture_iterations[-1]
                    if set(iterations[(mode,early)]) == set(iterations[(mode,late)]):
                        early_late.append((f"equal_seed_mixture:{mode}-{late} minus {mode}-{early}",
                                           f"equal_seed_mixture:{mode}-{late}",f"equal_seed_mixture:{mode}-{early}"))
            density_comparisons = []
            density_unmatched = []
            density_iterations = sorted({i for mode,i in iterations if mode in ("average-base","average-dense")})
            for iteration in density_iterations:
                base = iterations.get(("average-base",iteration),{})
                dense = iterations.get(("average-dense",iteration),{})
                for seed in sorted(set(base) & set(dense)):
                    density_comparisons.append((f"seed-{seed}:average-dense-{iteration} minus average-base-{iteration}",
                                                dense[seed],base[seed]))
                if set(base) == set(dense) and len(base)>1:
                    density_comparisons.append((f"equal_seed_mixture:average-dense-{iteration} minus average-base-{iteration}",
                                                f"equal_seed_mixture:average-dense-{iteration}",
                                                f"equal_seed_mixture:average-base-{iteration}"))
                elif set(base) != set(dense):
                    density_unmatched.append({"iteration":iteration,"base_seeds":sorted(base),"dense_seeds":sorted(dense),
                        "mixture_comparison":"omitted: exactly identical seed membership required"})
            moments = collections.defaultdict(Moments)
            differences = collections.defaultdict(Moments)
            known = native | {"teacher"}
            reverse = {label:a for a,label in labels.items()}
            reverse[teacher] = "teacher"
            cursor = db.execute("SELECT cluster,arm,field,payload FROM rows ORDER BY cluster,arm,field")
            for cluster,group in itertools.groupby(cursor,key=lambda row:row[0]):
                values = collections.defaultdict(dict)
                for _,label,field,payload in group:
                    if label in reverse:
                        values[reverse[label]][field] = json.loads(payload)[0]
                require(set(values) == known and all(set(v)=={0,1,2} for v in values.values()), "joint cross dataset incomplete")
                for mixture,arms in mixtures.items():
                    values[mixture] = {f:[sum(values[a][f][s] for a in arms)/len(arms) for s in range(8)] for f in range(3)}
                scope_values = {}
                for arm,v in values.items():
                    measures = {"overall":sum(sum(v[f]) for f in range(3))/4800}
                    measures.update({f"source:{f}":sum(v[f])/1600 for f in range(3)})
                    measures.update({f"seat:{s}":sum(v[f][s] for f in range(3))/600 for s in range(8)})
                    scope_values[arm] = measures
                    for scope,value in measures.items():
                        moments[(arm,scope)].add(value)
                for arm in sorted(native | set(mixtures)):
                    for scope,value in scope_values[arm].items():
                        differences[(arm,"teacher",scope)].add(value-scope_values["teacher"][scope])
                for name,left,right in early_late+density_comparisons:
                    for scope,value in scope_values[left].items():
                        differences[(left,right,scope)].add(value-scope_values[right][scope])
            def report(store,key):
                result = {"overall":store[key+("overall",)].result(),
                    "by_source":{name:store[key+(f"source:{f}",)].result() for f,name in enumerate(FIELDS)},
                    "by_position":[dict(seat=s,position=["SB","BB","UTG_straddle","UTG+1","LJ","HJ","CO","BTN"][s],
                        **store[key+(f"seat:{s}",)].result()) for s in range(8)]}
                result["power_estimate"] = power(result["overall"])
                return result
            policy_results = {}
            for arm in sorted(known | set(mixtures)):
                if arm in mixtures:
                    members = [labels[a] for a in mixtures[arm]]
                    placeholders = ",".join("?" for _ in members)
                    db.execute(f"INSERT INTO hands SELECT ?,cluster,field,seat,ticks,mask FROM hands WHERE arm IN ({placeholders})",(arm,*members))
                    tail_label = arm
                else:
                    tail_label = teacher if arm == "teacher" else labels[arm]
                policy_results[arm] = dict(report(moments,(arm,)),tails=tail_report(db,tail_label))
            def contrast_with_tails(name,left,right):
                left_tail = policy_results[left]["tails"]
                right_tail = policy_results[right]["tails"]
                return dict(name=name,left=left,right=right,**report(differences,(left,right)),tails={
                    "left":left_tail,"right":right_tail,
                    "lower10_cvar_difference_bb":left_tail["lower10_cvar_bb"]-right_tail["lower10_cvar_bb"],
                    "scope":"Separate arm marginal tails and their descriptive CVaR difference; not the tail of a paired-return-difference wallet. No tail CI or causal attribution."})
            unbound = sorted({a for source in sources for a in source["unbound_models"]})
            return {"format":"zoom8-cross-teacher-score-v1","status":"unbound_development_only" if unbound else "hash_bound_paired_evaluation",
                "independent_deal_clusters":bridge["clusters_per_field"],"hands_per_arm":bridge["clusters_per_field"]*24,
                "paired_validation":{"matched_common_arm_cluster_rows":checked,"common_real_model_arms":sorted((native & set(bridge_labels))-BASELINES),
                    "required_matches":"all eight returns and rakes, decisions/matched/missing/shape_mismatch/empty_weights street vectors for every shared arm/source/cluster",
                    "deck_identity":"protocol seed plus exact bridge cluster seed checked against native evaluator deterministic mix; full deck cards unavailable"},
                "policies":policy_results,"native_minus_teacher":{a:report(differences,(a,"teacher")) for a in sorted(native | set(mixtures))},
                "early_late":[dict(name=name,left=left,right=right,**report(differences,(left,right))) for name,left,right in early_late],
                "averaging_density_comparisons":[contrast_with_tails(name,left,right) for name,left,right in density_comparisons],
                "averaging_density_unmatched_seed_groups":density_unmatched,
                "seed_mixtures":{name:{"members":members,"weights":[1/len(members)]*len(members),
                    "interpretation":"Expected return when Hero randomly chooses one training-seed policy per hand with equal probability; not majority-vote actions or an ensemble rollout. Seeds share every deck, so they are not independent sampling units.",
                    "tails":"Marginal distribution mixes member-policy hand outcomes; mixture tails do not average payoffs across policies before computing quantiles."} for name,members in mixtures.items()},
                "unbound_native_models":unbound,"recorded_model_hashes":hashes,"native_sources":sources,"bridge_sources":bridge_sources,
                "available_training_seeds_by_checkpoint":{str(i) if mode == "policy" else f"{mode}-{i}":sorted(group)
                    for (mode,i),group in iterations.items()},
                "mode_label_scope":"policy/average/average-base/average-dense are filename grouping labels only. They do not prove average-or-current/average-or-uniform semantics, mathematical averaging, or regret/snapshot identity in the density A/B; source sidecars and training-state identity require separate audits.",
                "integrity":{"illegal_count":0,"conservation_failures":0,"bridge_state_parity_failures":0,
                    "scope":"all recorded execution counters and matching summaries verified zero; full hand trajectories unavailable"},
                "timing":{"bridge_elapsed_seconds":bridge_sources[0]["complete"]["elapsed_seconds"],
                    "native_arm_evaluation_seconds_sum":sum(row.get("seconds",0) for source in sources for row in source["summaries"].values()),
                    "scope":"native arm timings omit model loading; per-input latency summaries retained separately"},
                "protocol_comparison":{"deck_seed":bridge["deck_seed"],"fields":FIELDS,"hero_rotations":8,
                    "game":bridge["configuration"]["game"],"sizing":bridge["configuration"]["sizing"],"original_bb_ticks":200},
                "scoring_seconds":time.monotonic()-started,
                "limitations":["Complete deck clusters remain the CI unit across sources, positions, arms and seed mixtures; nominal Student-t intervals are not corrected for repeated inspection or multiple comparisons.",
                    "Filename modes are kept separate in seed mixtures and early/late contrasts; mode labels do not establish export mathematics or validate source sidecars.",
                    "Historical unbound development records have no cryptographic native model binding. Common exact outcomes/diagnostics do not prove missing model hashes.",
                    "Native files omit Hero street-opportunity masks. Conditional street-return reports cannot be reconstructed without new trajectory data; no causal street contribution is estimated.",
                    "Shared-arm equivalence empirically validates this finite paired dataset, not universal equality of engine/policy behavior. Synthetic field results do not establish human-opponent strength.",
                    "Hash ledgers and integrity attestations are validated as recorded; this scorer never opens models/buckets. Bridge lacks a post-evaluation model hash attestation.",
                    "Power estimates extrapolate observed paired development variance; they are approximate planning quantities, not acceptance thresholds or proof of adequate power.",
                    "Tail statistics are descriptive correlated hand marginals. Per-input latency percentiles remain separate and are not pooled."]}
        finally:
            db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("bridge")
    parser.add_argument("native",nargs="+")
    parser.add_argument("--allow-unbound-development",action="store_true")
    args = parser.parse_args()
    result = score_cross(args.bridge,args.native,args.allow_unbound_development)
    with Path(args.output).open("x",encoding="utf-8") as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output":args.output,"status":result["status"],"independent_deal_clusters":result["independent_deal_clusters"],
        "validation":result["paired_validation"],"native_minus_teacher":{a:v["overall"] for a,v in result["native_minus_teacher"].items()}}))


if __name__ == "__main__":
    main()
