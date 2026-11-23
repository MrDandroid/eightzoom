"""Summarize the single frozen final exam; no new experiments or criteria.

The final JSON is read only after the evaluator has finished writing it. Missing
or invalid files stop without producing a result. Existing outputs are retained.
"""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
from statistics import NormalDist

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    path = Path(path)
    if not path.exists() and Path(str(path)+".gz").exists():
        path = Path(str(path)+".gz")
    stored = path.read_bytes()
    raw = gzip.decompress(stored) if path.suffix == ".gz" else stored
    return json.loads(raw), {"path":str(path.resolve()), "sha256":hashlib.sha256(raw).hexdigest(),
                             "artifact_sha256":hashlib.sha256(stored).hexdigest(), "bytes":len(raw)}


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def validate_freeze(final, freeze):
    if final["inputs"] != freeze["inputs"]:
        raise ValueError("Final whole inputs differ from the registered freeze")
    actual = canonical_hash(final["inputs"])
    if actual != final["inputs_sha256"] or actual != freeze["inputs_sha256"]:
        raise ValueError("Frozen/final input hash mismatch")
    if final["inputs"]["phase"] != "final" or freeze.get("final_games_played") != 0:
        raise ValueError("Expected a pre-examination freeze and sole final-domain result")


def pair(row, left, right):
    if left == right:
        return {"mean":0.,"lower95":0.,"upper95":0.}
    key = f"{left}_minus_{right}"
    if key in row["paired_bb100"]:
        return dict(row["paired_bb100"][key])
    key = f"{right}_minus_{left}"
    if key not in row["paired_bb100"]:
        raise ValueError(f"Missing registered paired contrast {left} minus {right}")
    value = row["paired_bb100"][key]
    negate = lambda x: -x if x is not None else None
    return {"mean":negate(value["mean"]), "lower95":negate(value["upper95"]), "upper95":negate(value["lower95"])}


def family_upper(interval, critical):
    if any(interval.get(key) is None for key in ("mean","lower95","upper95")):
        return None
    # Raw evaluator intervals use exactly 1.96 normal SE. Preserve the paired
    # cluster variance; do not combine independent marginal intervals.
    se = (interval["upper95"]-interval["lower95"])/(2*1.96)
    return interval["mean"]+critical*se


def model_roster(final, manifest, rules):
    seeds = sorted(rules["training_seeds"])
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("Expected the three registered actual training seeds")
    registered = {(m["seed"],m["stage"]):m for m in manifest["models"]}
    checkpoints = final["inputs"]["checkpoints"]
    result = {}
    for seed in seeds:
        rows = sorted((c for c in checkpoints if c["seed"] == seed),key=lambda c:c["stage_collected_decision_transitions"])
        if len(rows) != 3 or rows[0]["stage_collected_decision_transitions"] != 0 or not 100000 <= rows[1]["stage_collected_decision_transitions"] < 200000 or rows[2]["stage_collected_decision_transitions"] < 1000000:
            raise ValueError("Expected initial, 100k and 1M registered checkpoints for each seed")
        for checkpoint in rows:
            saved = registered[(seed,checkpoint["stage_collected_decision_transitions"])]
            if checkpoint["sha256"] != saved["sha256"] or checkpoint["path"] != saved["path"]:
                raise ValueError("Final model artifact differs from published manifest")
            if saved["metadata"].get("diagnostic_control_not_learned"):
                raise ValueError("A diagnostic control cannot count as a training seed")
        result[seed] = {"initial":rows[0],"100k":rows[1],"1m":rows[2],"counts":registered[(seed,rows[2]["stage_collected_decision_transitions"])]["metadata"]}
    control = [c for c in checkpoints if c["path"] == manifest["control"]["path"]]
    if len(control) != 1 or control[0]["seed"] in seeds or control[0]["sha256"] != manifest["control"]["sha256"] or not manifest["control"]["not_learned_not_a_training_seed"]:
        raise ValueError("Constant diagnostic control identity/counting mismatch")
    if len(checkpoints) != 10:
        raise ValueError("Final checkpoint roster differs from nine learned stages plus constant control")
    return result,control[0]


def comparison_table(row, roster, control):
    current = {}
    for seed, model in roster.items():
        arm = model["1m"]["arm"]
        references = {"initial":model["initial"]["arm"],"100k":model["100k"]["arm"],
                      "random":"random_legal","teacher":"teacher","student":"student_b","blueprint":"blueprint_v1","constant_control":control["arm"]}
        current[str(seed)] = {"arm":arm,"bb100":row["bb100"][arm],
                              "paired_vs":{label:pair(row,arm,other) for label,other in references.items()}}
    return {"terminal_hands":row["paired_terminal_hands"],"independent_clusters":row["independent_clusters"],
            "bb100_all_frozen_and_learned_stages":row["bb100"],"current_1m":current}


def regression_stop(final, development, roster, rules):
    registered = rules["stop_major_regression"]
    critical = registered["normal_critical_value"]
    expected=NormalDist().inv_cdf(1-registered["family_two_sided_alpha"]/(2*registered["comparisons"]))
    if abs(critical-expected)>1e-12:
        raise ValueError("Registered family normal critical is arithmetically inconsistent")
    margin = registered["margin_bb100"]
    rows = []
    for source in final["inputs"]["source_order"][:6]:
        for seed, model in roster.items():
            left,right=model["1m"]["arm"],model["100k"]["arm"]
            dev=pair(development["by_source"][source],left,right)
            examined=pair(final["by_source"][source],left,right)
            upper=family_upper(examined,critical)
            trigger=dev["mean"] is not None and dev["mean"]<0 and upper is not None and upper < -margin
            rows.append({"source":source,"seed":seed,"development_increment_bb100":dev,
                         "final_increment_bb100":examined,"family_adjusted_final_upper":upper,"triggers_registered_stop":trigger})
    if len(rows) != registered["comparisons"]:
        raise ValueError("Family comparison count differs from registration")
    return {"critical_value":critical,"margin_bb100":margin,"comparisons":len(rows),
            "family_two_sided_alpha":registered["family_two_sided_alpha"],"rows":rows,
            "any_trigger":any(row["triggers_registered_stop"] for row in rows)}


def postflop_evidence(attribution, roster):
    result = {}
    for mode in ("cards_postflop","history_postflop"):
        comparisons=[row for row in attribution["comparisons"] if row["ablation"] == mode]
        if len(comparisons) != 1:
            raise ValueError(f"Missing or duplicate registered postflop diagnostic {mode}")
        values={str(seed):comparisons[0]["mandatory_original_three_sources"][model["1m"]["arm"]] for seed,model in roster.items()}
        result[mode]={"original_three":values,"positive_lcb_training_seeds":[int(seed) for seed,row in values.items() if row.get("lower95") is not None and row["lower95"]>0]}
    return {"required_positive_card_channel_seeds":2,"card_channel_replicability_pass":len(result["cards_postflop"]["positive_lcb_training_seeds"])>=2,
            "interventions":result,"limits":"Development-only zero-mask interventions are a distribution shift. Coverage, entropy and nonuniform outputs alone establish neither useful postflop decisions nor winning play."}


def runtime_summary(runtime):
    cpu_checks=[p for m in runtime["models"] for p in m["parity"] if p["device"]=="cpu"]
    return {"strict_all_device_pass_as_recorded":runtime["pass"],"absolute_tolerance_unchanged":runtime["absolute_tolerance"],
            "production_cpu_parity_pass":len(cpu_checks)==3 and all(p["pass"] for p in cpu_checks),
            "models":[{key:m[key] for key in ("metadata","sha256","parity","fresh_process_latency","pass")} for m in runtime["models"]],
            "scope":runtime["scope"],"latency_definition":runtime["latency_definition"],
            "numeric_caveat":"Retain every strict tolerance failure. FP32 device/reduction-order differences can alter logits slightly even with unchanged argmax; this observation does not waive the registered tolerance. CPU deployment parity and CUDA parity are reported separately."}


def summarize(final,freeze,rules,manifest,development,attribution,reference,toy,runtime):
    validate_freeze(final,freeze)
    if len(final["inputs"]["source_order"]) != 6 or final["inputs"].get("historical_pools") or rules["formal_runs"] != 1:
        raise ValueError("Expected the sole registered six-source final exam without historical diagnostic pools")
    if final["inputs"]["deals_per_cell"] != rules["final_deals_per_source_style"] or final["inputs"]["cap_seconds"] != rules["maximum_final_seconds"]:
        raise ValueError("Final sample/deadline design differs from locked decision rules")
    if rules["stop_major_regression"]["margin_bb100"] != final["inputs"]["criteria"]["max_source_loss_bb100"]:
        raise ValueError("Major regression margin differs from frozen numeric criteria")
    expected_clusters=(final["inputs"]["deals_per_cell"]//final["inputs"]["cluster_deals"])*len(final["inputs"]["source_order"])*len(final["inputs"]["style_order"])
    if final["planned_clusters"] != expected_clusters or final["hero_hands"] != final["completed_clusters"]*final["inputs"]["cluster_deals"]*8 or final["decks"] != final["completed_clusters"]*final["inputs"]["cluster_deals"]:
        raise ValueError("Final counts do not reconstruct the frozen clustered design")
    roster,control=model_roster(final,manifest,rules)
    if development["inputs"]["phase"] != "dev" or development["inputs"]["source_order"][:6] != final["inputs"]["source_order"][:6]:
        raise ValueError("Development reference population design mismatch")
    dev_models={(c["seed"],c["stage_collected_decision_transitions"]):c["sha256"] for c in development["inputs"]["checkpoints"]}
    for seed,model in roster.items():
        for stage in ("initial","100k","1m"):
            checkpoint=model[stage]
            if dev_models.get((seed,checkpoint["stage_collected_decision_transitions"])) != checkpoint["sha256"]:
                raise ValueError("Development/final checkpoint weights differ")
    if runtime["binary"]["sha256"] != final["inputs"]["executable_sha256"]:
        raise ValueError("Runtime verification used another executable")
    runtime_weights={model["metadata"]["seed"]:model["sha256"] for model in runtime["models"]}
    if runtime_weights != {seed:model["1m"]["sha256"] for seed,model in roster.items()}:
        raise ValueError("Runtime parity models differ from final models")
    stop=regression_stop(final,development,roster,rules)
    postflop=postflop_evidence(attribution,roster)
    engineering=all(final.get(key)==0 for key in ("illegal_actions","settlement_conservation_failures","neural_teacher_fallbacks","neural_random_fallbacks"))
    raw_pass=final.get("formal_acceptance",{}).get("repeatability_pass") is True
    complete=final["completed"] is True and final["completed_clusters"]==final["planned_clusters"]
    stop["eligible_completed_final_design"]=complete
    stop["applied"]=complete and stop["any_trigger"]
    research_pass=raw_pass and postflop["card_channel_replicability_pass"] and engineering and reference.get("status")=="passed" and runtime["pass"] is True
    if not complete:
        status,reason="INCONCLUSIVE","The sole final exam did not complete its frozen design; no formal positive conclusion."
    elif stop["any_trigger"]:
        status,reason="FAIL","The current implementation triggered the predeclared major-source-regression stop."
    elif research_pass:
        status,reason="RESEARCH_PASS","All combined registered feasibility requirements support further bounded research only."
    else:
        status,reason="INCONCLUSIVE","No major-source stop, but combined repeatability/postflop/engineering evidence is insufficient for a research pass."
    table=lambda row:comparison_table(row,roster,control)
    return {"format":"zoom8-neural-final-result-v1","created_utc":datetime.now(timezone.utc).isoformat(),
            "decision":{"status":status,"reason":reason,"scope":"Current Neural Multiway V1 implementation on frozen synthetic cash-game populations; never a claim that neural selfplay is impossible, a human-strength result, multiplayer Nash convergence, or permission to replace Teacher."},
            "frozen_inputs_validated":True,"final_complete":complete,"registered_training_seeds":list(roster),"constant_control_excluded_from_training_seeds":True,
            "builtin_repeatability_as_recorded":final.get("formal_acceptance"),"builtin_repeatability_is_not_global_pass":True,
            "registered_major_regression_stop":stop,"postflop_generalization":postflop,
            "engineering_zero_illegal_settlement_and_fallback":engineering,"runtime_numeric_and_latency":runtime_summary(runtime),
            "actual_training_counts_by_seed":{str(seed):model["counts"] for seed,model in roster.items()},
            "actual_final_counts":{key:final[key] for key in ("hero_hands","decks","completed_clusters","planned_clusters","illegal_actions","settlement_conservation_failures","neural_teacher_fallbacks","neural_random_fallbacks")},
            "overall_all_six_sources":table(final["overall"]),"mandatory_original_three_sources":table(final["mandatory_original_three_sources"]),
            "by_source":{name:table(row) for name,row in final["by_source"].items()},
            "by_street_teacher_reached":{name:table(row) for name,row in final["by_street_teacher_reached"].items()},
            "by_position":{name:table(row) for name,row in final["by_position"].items()},
            "by_style":{name:table(row) for name,row in final["by_style"].items()},
            "policy_risk_and_latency_all_arms":final["policies"],
            "conditional_terminal_risk":{key:final[key] for key in ("terminal_risk_by_source","terminal_risk_by_style","terminal_risk_by_position","terminal_risk_by_street_teacher_reached")},
            "positive_learning_evidence_original_three":{str(seed):{label:pair(final["mandatory_original_three_sources"],model["1m"]["arm"],right) for label,right in (("vs_random","random_legal"),("vs_initial",model["initial"]["arm"]),("vs_100k",model["100k"]["arm"]))} for seed,model in roster.items()},
            "final_resources":final["throughput"],"development_resources":development["throughput"],
            "reference_arithmetic_as_recorded":reference,"toy_learning_summary_as_recorded":toy,
            "toy_limits":"Passing exact reference arithmetic is not convergence of neural NFSP. Preserve finite toy learning failures and replay-sensitive results. Two-player constant-sum convergence arguments do not establish eight-player raked-game convergence.",
            "interpretation_limits":["All intervals concern matched terminal net BB/100 on synthetic populations. Source/player mechanisms share some generic utilities; original-three evidence remains separate.","Street cohorts condition on frozen Teacher reaching that street and report full-terminal payoff; they are not street-local EV.","Constant fold/check comparisons are descriptive registered controls, not learned training seeds or an added post-data pass gate.","Full raw evaluation artifacts remain the authority; this summary does not remove negative results or substitute marginal confidence intervals for paired ones."]}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--directory",type=Path,default=ROOT/"experiments/neural-multiway-v1")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    output=args.output or args.directory/"final-result.json"
    if output.exists():raise FileExistsError("Refusing to overwrite final-result evidence")
    names=["final-independent-1m.json","final-freeze.json","final-decision-rules.json","model-checkpoint-manifest.json",
           "development-all-seeds-1m.json","attribution-all-seeds-1m.json","reference-self-test.json","toy-summary.json","runtime-verification-1m.json"]
    artifacts=[load(args.directory/name) for name in names]
    result=summarize(*(value for value,_ in artifacts))
    result["summary_helper_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result["provenance"]={name:metadata for name,(_,metadata) in zip(names,artifacts)}
    with output.open("x",encoding="utf-8") as target:
        json.dump(result,target,indent=2,allow_nan=False)
        target.write("\n")
    print(json.dumps({"output":str(output),"decision":result["decision"]}))


if __name__=="__main__":main()
