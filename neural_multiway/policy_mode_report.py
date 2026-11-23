"""Strict paired average-minus-greedy-Q diagnostic, with historical cross-play.

Mode identity is explicit. Input reports are never rewritten as ablation runs.
This compares terminal returns, not independent marginal confidence intervals.
"""
import argparse
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("neural_paired_attribution", ROOT/"experiments/neural-multiway-v1/compare_ablations.py")
PAIRED = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PAIRED)


def validate(average, br):
    for report, mode in ((average, "average"), (br, "best_response_diagnostic")):
        if not report["completed"] or report["inputs"]["phase"] != "dev":
            raise ValueError("Mode attribution requires completed development runs")
        if report["inputs"]["network"] != mode or report.get("ablation", "none") != "none":
            raise ValueError("Expected unablated average and greedy-Q diagnostic runs")
        if report["neural_teacher_fallbacks"] or report["neural_random_fallbacks"]:
            raise ValueError("Neural fallback invalidates the mode comparison")
    required = {"phase","network","deck_domain","deal_seed_domain","population_seed_domain","population_seeds",
                "deals_per_cell","cluster_deals","stack_bb","stacks_btn_first_ticks","arm_order","source_order","style_order",
                "fees","on_menu_opponents","teacher_sha256","student_sha256","blueprint_v1_sha256","anchor_sha256",
                "blueprint_profile_sha256","checkpoints","historical_pools","executable_sha256","engine_source_sha256",
                "opponent_source_sha256","benchmark_source_sha256","newparams_npc_source_sha256","neural_inference_source_sha256"}
    if not required.issubset(average["inputs"]) or not required.issubset(br["inputs"]):
        raise ValueError("Missing required mode comparison provenance")
    # Every field except the explicitly changed mode and candidate arm labels
    # must match, including all binary/model/menu/pool/seed/rake provenance.
    excluded = {"network", "arm_order", "checkpoints"}
    a = {key: value for key, value in average["inputs"].items() if key not in excluded}
    b = {key: value for key, value in br["inputs"].items() if key not in excluded}
    if a != b:
        mismatched = sorted(key for key in set(a)|set(b) if a.get(key) != b.get(key))
        raise ValueError(f"Unmatched mode-comparison inputs: {mismatched}")
    left, right = average["inputs"]["checkpoints"], br["inputs"]["checkpoints"]
    if len(left) != len(right):
        raise ValueError("Checkpoint roster lengths differ")
    for normal, greedy in zip(left, right):
        if {k:v for k,v in normal.items() if k != "arm"} != {k:v for k,v in greedy.items() if k != "arm"}:
            raise ValueError("Checkpoint identity/weights differ across policy modes")
        stage, seed = normal["stage_collected_decision_transitions"], normal["seed"]
        if normal["arm"] != f"nn_{stage}_seed{seed}" or greedy["arm"] != f"nnbr_{stage}_seed{seed}":
            raise ValueError("Candidate arm label does not match its declared policy mode")
    baseline = ["random_legal", "teacher", "student_b", "blueprint_v1"]
    if average["inputs"]["arm_order"] != baseline+[c["arm"] for c in left] or br["inputs"]["arm_order"] != baseline+[c["arm"] for c in right]:
        raise ValueError("Arm order differs from fixed baselines and registered checkpoint identities")


def summarize(average, br):
    validate(average, br)
    names = average["inputs"]["arm_order"]
    sources = average["inputs"]["source_order"]
    left = {(row["source"],row["style"]):row for row in average["paired_deck_clusters"]}
    right = {(row["source"],row["style"]):row for row in br["paired_deck_clusters"]}
    if left.keys() != right.keys():
        raise ValueError("Source/style strata differ")
    groups = {name:[] for name in names}
    original = {name:[] for name in names}
    per_source = {source:{name:[] for name in names} for source in sources}
    for key, a in left.items():
        b = right[key]
        if a["cluster_indices"] != b["cluster_indices"]:
            raise ValueError("Cluster identities differ")
        if len(a["all_net_ticks_by_arm"]) != len(a["cluster_indices"]) or len(b["all_net_ticks_by_arm"]) != len(b["cluster_indices"]):
            raise ValueError("Cluster utility row counts differ")
        for arm, name in enumerate(names):
            observations = []
            for index, net_a, net_b in zip(a["cluster_indices"],a["all_net_ticks_by_arm"],b["all_net_ticks_by_arm"]):
                aa = [o for o in a["terminal_outcomes"] if o["cluster_index"] == index]
                bb = [o for o in b["terminal_outcomes"] if o["cluster_index"] == index]
                identity = lambda rows:[(o["deck_index"],o["position"]) for o in rows]
                if identity(aa) != identity(bb) or len(aa) != average["inputs"]["cluster_deals"]*8:
                    raise ValueError("Deck/Hero identities differ")
                if sum(o["net_ticks_by_arm"][arm] for o in aa) != net_a[arm] or sum(o["net_ticks_by_arm"][arm] for o in bb) != net_b[arm]:
                    raise ValueError("Terminal rows do not reconstruct cluster utility")
                observations.append((net_a[arm]-net_b[arm],len(aa)))
            groups[name].append(observations)
            per_source[key[0]][name].append(observations)
            if key[0] in sources[:3]:
                original[name].append(observations)
    def aggregate(groups):
        result = {}
        for name, values in groups.items():
            row = PAIRED.paired_summary(values)
            row["average_minus_greedy_q_bb100"] = row.pop("normal_minus_masked_bb100")
            result[name] = row
        return result
    within = lambda report:{key:report[key] for key in ("overall","mandatory_original_three_sources","same_seed_stage_progression","throughput")}
    return {"format":"zoom8-neural-average-versus-greedy-q-diagnostic-v1", "diagnostic_only":True,
            "registered_checkpoints":average["inputs"]["checkpoints"], "historical_pools":average["inputs"]["historical_pools"],
            "source_order":sources,"overall":aggregate(groups),"mandatory_original_three_sources":aggregate(original),
            "by_source":{source:aggregate(values) for source,values in per_source.items()},
            "average_run":within(average),"greedy_q_run":within(br),
            "interpretation":"Paired average-minus-greedy learned-Q full-terminal return on identical held-out deals/pools. Original three independent sources are mandatory; pooled historical/cross-seed performance is descriptive and cannot inflate the independent learning claim. This diagnostic can identify relative weakness of the learned heads on these populations; it does not uniquely establish stale averaging, best-response error, or any causal training defect. Greedy Q is not a replacement policy and introduces no new formal acceptance gate."}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--average",type=Path,required=True)
    parser.add_argument("--best-response",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    average,a=PAIRED.artifact(args.average)
    br,b=PAIRED.artifact(args.best_response)
    result=summarize(average,br)
    result["average_artifact"],result["greedy_q_artifact"]=a,b
    with args.output.open("x",encoding="utf-8") as target:
        json.dump(result,target,indent=2,allow_nan=False)
        target.write("\n")
    print(json.dumps({"output":str(args.output),"average_sha256":a["sha256"],"greedy_q_sha256":b["sha256"]}))


if __name__=="__main__":
    main()
