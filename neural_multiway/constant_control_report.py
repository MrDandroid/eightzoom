"""Extract measured fold/check falsification results without changing any gate."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path


def tail(values):
    values = sorted(values)
    count = math.ceil(len(values)/10)
    return {"terminal_hands": len(values), "tail_hands": count,
            "cvar10_bb": sum(values[:count])/count/200 if count else None,
            "worst_hand_bb": values[0]/200 if values else None}


def summarize(value):
    control = "nn_0_seed9000001"
    names = value["inputs"]["arm_order"]
    if not value["completed"] or control not in names:
        raise ValueError("Expected a completed development evaluation containing the designated constant control")
    if value["inputs"]["phase"] != "dev":
        raise ValueError("This falsification summary is development-only")
    learned = [name for name in names if name.startswith("nn_") and name != control]
    def table(row):
        comparisons = {f"{control}_minus_random_legal": row["paired_bb100"][f"{control}_minus_random_legal"]}
        for arm in learned:
            for reference in (control, "random_legal"):
                key = f"{arm}_minus_{reference}"
                comparisons[key] = row["paired_bb100"][key]
        return {"terminal_hands": row["paired_terminal_hands"], "independent_clusters": row["independent_clusters"],
                "bb100": row["bb100"], "paired_bb100": comparisons}
    original = set(value["inputs"]["source_order"][:3])
    risks = {}
    for arm in [control]+learned:
        index = names.index(arm)
        outcomes = [outcome["net_ticks_by_arm"][index] for row in value["paired_deck_clusters"] if row["source"] in original for outcome in row["terminal_outcomes"]]
        risks[arm] = tail(outcomes)
    return {"format": "zoom8-neural-constant-fold-check-falsification-v1",
            "status": "development_diagnostic_no_new_formal_gate",
            "control": {"arm": control, "seed": 9000001, "diagnostic_control_not_learned": True,
                        "counts_as_training_seed": False, "used_for_training": False,
                        "mechanism": "zero network weights; fixed average logits fold80/check0/other-80; exact engine legal mask"},
            "learned_arms": learned, "deals_per_source_style": value["inputs"]["deals_per_cell"],
            "hero_hands": value["hero_hands"], "source_order": value["inputs"]["source_order"],
            "executable_sha256": value["inputs"]["executable_sha256"],
            "inputs_sha256": value["inputs_sha256"], "checkpoints": value["inputs"]["checkpoints"],
            "overall": table(value["overall"]),
            "mandatory_original_three_sources": table(value["mandatory_original_three_sources"]),
            "by_source": {name: table(row) for name, row in value["by_source"].items()},
            "overall_terminal_risk": {arm: value["policies"][arm]["terminal_risk"] for arm in [control]+learned},
            "original_three_terminal_risk": risks,
            "resources": value["throughput"],
            "illegal_actions": value["illegal_actions"],
            "neural_teacher_fallbacks": value["neural_teacher_fallbacks"],
            "interpretation": "Report learning-versus-random and learned-policy-versus-constant-control separately. Positive improvement over random can coexist with materially worse return and tail risk than folding when facing bets. This sanity control is not a learned policy, a training seed, a rule patch, or a post-data change to formal acceptance. Findings apply to these held-out synthetic development populations; registration in any final exam is a separate prior protocol decision."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stored = args.evaluation.read_bytes()
    raw = gzip.decompress(stored) if args.evaluation.suffix == ".gz" else stored
    result = summarize(json.loads(raw))
    result["evaluation_sha256"] = hashlib.sha256(raw).hexdigest()
    result["evaluation_artifact_sha256"] = hashlib.sha256(stored).hexdigest()
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(result, target, indent=2, allow_nan=False)
        target.write("\n")
    print(json.dumps({"summary": str(args.output), "evaluation_sha256": result["evaluation_sha256"]}))


if __name__ == "__main__":
    main()
