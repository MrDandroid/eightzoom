"""Score the frozen blueprint milestone from actual self-play and game reports."""
import argparse
import hashlib
import json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("freeze", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.directory
    freeze = load(args.freeze)
    final_path = root / "final.json"
    final = load(final_path)
    dev = load(root / "dev-10000.json")
    reference = load(root / "reference.json")
    for actual, key in (
        (final["inputs"]["deck_domain"], "deck_domain"),
        (final["inputs"]["deals_per_cell"], "deals_per_cell"),
        (final["inputs"]["checkpoints"], "checkpoints"),
    ):
        if actual != freeze[key]:
            raise ValueError(f"final differs from frozen {key}")
    if (final["inputs"].get("on_menu_opponents", False) or final["inputs"]["stack_bb"] != 100
            or final["inputs"]["blueprint_profile"] != freeze["profile"]):
        raise ValueError("final is a diagnostic or uses another profile")
    scores = {}
    for name, policy in final["policies"].items():
        if not name.startswith("blueprint_"):
            continue
        pair = final["overall"]["paired_bb100"][f"{name}_minus_teacher"]
        comparisons = [
            row["paired_bb100"][f"{name}_minus_teacher"]
            for group in ("by_source", "by_style") for row in final[group].values()
        ]
        risk = policy["terminal_risk"]
        checks = {
            "reference": reference["status"] == "PASS",
            "complete": final["completed"],
            "practical_gain": pair["mean"] >= 3,
            "positive_lower95": pair["lower95"] is not None and pair["lower95"] > 0,
            "source_and_style_bounds": all(p["lower95"] is not None and p["lower95"] > -15 for p in comparisons),
            "tail": risk["cvar10_bb"] >= final["policies"]["teacher"]["terminal_risk"]["cvar10_bb"] - 2,
            "worst_hand": risk["worst_hand_bb"] >= final["policies"]["teacher"]["terminal_risk"]["worst_hand_bb"] - 25,
            "legal_balanced": final["illegal_actions"] == final["settlement_conservation_failures"] == 0,
        }
        excluded = pair["upper95"] is not None and pair["upper95"] < 3
        scores[name] = {
            "verdict": "PASS" if all(checks.values()) else "FAIL" if final["completed"] and excluded else "INCONCLUSIVE",
            "checks": checks,
            "minus_teacher_bb100": pair,
            "net_bb100": final["overall"]["bb100"][name],
            "policy_metrics": policy,
        }
    stages = []
    for path in sorted(root.glob("seed*-*.json")):
        report = load(path)
        if report.get("format") == "eightzoom-blueprint-training-v1":
            stages.append(report)
    inspections = {path.stem: load(path) for path in sorted(root.glob("seed*-inspect.json"))}
    verdict = "PASS" if any(v["verdict"] == "PASS" for v in scores.values()) else "FAIL" if all(v["verdict"] == "FAIL" for v in scores.values()) else "INCONCLUSIVE"
    result = {
        "format": "eightzoom-blueprint-milestone-v1",
        "strategy_verdict": verdict,
        "reference": reference,
        "status": {
            "implemented": ["8-player external-sampling self-play", "versioned profile and finite menu",
                            "linear/vanilla/stochastic-CFR+ kernels", "sampled realization-weighted averages",
                            "atomic checkpoint, exact deterministic resume", "independent evaluator", "public-state inference"],
            "compiled": "Windows Release",
            "trained": "1,000 and 10,000 traversals for seed0; 10,000 for seeds1 and2",
            "independent_evaluation": {"hands": final["hero_hands"], "clusters": final["completed_clusters"], "results": scores},
            "not_completed": ["100k and 1M expansion", "mixed-stack joint training and admission",
                              "blueprint-initialized realtime subgame solving", "human playing strength validation"],
        },
        "training": stages,
        "checkpoint_inspections": inspections,
        "average_change": load(root / "policy-drift.json"),
        "expansion_gate": dev["same_seed_stage_progression"],
        "diagnosis": {
            "primary": "Public-history/card-bucket keys spread samples over single-visit postflop rows. Exported postflop averages remain uniform.",
            "on_menu_control": load(root / "on-menu-diagnostic.json"),
            "conclusion": "Forcing opponents onto the finite menu still produced zero postflop learned lookup in this diagnostic. Off-menu projection alone does not explain the coverage gap.",
        },
        "frozen_final_sha256": digest(args.freeze),
        "final_report_sha256": digest(final_path),
        "independent_audit": load(root / "independent-audit.json") if (root / "independent-audit.json").exists() else None,
        "verification_record": load(root / "verification.json") if (root / "verification.json").exists() else None,
        "scope": "Independent self-play implementation inspired by public literature. Poker admission is separate from toy-game correctness. Eight-player raked abstract-game Nash convergence and human profitability are unproven.",
    }
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(verdict)


if __name__ == "__main__":
    main()
