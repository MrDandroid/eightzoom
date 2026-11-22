"""Freeze whole-hand sample size and score the single public-range final."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import variance


def load(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def freeze(args):
    protocol, dev = load(args.protocol), load(args.dev)
    rows = dev["paired_deck_clusters"]
    samples = [
        (net[2] - net[0]) * 100 / (200 * 48)
        for row in rows for net in row["all_net_chips_by_arm"]
    ]
    interval = dev["overall"]["paired_bb100"]["C-A"]
    k = len(samples)
    width = (interval["upper95"] - interval["lower95"]) / (2 * 1.96) if interval["lower95"] is not None else None
    usable = dev["completed"] and width is not None and k > 1
    empirical = max(variance(samples), k * width * width) if usable else None
    cells = len({(r["source"], r["style"], r["lineup"]) for r in rows})
    plans = {}
    groups = {"overall": rows, "cold": [r for r in rows if r["cohort"] == "cold"]}
    groups.update({f"source/{s}": [r for r in rows if r["source"] == s] for s in {r["source"] for r in rows}})
    groups.update({f"style/{s}": [r for r in rows if r["style"] == s] for s in {r["style"] for r in rows}})
    for name, subset in groups.items():
        values = [(net[2] - net[0]) * 100 / (200 * 48)
                  for row in subset for net in row["all_net_chips_by_arm"]]
        target = 3 if name in ("overall", "cold") else 15
        group_variance = variance(values) if len(values) > 1 else None
        if name == "overall" and empirical is not None:
            group_variance = max(group_variance, empirical)
        required = math.ceil(group_variance * ((1.96 + 0.841621) / target) ** 2) if group_variance is not None else 0
        fraction = len(values) / k if k else 0
        plans[name] = {"cluster_variance": group_variance, "target_bb100": target,
                       "required_group_clusters": required,
                       "required_overall_clusters": math.ceil(required / fraction) if fraction else 0}
    required = max((x["required_overall_clusters"] for x in plans.values()), default=0)
    # Four clusters per cell gives two complete sessions in each cohort.
    per_cell = max(4, math.ceil(required / cells)) if usable else 0
    per_cell += per_cell % 2
    total = cells * per_cell
    elapsed = dev["throughput"]["wall_seconds"]
    rate = dev["throughput"]["measured_clusters_per_second"]
    remaining = max(0, math.floor(protocol["maximum_evaluation_wall_seconds"] - elapsed - 10))
    projected = total / rate * protocol["planning_margin"] if usable and rate else None
    authorized = bool(usable and empirical > 0 and projected <= remaining)
    output = {
        "format": "eightzoom-public-range-freeze-v1",
        "authorized": authorized,
        "reason": "fixed-size design fits" if authorized else "required sample exceeds cap or development variance unavailable",
        "deals_per_cell": per_cell * 6,
        "required_independent_clusters": total,
        "required_decks": total * 6,
        "required_hero_hands": total * 48,
        "development_cluster_variance_bb100_squared": empirical,
        "power_by_required_group": plans,
        "development_wall_seconds": elapsed,
        "measured_clusters_per_second": rate,
        "projected_final_wall_seconds_with_margin": projected,
        "final_seconds": remaining,
        "maximum_machine_seconds": protocol["maximum_evaluation_wall_seconds"],
        "model_sha256": dev["artifacts"]["model_sha256"],
        "executable_sha256": dev["artifacts"]["executable_sha256"],
        "protocol_sha256": sha(args.protocol),
        "student_sha256": dev["artifacts"]["student_sha256"],
        "adaptive_config_sha256": dev["artifacts"]["adaptive_config_sha256"],
        "dev_sha256": sha(args.dev),
        "scoring_sha256": sha(args.scoring),
        "final_deck_domain": protocol["final_deck_domain"],
        "thresholds": protocol["promotion"],
    }
    write(args.output, output)
    print(json.dumps(output, indent=2))


def score(args):
    frozen, accuracy = load(args.freeze), load(args.accuracy)
    result = {"format": "eightzoom-public-range-verdict-v1", "freeze_sha256": sha(args.freeze),
              "accuracy_sha256": sha(args.accuracy)}
    if not frozen["authorized"]:
        result.update(verdict="INCONCLUSIVE", reason=frozen["reason"], blind_started=False)
        write(args.output, result)
        print(json.dumps(result, indent=2))
        return
    if not args.final:
        raise ValueError("authorized final requires an actual final report")
    final = load(args.final)
    if (final["inputs"]["deals_per_cell"] != frozen["deals_per_cell"]
            or final["planned_clusters"] != frozen["required_independent_clusters"]
            or final["inputs"]["deck_domain"] != frozen["final_deck_domain"]):
        raise ValueError("final geometry differs from the frozen design")
    for name in ("model_sha256", "executable_sha256", "protocol_sha256", "student_sha256", "adaptive_config_sha256"):
        if final["artifacts"][name] != frozen[name]:
            raise ValueError(f"changed frozen {name}")
    if final["artifacts"]["freeze_sha256"] != sha(args.freeze):
        raise ValueError("final report used another frozen plan")
    pair = final["overall"]["paired_bb100"]["C-A"]
    gates = frozen["thresholds"]
    source_pairs = {k: v["paired_bb100"]["C-A"] for k, v in final["by_source"].items()}
    lag = final["by_style"]["loose_aggressive"]["paired_bb100"]["C-A"]
    cold = final["by_cohort"]["cold"]["paired_bb100"]["C-A"]
    risk = final["terminal_risk"]
    checks = {
        "complete": final["completed"],
        "practical": pair["mean"] >= gates["C_minus_A_mean_at_least_bb100"],
        "superior_teacher": pair["lower95"] is not None and pair["lower95"] > 0,
        "sources": all(p["lower95"] is not None and p["lower95"] > -15 for p in source_pairs.values()),
        "loose_aggressive": lag["lower95"] is not None and lag["lower95"] > -15,
        "unseen_players": cold["lower95"] is not None and cold["lower95"] > 0,
        "tail": all(risk["C"]["cvar10_bb"] >= risk[b]["cvar10_bb"] - 2
                    and risk["C"]["worst_hand_bb"] >= risk[b]["worst_hand_bb"] - 25 for b in ("A", "B")),
        "deadline": final["timing"]["C"]["latency"]["max_us"] <= 3_000_000,
        "legality": final["illegal_actions"] == final["settlement_conservation_failures"] == 0,
        "independent_accuracy": bool(accuracy.get("independent_improvement", False)),
    }
    fail = final["completed"] and (pair["upper95"] is not None and pair["upper95"] < 3
        or any(p["upper95"] is not None and p["upper95"] < -15 for p in source_pairs.values()))
    result.update(verdict="PASS" if all(checks.values()) else "FAIL" if fail else "INCONCLUSIVE",
                  checks=checks, paired_bb100=final["overall"]["paired_bb100"],
                  final_sha256=sha(args.final), blind_started=True)
    write(args.output, result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    f = sub.add_parser("freeze")
    for name in ("protocol", "dev", "scoring", "output"):
        f.add_argument(name)
    f.set_defaults(fn=freeze)
    s = sub.add_parser("score")
    for name in ("freeze", "accuracy", "output"):
        s.add_argument(name)
    s.add_argument("--final")
    s.set_defaults(fn=score)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
