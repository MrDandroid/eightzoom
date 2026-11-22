"""Freeze the blind protocol from measured development data and score it once."""
import argparse
import hashlib
import json
from math import ceil, floor, isfinite, sqrt
from pathlib import Path
from statistics import variance


EFFECT = 3.0
LAG_FLOOR = -15.0
CVAR_LOSS = 2.0
WORST_LOSS = 25.0
MACHINE_SECONDS = 1200
THROUGHPUT_MARGIN = 1.25
Z_95 = 1.96
Z_80 = 0.841621
FINAL_DOMAIN = "cf8105e76842bd9a"
CLOCK_SLACK_SECONDS = 10


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, report):
    with Path(path).open("x", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def estimate(report, contrast, left, right, effect, pool=None):
    overall = report["overall"] if pool is None else report["by_pool"][pool]
    interval = overall["paired_bb100"].get(contrast, {})
    lower, upper = interval.get("lower95"), interval.get("upper95")
    if lower is None or upper is None:
        return None
    rows = [row for row in report["paired_deck_clusters"] if pool is None or row["pool"] == pool]
    deltas = [
        (net[left] - net[right]) * 100 / (200 * 8 * report["inputs"]["cluster_deals"])
        for row in rows for net in row["all_net_chips_by_arm"]
    ]
    design_variance = len(deltas) * ((upper - lower) / (2 * Z_95)) ** 2
    empirical = max(variance(deltas), design_variance)
    if not isfinite(empirical) or empirical <= 0:
        return None
    required = ceil(empirical * ((Z_95 + Z_80) / effect) ** 2)
    return {
        "cluster_variance_bb100_squared": empirical,
        "development_cluster_count": len(deltas),
        "target_difference_bb100": effect,
        "unrounded_required_clusters": required,
        "required_clusters_per_cell": max(2, ceil(required / len(rows))),
    }


def freeze(args):
    scan, dev = load(args.scan), load(args.dev)
    if scan["inputs"]["phase"] != "scan" or dev["inputs"]["phase"] != "dev":
        raise ValueError("the freeze requires scan and dev reports")
    for name in ("teacher_sha256", "anchor_sha256", "adaptive_config", "student_dataset_sha256"):
        if scan["inputs"][name] != dev["inputs"][name]:
            raise ValueError(f"scan and dev used different {name}")
    estimates = {
        "D-A": estimate(dev, "D-A", 3, 0, EFFECT),
        "D-C": estimate(dev, "D-C", 3, 2, EFFECT),
        "loose-aggressive D-A noninferiority": estimate(
            dev, "D-A", 3, 0, abs(LAG_FLOOR), "loose-aggressive"
        ),
    }
    cells = len(dev["paired_deck_clusters"])
    cluster_deals = dev["inputs"]["cluster_deals"]
    ready = scan["completed"] and dev["completed"] and all(estimates.values())
    per_cell = max(entry["required_clusters_per_cell"] for entry in estimates.values()) if ready else 0
    clusters = per_cell * cells
    consumed = scan["throughput"]["wall_seconds"] + dev["throughput"]["wall_seconds"]
    seconds_left = MACHINE_SECONDS - consumed - CLOCK_SLACK_SECONDS
    final_minutes = max(0, floor(seconds_left / 60))
    rate = dev["throughput"]["measured_clusters_per_second"]
    raw_time = clusters / rate if ready and rate > 0 else None
    projected = raw_time * THROUGHPUT_MARGIN if raw_time is not None else None
    fits = ready and projected is not None and projected <= final_minutes * 60
    remaining_clusters = max(0, floor(final_minutes * 60 * rate / THROUGHPUT_MARGIN / cells)) * cells
    report = {
        "format": "zoom8-hu-river-frozen-v1",
        "authorized": bool(fits),
        "reason": (
            "frozen size fits machine limit" if fits else
            "required frozen size exceeds the machine limit" if ready else
            "development phase cannot estimate a usable variance"
        ),
        "executable_sha256": digest(args.exe),
        "config_sha256": digest(args.config),
        "student_sha256": digest(args.student),
        "teacher_sha256": dev["inputs"]["teacher_sha256"],
        "anchor_sha256": dev["inputs"]["anchor_sha256"],
        "scan_sha256": digest(args.scan),
        "dev_sha256": digest(args.dev),
        "primary_minimum_gain_bb100": EFFECT,
        "loose_aggressive_lower_bound_floor_bb100": LAG_FLOOR,
        "cvar10_max_loss_bb": CVAR_LOSS,
        "worst_hand_max_loss_bb": WORST_LOSS,
        "maximum_decision_ms": 3000,
        "target_power_against_zero": 0.8,
        "planning": "95% cluster-normal CI and 80% marginal power at +3 BB/100 vs zero "
                    "for each overall contrast. The +3 D-A point gate is separate. LAG is powered at a "
                    "zero true effect vs the -15 floor. Uses max(raw, design-equivalent) variance.",
        "planned_size_by_contrast": estimates,
        "maximum_machine_wall_seconds": MACHINE_SECONDS,
        "development_measured_wall_seconds": consumed,
        "development_measured_clusters_per_second": rate,
        "development_trigger_hands": scan["trigger_hands"],
        "development_whole_hands": scan["hero_hands"],
        "projected_final_wall_seconds": raw_time,
        "projected_final_with_margin_seconds": projected,
        "throughput_margin": THROUGHPUT_MARGIN,
        "max_feasible_clusters": remaining_clusters,
        "min_detectable_gain_within_cap_bb100": {
            name: sqrt(estimates[name]["cluster_variance_bb100_squared"] / remaining_clusters)
            * (Z_95 + Z_80) if remaining_clusters and estimates[name] else None
            for name in ("D-A", "D-C")
        },
        "frozen_deck_domain": FINAL_DOMAIN,
        "deals_per_cell": per_cell * cluster_deals,
        "required_independent_clusters": clusters,
        "required_decks": clusters * cluster_deals,
        "final_budget_minutes": final_minutes,
        "stop_rule": "No blind if projected cost exceeds cap or variance is unavailable. "
                     "One fixed-size final run at most. No early significance looks. "
                     "Incomplete final or overlapping intervals retain Teacher. "
                     "D-A upper95 below the minimum or D-C upper95 at/below zero stops investment.",
    }
    write(args.output, report)
    print(json.dumps(report, indent=2))


def score(args):
    protocol = load(args.freeze)
    if not protocol["authorized"]:
        raise ValueError("the frozen protocol did not open the blind")
    final = load(args.final)
    inputs = final["inputs"]
    artifacts = final["artifacts"]
    if (inputs["phase"] != protocol.get("expected_phase", "final")
            or inputs["deck_domain"] != protocol["frozen_deck_domain"]
            or inputs["deals_per_cell"] != protocol["deals_per_cell"]
            or final["planned_clusters"] != protocol["required_independent_clusters"]
            or inputs["teacher_sha256"] != protocol["teacher_sha256"]
            or inputs["anchor_sha256"] != protocol["anchor_sha256"]
            or artifacts["executable_sha256"] != protocol["executable_sha256"]
            or artifacts["config_sha256"] != protocol["config_sha256"]
            or artifacts["student_sha256"] != protocol["student_sha256"]
            or artifacts.get("correctness_sha256") != protocol.get("correctness_sha256")
            or artifacts["freeze_sha256"] != digest(args.freeze)):
        raise ValueError("final inputs differ from the frozen plan")
    contrasts = final["overall"]["paired_bb100"]
    da, dc = contrasts.get("D-A", {}), contrasts.get("D-C", {})
    lag = final["by_pool"]["loose-aggressive"]["paired_bb100"].get("D-A", {})
    risk = final["terminal_risk"]
    timing = final["timing"]["D"]
    tail_ok = all(
        risk["D"]["cvar10_bb"] >= risk[base]["cvar10_bb"] - protocol["cvar10_max_loss_bb"]
        and risk["D"]["worst_hand_bb"] >= risk[base]["worst_hand_bb"] - protocol["worst_hand_max_loss_bb"]
        for base in ("A", "C")
    ) if final["hero_hands"] else False
    checks = {
        "full_sample": final["completed"],
        "practical_gain": da.get("mean", float("-inf")) >= protocol["primary_minimum_gain_bb100"],
        "superior_to_teacher": da.get("lower95") is not None and da["lower95"] > 0,
        "superior_to_deep_adaptive": dc.get("lower95") is not None and dc["lower95"] > 0,
        "loose_aggressive_gate": lag.get("lower95") is not None
        and lag["lower95"] > protocol["loose_aggressive_lower_bound_floor_bb100"],
        "tail_risk_gate": tail_ok,
        "legal_and_balanced": final["illegal_actions"] == final["settlement_conservation_failures"] == 0,
        "deadline_gate": timing["eligible_decisions"] > 0
        and timing["latency"]["max_us"] <= 1000 * protocol["maximum_decision_ms"],
    }
    excluded = (
        da.get("upper95") is not None and da["upper95"] < protocol["primary_minimum_gain_bb100"]
        or dc.get("upper95") is not None and dc["upper95"] <= 0
    )
    status = "PASS" if all(checks.values()) else "STOP" if checks["full_sample"] and excluded else "INCONCLUSIVE"
    output = {"verdict": status, "checks": checks, "paired_bb100": contrasts,
              "loose_aggressive_D-A": lag, "final_sha256": digest(args.final)}
    write(args.output, output)
    print(json.dumps(output, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    freeze_parser = commands.add_parser("freeze")
    for field in ("scan", "dev", "exe", "config", "student", "output"):
        freeze_parser.add_argument(field)
    freeze_parser.set_defaults(function=freeze)
    score_parser = commands.add_parser("score")
    for field in ("freeze", "final", "output"):
        score_parser.add_argument(field)
    score_parser.set_defaults(function=score)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
