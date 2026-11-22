"""Prepare the fixed-size independent promotion run from diagnostic evidence."""
import argparse
import json
from math import floor, sqrt

from hu_river_trial import Z_80, Z_95, digest, estimate, load, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("protocol", "correctness", "factor", "pilot", "output"):
        parser.add_argument(field)
    args = parser.parse_args()
    protocol, correctness, factor, pilot = (
        load(path) for path in (args.protocol, args.correctness, args.factor, args.pilot)
    )
    if (correctness["status"] != "PASS" or factor["inputs"]["phase"] != "factor"
            or pilot["inputs"]["phase"] != "promotion-pilot"):
        raise ValueError("preflight requires the passed matrix reference and both diagnostic phases")
    actual_correctness = digest(args.correctness)
    for field in ("executable_sha256", "config_sha256", "student_sha256", "correctness_sha256"):
        if factor["artifacts"][field] != pilot["artifacts"][field]:
            raise ValueError(f"mismatched diagnostic {field}")
    if (pilot["artifacts"]["correctness_sha256"] != actual_correctness
            or pilot["factor_calibration"] != factor["factor_calibration"]):
        raise ValueError("diagnostic runs used a different reference or model")
    gate = protocol["cfr_promotion_gate"]
    minimum = gate["minimum_gain_bb100"]
    lag_floor = gate["loose_aggressive_lower95_vs_teacher_floor_bb100"]
    estimates = {
        "D-A": estimate(pilot, "D-A", 3, 0, minimum),
        "D-C": estimate(pilot, "D-C", 3, 2, minimum),
        "loose-aggressive D-A": estimate(pilot, "D-A", 3, 0, abs(lag_floor), "loose-aggressive"),
    }
    usable = factor["completed"] and pilot["completed"] and all(estimates.values())
    width = len(pilot["paired_deck_clusters"])
    cluster_deals = pilot["inputs"]["cluster_deals"]
    needed_each = max(e["required_clusters_per_cell"] for e in estimates.values()) if usable else 0
    needed = needed_each * width
    consumed = sum(x["throughput"]["wall_seconds"] for x in (factor, pilot))
    maximum = gate["preflight_machine_cap_seconds"]
    minutes_left = max(0, floor((maximum - consumed - 10) / 60))
    rate = pilot["throughput"]["measured_clusters_per_second"]
    margin = 1.25
    raw_time = needed / rate if usable and rate > 0 else None
    projected = raw_time * margin if raw_time is not None else None
    affordable = floor(minutes_left * 60 * rate / margin / width) * width
    fits = bool(usable and projected is not None and projected <= minutes_left * 60)
    output = {
        "format": "zoom8-revised-cfr-frozen-v1",
        "authorized": fits,
        "reason": ("frozen design fits cap" if fits else
                   "revised design exceeds cap" if usable else "diagnostic variance unavailable"),
        "expected_phase": "promotion-final",
        "frozen_deck_domain": gate["reserved_blind_domain"],
        "deals_per_cell": needed_each * cluster_deals,
        "required_independent_clusters": needed,
        "required_decks": needed * cluster_deals,
        "maximum_machine_wall_seconds": maximum,
        "diagnostics_wall_seconds": consumed,
        "final_budget_minutes": minutes_left,
        "projected_final_wall_seconds": raw_time,
        "projected_final_with_margin_seconds": projected,
        "clusters_feasible_under_cap": affordable,
        "min_detectable_gain_within_cap_bb100": {
            name: sqrt(estimates[name]["cluster_variance_bb100_squared"] / affordable) * (Z_95 + Z_80)
            if estimates[name] and affordable else None
            for name in ("D-A", "D-C")
        },
        "primary_minimum_gain_bb100": minimum,
        "loose_aggressive_lower_bound_floor_bb100": lag_floor,
        "cvar10_max_loss_bb": gate["cvar10_max_loss_bb"],
        "worst_hand_max_loss_bb": gate["worst_hand_max_loss_bb"],
        "maximum_decision_ms": gate["maximum_end_to_end_ms"],
        "planned_size_by_contrast": estimates,
        "factor_sha256": digest(args.factor),
        "pilot_sha256": digest(args.pilot),
        "protocol_sha256": digest(args.protocol),
        "teacher_sha256": pilot["inputs"]["teacher_sha256"],
        "anchor_sha256": pilot["inputs"]["anchor_sha256"],
        **{name: pilot["artifacts"][name] for name in (
            "executable_sha256", "config_sha256", "student_sha256", "correctness_sha256"
        )},
    }
    write(args.output, output)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
