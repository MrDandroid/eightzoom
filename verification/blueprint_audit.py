"""Independently recompute paired poker statistics and inspect seed separation."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics


def load(path):
    return json.loads(Path(path).read_bytes())


MASK = (1 << 64) - 1


def mix(x):
    x = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & MASK
    x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & MASK
    return x ^ (x >> 31)


def scramble(x):
    return mix((x + 0x9e3779b97f4a7c15) & MASK)


def recompute(cells, names, select):
    # Cells are independently sampled source/style strata. Each observation
    # contains the total across six decks and all eight paired seat rotations.
    observations = [[select(cell, k) for k in range(len(cell["cluster_indices"]))] for cell in cells]
    hands = sum(row[0] for rows in observations for row in rows)
    sums = [sum(row[1][i] for rows in observations for row in rows) for i in range(len(names))]
    factor = 100 / 200  # 200 chip ticks per original BB, exact 0.005 BB ticks.
    means = {name: factor * total / hands for name, total in zip(names, sums)}
    contrasts = {}
    for hi in range(1, len(names)):
        for lo in range(hi):
            raw_mean = (sums[hi] - sums[lo]) / hands
            variance = 0.0
            for rows in observations:
                residuals = [payoffs[hi] - payoffs[lo] - raw_mean * count for count, payoffs in rows]
                variance += len(rows) * statistics.variance(residuals)
            radius = 1.96 * factor * math.sqrt(variance) / hands
            point = raw_mean * factor
            contrasts[f"{names[hi]}_minus_{names[lo]}"] = {"mean": point, "lower95": point-radius, "upper95": point+radius}
    return means, contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("freeze", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data, freeze = load(args.report), load(args.freeze)
    inputs = data["inputs"]
    cells = data["paired_deck_clusters"]
    names = inputs["arm_order"]
    assert data["completed"] and data["completed_clusters"] == freeze["independent_clusters"]
    assert inputs["checkpoints"] == freeze["checkpoints"]
    assert inputs["benchmark_source_sha256"] == freeze["benchmark_source_sha256"]
    assert inputs["blueprint_profile"] == freeze["profile"]
    for field, value in freeze["frozen_controls"].items():
        assert inputs[field] == value
    tested = 0

    def check(actual, chosen, select):
        nonlocal tested
        means, contrasts = recompute(chosen, names, select)
        for name, value in means.items():
            assert math.isclose(actual["bb100"][name], value, rel_tol=1e-11, abs_tol=1e-9)
        for key, values in contrasts.items():
            for field, value in values.items():
                assert math.isclose(actual["paired_bb100"][key][field], value, rel_tol=1e-11, abs_tol=1e-8)
            tested += 1

    all_select = lambda cell, index: (48, cell["all_net_ticks_by_arm"][index])
    check(data["overall"], cells, all_select)
    for group, field in (("by_source", "source"), ("by_style", "style")):
        for label, actual in data[group].items():
            check(actual, [cell for cell in cells if cell[field] == label], all_select)
    for field, order in (("by_position", "seat_order"), ("by_hand_class", "hand_class_order")):
        for index, label in enumerate(inputs[order]):
            def select(cell, k):
                row = cell[field][k][index]
                return row["hands"], row["net_ticks_by_arm"]
            check(data[field][label], cells, select)
        for cell in cells:
            for k, total in enumerate(cell["all_net_ticks_by_arm"]):
                parts = cell[field][k]
                assert sum(part["hands"] for part in parts) == 48
                assert [sum(part["net_ticks_by_arm"][i] for part in parts) for i in range(len(names))] == total
    training = {mix(mix(i ^ 0x708e26b2a53558a5) ^ seed ^ 0xc79147dcbd7228d5)
                for seed in (0, 1, 2) for i in range(10000)}
    def eval_seeds(domain, deals):
        return {scramble(domain ^ 0x2f445be307782fe1 ^ (source << 48) ^ (style << 40) ^ index)
                for source, style, index in itertools.product(range(3), range(6), range(deals))}
    dev = eval_seeds(0x2250a739841cef0d, 24)
    final = eval_seeds(int(inputs["deck_domain"], 16), inputs["deals_per_cell"])
    assert len(training) == 30000 and len(dev) == 432 and len(final) == 3456
    assert not training & dev and not training & final and not dev & final
    result = {"status":"PASS", "independent_paired_intervals_recomputed":tested,
              "checks":["all arm means", "overall/source/style/position/hole-class paired intervals",
                        "whole-hand partition conservation", "frozen models, opponents and evaluation source",
                        "distinct train/development/final shuffle seeds"],
              "shuffle_seed_counts":{"training":len(training),"development":len(dev),"final":len(final)},
              "shuffle_seed_overlap":0,
              "scope":"Seed separation verifies distinct shuffle streams; the evaluation still uses synthetic opponents, not human data.",
              "input_sha256":hashlib.sha256(args.report.read_bytes()).hexdigest()}
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,indent=2)
        stream.write("\n")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
