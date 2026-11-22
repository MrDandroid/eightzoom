"""Independent exhaustive known-answer checks for production MCCFR policy exports."""

import argparse
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path


CHECKPOINTS = (1_000, 10_000, 50_000)
SEEDS = (0, 1, 2)
ALGORITHMS = ("linear", "cfr_plus")
PROB_TOL = 1e-10
GRADIENT_FLOOR = 1e-9
STATISTICAL_Z = 6.0
NASHCONV_LIMITS = {
    "matching_pennies": 0.06,
    "rock_paper_scissors": 0.06,
    "three_card_kuhn": 0.05,
}
KUHN_VALUE_LIMIT = 0.04
KUHN_VALUE = Fraction(-1, 18)


def weighted_payoffs(kind, x, y, a):
    # Explicit chance/decision tables, indexed by the actual sampled actions.
    leverage = (-1, 3)[kind] + (-2, 5)[x] + (-1, 1)[y]
    return (
        (leverage, -leverage)[a] + (x - y),
        (kind + 2 * x - y) + (0, 3)[a],
        2 - kind + (x + y) - a,
    )


def standard_deals(name):
    if name == "three_card_kuhn":
        terminals = {
            (0, 0): lambda w: w,
            (1, 2): lambda w: 2 * w,
            (1, 3): lambda _: 1,
            (0, 1, 2): lambda w: 2 * w,
            (0, 1, 3): lambda _: -1,
        }
        return [
            ((a, b), 0, history, (u, -u))
            for a, b in itertools.permutations(range(3), 2)
            for history, payoff in terminals.items()
            for u in [payoff(1 if a > b else -1)]
        ]
    if name == "matching_pennies":
        payoff = [[1, -1], [-1, 1]]
    elif name == "rock_paper_scissors":
        payoff = [[0, -1, 1], [1, 0, -1], [-1, 1, 0]]
    elif name == "weighted_chance_three_player":
        return [((0, 0), kind, (x, y, a), weighted_payoffs(kind, x, y, a))
                for kind, x, y, a in itertools.product(range(2), repeat=4)]
    else:
        raise ValueError(f"unknown game {name}")
    return [((0, 0), 0, (i, j), (u, -u))
            for i, row in enumerate(payoff) for j, u in enumerate(row)]


def infosets(name):
    if name == "three_card_kuhn":
        return (
            {f"p0:{rank}:root": (0, 1) for rank in range(3)}
            | {f"p0:{rank}:check_bet": (2, 3) for rank in range(3)},
            {f"p1:{rank}:check": (0, 1) for rank in range(3)}
            | {f"p1:{rank}:bet": (2, 3) for rank in range(3)},
        )
    n = 2 if name == "matching_pennies" else 3
    return {"p0": tuple(range(n))}, {"p1": tuple(range(n))}


def leaves(name):
    """The two private-policy choices at a history share infosets across deals."""
    result = []
    for (a, b), _, history, u in standard_deals(name):
        if name == "three_card_kuhn":
            left = [(f"p0:{a}:root", history[0])]
            if history[0] == 1:
                right = [(f"p1:{b}:bet", history[1])]
            else:
                right = [(f"p1:{b}:check", history[1])]
                if history[1] == 1:
                    left.append((f"p0:{a}:check_bet", history[2]))
            mass = Fraction(1, 6)
        else:
            left = [("p0", history[0])]
            right = [("p1", history[1])]
            mass = Fraction(1)
        result.append((mass, (tuple(left), tuple(right)), u))
    return result


def payoff_from_leaves(tree, profile, player):
    return sum(chance * utility[player]
               * math.prod(profile[info][action] for path in paths for info, action in path)
               for chance, paths, utility in tree)


def best_response(tree, profile, scope, player):
    opponent = 1 - player
    values = [
        (paths[player], chance * utility[player]
         * math.prod(profile[info][action] for info, action in paths[opponent]))
        for chance, paths, utility in tree
    ]
    best = None
    for sequence in itertools.product(*scope.values()):
        pure = dict(zip(scope, sequence, strict=True))
        payoff = sum(value for path, value in values if all(pure[key] == action for key, action in path))
        best = payoff if best is None else max(best, payoff)
    return best


def equilibrium_kuhn():
    alpha = Fraction(1, 6)
    values = {}
    for rank in range(3):
        p0_bet = (alpha, 0, 3 * alpha)[rank]
        p0_call = (0, alpha + Fraction(1, 3), 1)[rank]
        p1_bet = (Fraction(1, 3), 0, 1)[rank]
        p1_call = (0, Fraction(1, 3), 1)[rank]
        values[f"p0:{rank}:root"] = {0: 1 - p0_bet, 1: p0_bet}
        values[f"p0:{rank}:check_bet"] = {2: p0_call, 3: 1 - p0_call}
        values[f"p1:{rank}:check"] = {0: 1 - p1_bet, 1: p1_bet}
        values[f"p1:{rank}:bet"] = {2: p1_call, 3: 1 - p1_call}
    return values


def measure(tree, profile, keys):
    actual = [payoff_from_leaves(tree, profile, p) for p in range(2)]
    best = [best_response(tree, profile, keys[p], p) for p in range(2)]
    gains = [b - x for b, x in zip(best, actual, strict=True)]
    if any(gain < -1e-9 for gain in gains):
        raise ValueError("computed best response is below deployed behavior")
    return {
        "payoff": list(map(float, actual)),
        "best_response": list(map(float, best)),
        "unilateral_improvement": list(map(float, gains)),
        "nashconv": float(sum(gains)),
    }


def probability(vector, actions):
    if (len(vector) != len(actions)
            or any(not math.isfinite(p) or not 0 <= p <= 1 for p in vector)
            or abs(math.fsum(vector) - 1.) > PROB_TOL):
        raise ValueError("invalid strategy probabilities")
    return dict(zip(actions, vector, strict=True))


def verify_terminals(production):
    expected_names = {*NASHCONV_LIMITS, "weighted_chance_three_player"}
    if {game["game"] for game in production} != expected_names or len(production) != len(expected_names):
        raise ValueError("terminal fixture coverage")
    result = {}
    for fixture in production:
        name = fixture["game"]
        actual = {(tuple(row["cards"]), row["weighted_type"], tuple(row["history"])):
                  tuple(row["utility"]) for row in fixture["rows"]}
        expected = {(cards, kind, hist): utility for cards, kind, hist, utility in standard_deals(name)}
        equal = actual == expected and len(actual) == len(fixture["rows"])
        result[name] = {
            "tested_terminals": len(actual),
            "all_chip_payoffs_exact": equal,
            "total_utility_set": sorted({sum(utility) for utility in expected.values()}),
        }
    return result


def verify_first_step(rows):
    result = {}
    if {row["algorithm"] for row in rows} != set(ALGORITHMS) or len(rows) != len(ALGORITHMS):
        raise ValueError("first-step algorithm coverage")
    for row in rows:
        algorithm = row["algorithm"]
        # Uniform pre-update policy with action payoffs +1 and -1.
        # CFR+ projects only the negative cumulative regret to zero.
        expected = [1., -1.] if algorithm == "linear" else [1., 0.]
        status = (row["regrets"] == expected and row["current"] == [1., 0.]
                  and row["average"] == [0.5, 0.5] and row["strategy_sum"] == [0.5, 0.5]
                  and row["actions"] == [0, 1])
        result[algorithm] = {"passed": status, "reference_regrets": expected,
                             "reference_pre_update_average": [0.5, 0.5], "production": row}
    return result


def verify_second_step(rows):
    result = {}
    if {row["algorithm"] for row in rows} != set(ALGORITHMS) or len(rows) != len(ALGORITHMS):
        raise ValueError("second-step algorithm coverage")
    for row in rows:
        name = row["algorithm"]
        expected = [2., -2.] if name == "linear" else [1., 0.]
        average_error = max(abs(s - 1.5) for s in row["strategy_sum"])
        status = (row["regrets"] == expected and average_error <= PROB_TOL
                  and row["current"] == [1., 0.] and row["average"] == [0.5, 0.5])
        result[name] = {"passed": status, "reference_regrets_at_step_2": expected,
                        "reference_sum_at_step_2": [1.5, 1.5], "production": row}
    return result


def verify_rollback(rows):
    if {row["expected"] for row in rows} != {"node_budget", "deadline"} or len(rows) != 2:
        raise ValueError("missing transactional abort fixture")
    return [{**row, "passed": row["actual"] == row["expected"] and row["state_unchanged"]
             and row["retry_matches_uninterrupted"]} for row in rows]


def verify_study(study):
    name = study["game"]
    tree = leaves(name)
    by_player = infosets(name)
    keys = by_player[0] | by_player[1]
    snapshots = []
    if tuple(row["steps"] for row in study["checkpoints"]) != CHECKPOINTS:
        raise ValueError("checkpoint coverage")
    for snap in study["checkpoints"]:
        rows = {row["key"]: row for row in snap["policies"]}
        if len(rows) != len(snap["policies"]) or set(rows) != set(keys):
            raise ValueError("missing or aliased information sets")
        current, average = {}, {}
        covered = 0
        difference = 0.
        normalized_error = 0.
        for key, legal in keys.items():
            row = rows[key]
            if tuple(row["actions"]) != legal:
                raise ValueError(f"unexpected legal actions at {key}")
            current[key] = probability(row["current"], legal)
            average[key] = probability(row["average"], legal)
            if any(not math.isfinite(s) or s < 0 for s in row["strategy_sum"]):
                raise ValueError("invalid strategy accumulators")
            cumulative = math.fsum(row["strategy_sum"])
            if row["average_visits"] > 0 and cumulative > 0:
                covered += 1
                normalized_error = max(normalized_error,
                    *(abs(v / cumulative - average[key][action])
                      for action, v in zip(legal, row["strategy_sum"], strict=True)))
            difference = max(difference, *(abs(current[key][a] - average[key][a]) for a in legal))
        measured = measure(tree, average, by_player)
        snapshots.append({
            "steps": snap["steps"], "average": measured, "current": measure(tree, current, by_player),
            "known_information_sets": len(keys), "positive_average_support": covered,
            "max_average_current_difference": difference,
            "max_average_normalization_error": normalized_error,
        })
    final = snapshots[-1]
    threshold = NASHCONV_LIMITS[name]
    value_kuhn = final["average"]["payoff"][0] - float(KUHN_VALUE) if name == "three_card_kuhn" else None
    passes = (
        final["average"]["nashconv"] <= threshold
        and (value_kuhn is None or abs(value_kuhn) <= KUHN_VALUE_LIMIT)
        and all(s["max_average_normalization_error"] <= PROB_TOL for s in snapshots)
        and final["positive_average_support"] == len(keys)
    )
    return {"game": name, "algorithm": study["algorithm"], "seed": study["seed"],
            "passed": passes, "final_nashconv_limit": threshold, "final_kuhn_value_error": value_kuhn,
            "checkpoints": snapshots}


def verify_gradient(raw):
    true_weight = (Fraction(3, 4), Fraction(1, 4))
    behavior = [[Fraction(1, 2), Fraction(1, 2)],
                [Fraction(9, 10), Fraction(1, 10)], [Fraction(1, 5), Fraction(4, 5)]]
    assert raw["opponent_sampler"] == "current_strategy"
    exact = [Fraction(0), Fraction(0)]
    theoretical_second = [Fraction(0), Fraction(0)]
    for kind, x, y in itertools.product(range(2), repeat=3):
        payoff = [weighted_payoffs(kind, x, y, a)[0] for a in range(2)]
        value = sum(behavior[0][a] * u for a, u in enumerate(payoff))
        occurrence = true_weight[kind] * behavior[1][x] * behavior[2][y]
        for a in range(2):
            observed_gradient = payoff[a] - value
            exact[a] += occurrence * observed_gradient
            theoretical_second[a] += occurrence * observed_gradient * observed_gradient
    moment = raw["moments"]
    n = moment["n"]
    assert n == sum(raw["type_counts"]) and n >= 1_000
    assert raw["traverser"] == 0 and raw["strategy_before"] == [list(map(float, s)) for s in behavior]
    tests = []
    for a in range(2):
        sample = moment["sum"][a] / n
        expected = float(exact[a])
        var = float(theoretical_second[a] - exact[a] * exact[a])
        sem = math.sqrt(var / n)
        tests.append({"action": a, "exact_gradient": str(exact[a]), "sample_mean": sample,
                      "theory_standard_error": sem, "sample_second_moment": moment["sum_squares"][a] / n,
                      "theory_second_moment": float(theoretical_second[a]),
                      "passed": abs(sample - expected) <= STATISTICAL_Z * sem + GRADIENT_FLOOR})
    sampled_chance = raw["type_counts"][1] / n
    chance_error = STATISTICAL_Z * math.sqrt(0.25 * 0.75 / n) + GRADIENT_FLOOR
    chance_passed = abs(sampled_chance - 0.25) <= chance_error
    return {"passed": chance_passed and all(row["passed"] for row in tests),
            "chance": {"n": n, "sample_type_1": sampled_chance, "exact_type_1": 0.25,
                       "tolerance": chance_error, "passed": chance_passed},
            "gradients": tests, "scope": "three-player non-constant-sum chip payoffs; estimator only"}


def verify_average(raw, exploration):
    parameters = [[0.85, 0.65, 0.9], [0.15, 0.35, 0.1]]
    assert raw["strategy_parameters"] == parameters
    elapsed = raw["steps"]
    assert sum(raw["regime_steps"]) == elapsed
    assert sum(raw["sum_weights"]) == elapsed * (elapsed + 1) / 2
    tests = []
    expected = [0., 0.]
    biased = [0., 0.]
    for group, (opponent, own, action) in enumerate(parameters):
        inclusion = ((1 - exploration) * opponent + exploration / 2) * (
            (1 - exploration) * own + exploration / 2)
        n = raw["regime_steps"][group]
        vis = raw["regime_visits"][group]
        visit_error = STATISTICAL_Z * math.sqrt(n * inclusion * (1 - inclusion))
        actions = []
        for i, p in enumerate((action, 1 - action)):
            weight = raw["sum_weights"][group]
            target = weight * own * p
            var = raw["sum_squared_weights"][group] * (own * p) ** 2 * (1 / inclusion - 1)
            error_limit = STATISTICAL_Z * math.sqrt(var) + GRADIENT_FLOOR
            observed = raw["sum"][group][i]
            expected[i] += target
            biased[i] += weight * inclusion * p
            actions.append({"action": i, "expected_weight": target, "observed_weight": observed,
                            "six_sigma_tolerance": error_limit,
                            "passed": abs(observed - target) <= error_limit})
        visits_ok = abs(vis - n * inclusion) <= visit_error
        tests.append({"regime": group, "visits": vis, "n": n, "sampler_probability": inclusion,
                      "visits_passed": visits_ok, "updates": actions})
    sums = [sum(raw["sum"][group][a] for group in range(2)) for a in range(2)]
    observed = proportion(sums)
    target = proportion(expected)
    naive = proportion(biased)
    normalized_ok = all(abs(a - b) <= PROB_TOL
                        for a, b in zip(observed, raw["average"], strict=True))
    tests_ok = all(case["visits_passed"] and all(row["passed"] for row in case["updates"]) for case in tests)
    return {"passed": normalized_ok and tests_ok, "regimes": tests,
            "production_average": raw["average"], "independent_own_reach_time_weighted": target,
            "biased_visit_conditioned_comparator": naive, "last_strategy": raw["last"],
            "strategy_sum_normalization_passed": normalized_ok}


def proportion(vector):
    total = math.fsum(vector)
    return [x / total for x in vector]


def audit(wire):
    if wire["format"] != "zoom8-blueprint-kernel-reference-v1" or wire["exploration"] != 0.2:
        raise ValueError("unexpected raw kernel version or probe exploration")
    expected = set(itertools.product(NASHCONV_LIMITS, ALGORITHMS, SEEDS))
    real = {(s["game"], s["algorithm"], s["seed"]) for s in wire["studies"]}
    if real != expected or len(wire["studies"]) != len(expected):
        raise ValueError("missing solver, seed, or game coverage")
    terminal = verify_terminals(wire["terminals"])
    first = verify_first_step(wire["first_step"])
    second = verify_second_step(wire["second_step"])
    rollback = verify_rollback(wire["rollback"])
    gradient = verify_gradient(wire["gradient"])
    average = verify_average(wire["average"], wire["exploration"])
    games = [verify_study(study) for study in wire["studies"]]
    gates = {
        "independent_terminal_payoffs": all(v["all_chip_payoffs_exact"] for v in terminal.values()),
        "first_update_clipping_and_timing": all(v["passed"] for v in first.values()),
        "second_update_linear_and_cfr_plus_weighting": all(v["passed"] for v in second.values()),
        "abort_retry_preserve_state": all(v["passed"] for v in rollback),
        "weighted_chance_three_player_gradient": gradient["passed"],
        "own_reach_time_weighted_average": average["passed"],
        "held_foreknown_equilibrium": all(v["passed"] for v in games),
    }
    return {
        "format": "zoom8-blueprint-independent-reference-v1",
        "status": "PASS" if all(gates.values()) else "FAIL",
        "solver_correctness_gate": all(gates.values()),
        "gates": gates,
        "thresholds": {"probability_absolute": PROB_TOL, "gradient_absolute_floor": GRADIENT_FLOOR,
                       "sampling_z": STATISTICAL_Z, "late_nashconv_native_units": NASHCONV_LIMITS,
                       "kuhn_value_absolute_error": KUHN_VALUE_LIMIT,
                       "scored_at_steps": CHECKPOINTS[-1]},
        "terminal_payoffs": terminal, "first_update": first, "second_update": second,
        "abort_rollback": rollback, "weighted_gradient": gradient,
        "own_reach_averaging": average, "known_answer_games": games,
        "method": "Independent exhaustive chance and terminal enumeration; pure best responses over "
                  "complete imperfect-information plans; no regret update loop in the reference.",
        "scope": "The two-player zero-sum cases test the sampled kernel on their finite games. "
                 "The three-player variable-sum case tests expected gradients and normalization only. "
                 "Neither result establishes convergence or win rate for abstract eight-seat post-rake poker.",
        "references": [
            "https://proceedings.neurips.cc/paper/2009/hash/00411460f7c92d2124a67ea0f4cb5f85-Abstract.html",
            "https://proceedings.mlr.press/v97/brown19b.html",
        ],
    }


def self_test():
    tree = leaves("three_card_kuhn")
    eq = equilibrium_kuhn()
    keys = infosets("three_card_kuhn")
    assert payoff_from_leaves(tree, eq, 0) == KUHN_VALUE
    assert best_response(tree, eq, keys[0], 0) == KUHN_VALUE
    assert best_response(tree, eq, keys[1], 1) == -KUHN_VALUE
    for name in ("matching_pennies", "rock_paper_scissors"):
        keys = infosets(name)
        u = {key: {a: Fraction(1, len(actions)) for a in actions}
             for side in keys for key, actions in side.items()}
        assert measure(leaves(name), u, keys)["nashconv"] == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("production", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test()
    if args.self_test:
        print("Blueprint independent reference self-test passed.")
        return 0
    if args.production is None or args.output is None:
        parser.error("provide the raw kernel JSON and a new output path, or use --self-test")
    scored = audit(json.loads(args.production.read_text(encoding="utf-8-sig")))
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(scored, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")
    print(f"Blueprint production-kernel reference: {scored['status']}.")
    return int(not scored["solver_correctness_gate"])


if __name__ == "__main__":
    raise SystemExit(main())
