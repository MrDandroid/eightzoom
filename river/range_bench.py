"""Paired closing-river benchmark with a settlement and ranking oracle.

Opponent pools are synthetic policies distinct from the candidate's
percentile ranges. Each board and hero hand is one statistical observation.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random
import statistics
import subprocess

from river_audit import BB, DECK, board_ranking, five, seven

SEED = 202611226319
NODES = 1200
POOLS = ("strong_value", "thin_value", "blocker_bluff")
EXPECTED_BLUFF_FRACTIONS = (0.08, 0.22, 0.40)


def make_spots():
    rng = random.Random(SEED)
    for index in range(NODES):
        cards = rng.sample(DECK, 7)
        hero = 2 + index % 2
        villain = 5 - hero
        # Use integer chips, including non-integer original BB stacks.
        level = rng.randint(10000, 56000)
        stacks = [rng.randint(10000, 60000) for _ in range(8)]
        stacks[villain] = level
        stacks[hero] = rng.randint(level, 60000)
        pre, flop, turn = ((2, 0, 0), (4, 5, 10), (5, 8, 18), (4, 12, 25))[index % 4]
        actions = ["fold"] * 6 + (["call", "check"] if pre == 2 else [pre, "call"])
        for bet in (flop, turn):
            actions.extend([bet, "call"] if bet else ["check", "check"])
        if hero == 2:
            actions.append("check")
        cost = level - BB * (pre + flop + turn)
        actions.append(cost / BB)
        query = dict(id=str(index), hero=hero, hole=cards[:2], board=cards[2:],
                     stacks_bb=[s / BB for s in stacks], actions=actions)
        yield query, level, cost


def interval(samples):
    mean = statistics.mean(samples)
    half = 1.96 * statistics.stdev(samples) / len(samples) ** 0.5
    return [mean, mean - half, mean + half]


def pool_weights(board, pair, rank, board_rank):
    # Three distinct, declared river aggression models with support on every
    # combination. They use made-hand categories, turn improvement and a
    # top-card/suit blocker. They never consume the hero's rank or action.
    category = rank[0]
    two_pair_or_better = category >= 2 and rank > board_rank
    improved_pair = category == 1 and rank > board_rank
    high_board_rank = max("23456789TJQKA".index(c[0]) for c in board)
    counts = {suit: sum(c[1] == suit for c in board) for suit in "cdhs"}
    dominant_suit = max(counts, key=counts.get)
    blocks_value = any(
        "23456789TJQKA".index(card[0]) == high_board_rank
        or (counts[dominant_suit] >= 3 and card[1] == dominant_suit and card[0] in "AKQ")
        for card in pair
    )
    turn_rank = max(five(tuple(sorted(hand))) for hand in itertools.combinations(board[:4] + pair, 5))
    strong_on_turn = turn_rank[0] >= 2
    made_value = float(two_pair_or_better)
    pair_value = float(improved_pair)
    bluff = float(not two_pair_or_better and not improved_pair)
    return (
        .005 + made_value * (.65 + .30 * strong_on_turn) + .03 * pair_value + .004 * bluff,
        .015 + .75 * made_value + .27 * pair_value + bluff * (.016 + .03 * blocks_value),
        .02 + .68 * made_value + .06 * pair_value + bluff * (.12 + .30 * blocks_value),
    )


def score(query, level, cost, reply):
    assert "error" not in reply, reply
    observed = reply["river_range"]
    assert observed and reply["action"] in ("call", "fold"), reply
    board, hole = tuple(query["board"]), tuple(query["hole"])
    hero = seven(board + hole)
    board_rank = five(tuple(sorted(board)))
    board_combos, high, low = board_ranking(board, int(query["id"]) % 30 == 0)
    gross = 2 * level + BB // 2  # Only the folded SB posted extra chips.
    net = gross - min(gross * 5 // 100, 5 * BB)
    tie = net // 2 + int(query["hero"] == 2) * (net % 2)
    deltas = []
    conditional = [[], []]
    weighted = [0., 0., 0.]
    totals = [0., 0., 0.]
    for pair, rank in board_combos.items():
        if any(c in hole for c in pair):
            continue
        delta = ((net if hero > rank else tie if hero == rank else 0) - cost) / BB
        deltas.append(delta)
        if rank >= high:
            conditional[0].append(delta)
        elif rank <= low:
            conditional[1].append(delta)
        for pool, weight in enumerate(pool_weights(board, pair, rank, board_rank)):
            weighted[pool] += delta * weight
            totals[pool] += weight
    assert len(deltas) == observed["possible_opponent_combos"] == 990
    assert observed["net_payout_bb"] == net / BB
    assert observed["tie_payout_bb"] == tie / BB
    assert observed["call_cost_bb"] == cost / BB == reply["cost_bb"]
    assert min(deltas) == observed["min_possible_bb"] and max(deltas) == observed["max_possible_bb"]
    assert tuple(observed["bluff_fractions"]) == EXPECTED_BLUFF_FRACTIONS
    scenario_ev = None
    if all(conditional):
        value_ev, bluff_ev = (statistics.mean(x) for x in conditional)
        scenario_ev = [(1 - p) * value_ev + p * bluff_ev for p in EXPECTED_BLUFF_FRACTIONS]
        for expected, observed_ev in zip(scenario_ev, observed["call_ev_bb"], strict=True):
            assert abs(expected - observed_ev) < 1e-9, (query, observed)
    else:
        assert observed["call_ev_bb"] is None, (query, observed)
    lowest, highest = min(deltas), max(deltas)
    margin = max(1, 0.02 * cost / BB)
    if lowest > 0 or highest < 0:
        expected_action, expected_reason = ("call" if lowest > 0 else "fold"), "exact"
        assert reply["action"] == expected_action, (query, reply)
    elif scenario_ev is None:
        expected_action, expected_reason = reply["action"], "range_support_missing"
    elif min(scenario_ev) > margin:
        expected_action, expected_reason = "call", "scenario_consensus"
    elif max(scenario_ev) < -margin:
        expected_action, expected_reason = "fold", "scenario_consensus"
    else:
        expected_action, expected_reason = reply["action"], "scenario_uncertainty"
    assert (observed["candidate_action"], observed["reason"]) == (expected_action, expected_reason), (query, reply)
    switch = int(expected_action == "call") - int(reply["action"] == "call")
    return min(deltas) < 0 < max(deltas), switch, [ev / weight for ev, weight in zip(weighted, totals)]


def main():
    if not __debug__:
        raise SystemExit("Run without Python optimization so the oracle assertions are enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; choose a new report path")
    probe = args.probe.resolve(strict=True)
    model = args.model.resolve(strict=True)
    probe_hash = hashlib.sha256(probe.read_bytes()).hexdigest()
    model_hash = hashlib.sha256(model.read_bytes()).hexdigest()
    spots = list(make_spots())
    assert len({tuple(s[0]["board"] + s[0]["hole"]) for s in spots}) == NODES
    process = subprocess.run(
        [str(probe), str(model), "--exact-river-guard", "--river-range-audit"],
        input="".join(json.dumps(query) + "\n" for query, *_ in spots),
        text=True, capture_output=True, check=True,
    )
    if (hashlib.sha256(probe.read_bytes()).hexdigest() != probe_hash
            or hashlib.sha256(model.read_bytes()).hexdigest() != model_hash):
        raise RuntimeError("probe or model changed during evaluation")
    results = []
    for (query, level, cost), line in zip(spots, process.stdout.splitlines(), strict=True):
        reply = json.loads(line)
        assert reply["id"] == query["id"]
        sensitive, switch, ev = score(query, level, cost, reply)
        if sensitive:
            results.append({"id": query["id"], "old_action": reply["action"],
                            "candidate_action": reply["river_range"]["candidate_action"],
                            "range_call_ev_bb": reply["river_range"]["call_ev_bb"],
                            "pool_paired_gain_bb": [switch * v for v in ev]})
    intervals = {
        name: interval([r["pool_paired_gain_bb"][i] for r in results])
        for i, name in enumerate(POOLS)
    }
    overall = interval([statistics.mean(r["pool_paired_gain_bb"]) for r in results])
    changed = sum(r["old_action"] != r["candidate_action"] for r in results)
    changes = {}
    for previous, following in (("call", "fold"), ("fold", "call")):
        selected = [r for r in results if (r["old_action"], r["candidate_action"]) == (previous, following)]
        changes[f"{previous}_to_{following}"] = {
            "count": len(selected),
            "total_paired_bb_by_pool": {
                name: sum(r["pool_paired_gain_bb"][i] for r in selected)
                for i, name in enumerate(POOLS)
            },
        }
    gates = {
        "minimum_30_changed_decisions": changed >= 30,
        "paired_overall_lower_95_above_zero": overall[1] > 0,
        "all_pool_lower_95_nonnegative": all(v[1] >= 0 for v in intervals.values()),
    }
    report = {
        "seed": SEED, "generated_spots": len(spots), "oracle_checked": len(spots),
        "independent_best_five_rank_crosschecks": sum(int(q["id"]) % 30 == 0 for q, *_ in spots),
        "range_sensitive_spots": len(results), "changed": changed,
        "changes": changes,
        "paired_bb_per_sensitive_spot": {"overall": overall, "pools": intervals},
        "synthetic_gate_passed": all(gates.values()), "gates": gates, "activated_for_play": False,
        "method": "Exact opponent enumeration per synthetic pool; paired per public spot, normal 95% interval. "
                  "Three pools share spots; overall interval averages their gains within each spot. "
                  "This conditional fixture benchmark does not estimate whole-hand or human win rate.",
        "baseline": "frozen zoom8-mix with exact river guard",
        "model_sha256": model_hash, "probe_sha256": probe_hash, "rows": results,
    }
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
