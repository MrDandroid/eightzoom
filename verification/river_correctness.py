"""Independent matrix and terminal accounting reference for the river audit."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache
from itertools import combinations, product
import json
import math
from pathlib import Path


PROB_TOL = 1e-10
VALUE_TOL_POTS = 1e-8
DEPLOY_ITERATIONS = 96
DEPLOY_NASHCONV_POTS = 0.02
LONG_NASHCONV_POTS = 0.005
UNIQUE_MIX_TOL = 0.10


def five_card_rank(cards):
    ranks = [card // 4 for card in cards]
    counts = Counter(ranks)
    groups = sorted(((count, rank) for rank, count in counts.items()), reverse=True)
    flush = len({card % 4 for card in cards}) == 1
    distinct = set(ranks)
    straight = next((high for high in range(12, 3, -1)
                     if set(range(high - 4, high + 1)) <= distinct),
                    3 if distinct == {12, 0, 1, 2, 3} else None)
    ordered = tuple(sorted(ranks, reverse=True))
    by_group = tuple(rank for _, rank in groups)
    if straight is not None and flush:
        return 8, straight
    if groups[0][0] == 4:
        return (7, *by_group)
    if groups[0][0] == 3 and groups[1][0] == 2:
        return (6, *by_group)
    if flush:
        return (5, *ordered)
    if straight is not None:
        return 4, straight
    category = {(3, 1): 3, (2, 2): 2, (2, 1): 1}.get(
        tuple(count for count, _ in groups[:2]), 0)
    return (category, *by_group)


def hand_rank(cards):
    return max(five_card_rank(hand) for hand in combinations(cards, 5))


def accounting(term, seats, ranks):
    committed = term["commit"]
    alive = [seat for seat, folded in enumerate(term["folded"]) if not folded]
    biggest, second = sorted(committed, reverse=True)[:2]
    matched = sum(committed) - (biggest - second)
    rake = min(matched * term["rake_bps"] // 10_000, term["cap_bb"] * term["bb"])
    if not term["board_len"] and not term["rake_preflop"]:
        rake = 0
    net = [-chips for chips in committed]
    if len(alive) == 1:
        net[alive[0]] += sum(committed) - rake
        return rake, net
    assert set(alive) == set(seats), "showdown roster differs from solver seats"
    by_seat = dict(zip(seats, ranks))
    bonus_order = [(term["button"] + 1 + i) % len(net) for i in range(len(net))]
    last_level = 0
    gross = 0
    paid_rake = 0
    for level in sorted({committed[seat] for seat in alive} - {0}):
        layer = sum(max(0, min(level, chips) - last_level) for chips in committed)
        gross += layer
        rake_through = rake * min(gross, matched) // matched if matched else 0
        eligible = [seat for seat in bonus_order if seat in alive and committed[seat] >= level]
        strongest = max(by_seat[seat] for seat in eligible)
        winners = [seat for seat in eligible if by_seat[seat] == strongest]
        share, odd = divmod(layer - (rake_through - paid_rake), len(winners))
        for i, seat in enumerate(winners):
            net[seat] += share + (i < odd)
        last_level = level
        paid_rake = rake_through
    return rake, net


def linear_system(equations):
    """Solve a square system exactly, returning None for singular systems."""
    rows = [[Fraction(value) for value in row] for row in equations]
    for i in range(len(rows)):
        pivot = next((j for j in range(i, len(rows)) if rows[j][i]), None)
        if pivot is None:
            return None
        rows[i], rows[pivot] = rows[pivot], rows[i]
        scale = rows[i][i]
        rows[i] = [v / scale for v in rows[i]]
        for j, row in enumerate(rows):
            if j != i and row[i]:
                rows[j] = [v - row[i] * p for v, p in zip(row, rows[i])]
    return tuple(row[-1] for row in rows)


def maximin_vertices(matrix):
    """Enumerate basic feasible vertices of the finite-game maximin LP."""
    width = len(matrix)
    columns = list(zip(*matrix))
    highest = None
    optimal = set()
    # Enumerating supports omits the complementary zero-probability rows.
    for size in range(1, min(width, len(columns)) + 1):
        for support in combinations(range(width), size):
            for tight in combinations(columns, size):
                equations = [[1] * size + [0, 1]]
                equations.extend([[column[i] for i in support] + [-1, 0] for column in tight])
                result = linear_system(equations)
                if result is None:
                    continue
                *weights, value = result
                if min(weights) < 0 or any(
                    sum(column[i] * p for i, p in zip(support, weights)) < value
                    for column in columns
                ):
                    continue
                full = [Fraction(0)] * width
                for i, p in zip(support, weights):
                    full[i] = p
                if highest is None or highest < value:
                    highest, optimal = value, set()
                if value == highest:
                    optimal.add(tuple(full))
    return highest, sorted(optimal)


def minimax(matrix):
    value, rows = maximin_vertices(matrix)
    opposite, cols = maximin_vertices([[-x for x in col] for col in zip(*matrix)])
    assert value is not None and opposite == -value, "primal and dual values disagree"
    return value, rows, cols


def strategic_residual(matrix):
    return max(abs(x - row[0] - matrix[0][j] + matrix[0][0])
               for row in matrix for j, x in enumerate(row))


class Game:
    def __init__(self, wire):
        self.wire = wire
        self.root = wire["root"]
        self.nodes = wire["nodes"]
        self.seats = wire["seats"]
        self.pot = wire["pot_chips"]
        self.cards = tuple({row["combo"]: tuple(row["cards"]) for row in side}
                           for side in wire["ranges"])
        self.weights = tuple({row["combo"]: Fraction(str(row["weight"])) for row in side}
                             for side in wire["ranges"])
        self.types = tuple({row["combo"]: row.get("range_index", i)
                            for i, row in enumerate(side)} for side in wire["ranges"])
        self.pairs = {pair: self.weights[0][pair[0]] * self.weights[1][pair[1]]
                      for pair in product(*self.cards)
                      if not set(self.cards[0][pair[0]]) & set(self.cards[1][pair[1]])}
        self.mass = sum(self.pairs.values())
        self.payoffs = {}
        self.parents = {}
        self.path(self.root, ())

    def path(self, node, passed):
        assert node not in self.parents, "expected a public tree with unique node parents"
        self.parents[node] = passed
        for i, action in enumerate(self.nodes[node]["actions"]):
            if "node" in action["child"]:
                self.path(action["child"]["node"], (*passed, (node, i)))

    def payoff(self, child, pair):
        return self.payoffs[pair][child["terminal"]]

    def validate_accounting(self):
        board = self.wire["board"]
        assert len(board) == len(set(board)) == 5 and all(0 <= c < 52 for c in board)
        assert self.pot > 0 and self.mass > 0
        assert len(self.parents) == len(self.nodes), "orphaned public decisions"
        for side, ranges in enumerate(self.wire["ranges"]):
            assert len(ranges) == len(self.cards[side]), "duplicate combo ID"
            for row in ranges:
                a, b = sorted(row["cards"])
                assert 0 <= a < b < 52 and a not in board and b not in board
                assert row["combo"] == b * (b - 1) // 2 + a
                assert self.weights[side][row["combo"]] > 0
        chance_rows = self.wire["chance"]
        chance = {tuple(row["combo"]): row for row in chance_rows}
        assert len(chance_rows) == len(chance) and set(chance) == set(self.pairs), (
            "chance pairs must remove precisely board and opposite-hole blockers")
        assert abs(math.fsum(row["prob"] for row in chance_rows) - 1.) <= PROB_TOL
        rank = [{combo: hand_rank((*board, *cards)) for combo, cards in side.items()}
                for side in self.cards]
        for pair, weight in self.pairs.items():
            assert error(chance[pair]["weight"], weight) <= PROB_TOL, "chance product weight"
            assert error(chance[pair]["prob"], weight / self.mass) <= PROB_TOL, "chance normalized weight"
        for term_index, term in enumerate(self.wire["terminals"]):
            payouts = {tuple(row["combo"]): row for row in term["utility_by_pair"]}
            assert len(term["utility_by_pair"]) == len(payouts) and set(payouts) == set(self.pairs)
            if "payoff_table" in term:
                table = term["payoff_table"]
                if term["folded"].count(False) == 1:
                    _, net = accounting(term, self.seats, [1, 1])
                    assert table["fold"] == [net[p] for p in self.seats]
                else:
                    strength = [[2, 1], [1, 1], [1, 2]]
                    by_rank = [accounting(term, self.seats, ranks)[1] for ranks in strength]
                    assert table["showdown"] == [
                        [net[self.seats[0]] for net in by_rank],
                        [net[self.seats[1]] for net in reversed(by_rank)],
                    ], f"terminal {term_index} full win/tie/loss table"
            for pair, observed in payouts.items():
                strength = [rank[p][pair[p]] for p in (0, 1)]
                rake, net = accounting(term, self.seats, strength)
                assert term["rake"] == rake, f"terminal {term_index} rake"
                assert sum(net) == -rake, f"terminal {term_index} accounting conservation"
                assert observed["utility"] == net, f"terminal {term_index} pair {pair} payoff"
                if "production_solver_utility" in observed:
                    assert max(error(a, net[p]) for a, p in zip(
                        observed["production_solver_utility"], self.seats, strict=True
                    )) <= VALUE_TOL_POTS * self.pot, f"solver terminal {term_index} pair {pair} payoff"
                if term["folded"].count(False) == 2:
                    left, right = observed["rank"]
                    sign = (left > right) - (left < right)
                    assert sign == (strength[0] > strength[1]) - (strength[0] < strength[1])
                self.payoffs.setdefault(pair, {})[term_index] = tuple(net[p] for p in self.seats)

    @cache
    def plans(self, player, node):
        # Reduced normal-form plans. Past our own chosen action, alternative
        # branches cannot matter; every opponent branch remains possible.
        actions = self.nodes[node]["actions"]
        children = [self.plans(player, action["child"]["node"])
                    if "node" in action["child"] else ((),) for action in actions]
        if self.nodes[node]["actor"] == player:
            return tuple(((node, i), *rest) for i, entries in enumerate(children)
                         for rest in entries)
        return tuple(tuple(entry for part in parts for entry in part)
                     for parts in product(*children))

    def play_pair(self, pair, plans):
        child = {"node": self.root}
        while "node" in child:
            node = child["node"]
            actor = self.nodes[node]["actor"]
            child = self.nodes[node]["actions"][plans[actor][node]]["child"]
        return self.payoff(child, pair)

    def continuation(self, pair, profile, plan=None, player=None):
        @cache
        def value(child_index, terminal):
            if terminal:
                return self.payoffs[pair][child_index]
            actor = self.nodes[child_index]["actor"]
            choices = self.nodes[child_index]["actions"]
            weights = profile[child_index, pair[actor]] if actor != player else None
            if weights is None:
                return evaluate(choices[plan[child_index]]["child"])
            samples = [evaluate(a["child"]) for a in choices]
            return tuple(math.fsum(w * pay[p] for w, pay in zip(weights, samples))
                         for p in (0, 1))

        def evaluate(child):
            if "node" in child:
                return value(child["node"], False)
            return value(child["terminal"], True)

        return evaluate

    def reach(self, profile, pair, node, player=None):
        result = 1.
        for parent, action in self.parents[node]:
            actor = self.nodes[parent]["actor"]
            if player is None or player == actor:
                result *= profile[parent, pair[actor]][action]
        return result

    def pure_root_best_response(self, profile, player, combo):
        candidates = self.plans(player, self.root)
        pairs = [pair for pair in self.pairs if pair[player] == combo]
        return max(math.fsum(float(self.weights[1 - player][pair[1 - player]])
                             * self.continuation(pair, profile, dict(plan), player)(
                                 {"node": self.root})[player]
                             for pair in pairs)
                   for plan in candidates)


def error(observed, expected):
    return abs(float(observed) - float(expected)) if math.isfinite(float(observed)) else math.inf


def fields_by_key(rows, fields):
    indexed = {tuple(row[key] for key in fields): row for row in rows}
    assert len(rows) == len(indexed), f"duplicate row for {fields}"
    return indexed


def snapshot(game, wire):
    infosets = fields_by_key(wire["infosets"], ("node", "combo"))
    best_responses = fields_by_key(wire["best_response"], ("player", "combo"))
    good_keys = {(node, combo) for node, state in enumerate(game.nodes)
                 for combo in game.cards[state["actor"]]}
    assert set(infosets) == good_keys, "incomplete supported information set table"
    assert set(best_responses) == {(p, c) for p in (0, 1) for c in game.cards[p]}
    profile = {key: row["average"] for key, row in infosets.items()}
    current = {key: row["current"] for key, row in infosets.items()}
    for node, combo in good_keys:
        for policy in (profile, current):
            vector = policy[node, combo]
            assert len(vector) == len(game.nodes[node]["actions"])
            assert all(math.isfinite(p) and p >= -PROB_TOL for p in vector), (
                "non-finite or negative probability")
            assert abs(math.fsum(vector) - 1.) <= PROB_TOL, "strategy probabilities do not sum to one"
    average_roots = {pair: game.continuation(pair, profile) for pair in game.pairs}
    current_roots = {pair: game.continuation(pair, current) for pair in game.pairs}
    widest = [0., 0., 0.]
    reached = {}
    ratios = {}
    for (node, combo), row in infosets.items():
        player = game.nodes[node]["actor"]
        opponent = 1 - player
        pairs = [pair for pair in game.pairs if pair[player] == combo]
        incoming = {pair: float(game.weights[opponent][pair[opponent]])
                    * game.reach(profile, pair, node, opponent) for pair in pairs}
        mass = math.fsum(incoming.values())
        widest[0] = max(widest[0], error(row["compat_mass"], mass))
        reaches = math.fsum(float(game.pairs[pair]) * game.reach(profile, pair, node)
                             for pair in pairs) / float(game.mass)
        reached[node, combo] = reaches
        ratios[node, combo] = mass
        if mass <= PROB_TOL:
            continue
        acts = game.nodes[node]["actions"]
        expected = [math.fsum(incoming[p] * average_roots[p](act["child"])[player]
                              for p in pairs) for act in acts]
        values = row["action_values"]
        assert len(values) == len(expected)
        normalization = game.pot * mass
        widest[1] = max(widest[1], max(error(a, b) / normalization
                                        for a, b in zip(values, expected)))
        if "current_action_values" in row:
            weights = {pair: float(game.weights[opponent][pair[opponent]])
                       * game.reach(current, pair, node, opponent) for pair in pairs}
            current_mass = math.fsum(weights.values())
            if current_mass > PROB_TOL:
                expected = [math.fsum(weights[p] * current_roots[p](a["child"])[player]
                                      for p in pairs) for a in acts]
                widest[1] = max(widest[1], max(error(a, b) / (game.pot * current_mass)
                                                for a, b in zip(row["current_action_values"], expected)))
    root = {"node": game.root}
    dip = tuple(math.fsum(float(weight / game.mass) * average_roots[pair](root)[player]
                          for pair, weight in game.pairs.items()) for player in (0, 1))
    dev = [0., 0.]
    for (player, combo), row in best_responses.items():
        opponent = 1 - player
        mass = sum(game.weights[opponent][pair[opponent]]
                   for pair in game.pairs if pair[player] == combo)
        widest[0] = max(widest[0], error(row["compat_mass"], mass))
        if mass <= PROB_TOL:
            continue
        reference = game.pure_root_best_response(profile, player, combo)
        widest[2] = max(widest[2], error(row["value"], reference) / (game.pot * float(mass)))
        if "average_profile_value" in row:
            root_value = math.fsum(
                float(game.weights[opponent][pair[opponent]]) * average_roots[pair](root)[player]
                for pair in game.pairs if pair[player] == combo)
            widest[1] = max(widest[1], error(row["average_profile_value"], root_value)
                            / (game.pot * float(mass)))
        dev[player] += float(game.weights[player][combo] / game.mass) * reference
    gains = [(b - a) / game.pot for a, b in zip(dip, dev)]
    assert all(value >= -VALUE_TOL_POTS for value in gains), "negative independent best-response gain"
    return ({
        "iterations": wire["iterations"],
        "current_and_average_infosets": len(infosets),
        "reached_infosets": sum(v > PROB_TOL for v in reached.values()),
        "compatible_counterfactual_infosets": sum(v > PROB_TOL for v in ratios.values()),
        "max_compat_mass_error": widest[0],
        "max_action_value_error_pots": widest[1],
        "max_best_response_error_pots": widest[2],
        "average_payoff_chips": dip,
        "best_response_payoff_chips": dev,
        "unilateral_gains_pots": gains,
        "nashconv_pots": math.fsum(gains),
        "nashconv_percent_of_root_pot": 100 * math.fsum(gains),
        "checks": {
            "compatibility_reach": widest[0] <= PROB_TOL,
            "counterfactual_action_values": widest[1] <= VALUE_TOL_POTS,
            "best_responses": widest[2] <= VALUE_TOL_POTS,
        },
    }, reached, profile, current)


def matrix_diagnostic(game):
    """Test separability per deal using reduced normal-form plans.

    Changing one plan for one private type on each side can isolate its
    chance pair. Hence the whole game's mixed second differences vanish
    exactly when the individual positive-probability pairs' do.
    """
    plans = [list(map(dict, game.plans(player, game.root))) for player in (0, 1)]
    constant_terminal_sum = len({sum(payoff) for terms in game.payoffs.values()
                                 for payoff in terms.values()}) == 1
    witness = None
    examined = 0
    if not constant_terminal_sum:
        for pair in game.pairs:
            totals = [[sum(game.play_pair(pair, (a, b))) for b in plans[1]] for a in plans[0]]
            examined += 1
            for i, row in enumerate(totals):
                for j, total in enumerate(row):
                    difference = total - row[0] - totals[0][j] + totals[0][0]
                    if difference:
                        witness = {
                            "combo": pair,
                            "pair_total_payoff_rectangle_chips": [
                                [totals[0][0], totals[0][j]], [row[0], total],
                            ],
                            "mixed_difference_chips": difference,
                            "weighted_mixed_difference_chips": float(
                                difference * game.pairs[pair] / game.mass),
                        }
                        break
                if witness:
                    break
            if witness:
                break
    return {
        "constant_terminal_sum": constant_terminal_sum,
        "strategically_zero_sum": witness is None,
        "compatible_pair_matrices_examined": examined,
        "mixed_difference_witness": witness,
        "reduced_plans_per_type": [len(p) for p in plans],
    }


def plan_matrix(game, counts):
    widths = [counts[p] ** len(game.cards[p]) for p in (0, 1)]
    if sum(widths) > 24 or math.comb(sum(widths), min(widths)) > 40_000:
        return None, None
    plans = [
        [dict(zip(game.cards[p], row)) for row in product(
            list(map(dict, game.plans(p, game.root))), repeat=len(game.cards[p]))]
        for p in (0, 1)
    ]
    matrix = []
    for a in plans[0]:
        row = []
        for b in plans[1]:
            payoffs = [(weight, game.play_pair(pair, (a[pair[0]], b[pair[1]])))
                       for pair, weight in game.pairs.items()]
            row.append(tuple(sum(weight * u[side] for weight, u in payoffs) / game.mass
                             for side in (0, 1)))
        matrix.append(row)
    return matrix, plans


def pure_equilibria(matrix):
    return [(i, j) for i, row in enumerate(matrix) for j, (a, b) in enumerate(row)
            if a == max(r[j][0] for r in matrix) and b == max(v[1] for v in row)]


def general_sum_supports(matrix):
    """Find exact, nonsingular equilibria with equal support sizes.

    Degenerate equilibria with unequal supports need not be represented.
    This diagnostic does not assume that either player minimizes the other's
    rake-adjusted payoff.
    """
    row_payoffs = [[u[0] for u in row] for row in matrix]
    col_payoffs = [[u[1] for u in col] for col in zip(*matrix)]
    found = []
    for size in range(1, min(len(matrix), len(matrix[0])) + 1):
        for rowset in combinations(range(len(matrix)), size):
            for colset in combinations(range(len(matrix[0])), size):
                def equalize(payoffs, actors, opponents):
                    equations = [[1] * size + [0, 1]]
                    equations.extend([[payoffs[i][j] for j in opponents] + [-1, 0]
                                      for i in actors])
                    result = linear_system(equations)
                    if result is None:
                        return None
                    *probs, value = result
                    if min(probs) <= 0 or any(
                        sum(row[j] * p for j, p in zip(opponents, probs)) > value
                        for row in payoffs
                    ):
                        return None
                    return probs, value

                right = equalize(row_payoffs, rowset, colset)
                left = equalize(col_payoffs, colset, rowset)
                if left is None or right is None:
                    continue
                found.append({
                    "row_support": list(rowset), "column_support": list(colset),
                    "row_weights_exact": [str(p) for p in left[0]],
                    "column_weights_exact": [str(p) for p in right[0]],
                    "payoff_chips_exact": [str(right[1]), str(left[1])],
                })
    return found


def unique_behavior(game, plans, distributions):
    result = {}
    for node, state in enumerate(game.nodes):
        actor = state["actor"]
        for combo in game.cards[actor]:
            mixture = distributions[actor]
            conditional = [Fraction(0)] * len(state["actions"])
            for plan, weight in zip(plans[actor], mixture):
                if node in plan[combo]:
                    conditional[plan[combo][node]] += weight
            total = sum(conditional)
            if total > 0:
                result[node, combo] = [float(p / total) for p in conditional]
    return result


def equilibrium(game, strategic, reached, profile, current):
    matrix, plans = plan_matrix(game, strategic["reduced_plans_per_type"])
    if matrix is None:
        return {"method": "direct best responses only; full pure-plan product exceeds exact vertex cap"}
    totals = [[sum(value) for value in row] for row in matrix]
    assert (strategic_residual(totals) == 0) == strategic["strategically_zero_sum"]
    output = {"matrix_shape": [len(matrix), len(matrix[0])],
              "pure_nash_equilibria": len(pure_equilibria(matrix))}
    if not strategic["strategically_zero_sum"]:
        output["method"] = ("exact nonsingular equal-size Nash supports and direct mixed-policy "
                            "NashConv; no minimax claim")
        output["exact_nash_supports"] = general_sum_supports(matrix)
        return output
    # Subtract the column-only component from player 0 and the row-only
    # component from player 1. This preserves both best-response maps.
    adjusted = [[u[0] - totals[0][j] for j, u in enumerate(row)] for row in matrix]
    value, rows, cols = minimax(adjusted)
    output.update(method="independent exact Fraction primal and dual vertices",
                  transformed_value_chips=float(value),
                  optimal_vertices=[len(rows), len(cols)],
                  unique_normal_form_mixture=len(rows) == len(cols) == 1)
    if len(rows) == len(cols) == 1:
        exact = unique_behavior(game, plans, [rows[0], cols[0]])
        # Resolve only information sets realized by both the candidate and
        # reference. Own behavioral realization alone is insufficient.
        deviations = []
        rows_at_reached_infosets = []
        for key, expected in exact.items():
            node, combo = key
            possible = any(
                pair[game.nodes[node]["actor"]] == combo
                and all((parent, pair[game.nodes[parent]["actor"]]) in exact
                        for parent, _ in game.parents[node])
                and game.reach(exact, pair, node) > PROB_TOL
                for pair in game.pairs
            )
            if possible and reached.get(key, 0.) > PROB_TOL:
                observed = profile[key]
                deviations.append(max(error(a, b) for a, b in zip(observed, expected)))
                player = game.nodes[node]["actor"]
                rows_at_reached_infosets.append({
                    "node": node, "player": player, "range_index": game.types[player][combo],
                    "reference": expected, "production_average": observed,
                    "production_current": current[key], "average_max_error": deviations[-1],
                })
        output["unique_reached_infosets_compared"] = len(deviations)
        output["unique_reached_profiles"] = rows_at_reached_infosets
        output["max_unique_probability_error"] = max(deviations, default=None)
        if deviations:
            output["unique_behavior_gate"] = max(deviations) <= UNIQUE_MIX_TOL
    return output


def trace_checks(game, trace):
    uniform = {(node, combo): [1 / len(state["actions"])] * len(state["actions"])
               for node, state in enumerate(game.nodes) for combo in game.cards[state["actor"]]}
    policies = [uniform, uniform.copy()]
    result = []
    for pass_data in trace:
        player = pass_data["player"]
        opponent = 1 - player
        strategy = policies[player]
        eval_pair = {pair: game.continuation(pair, strategy) for pair in game.pairs}
        worst = [0., 0., 0., 0., 0.]
        for row in pass_data["infosets"]:
            node, combo = row["node"], row["combo"]
            probs = strategy[node, combo]
            own_reach = float(game.weights[player][combo])
            own_reach *= math.prod(strategy[parent, combo][action]
                                   for parent, action in game.parents[node]
                                   if game.nodes[parent]["actor"] == player)
            incoming = {pair: float(game.weights[opponent][pair[opponent]])
                        * game.reach(strategy, pair, node, opponent)
                        for pair in game.pairs if pair[player] == combo}
            values = [math.fsum(weight * eval_pair[pair](action["child"])[player]
                                for pair, weight in incoming.items())
                      for action in game.nodes[node]["actions"]]
            expected = math.fsum(u * p for u, p in zip(values, probs, strict=True))
            # A local one-step identity check, independent of how the
            # fixed-strategy best-response and equilibrium references work.
            regrets = [max(0., v - expected + old)
                       for v, old in zip(values, row["regret_before"], strict=True)]
            averages = [old + own_reach * p for old, p in
                        zip(row["strat_before"], probs, strict=True)]
            scale = game.pot * max(PROB_TOL, math.fsum(incoming.values()))
            errors = [
                max(error(a, b) for a, b in zip(row["strategy"], probs, strict=True)),
                error(row["own_reach"], own_reach),
                max(error(a, b) / scale for a, b in
                    zip(row["action_values"], values, strict=True)),
                max(error(a, b) / scale for a, b in
                    zip(row["regret_after"], regrets, strict=True)),
                max(error(a, b) for a, b in zip(row["strat_after"], averages, strict=True)),
            ]
            worst = list(map(max, zip(worst, errors)))
            if player == 0:
                total = math.fsum(regrets)
                policies[1][node, combo] = ([r / total for r in regrets]
                                          if total > 0. else probs)
        root_error = 0.
        for row in pass_data["root_values"]:
            combo = row["combo"]
            expected = math.fsum(float(game.weights[opponent][pair[opponent]])
                                 * eval_pair[pair]({"node": game.root})[player]
                                 for pair in game.pairs if pair[player] == combo)
            root_error = max(root_error, error(row["actual"], expected) / game.pot,
                             error(row["profile"], expected) / game.pot)
        limits = [PROB_TOL, PROB_TOL, VALUE_TOL_POTS, VALUE_TOL_POTS, PROB_TOL]
        result.append({"player": player, "max_strategy_error": worst[0],
                       "max_own_reach_error": worst[1], "max_action_value_error_pots": worst[2],
                       "max_regret_update_error_pots": worst[3], "max_average_increment_error": worst[4],
                       "max_root_value_error_pots": root_error,
                       "passed": root_error <= VALUE_TOL_POTS and
                       all(value <= limit for value, limit in zip(worst, limits))})
    return result


def sampling_checks(game, samples, profile):
    expected_combos = set(game.cards[0])
    assert {row["combo"] for row in samples} == expected_combos, "missing root sampling rows"
    result = []
    for row in samples:
        probs = profile[game.root, row["combo"]]
        counts = row["counts"]
        n = row["draws"]
        assert len(counts) == len(probs) and n > 0
        observed = [count / n for count in counts]
        limits = [max(0.01, 6 * math.sqrt(p * (1 - p) / n)) for p in probs]
        examples_ok = True
        for sample in row["examples"]:
            draw = sample["draw"]
            selected = next((i for i in range(len(probs))
                             if draw < math.fsum(probs[:i + 1])), None)
            examples_ok &= 0 <= draw < 1 and sample["action_index"] == selected
        result.append({
            "combo": game.types[0][row["combo"]], "draws": n, "expected": probs,
            "observed": observed, "sampling_tolerance": limits, "explicit_draws_match": examples_ok,
            "missed": row["missing"], "source": row.get("source"),
            "passed": examples_ok and row["missing"] == 0 and sum(counts) == n
            and all(abs(a - b) <= t for a, b, t in zip(observed, probs, limits))
            and all(v == 0 for p, v in zip(probs, counts) if p == 0),
        })
    return result


def suit_invariance(baseline, alternate):
    ref, other = baseline["game"], alternate["game"]
    shift = other.wire["suit_seed"] - ref.wire["suit_seed"]

    def rotate(c):
        return (c & ~3) | ((c + shift) & 3)

    cards_ok = other.wire["board"] == [rotate(c) for c in ref.wire["board"]]
    brackets = [{tag: combo for combo, tag in types.items()} for types in other.types]
    mappings = [{combo: brackets[p][tag] for combo, tag in ref.types[p].items()}
                for p in (0, 1)]
    for p in (0, 1):
        for combo, mapped in mappings[p].items():
            cards_ok &= set(map(rotate, ref.cards[p][combo])) == set(other.cards[p][mapped])
            cards_ok &= ref.weights[p][combo] == other.weights[p][mapped]
    pairs_ok = len(ref.pairs) == len(other.pairs)
    for (left, right), own_values in ref.payoffs.items():
        mapped = (mappings[0][left], mappings[1][right])
        pairs_ok &= (mapped in other.pairs and own_values == other.payoffs[mapped]
                     and ref.pairs[left, right] == other.pairs[mapped])
    comparisons = []
    for (a, reach_a, profile_a, current_a), (b, reach_b, profile_b, current_b) in zip(
        baseline["snapshots"], alternate["snapshots"], strict=True
    ):
        gaps = [0., 0.]
        compared = 0
        assert a["iterations"] == b["iterations"]
        for (node, combo), reached in reach_a.items():
            key = node, mappings[ref.nodes[node]["actor"]][combo]
            if reached <= PROB_TOL or reach_b[key] <= PROB_TOL:
                continue
            compared += 1
            for j, (left, right) in enumerate(((profile_a, profile_b), (current_a, current_b))):
                gaps[j] = max(gaps[j], max(error(x, y) for x, y in
                                           zip(left[node, combo], right[key], strict=True)))
        nash_gap = error(a["nashconv_pots"], b["nashconv_pots"])
        payoff_gap = max(error(x, y) / ref.pot for x, y in
                         zip(a["average_payoff_chips"], b["average_payoff_chips"], strict=True))
        comparisons.append({"iterations": a["iterations"], "shared_reached_infosets": compared,
                            "max_average_probability_delta": gaps[0],
                            "max_current_probability_delta": gaps[1],
                            "nashconv_delta_pots": nash_gap, "payoff_delta_pots": payoff_gap,
                            "numerical_values_match": max(nash_gap, payoff_gap) <= VALUE_TOL_POTS})
    return {"baseline_suit_seed": ref.wire["suit_seed"], "alternate_suit_seed": other.wire["suit_seed"],
            "cards_weights_match": cards_ok, "chance_and_terminals_match": pairs_ok,
            "public_tree_matches": ref.nodes == other.nodes and ref.pot == other.pot,
            "checkpoints": comparisons,
            "passed": cards_ok and pairs_ok and ref.nodes == other.nodes and ref.pot == other.pot
            and all(row["numerical_values_match"] for row in comparisons)}


def audit_case(wire):
    game = Game(wire)
    game.validate_accounting()
    states = [snapshot(game, state) for state in wire["snapshots"]]
    deployed, deployed_wire = next((state, sw) for state, sw in zip(states, wire["snapshots"])
                                   if state[0]["iterations"] == DEPLOY_ITERATIONS)
    last = max(states, key=lambda state: state[0]["iterations"])
    strategic = matrix_diagnostic(game)
    reference = equilibrium(game, strategic, last[1], last[2], last[3])
    sampling = sampling_checks(game, deployed_wire["root_samples"], deployed[2])
    trace = trace_checks(game, wire.get("trace", []))
    gates = {
        "exact_terminal_accounting": True,
        "independent_action_value_and_br_differential": all(
            all(row[0]["checks"].values()) for row in states),
        "first_half_passes": bool(trace) and all(row["passed"] for row in trace),
        "root_sampling": all(row["passed"] for row in sampling),
        "deployed_nashconv": deployed[0]["nashconv_pots"] <= DEPLOY_NASHCONV_POTS,
        "long_run_constant_sum_nashconv": (
            last[0]["nashconv_pots"] <= LONG_NASHCONV_POTS
            if strategic["strategically_zero_sum"] else None),
        "unique_reached_behavior": reference.get("unique_behavior_gate"),
    }
    record = {
        "name": wire["name"], "case": wire["case"], "variant": wire["variant"],
        "suit_seed": wire["suit_seed"], "pot_chips": game.pot,
        "terminals": len(wire["terminals"]), "compatible_card_pairs": len(game.pairs),
        "incompatible_card_pairs": math.prod(map(len, game.cards)) - len(game.pairs),
        "strategic_sum": strategic, "equilibrium_reference": reference,
        "checkpoints": [row[0] for row in states], "sampling": sampling, "half_passes": trace,
        "gates": gates, "status": "PASS" if False not in gates.values() else "FAIL",
    }
    return record, {"game": game, "snapshots": states}


def audit(wire):
    assert wire["version"] == 1, "unexpected fixture wire version"
    assert wire["rank_order"] == ["win", "tie", "loss"]
    records = []
    groups = defaultdict(list)
    for item in wire["fixtures"]:
        try:
            record, state = audit_case(item)
            groups[item["case"], item["variant"]].append((record, state))
        except (AssertionError, ValueError, KeyError, TypeError) as exc:
            record = {"name": item["name"], "case": item["case"], "variant": item["variant"],
                      "suit_seed": item["suit_seed"], "status": "FAIL",
                      "validation_error": f"{type(exc).__name__}: {exc}"}
        records.append(record)
    seed_comparisons = []
    rake_comparisons = []
    for (case, variant), group in groups.items():
        entries = sorted(group, key=lambda item: item[0]["suit_seed"])
        found = [r["suit_seed"] for r, _ in entries]
        variants = [suit_invariance(entries[i][1], entries[j][1])
                    for i, j in combinations(range(len(entries)), 2)]
        seed_comparisons.append({
            "case": case, "variant": variant, "seeds": found, "seed_pairs": variants,
            "passed": found == [0, 1, 2, 3] and all(row["passed"] for row in variants),
        })
        if variant == "no_rake":
            continue
        control = groups.get((case, "no_rake"))
        if control:
            a, b = control[0][0], entries[0][0]
            a_terms = control[0][1]["game"].wire["terminals"]
            b_terms = entries[0][1]["game"].wire["terminals"]
            rake_comparisons.append({
                "case": case, "variant": variant,
                "no_rake_terminal_fees": sorted({t["rake"] for t in a_terms}),
                "raked_terminal_fees": sorted({t["rake"] for t in b_terms}),
                "no_rake_sum": a["strategic_sum"], "raked_sum": b["strategic_sum"],
                "per_checkpoint_nashconv_pots": [
                    {"iterations": c["iterations"], "without_rake": c["nashconv_pots"],
                     "with_rake": d["nashconv_pots"]}
                    for c, d in zip(a["checkpoints"], b["checkpoints"], strict=True)
                ],
            })
    status = bool(records) and all(record["status"] == "PASS" for record in records) and all(
        row["passed"] for row in seed_comparisons)
    return {
        "format": "zoom8-independent-river-matrix-v1",
        "status": "PASS" if status else "FAIL",
        "tolerances": {
            "probability_absolute": PROB_TOL, "differential_pots": VALUE_TOL_POTS,
            "deployed_iterations": DEPLOY_ITERATIONS, "deployed_nashconv_pots": DEPLOY_NASHCONV_POTS,
            "long_nashconv_pots": LONG_NASHCONV_POTS, "unique_behavior_absolute": UNIQUE_MIX_TOL,
        },
        "method": ("Independent 5-card ranking and chip ledger; reduced pure normal-form plans; "
                   "exact rational minimax LP vertices where tractable; direct unilateral best "
                   "responses to every exported average checkpoint. No regret-training loop."),
        "strategic_sum_note": (
            "A two-player game's sum matrix can be removed by adding opponent-only terms to "
            "each payoff precisely when its mixed second differences vanish. This preserves "
            "best responses. A nonzero mixed difference shows that this transformation fails, "
            "even when the tested average has small local NashConv."
        ),
        "units": "one NashConv pot is the initial river pot; both unilateral gains are summed",
        "fixtures": records, "suit_seed_comparisons": seed_comparisons, "rake_pairs": rake_comparisons,
    }


def self_test():
    assert hand_rank([48, 0, 5, 10, 15, 24, 43])[0:2] == (4, 3)
    assert hand_rank([48, 49, 50, 44, 45, 46, 0]) == (6, 12, 11)
    assert minimax([[3, -1], [-2, 0]]) == (
        Fraction(-1, 3),
        [(Fraction(1, 3), Fraction(2, 3))],
        [(Fraction(1, 6), Fraction(5, 6))],
    )
    assert strategic_residual([[4, 8], [1, 5]]) == 0
    assert strategic_residual([[4, 8], [1, 4]]) == 1
    game = [[(2, 1), (0, 0)], [(0, 0), (1, 2)]]
    support = general_sum_supports(game)
    assert len(support) == 3
    assert support[-1]["row_weights_exact"] == ["2/3", "1/3"]
    assert support[-1]["column_weights_exact"] == ["1/3", "2/3"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture_wire", nargs="?", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("Independent river matrix self-test passed.")
        return 0
    if not args.fixture_wire:
        parser.error("provide the Rust fixture JSON, or use --self-test")
    report = audit(json.loads(args.fixture_wire.read_text(encoding="utf-8-sig")))
    serialized = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(serialized, encoding="utf-8", newline="\n")
    else:
        print(serialized, end="")
    print(f"Independent river audit: {report['status']}.")
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
