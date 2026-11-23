"""Independent exact small-game evaluators; no trainer or game-engine imports.

Kuhn: cards J=0, Q=1, K=2, each antes 1, bet size 1.
Action 0 is check/fold, action 1 is bet/call; histories use p/b.
A policy is a dict {(own_card, public_history): (p0, p1)} or a callable
policy(player, own_card, public_history)->(p0,p1). Missing rows are errors.
The exact BR enumerates all 64 deterministic information-set policies/player.
It cannot see opponents' cards. This deliberately differs from local statewise
maximization, which would compute an invalid clairvoyant response.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path


def _distribution(row):
    row = tuple(float(x) for x in row)
    if not row or any(not math.isfinite(x) or x < 0 for x in row):
        raise ValueError("probabilities must be finite and nonnegative")
    if not math.isclose(sum(row), 1.0, abs_tol=1e-9):
        raise ValueError("probabilities must sum to one")
    return row


def normal_form_metrics(payoffs, profile, *, constant_sum=False):
    """Exact unilateral-deviation metrics for any finite normal-form game.

    payoffs: dict {joint_action_tuple: tuple(player_payoffs)}.
    profile: sequence of independent mixed action distributions.
    General-sum outputs deliberately have no `exploitability` field.
    """
    profile = [_distribution(p) for p in profile]
    n = len(profile)
    values = [0.0] * n
    action_values = [[0.0] * len(p) for p in profile]
    sums = []
    for actions in itertools.product(*(range(len(p)) for p in profile)):
        rewards = tuple(float(x) for x in payoffs[actions])
        if len(rewards) != n or any(not math.isfinite(x) for x in rewards):
            raise ValueError("invalid payoff vector")
        sums.append(sum(rewards))
        joint_probability = math.prod(profile[i][a] for i, a in enumerate(actions))
        for i in range(n):
            values[i] += joint_probability * rewards[i]
            opponents_probability = math.prod(profile[j][actions[j]] for j in range(n) if j != i)
            action_values[i][actions[i]] += opponents_probability * rewards[i]
    br = [max(q) for q in action_values]
    improvements = [max(0.0, br[i] - values[i]) for i in range(n)]
    result = dict(on_policy_values=values, best_response_values=br,
                  player_improvements=improvements, nash_conv=sum(improvements),
                  best_response_actions=[max(range(len(q)), key=q.__getitem__) for q in action_values],
                  action_values=action_values)
    if constant_sum:
        if n != 2 or any(not math.isclose(x, sums[0], abs_tol=1e-9) for x in sums):
            raise ValueError("exploitability requires two-player constant-sum payoffs")
        result["exploitability"] = result["nash_conv"] / 2
    return result


def matching_pennies():
    return {(a, b): (1.0 if a == b else -1.0, -1.0 if a == b else 1.0)
            for a, b in itertools.product(range(2), repeat=2)}


def rock_paper_scissors():
    def win(a, b):
        return 0 if a == b else (1 if (a - b) % 3 == 1 else -1)
    return {(a, b): (win(a, b), -win(a, b))
            for a, b in itertools.product(range(3), repeat=2)}


def three_player_coordination():
    """General-sum unequal-preference coordination, not a poker surrogate.

    All-0 rewards (3,2,1), all-1 rewards (1,2,3), other profiles zero.
    Two pure equilibria; uniform profile is not equilibrium for players 0/2.
    """
    return {a: ((3., 2., 1.) if a == (0, 0, 0) else
                (1., 2., 3.) if a == (1, 1, 1) else (0., 0., 0.))
            for a in itertools.product(range(2), repeat=3)}


def kuhn_infosets(player):
    if player not in (0, 1):
        raise ValueError("Kuhn has two players")
    return [(card, h) for card in range(3) for h in (("", "pb") if player == 0 else ("p", "b"))]


def _kuhn_probs(profile, player, card, history):
    row = profile(player, card, history) if callable(profile) else profile[player][card, history]
    row = _distribution(row)
    if len(row) != 2:
        raise ValueError("Kuhn requires two legal actions")
    return row


def kuhn_value(profile):
    """Expected utilities from exact six-deal tree enumeration (ante units)."""
    def visit(cards, h):
        winner = 1.0 if cards[0] > cards[1] else -1.0
        if h == "pp":
            return winner
        if h in ("bb", "pbb"):
            return 2 * winner
        if h == "bp":
            return 1.0
        if h == "pbp":
            return -1.0
        player = len(h) % 2
        p = _kuhn_probs(profile, player, cards[player], h)
        return p[0] * visit(cards, h + "p") + p[1] * visit(cards, h + "b")
    v = sum(visit(cards, "") for cards in itertools.permutations(range(3), 2)) / 6
    return [v, -v]


def kuhn_best_response(profile, player):
    """Return (exact BR utility, dict of legal probability rows).

    Exhaustive enumeration uses a single action per information set, with
    chance probabilities 1/6. Pure BR suffices because utility is linear in a
    mixture over the finite pure strategy space against fixed opponents.
    """
    keys = kuhn_infosets(player)
    best_value, best_policy = -math.inf, None
    for actions in itertools.product(range(2), repeat=len(keys)):
        candidate = {k: (1.0 - a, float(a)) for k, a in zip(keys, actions)}
        def response(p, card, h):
            return candidate[card, h] if p == player else _kuhn_probs(profile, p, card, h)
        value = kuhn_value(response)[player]
        if value > best_value:
            best_value, best_policy = value, candidate
    return best_value, best_policy


def kuhn_metrics(profile):
    values = kuhn_value(profile)
    br = [kuhn_best_response(profile, p)[0] for p in range(2)]
    improvements = [max(0.0, br[p] - values[p]) for p in range(2)]
    return dict(on_policy_values=values, best_response_values=br,
                player_improvements=improvements, nash_conv=sum(improvements),
                exploitability=sum(improvements) / 2)


def kuhn_equilibrium(alpha=1 / 3):
    """Analytic Kuhn Nash family, 0<=alpha<=1/3; game value -1/18.

    Player 0 bets J with alpha and K with 3alpha; calls Q with alpha+1/3.
    Player 1 bluffs J with 1/3 after check and calls Q with 1/3 facing bet.
    """
    if not 0 <= alpha <= 1 / 3:
        raise ValueError("alpha outside equilibrium family")
    p1 = lambda x: (1 - x, x)
    return [
        {(c, h): p1(([alpha, 0., 3 * alpha] if h == "" else [0., alpha + 1 / 3, 1.])[c])
         for c, h in kuhn_infosets(0)},
        {(c, h): p1(([1 / 3, 0., 1.] if h == "p" else [0., 1 / 3, 1.])[c])
         for c, h in kuhn_infosets(1)},
    ]


def reach_weighted_average(policies, own_reaches, weights=None):
    """Realization-equivalent row average: sum(w*x*pi)/sum(w*x).

    All entries describe the same infoset. `own_reaches` exclude chance and
    other players. This is an exact algebra check, not an NFSP correction.
    NFSP trajectory reservoirs do not automatically yield unbiased arbitrary
    off-policy row averages when opponent visitation changes across time.
    """
    policies = [_distribution(p) for p in policies]
    if not policies or len({len(p) for p in policies}) != 1:
        raise ValueError("policies must have one common nonzero action count")
    weights = [1.] * len(policies) if weights is None else list(weights)
    own_reaches = list(own_reaches)
    if len(weights) != len(policies) or len(own_reaches) != len(policies):
        raise ValueError("length mismatch")
    mass = [float(w) * float(r) for w, r in zip(weights, own_reaches)]
    if any(not math.isfinite(x) or x < 0 for x in weights + own_reaches):
        raise ValueError("invalid weights or reaches")
    if sum(mass) == 0:
        return [1 / len(policies[0])] * len(policies[0])
    return [sum(m * p[a] for m, p in zip(mass, policies)) / sum(mass)
            for a in range(len(policies[0]))]


def self_test():
    """Analytic anchors plus adversarial policies; raises on inconsistency."""
    mp = normal_form_metrics(matching_pennies(), [[.5, .5]] * 2, constant_sum=True)
    assert mp["nash_conv"] == 0
    mp_bad = normal_form_metrics(matching_pennies(), [[1., 0.]] * 2, constant_sum=True)
    assert mp_bad["nash_conv"] == 2 and mp_bad["exploitability"] == 1
    rps = normal_form_metrics(rock_paper_scissors(), [[1 / 3] * 3] * 2, constant_sum=True)
    assert rps["nash_conv"] < 1e-12
    three = normal_form_metrics(three_player_coordination(), [[.5, .5]] * 3)
    assert three["player_improvements"] == [.25, 0., .25]
    assert "exploitability" not in three
    coord_eq = normal_form_metrics(three_player_coordination(), [[1., 0.]] * 3)
    assert coord_eq["nash_conv"] == 0
    eqs = []
    for alpha in (0., 1 / 6, 1 / 3):
        metrics = kuhn_metrics(kuhn_equilibrium(alpha))
        assert abs(metrics["on_policy_values"][0] + 1 / 18) < 1e-12
        assert metrics["nash_conv"] < 1e-12
        eqs.append(metrics)
    uniform = [{k: (.5, .5) for k in kuhn_infosets(p)} for p in range(2)]
    ku = kuhn_metrics(uniform)
    assert abs(ku["on_policy_values"][0] - .125) < 1e-12
    assert abs(ku["nash_conv"] - 11 / 12) < 1e-12
    assert reach_weighted_average([(1., 0.), (0., 1.)], [.1, .9]) == [.1, .9]
    return dict(status="passed", matching_pennies_equilibrium=mp,
                matching_pennies_pure=mp_bad, rps_equilibrium=rps,
                three_player_uniform=three, three_player_pure_equilibrium=coord_eq,
                kuhn_equilibrium_family=eqs, kuhn_uniform=ku,
                definitions={"nash_conv": "sum_i [max_tau_i u_i(tau_i,sigma_-i)-u_i(sigma)]",
                             "exploitability": "NashConv/2 only for two-player constant-sum games",
                             "units": "Kuhn ante chips; matrix games payoff units"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = self_test()
    serialized = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized)
