"""Independent finite-range compact-key recall and conditional aliasing audit.

No policy-network or Teacher values. EVs are bounded, fixed-range river best
responses; they are neither eight-player Nash values nor population loss.
"""
from __future__ import annotations

import itertools
import json
import math
from collections import defaultdict

from verification.action_oracle.state_ref import State
from verification.action_oracle.oracle_core import river_values
from verification.action_oracle.math_ref import rank_cards

RESPONSES = ("station", "price_rank", "polar")
# Frozen before pilot probes are observed. This is a conditional stress gate.
SERIOUS_CRITERION = {"minimum_natural_groups": 10, "mean_loss_bb": 5.,
                     "fraction_groups_above_threshold": .25, "minimum_response_models": 2}


class MenuMismatchError(ValueError):
    """Shared abstract ID denotes incompatible actions, or emitted menu is illegal."""


def canonical_json(value):
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, (dict, list)):
                value = parsed
        except ValueError:
            pass
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def aliasing_loss(ev_rows, weights=None, mixture=None):
    """E[max Q(s,a)] - max E[Q(s,a)] on a common semantic action menu."""
    if not ev_rows or not ev_rows[0]:
        raise ValueError("nonempty EV rows required")
    actions = tuple(sorted(ev_rows[0]))
    if any(set(row) != set(actions) for row in ev_rows):
        raise MenuMismatchError("incompatible EV action menus")
    if any(not math.isfinite(v) for row in ev_rows for v in row.values()):
        raise ValueError("finite EVs required")
    weights = list(weights) if weights is not None else [1.] * len(ev_rows)
    if len(weights) != len(ev_rows) or any(not math.isfinite(w) or w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError("finite nonnegative weights with positive total required")
    weights = [w / sum(weights) for w in weights]
    means = {a: sum(w * row[a] for w, row in zip(weights, ev_rows)) for a in actions}
    aware = sum(w * max(row.values()) for w, row in zip(weights, ev_rows))
    shared = max(means.values())
    best_sets = [{a for a in actions if abs(row[a] - max(row.values())) < 1e-9} for row in ev_rows]
    result = {"state_aware_value_bb": aware, "shared_action_value_bb": shared,
              "aliasing_loss_bb": max(0., aware - shared), "mean_action_values_bb": means,
              "best_action_disagreement": not bool(set.intersection(*best_sets)),
              "best_actions_by_state": [sorted(s) for s in best_sets]}
    if mixture is not None:
        if set(mixture) != set(actions) or any(not math.isfinite(p) or p < 0 for p in mixture.values()) or abs(sum(mixture.values()) - 1) > 1e-8:
            raise ValueError("mixture must be a normalized common-action distribution")
        value = sum(mixture[a] * means[a] for a in actions)
        result.update(mixture_value_bb=value, mixture_loss_bb=aware - value,
                      mixture_excess_over_best_shared_bb=shared - value)
    return result


def _replay(probe):
    request = probe["evaluation_only"]
    state = State(request.get("deck52", request.get("deck")), request["button"],
                  request.get("stacks8", request.get("stacks", [20000] * 8)))
    snapshots = []
    # The final actor is known only after replay; collect all decisions first.
    for action in request.get("actions", []):
        snapshots.append({"actor": state.actor, "street": state.street, "board": list(state.board),
                          "own_cards": list(state.holes[state.actor]), "action": dict(action)})
        state.apply(action)
    if state.terminal:
        raise ValueError("probe must be a nonterminal decision")
    visible = probe.get("visible", {})
    if probe.get("actor", visible.get("actor", state.actor)) != state.actor:
        raise ValueError("probe actor does not match independent replay")
    if "own_cards" in visible and sorted(visible["own_cards"]) != sorted(state.holes[state.actor]):
        raise ValueError("visible own cards do not match replay")
    if "board" in visible and visible["board"] != state.board:
        raise ValueError("visible board does not match replay")
    if probe.get("street", probe.get("context", {}).get("street", state.street)) != state.street:
        raise ValueError("probe street does not match replay")
    if canonical_json(probe["menu"]) != canonical_json(state.menu()):
        raise MenuMismatchError("emitted menu differs from independent legal menu")
    return state, [s for s in snapshots if s["actor"] == state.actor]


def _cards_identity(state):
    # All 24 global suit permutations; own pair/flop order is unobservable.
    variants = []
    for permutation in itertools.permutations(range(4)):
        rename = lambda c: c // 4 * 4 + permutation[c % 4]
        variants.append(tuple(sorted(map(rename, state.holes[state.actor]))) +
                        tuple(sorted(map(rename, state.board[:3]))) + tuple(map(rename, state.board[3:])))
    return min(variants)


def _public_identity(state):
    return canonical_json({"actor": state.actor, "street": state.street, "button": state.button,
                           "board": state.board, "total": state.total, "paid": state.paid,
                           "stacks": state.stacks, "folded": state.folded, "acted": state.acted,
                           "bet": state.bet, "increment": state.increment, "raises": state.raises,
                           "history": state.history})


def _real_identity(state):
    public = json.loads(_public_identity(state))
    del public["board"]
    public["canonical_visible_cards"] = _cards_identity(state)
    return canonical_json(public)


def fixed_range_worlds(state, max_worlds=64):
    """Exact collision-conditioned product of small visible-only finite ranges.

    The ranges are a deterministic synthetic diagnostic, not an inferred poker
    population. No actual opponent/folded holes or hidden future cards enter.
    """
    if state.street != 3 or state.terminal:
        raise ValueError("nonterminal river required")
    if max_worlds < 1:
        raise ValueError("positive world cap required")
    hero = state.actor
    opponents = [i for i in state.live if i != hero]
    if not opponents:
        raise ValueError("live opponent required")
    known = set(state.board + state.holes[hero])
    pairs = list(itertools.combinations([c for c in range(52) if c not in known], 2))
    width = max(1, int(max_worlds ** (1 / len(opponents))))
    while (width + 1) ** len(opponents) <= max_worlds:
        width += 1
    while width ** len(opponents) > max_worlds:
        width -= 1
    # Rank category diversity and seat offsets create a declared frozen product.
    ranges = []
    for seat in opponents:
        ordered = sorted(pairs, key=lambda p: (((p[0] * 131 + p[1] * 977 + seat * 7919) * 2654435761) % 4294967291, p))
        ranges.append(ordered[:width])
    worlds = []
    for joint in itertools.product(*ranges):
        cards = [c for pair in joint for c in pair]
        if len(set(cards)) != len(cards):
            continue
        world = state.clone()
        world.holes = [[] for _ in range(8)]
        world.holes[hero] = list(state.holes[hero])
        for seat, pair in zip(opponents, joint):
            world.holes[seat] = list(pair)
        world.fullboard = list(state.board)
        # Remove actual hidden deal data even though river continuation never reads it.
        visible_order = world.holes[hero] + world.board + cards
        world.deck = visible_order + [c for c in range(52) if c not in set(visible_order)]
        worlds.append({"state": world, "weight": 1.})
    if not worlds:
        raise ValueError("finite product has zero collision-free joint mass")
    return worlds


def _semantic_menu(menu):
    return tuple(sorted((a["id"], a["kind"]) for a in menu))


def _next_structure(state):
    result = []
    for action in state.menu():
        future = state.clone()
        future.apply(action)
        result.append({"root_id": action["id"], "terminal": future.terminal,
                       "next_actor": None if future.terminal else future.actor,
                       "next_street": future.street, "next_live": len(future.live),
                       "next_menu_ids": [a["id"] for a in future.menu()]})
    return result


def _key_object(key):
    value = json.loads(canonical_json(key))
    return value if isinstance(value, dict) else {}


def _reference(state, max_worlds, max_nodes, guard):
    worlds = fixed_range_worlds(state, max_worlds)
    hero = state.actor
    equity = []
    hero_rank = rank_cards(state.holes[hero] + state.board)
    for world in worlds:
        ranks = [rank_cards(world["state"].holes[i] + state.board) for i in state.live]
        equity.append(0. if hero_rank != max(ranks) else 1. / ranks.count(hero_rank))
    result = {"joint_worlds": len(worlds), "hero_showdown_equity": sum(equity) / len(equity),
              "visible_blockers": sorted(state.holes[hero]), "responses": {}}
    for response in RESPONSES:
        if guard:
            guard()
        result["responses"][response] = river_values(worlds, hero, response, guard=guard, node_limit=max_nodes)
    return result


def audit_probes(document, *, evaluate=True, max_live=4, max_worlds=64,
                 max_nodes=20000, max_ev_groups=10, max_states_per_group=4,
                 guard=None, criterion=None):
    """Audit common natural probes. Cap omissions remain explicitly unknown."""
    criterion = dict(SERIOUS_CRITERION if criterion is None else criterion)
    if max_live > 4 or min(max_worlds, max_nodes, max_ev_groups, max_states_per_group) < 1:
        raise ValueError("positive caps and at most four live seats required")
    rows = []
    for row_index, probe in enumerate(document["probes"]):
        if guard:
            guard()
        state, snapshots = _replay(probe)
        weight = probe.get("weight", 1.)
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("finite nonnegative probe weight required")
        rows.append({"probe": probe, "state": state, "identity": _real_identity(state),
                     "snapshots": snapshots, "weight": weight, "row_index": row_index})
    groups = {kind: defaultdict(list) for kind in ("A", "B")}
    for row in rows:
        for kind in groups:
            groups[kind][canonical_json(row["probe"]["key_" + kind.lower()])].append(row)
    report = {"criterion": criterion, "keys": {"A": [], "B": []}, "recall_witnesses": [],
              "ev_references": [], "coverage": defaultdict(int), "responses": list(RESPONSES),
              "scope": "conditional fixed finite ranges; state-aware upper baseline, not eight-player Nash or population loss",
              "probe_coverage": {"total": len(rows),
                                 "nonriver_ev_unknown": sum(r["state"].street != 3 for r in rows),
                                 "above_live_cap_ev_unknown": sum(len(r["state"].live) > max_live for r in rows),
                                 "distinct_real_states": len({r["identity"] for r in rows})},
              "range_definition": "uniform product of seat-hashed visible-only candidate pairs, conditioned on joint card compatibility",
              "caps": {"max_live": max_live, "max_worlds": max_worlds, "max_nodes_per_response": max_nodes,
                       "max_ev_groups_per_key_type": max_ev_groups, "max_states_per_group": max_states_per_group}}
    for kind, grouped in groups.items():
        selected_groups = 0
        for key, members in grouped.items():
            if guard:
                guard()
            semantics = {_semantic_menu(r["probe"]["menu"]) for r in members}
            if len(semantics) != 1:
                raise MenuMismatchError(f"same {kind} key has incompatible abstract ID semantics")
            unique = {}
            for row in members:
                unique.setdefault(row["identity"], row)
            concrete_menus = {canonical_json(r["probe"]["menu"]) for r in members}
            next_structures = {canonical_json(_next_structure(r["state"])) for r in unique.values()}
            descriptor = {"key": json.loads(key), "probes": len(members), "distinct_real_states": len(unique),
                          "concrete_menu_variants": len(concrete_menus),
                          "concrete_amount_variation": len(concrete_menus) > 1,
                          "pressure": sorted({(sum(r["state"].total), r["state"].to_call(), len(r["state"].live)) for r in members}),
                          "next_actors": sorted({r["state"].actor for r in members}),
                          "next_action_structure_variants": len(next_structures),
                          "next_action_structures": [json.loads(v) for v in sorted(next_structures)]}
            report["keys"][kind].append(descriptor)
            if kind == "B":
                distinct_a = {canonical_json(r["probe"]["key_a"]) for r in unique.values()}
                descriptor["distinct_a_keys"] = len(distinct_a)
                if len(distinct_a) > 1:
                    pair = next(((a, b) for a, b in itertools.combinations(unique.values(), 2)
                                 if canonical_json(a["probe"]["key_a"]) != canonical_json(b["probe"]["key_a"])), None)
                    if pair:
                        a, b = pair
                        a_key, b_key = _key_object(a["probe"]["key_a"]), _key_object(b["probe"]["key_a"])
                        path_differs = any(a_key.get(field) != b_key.get(field) for field in ("private", "public_board"))
                        isolated = (_public_identity(a["state"]) == _public_identity(b["state"]) and
                                    sorted(a["state"].holes[a["state"].actor]) != sorted(b["state"].holes[b["state"].actor]) and
                                    a["snapshots"] != b["snapshots"] and bool(a["snapshots"]) and bool(b["snapshots"]) and path_differs)
                        report["recall_witnesses"].append({"ids": [a["probe"].get("id", a["row_index"]), b["probe"].get("id", b["row_index"])],
                            "key_b": json.loads(key), "key_a_pair": [a["probe"]["key_a"], b["probe"]["key_a"]],
                            "isolated_own_private_recall_witness": isolated,
                            "prior_own_observations": [a["snapshots"], b["snapshots"]],
                            "interpretation": "B merges distinct A accumulated bucket paths; public action hash can remain identical. A itself is a coarse abstraction, not proven full-game perfect recall"})
            if len(unique) < 2:
                continue
            natural = [r for r in unique.values() if r["probe"].get("natural_cluster", r["probe"].get("cluster") == "natural")]
            if len(natural) < 2:
                report["coverage"]["constructed_or_insufficient_natural_" + kind] += 1
                continue
            if not evaluate:
                report["coverage"]["evaluation_disabled_" + kind] += 1
                continue
            if any(r["state"].street != 3 for r in natural):
                report["coverage"]["nonriver_unknown_" + kind] += 1
                continue
            if any(len(r["state"].live) > max_live for r in natural):
                report["coverage"]["live_cap_unknown_" + kind] += 1
                continue
            if len(natural) > max_states_per_group or selected_groups >= max_ev_groups:
                report["coverage"]["group_or_state_cap_unknown_" + kind] += 1
                continue
            selected_groups += 1
            entry = {"key_type": kind, "key": json.loads(key), "natural": True,
                     "states": len(natural), "mixture": natural[0]["probe"].get("mixture"), "cluster_ids": [r["probe"].get("cluster_id", r["probe"].get("cluster")) for r in natural],
                     "action_interpretation": "common abstract IDs with state-specific legal concrete amounts",
                     "concrete_amount_variation": len(concrete_menus) > 1}
            try:
                refs = [_reference(r["state"], max_worlds, max_nodes, guard) for r in natural]
                entry["state_references"] = refs
                entry["showdown_equity_spread"] = max(ref["hero_showdown_equity"] for ref in refs) - min(ref["hero_showdown_equity"] for ref in refs)
                entry["responses"] = {response: aliasing_loss([ref["responses"][response] for ref in refs]) for response in RESPONSES}
                report["coverage"]["completed_groups_" + kind] += 1
            except RuntimeError as error:
                if str(error) != "independent finite-tree node cap reached":
                    raise
                entry["unknown_reason"] = str(error)
                report["coverage"]["node_cap_unknown_" + kind] += 1
            except ValueError as error:
                if isinstance(error, MenuMismatchError):
                    raise
                entry["unknown_reason"] = str(error)
                report["coverage"]["range_unknown_" + kind] += 1
            report["ev_references"].append(entry)
    report["coverage"] = dict(report["coverage"])
    # Equal source-cluster influence within the successfully audited subset.
    # Selection is capped and potentially biased; this is not population weighting.
    for kind in ("A", "B"):
        completed = [r for r in report["ev_references"] if r["key_type"] == kind and "responses" in r]
        cluster_counts = defaultdict(int)
        for entry in completed:
            for cluster in entry["cluster_ids"]:
                cluster_counts[canonical_json(cluster)] += 1
        for entry in completed:
            weights = [1. / cluster_counts[canonical_json(cluster)] for cluster in entry["cluster_ids"]]
            entry["within_group_state_weights"] = [w / sum(weights) for w in weights]
            entry["cluster_mass"] = sum(weights)
            entry["responses"] = {response: aliasing_loss(
                [ref["responses"][response] for ref in entry["state_references"]], weights, entry["mixture"])
                for response in RESPONSES}
    report["weighting_scope"] = "equal source-cluster influence among successfully audited states only; capped group selection may be biased"
    report["serious_aliasing_gate"] = _gate(report["ev_references"], criterion)
    return report


def _gate(references, criterion):
    result = {}
    for kind in ("A", "B"):
        entries = [r for r in references if r["key_type"] == kind and "responses" in r]
        models = {}
        for model in RESPONSES:
            values = [r["responses"][model]["aliasing_loss_bb"] for r in entries]
            group_mean = sum(values) / len(values) if values else None
            masses = [r["cluster_mass"] for r in entries]
            mean = sum(v * w for v, w in zip(values, masses)) / sum(masses) if masses else None
            fraction = sum(v > criterion["mean_loss_bb"] for v in values) / len(values) if values else None
            models[model] = {"cluster_equal_mean_conditional_loss_bb": mean,
                             "group_equal_mean_conditional_loss_bb": group_mean,
                             "fraction_groups_above_threshold": fraction,
                             "exceeds": bool(values) and mean > criterion["mean_loss_bb"] and fraction >= criterion["fraction_groups_above_threshold"]}
        adequate = len(entries) >= criterion["minimum_natural_groups"]
        result[kind] = {"completed_natural_groups": len(entries), "models": models,
                        "status": "SERIOUS_CONDITIONAL_ALIASING" if adequate and sum(m["exceeds"] for m in models.values()) >= criterion["minimum_response_models"] else "UNKNOWN" if not adequate else "CONDITIONAL_GATE_NOT_TRIGGERED",
                        "population_loss": "unknown"}
    return result
