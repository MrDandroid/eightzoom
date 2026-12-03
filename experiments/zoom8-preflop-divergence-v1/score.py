"""Paired first-action effects for a frozen discovery and one selected holdout test."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

from protocol import GROUPS, publish, read, sha


SEATS = 8
BB_TICKS = 200
POSITIONS = ("SB", "BB", "UTG_STRADDLE", "UTG+1", "LJ", "HJ", "CO", "BTN")
SUPPORT_STATES = ("neither", "early_only", "late_only", "both")


def require(value, message):
    if not value:
        raise ValueError(message)


def interval(values):
    """The input unit is already BB/100 or percentage points, once per independent deal."""
    point = float(values.mean())
    half = 1.96 * float(values.std(ddof=1)) / math.sqrt(len(values))
    return {"point": point, "ci95": [point-half, point+half]}


def describe(count, signed_ticks, seats):
    """Zero-filled deal vectors. Conditional effects weight events, not occupied deals equally."""
    events = int(count.sum())
    net = int(signed_ticks.sum())
    supporting = int(np.count_nonzero(count))
    scale = 100 / BB_TICKS
    conditional = {"point": None, "ci95": None}
    if events:
        rate = net / events
        conditional["point"] = scale * rate
        if supporting >= 2:
            # Influence function for the ratio of correlated cluster sums.
            influence = (signed_ticks - rate * count) * (scale / count.mean())
            half = 1.96 * float(influence.std(ddof=1)) / math.sqrt(len(count))
            conditional["ci95"] = [scale*rate-half, scale*rate+half]
    return dict(exposed_hands=len(count)*seats, events=events, supporting_clusters=supporting,
                signed_ticks=net, occurrence_per100=interval(count*(100/seats)),
                conditional_bb100=conditional, weighted_bb100=interval(signed_ticks*(scale/seats)))


def group_report(indices, deltas, clusters, fields, contrasts=False):
    """Pair seats first. The same deal is reused across all fields and eight seats."""
    coords = np.asarray(indices, dtype=np.intp)
    field_deal = coords // SEATS
    cells = clusters * len(fields)
    hits = np.bincount(field_deal, minlength=cells).reshape(len(fields), clusters)
    net = np.zeros(cells, dtype=np.int64)
    np.add.at(net, field_deal, deltas[coords])
    net = net.reshape(len(fields), clusters)
    report = dict(overall=describe(hits.sum(axis=0), net.sum(axis=0), len(fields)*SEATS),
                  by_source={name: describe(hits[f], net[f], SEATS) for f, name in enumerate(fields)})
    if contrasts:
        # Preserve field covariance: subtract the two scores on each common deal.
        report["paired_source_contrasts_bb100"] = {
            fields[a]+" minus "+fields[b]: interval((net[a]-net[b]) * (100/(BB_TICKS*SEATS)))
            for a,b in combinations(range(len(fields)), 2)
        }
    return report


def selection(group_reports):
    # Same number of hands for all groups/fields; integer sums make ties exact.
    totals = {g: abs(group_reports[g]["overall"]["signed_ticks"]) for g in GROUPS}
    winner = max(GROUPS, key=totals.get)
    return winner if totals[winner] else None


def sign(value):
    return 1 if value > 0 else -1 if value < 0 else 0


def ci_direction(stat):
    lo, hi = stat["ci95"]
    return 1 if lo > 0 else -1 if hi < 0 else 0


def replication(discovery, fresh, fields):
    """Only the selected category is tested on the new deals, with discovery signs locked."""
    old_effect = discovery["overall"]["weighted_bb100"]
    new_effect = fresh["overall"]["weighted_bb100"]
    old_signs = {f: sign(discovery["by_source"][f]["weighted_bb100"]["point"]) for f in fields}
    new_signs = {f: ci_direction(fresh["by_source"][f]["weighted_bb100"]) for f in fields}
    rank, categorical = fields[:2]
    opposite = old_signs[rank] * old_signs[categorical] == -1
    direction = sign(old_effect["point"])
    return dict(discovery_overall_direction=direction, holdout_overall_ci_direction=ci_direction(new_effect),
                overall_direction_replicates=direction != 0 and ci_direction(new_effect) == direction,
                discovery_source_point_directions=old_signs, holdout_source_ci_directions=new_signs,
                discovery_rank_categorical_opposed=opposite,
                rank_categorical_tradeoff_confirmed=opposite and
                    all(old_signs[f] == new_signs[f] for f in (rank, categorical)))


def scalar_int(value, lo, hi):
    return type(value) is int and lo <= value <= hi


def action_family(action, starting_stack):
    if action in ("fold", "check", "call"):
        return action
    prefix = "raise_to_"
    require(action.startswith(prefix), "unknown action family")
    target = int(action[len(prefix):])
    require(0 < target <= starting_stack, "invalid preflop raise target")
    return "allin_raise" if target == starting_stack else "raise"


def informed(event, model):
    # Native reach-weighted integration sums only populated strategy frames into informed_weight.
    reach, weight = (event[model+suffix] for suffix in ("_own_reach", "_informed_weight"))
    require(all(type(v) in (int,float) and math.isfinite(v) for v in (reach,weight))
            and 0 <= weight <= reach, "invalid preflop support weights")
    supported = reach > 0 and weight > 0
    if not supported:
        probs = event[model+"_probs"]
        require(len(probs) > 0 and all(math.isclose(p,1/len(probs),abs_tol=1e-7,rel_tol=0) for p in probs),
                "uninformed preflop strategy is not uniform")
    return supported


def collect(raw, clusters, deck_seed, fields, selected):
    shape = (len(fields), clusters)
    seen = np.zeros(shape, dtype=bool)
    deltas = np.zeros(seen.size * SEATS, dtype=np.int64)
    groups = GROUPS if selected is None else [selected]
    group_indices = {g: [] for g in groups}
    positions = {g: defaultdict(list) for g in groups}
    transitions = {g: defaultdict(list) for g in groups}
    support = {g: np.zeros((len(fields), len(SUPPORT_STATES)), dtype=np.int64) for g in groups}
    event_count = 0
    applied_count = 0
    summary = None
    with raw.open(encoding="utf8") as stream:
        proto = json.loads(next(stream))
        require(proto["type"] == "protocol" and proto["deck_seed"] == deck_seed and
                proto["clusters"] == clusters and proto["selected_group"] == selected, "wrong experiment protocol")
        for line in stream:
            row = json.loads(line)
            require(summary is None, "raw data after summary")
            if row["type"] == "summary":
                summary = row
                continue
            require(row["type"] == "cluster", "unexpected record type")
            f, c, hands = row["field"], row["cluster"], row["hands"]
            require(scalar_int(f, 0, len(fields)-1) and scalar_int(c, 0, clusters-1), "unknown field or deal")
            require(not seen[f,c] and len(hands) == SEATS, "duplicate deal or incomplete seat rotation")
            seen[f,c] = True
            heroes = set()
            for hand in hands:
                hero = hand["hero"]
                require(scalar_int(hero, 0, SEATS-1) and hero not in heroes, "unknown or duplicate Hero")
                heroes.add(hero)
                group, event = hand["group"], hand["divergence"]
                require((group is None and event is None) or (group in GROUPS and isinstance(event, dict)),
                        "fork group and divergence disagree")
                applied = group in group_indices
                require(hand["applied"] is applied, "intervention on wrong category")
                late, early = hand["late_ticks"], hand["early_ticks"]
                require(all(scalar_int(t, -40000, 280000) for t in (late, early)), "invalid net terminal ticks")
                event_count += event is not None
                if not applied:
                    require(late == early and hand["early_rake_ticks"] == hand["late_rake_ticks"],
                            "untreated hand has unequal terminal outcomes")
                    continue
                applied_count += 1
                index = (f*clusters+c)*SEATS+hero
                deltas[index] = late-early
                group_indices[group].append(index)
                require(POSITIONS[hero] == event["position"], "incorrect seat position")
                positions[group][event["position"]].append(index)
                status = int(informed(event,"early")) + 2*int(informed(event,"late"))
                support[group][f,status] += 1
                a, b = event["early_action"], event["late_action"]
                pa, pb = event["early_paid_ticks"], event["late_paid_ticks"]
                require(a != b and all(scalar_int(x, 0, 40000) for x in (pa, pb)), "invalid action transition")
                transitions[group][(a, pa, b, pb)].append(index)
    require(seen.all() and summary is not None and summary["clusters"] == clusters and
            summary["fields"] == len(fields) and summary["hands"] == deltas.size and
            summary["applied"] == applied_count and summary["divergences"] == event_count,
            "missing deals or invalid summary")
    return deltas, group_indices, positions, transitions, support, event_count


def score(freeze, raw, diagnostic_result=None, receipt=None):
    spec = read(freeze)
    fields = spec["fields"]
    require(spec["groups"] == list(GROUPS) and spec["config"]["game"]["bb"] == BB_TICKS
            and spec["config"]["game"]["stacks"] == [40000] * SEATS
            and fields == ["rank_price_tree", "categorical_spend_budget", "synthetic_stochastic_lag"],
            "unexpected units, fields or group definitions")
    sealed = sha(freeze)
    old = None
    selected = None
    phase = "discovery"
    protocol = spec
    if diagnostic_result:
        old = read(diagnostic_result)
        selected = old["selected_for_confirmation"]
        require(old["phase"] == "discovery" and old["freeze_sha256"] == sealed and
                old["deck_seed"] == spec["deck_seed"] and selected in GROUPS and selection(old["groups"]) == selected,
                "mismatched discovery selection")
        protocol = spec["confirmation"]
        require(protocol["deck_seed"] != spec["deck_seed"], "holdout reuses the discovery deck seed")
        phase = "confirmation"
    n, deck = protocol["clusters"], protocol["deck_seed"]
    require(n >= 2, "paired confidence intervals need multiple deals")
    digest = sha(raw)
    if receipt:
        audit = read(receipt)
        require(audit["freeze_sha256"] == sealed and audit["raw_sha256"] == digest and audit["phase"] == phase
                and audit["selected_group"] == selected and audit["clusters"] == n
                and audit["deck_seed"] == deck and audit["full_hands"] == n*len(fields)*SEATS,
                "integrity receipt is for another trial")
    delta, events, positions, pairs, support, all_divergences = collect(raw, n, deck, fields, selected)
    if receipt:
        require(audit["applied"] == sum(map(len,events.values()))
                and all_divergences == sum(audit["groups"].values()) and
                all(len(ids) == audit["groups"][g] for g,ids in events.items()),
                "scorer and independent verifier disagree on participation")
    reports = {}
    for group, indices in events.items():
        r = group_report(indices, delta, n, fields, contrasts=True)
        reports[group] = r
        counts = support[group]
        require(all(int(count.sum()) == r["by_source"][field]["events"] for field,count in zip(fields,counts)),
                "informed-support categories do not cover every treated fork")
        r["fork_informed_support"] = dict(overall=dict(zip(SUPPORT_STATES,counts.sum(axis=0).tolist())),
            by_source={field:dict(zip(SUPPORT_STATES,count.tolist())) for field,count in zip(fields,counts)})
        r["by_position"] = {
            p: group_report(positions[group].get(p, []), delta, n, fields) for p in POSITIONS
        }
        r["by_ordered_action_pair"] = [
            dict(early_action=a, early_paid_ticks=pa, late_action=b, late_paid_ticks=pb,
                 **group_report(ids, delta, n, fields)) for (a,pa,b,pb),ids in sorted(pairs[group].items())
        ]
        families = defaultdict(list)
        for (a, _, b, _), ids in pairs[group].items():
            stack = spec["config"]["game"]["stacks"][0]
            families[action_family(a, stack), action_family(b, stack)].extend(ids)
        r["by_action_family"] = [
            dict(early_family=a, late_family=b, **group_report(ids, delta, n, fields))
            for (a,b), ids in sorted(families.items())
        ]
    union = [index for members in events.values() for index in members]
    total = group_report(union, delta, n, fields, contrasts=True)
    require(total["overall"]["signed_ticks"] == int(delta.sum()) ==
            sum(r["overall"]["signed_ticks"] for r in reports.values()), "first-divergence attribution did not close")
    result = dict(phase=phase, freeze_sha256=sealed, raw_sha256=digest, deck_seed=deck, clusters=n,
                  verified_receipt_sha256=sha(receipt) if receipt else None,
                  training_seed=spec["seed"], hands=int(delta.size), all_divergences=all_divergences,
                  applied=len(union), groups=reports, total_applied=total,
                  unit="Original BB/100; 200 ticks per BB; positive = late action improves net return.",
                  inference="Paired 95% normal intervals across independent deal clusters, including all zero-effect "
                            "deals. Overall averages the three fields equally. Weighted contributions use all hands "
                            "in each field, including for position and action rows. Conditional rate divides by "
                            "event count; ratio-influence interval is unavailable below two occupied deals. "
                            "An all-in call is a call; a raise to the full starting stack is an allin_raise. "
                            "Fork support counts positive own reach and positive informed weight at the first "
                            "changed decision. A supported mixture can include uniform frames. "
                            "Detailed subgroups and paired source contrasts are descriptive.")
    if old is None:
        result["selected_for_confirmation"] = selection(reports)
    else:
        result["selected_group"] = selected
        result["diagnostic_result_sha256"] = sha(diagnostic_result)
        result["replication"] = replication(old["groups"][selected], reports[selected], fields)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("freeze", "raw", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--diagnostic-result", type=Path)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    result = score(args.freeze, args.raw, args.diagnostic_result, args.receipt)
    publish(args.output, result)
    print(json.dumps({k:result[k] for k in ("phase","selected_for_confirmation","replication") if k in result}))
