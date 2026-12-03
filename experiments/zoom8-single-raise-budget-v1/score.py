"""Score single preflop switches on previously unseen deals against the frozen budget policy."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

from protocol import GROUPS, publish, read, sha


SEATS = 8
BB = 200
FAMILY_TESTS = 25
ADJUSTED_Z = NormalDist().inv_cdf(1 - .05 / (2 * FAMILY_TESTS))
POSITIONS = ("SB", "BB", "UTG_STRADDLE", "UTG+1", "LJ", "HJ", "CO", "BTN")
FIELD = "categorical_spend_budget"
LANES = ("early", "late")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def in_range(x, lo, hi):
    return type(x) is int and lo <= x <= hi


def action_family(action, stack):
    if action in ("fold", "check", "call"):
        return action
    check(isinstance(action, str) and action.startswith("raise_to_"), "unknown action")
    target = int(action.removeprefix("raise_to_"))
    check(0 < target <= stack, "invalid raise target")
    return "allin_raise" if target == stack else "raise"


def size_direction(before, after):
    if before.startswith("raise_to_") and after.startswith("raise_to_"):
        return ("larger_raise" if int(after.removeprefix("raise_to_")) > int(before.removeprefix("raise_to_"))
                else "smaller_raise")
    if before.startswith("raise_to_"):
        return "changed_from_raise"
    if after.startswith("raise_to_"):
        return "changed_to_raise"
    return "neither_raises"


@dataclass
class Fork:
    cluster: int
    early: int
    late: int


def paired(group, clusters, *, adjust=False):
    rows = np.array([(e.cluster, e.early, e.late) for e in group], dtype=np.int64).reshape(-1, 3)
    occupied, inv, counts = np.unique(rows[:, 0], return_inverse=True, return_counts=True)
    deal_delta = np.zeros(len(occupied), dtype=np.int64)
    np.add.at(deal_delta, inv, rows[:, 2] - rows[:, 1])
    scale = 100 / (SEATS * BB)
    total = int(deal_delta.sum())
    point = total * scale / clusters
    # Each omitted deal contributes zero. Keep the eight seats paired inside each deal.
    centered = deal_delta.astype(float) * scale - point
    sumsq = centered @ centered + (clusters - len(occupied)) * point**2
    se = math.sqrt(float(sumsq) / ((clusters - 1) * clusters))
    ci = [point - 1.96*se, point + 1.96*se]
    n = len(rows)
    conditional = total / (BB*n) if n else None
    conditional_ci = None
    if len(occupied) >= 2:
        # Ratio of expected cluster totals to expected cluster fork count.
        # Non-supporting deals have zero influence for a conditional mean.
        influence = (deal_delta / BB - conditional * counts) * (clusters/n)
        half = 1.96 * math.sqrt(float(influence @ influence) / ((clusters-1)*clusters))
        conditional_ci = [conditional-half, conditional+half]
    result = dict(events=n, supporting_deals=len(occupied), exposed_hands=clusters*SEATS,
                  events_per100=100*n/(SEATS*clusters), signed_ticks=total, bb100=point,
                  ci95=ci, conditional_bb=conditional, conditional_ci95=conditional_ci,
                  early_mean_net_bb=float(rows[:,1].sum())/(BB*n) if n else None,
                  late_mean_net_bb=float(rows[:,2].sum())/(BB*n) if n else None)
    if adjust:
        lo, hi = point-ADJUSTED_Z*se, point+ADJUSTED_Z*se
        result.update(simultaneous_ci95=[lo, hi], supported_direction=(
            "loss" if hi < 0 else "gain" if lo > 0 else "unresolved"))
    return result


def observe_lane(hand, which):
    info = hand[which + "_lane"]
    event = hand["divergence"]
    action = event[which + "_action"]
    hero = hand["hero"]
    folded, live = info["hero_folded"], info["terminal_live"]
    street = info["last_action_street"]
    committed = info["hero_committed_ticks"]
    check(type(folded) is bool and in_range(live, 1, 8) and in_range(street, 0, 3)
          and in_range(committed, 0, 40000), "invalid terminal branch detail")
    counts = Counter(hands=1, hero_folded=int(folded), hero_showdown=int(not folded and live > 1),
                     hero_sole_survivor=int(not folded and live == 1), committed_ticks=committed)
    outcome = "hero_folded" if folded else "hero_showdown" if live > 1 else "hero_sole_survivor"
    counts[outcome+"_net_ticks"] += hand[which+"_ticks"]
    counts["last_street_"+("preflop","flop","turn","river")[street]] += 1
    if action == "fold":
        check(folded, "forced-fold Hero remained live")
        return counts
    counts["response_eligible"] = 1
    # Window closes just BEFORE Hero's next decision, including when shoved out of action.
    # A positive call or raise by any other seat contributes once per hand. Checks are free.
    responses = []
    for step in info["preflop_after_fork"]:
        if step["seat"] == hero:
            break
        responses.append(step)
    counts["opponent_paid"] = int(any(step["paid_ticks"] > 0 for step in responses))
    counts["opponent_raised"] = int(any(step["action"].startswith("raise_to_") for step in responses))
    return counts


def describe_lane(c):
    n = c["hands"]
    eligible = c["response_eligible"]
    return dict(events=n, response_denominator=eligible,
                opponent_paid_pct=100*c["opponent_paid"]/eligible if eligible else None,
                opponent_raised_pct=100*c["opponent_raised"]/eligible if eligible else None,
                hero_folded_pct=100*c["hero_folded"]/n, hero_showdown_pct=100*c["hero_showdown"]/n,
                hero_sole_survivor_pct=100*c["hero_sole_survivor"]/n,
                mean_final_hero_committed_bb=c["committed_ticks"]/(BB*n),
                net_bb_by_own_terminal={
                    status:dict(hands=c[status], mean_net_bb=c[status+"_net_ticks"]/(BB*c[status]) if c[status] else None)
                    for status in ("hero_folded","hero_showdown","hero_sole_survivor")},
                last_action_street_counts={s:c["last_street_"+s] for s in ("preflop","flop","turn","river")})


class Book:
    def __init__(self):
        self.all = []
        self.family = defaultdict(list)
        self.exact = defaultdict(list)
        self.direction = defaultdict(list)
        self.pos = defaultdict(list)
        self.open_size = defaultdict(list)
        self.lanes = defaultdict(Counter)
        self.late_response = defaultdict(lambda: defaultdict(list))
        self.late_terminal = defaultdict(lambda: defaultdict(list))
        self.support = Counter()

    def add(self, cluster, hand, stack):
        e = hand["divergence"]
        a, b = e["early_action"], e["late_action"]
        early, late = (action_family(t, stack) for t in (a,b))
        fam = early, late
        pa, pb = e["early_paid_ticks"], e["late_paid_ticks"]
        check(a != b and all(in_range(t, 0, stack) for t in (pa,pb)), "fork actions inconsistent")
        position = e["position"]
        check(position == POSITIONS[hand["hero"]], "position mismatch")
        price = e["current_bet_ticks"]
        check(in_range(price, 1, stack), "invalid opener size")
        item = Fork(cluster, hand["early_ticks"], hand["late_ticks"])
        self.all.append(item)
        self.family[fam].append(item)
        self.exact[(a,b,pa,pb)].append(item)
        self.direction[size_direction(a,b)].append(item)
        self.pos[position].append(item)
        self.open_size[(fam,price)].append(item)
        supported = []
        for w in LANES:
            reach, weight = e[w+"_own_reach"], e[w+"_informed_weight"]
            check(math.isfinite(reach) and 0 <= weight <= reach, "invalid informed weight")
            supported.append(weight > 0 and reach > 0)
            obs = observe_lane(hand,w)
            self.lanes[(fam,w)].update(obs)
            if w == "late":
                response = ("hero_fold_at_fork" if not obs["response_eligible"]
                            else "opponent_raised" if obs["opponent_raised"]
                            else "opponent_paid_without_raise" if obs["opponent_paid"]
                            else "no_observed_paid_response")
                terminal = ("hero_folded" if obs["hero_folded"] else
                            "hero_showdown" if obs["hero_showdown"] else "hero_sole_survivor")
                self.late_response[fam][response].append(item)
                self.late_terminal[fam][terminal].append(item)
        self.support[("neither","early_only","late_only","both")[supported[0]+2*supported[1]]] += 1


def collect(spec, raw):
    n = spec["clusters"]
    field = spec["field_index"]
    book = Book()
    seen = set()
    summary = None
    forks = 0
    with raw.open("rb") as stream:
        p = json.loads(next(stream))
        check(p["type"] == "protocol" and p["phase"] == "fresh" and p["fields"] == [FIELD]
              and p["field_index"] == field and p["clusters"] == n and p["deck_seed"] == spec["deck_seed"]
              and p["selected_group"] == "single_raise" and p["hero_rotations"] == SEATS,
              "incorrect evaluation protocol")
        for line in stream:
            r = json.loads(line)
            check(summary is None, "data after terminal summary")
            if r["type"] == "summary":
                summary = r
                continue
            cluster = r["cluster"]
            check(r["type"] == "cluster" and r["field"] == field and in_range(cluster, 0, n-1)
                  and cluster not in seen, "inconsistent deal or field")
            seen.add(cluster)
            hands = r["hands"]
            check(len(hands) == SEATS and {h["hero"] for h in hands} == set(range(SEATS)),
                  "invalid seat rotation")
            for h in hands:
                group = h["group"]
                active = group == "single_raise"
                check((group is None) == (h["divergence"] is None) and (group is None or group in GROUPS)
                      and h["applied"] is active, "first intervention scope mismatch")
                forks += group is not None
                check(all(in_range(h[w+"_ticks"], -40000, 280000) for w in LANES), "invalid settlement")
                if active:
                    book.add(cluster,h,spec["config"]["game"]["stacks"][h["hero"]])
                else:
                    check(h["early_ticks"] == h["late_ticks"] and h["early_rake_ticks"] == h["late_rake_ticks"]
                          and all(h[w+"_lane"] is None for w in LANES), "untreated branch differs")
    check(len(seen) == n and summary is not None and summary["hands"] == n*SEATS and summary["fields"] == 1
          and summary["clusters"] == n and summary["divergences"] == forks and summary["applied"] == len(book.all)
          and summary["illegal_count"] == summary["conservation_failures"] == 0, "native counts differ")
    return book, forks


def assemble(book,n):
    primary = paired(book.all,n)
    families = []
    for fam, group in sorted(book.family.items()):
        result = paired(group,n,adjust=True)
        result.update(early=fam[0], late=fam[1],
                      lanes={w:describe_lane(book.lanes[(fam,w)]) for w in LANES},
                      by_open_to_bb={str(price/BB):paired(v,n) for (f,price),v in sorted(book.open_size.items())
                                     if f == fam},
                      by_late_response={label:paired(v,n) for label,v in sorted(book.late_response[fam].items())},
                      by_late_terminal={label:paired(v,n) for label,v in sorted(book.late_terminal[fam].items())})
        for partition in (result["by_open_to_bb"], result["by_late_response"], result["by_late_terminal"]):
            check(sum(r["signed_ticks"] for r in partition.values()) == result["signed_ticks"]
                  and sum(r["events"] for r in partition.values()) == result["events"],
                  "descriptive partition does not reconcile")
        families.append(result)
    exact = [dict(early=a,late=b,early_paid_bb=pa/BB,late_paid_bb=pb/BB,**paired(v,n))
             for (a,b,pa,pb),v in sorted(book.exact.items())]
    directions = {k:paired(v,n) for k,v in book.direction.items()}
    positions = {p:paired(book.pos.get(p,[]),n) for p in POSITIONS}
    for partition in (families, exact, directions.values(), positions.values()):
        check(sum(x["events"] for x in partition) == primary["events"] and
              sum(x["signed_ticks"] for x in partition) == primary["signed_ticks"], "attribution does not close")
    lo, hi = primary["ci95"]
    return dict(primary=primary, prior_loss_on_fresh=(
        "confirmed" if hi < 0 else "opposite" if lo > 0 else "inconclusive"),
        action_families=families, exact_actions=exact, size_direction=directions, by_position=positions,
        fork_informed_support={k:book.support[k] for k in ("neither","early_only","late_only","both")})


def score(freeze, raw, receipt):
    f, audit = read(freeze), read(receipt)
    n = f["clusters"]
    check(in_range(n, 2, 2**31-1) and f["field_index"] == 1 and f["fields"][1] == FIELD
          and f["selected_group"] == "single_raise" and f["family_tests"] == FAMILY_TESTS
          and f["config"]["game"]["bb"] == BB and f["config"]["game"]["stacks"] == [40000]*SEATS,
          "wrong scoring units or preregistered cohort")
    digests = dict(raw_sha256=sha(raw), freeze_sha256=sha(freeze))
    check(all(audit[k] == v for k,v in digests.items()) and audit["phase"] == "fresh" and
          audit["clusters"] == n and audit["full_hands"] == n*SEATS and audit["field_index"] == 1 and
          audit["deck_seed"] == f["deck_seed"] and audit["selected_group"] == "single_raise",
          "verification receipt is for another trial")
    book, forks = collect(f, raw)
    check(audit["applied"] == len(book.all) == audit["groups"]["single_raise"] and
          forks == sum(audit["groups"].values()), "independent verification count differs")
    return dict(**digests, verified_sha256=sha(receipt), clusters=n, deck_seed=f["deck_seed"],
                hands=n*SEATS, opponent=FIELD, all_first_forks=forks, family_tests=FAMILY_TESTS,
                family_z=ADJUSTED_Z, **assemble(book,n),
                units="Original BB; weighted BB/100 divides by all hands, including zero-effect deals. "
                      "Conditional values are BB per trigger. Positive means late action improves net payoff.",
                inference="Two-sided normal intervals over independent deal clusters. Family claims use simultaneous "
                          "Bonferroni intervals with 25 prespecified slots. Amounts, positions and branch response "
                          "statistics are descriptive. Raise-to targets in exact_actions labels are in ticks (200/BB). "
                          "Opener size is the one prior voluntary raise's total on that street. "
                          "Any paid continuation/raise counts another seat's preflop response before Hero's next turn; "
                          "eligible hands have a non-fold fork action. Showdown means Hero remained among multiple live "
                          "players at settlement. Grouping by late branch responses or terminal status describes "
                          "where observed differences accrued; those events follow the intervention. Triggers depend "
                          "on the original common action sample.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("freeze","raw","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--receipt",type=Path,required=True)
    args = parser.parse_args()
    result = score(args.freeze,args.raw,args.receipt)
    publish(args.output,result)
    print(json.dumps({k:result[k] for k in ("primary","prior_loss_on_fresh")}),flush=True)
