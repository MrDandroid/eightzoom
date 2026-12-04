"""Compare every pressure endpoint to the frozen ledger and independently replay sampled branches."""
import argparse
from array import array
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from math import isclose, sqrt
from pathlib import Path
from statistics import NormalDist
import sys


HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DATA = EXP / "generated" / HERE.name
ORIGINAL = EXP / "zoom8-mixed-v3-direct-dose-transfer-v1"
PREVIOUS = EXP / "generated" / ORIGINAL.name
sys.path.insert(0, str(EXP / "zoom8-mixed-holdout-v1"))
import reference as ref
from protocol import check, publish, read, sha

original = ref.external("archived_direct_verifier", ORIGINAL / "verify.py")
SEEDS = (11, 22, 33)
STREETS = ("preflop", "flop", "turn", "river")
FIELD = 2
SOURCE = "initiative_pressure_mix"
LABEL_CLUSTERS = 32
HYBRID_CLUSTERS = 4


def action_label(state, action):
    actor = state.actor
    if action["kind"] == "fold":
        return "fold", 0
    if action["kind"] == "call":
        paid = min(state.to_call(), state.stacks[actor])
        if not paid:
            return "check", 0
        return ("call_allin" if paid == state.stacks[actor] else "call"), paid
    paid = action["to"] - state.paid[actor]
    if paid == state.stacks[actor]:
        return "allin", paid
    return ("raise" if state.bet else "bet"), paid


def event(state, options, early, late, step):
    old, old_paid = action_label(state, options[early])
    new, new_paid = action_label(state, options[late])
    return dict(step=step, street=state.street, pot=sum(state.total), to_call=state.to_call(),
                raises_this_street=state.raises, early_action=old, late_action=new,
                early_paid=old_paid, late_paid=new_paid)


def matches_event(actual, expected):
    return isinstance(actual, dict) and all(actual.get(k) == v for k, v in expected.items())


def archived_first(hand, deck, stacks):
    state = ref.state_ref.State(deck, 7, stacks)
    for step, (early, late) in enumerate(zip(hand["audit_early_path"], hand["audit_late_path"])):
        options = ref.menu(state, original.SIZING)
        if early != late:
            check(state.actor == hand["hero"], "divergence at an opponent on a common history")
            return event(state, options, early, late, step)
        state.apply(options[early])
    check(hand["audit_early_path"] == hand["audit_late_path"] and state.terminal,
          "one archived path is a strict prefix of the other")
    return None


def replay(hand, schedule, models, buckets, choose_dose, trace=False):
    """Conduct a complete game with the frozen Python state, independent policies and integer settlement."""
    cluster, hero = hand["cluster"], hand["hero"]
    deck_seed = schedule["deck_seed"]
    deck = ref.deck(deck_seed, cluster)
    state = ref.state_ref.State(deck, 7, schedule["stacks"][cluster])
    visits = Counter()
    path, switches = [], []
    while not state.terminal:
        actor, street = state.actor, state.street
        step = len(path)
        ticket = ref.draw(deck_seed, cluster, FIELD, hero, actor, street, visits[actor, street])
        visits[actor, street] += 1
        options = ref.menu(state, original.SIZING)
        if actor == hero:
            bucket = buckets[tuple(state.holes[actor]) + tuple(state.board)]
            args = original.public_key(state, options), bucket, len(options), ticket
            dose = choose_dose(street, step)
            if trace:
                picks = [m.choose(*args)[0] for m in models]
                if picks[0] != picks[1]:
                    switches.append(event(state, options, *picks, step))
                pick = picks[dose]
            else:
                pick = models[dose].choose(*args)[0]
        else:
            pick = original.opposing_choice(FIELD, state, options, ticket)
        path.append(pick)
        state.apply(options[pick])
    paid = ref.math_ref.settle(state.total, state.folded, state.holes, deck[16:21], 7, 500, 2000,
                               False, len(state.live) > 1 or street > 0)
    check(sum(paid["utilities"]) == -paid["rake"], "independent settlement imbalance")
    return paid["utilities"], paid["rake"], path, switches


def audit_hand(hand, row, schedule, models, buckets, checks):
    cluster, hero = hand["cluster"], hand["hero"]
    first = archived_first(hand, ref.deck(schedule["deck_seed"], cluster), schedule["stacks"][cluster])
    check(row["first"] is None if first is None else matches_event(row["first"], first),
          "first disagreement differs from archived public action prefix")
    checks["first_divergence_labels"] += 1
    checks["archived_changed_hands"] += first is not None
    for anchor, dose in enumerate(("early", "late")):
        utilities, rake, path, switches = replay(hand, schedule, models, buckets,
                                                lambda street, step: anchor, trace=True)
        check((utilities, rake, path) == (hand["audit_" + dose + "_net_all"], hand[dose + "_rake_ticks"],
                                          hand["audit_" + dose + "_path"]), "independent full trajectory differs")
        native = row[dose + "_path_switches"]
        check(len(native) == len(switches) and all(matches_event(a, b) for a, b in zip(native, switches)),
              "policy disagreement list or action label differs from Python replay")
        checks["independent_pure_trajectories"] += 1
        checks["pure_action_indices"] += len(path)
        checks["ordered_switch_labels"] += len(switches)
        if cluster < HYBRID_CLUSTERS:
            # Use the opposite policy starting at successive global path indices. Equally
            # ranked actions before the boundary do not affect the payoff difference.
            for sw in native:
                def endpoint(boundary):
                    return replay(hand, schedule, models, buckets,
                                  lambda street, step: anchor if step < boundary else 1 - anchor)[0][hero]
                step = sw["step"]
                difference = endpoint(step + 1) - endpoint(step)
                check(sw["delta_ticks"] == (difference if anchor else -difference),
                      "counterfactual action-switch payoff differs")
                checks["ordered_switch_deltas"] += 1
    if cluster < HYBRID_CLUSTERS:
        for mask in range(16):
            net = replay(hand, schedule, models, buckets, lambda street, step: (mask >> street) & 1)[0][hero]
            check(net == row["mask_ticks"][mask], f"independent street mask {mask} payoff differs")
            checks["independent_mask_trajectories"] += 1


def audit_seed(seed, n, stage, phase, schedule, prior_hashes, model_hashes, buckets, totals, checks):
    folder = stage / f"seed-{seed}"
    prior_folder = PREVIOUS / f"{phase}-runs" / folder.name
    source = prior_folder / "hands.jsonl"
    native = folder / "hands.jsonl"
    prior_summary = read(prior_folder / "summary.json")
    policies = []
    for dose in ("early", "late"):
        spec_file = original.MODELS / f"{dose}-{seed}.json"
        check(sha(spec_file) == model_hashes[f"{dose}-{seed}"]["spec_sha256"], "changed frozen model spec")
        policies.append(original.checked_model(seed, dose, read(spec_file), prior_summary))
    archive_sha = prior_hashes[f"{folder.name}/hands.jsonl"]
    check(sha(source) == archive_sha, "archived ledger changed")
    ledger_sha = sha256()
    with source.open("rb") as prior, native.open("rb") as current:
        for cluster in range(n):
            # The archive is ordered by cluster, source, seat. Its full bytes are hash-locked.
            for _ in range(FIELD * 8):
                next(prior)
            for hero in range(8):
                old = json.loads(next(prior))
                line = next(current)
                ledger_sha.update(line)
                row = json.loads(line)
                identity = (cluster, seed, SOURCE, hero)
                try:
                    check(tuple(old[k] for k in ("cluster", "seed", "source", "hero")) == identity and
                          all(row.get(k) == v for k, v in old.items()), "archived identity, returns, rake or trace differs")
                    masks = row["mask_ticks"]
                    check(len(masks) == 16 and all(type(x) is int for x in masks)
                          and (masks[0], masks[15]) == (old["early_ticks"], old["late_ticks"]),
                          "invalid masks or pure-mask endpoint differs")
                    for key in ("early_path_switches", "late_path_switches"):
                        check(sum(item["delta_ticks"] for item in row[key]) == masks[15] - masks[0],
                              "action-switch decomposition does not sum to the pure payoff difference")
                    if cluster < LABEL_CLUSTERS:
                        audit_hand(old, row, schedule, policies, buckets, checks)
                except Exception as exc:
                    raise ValueError(f"{identity}: {exc}") from exc
                start = cluster * 16
                for m, value in enumerate(masks):
                    totals[start + m] += value
                checks["pressure_pairs"] += 1
        check(not current.read(1), "more native rows than registered")
        if n == len(schedule["stacks"]):
            check(not prior.read(1), "more archived rows than registered")
    return dict(original_ledger_sha256=archive_sha, native_ledger_sha256=ledger_sha.hexdigest(),
                pressure_pairs=n * 8, endpoint_payouts=2 * n * 8, endpoint_rakes=2 * n * 8)


def cluster_interval(totals, divisor):
    n = len(totals)
    numerator = sum(totals)
    point = numerator / (n * divisor)
    if n == 1:
        return dict(estimate=point, ci95=None)
    # Integer sums avoid cancellation near the origin.
    se = sqrt((n * sum(x * x for x in totals) - numerator ** 2) / (n - 1)) / (n * divisor)
    hw = NormalDist().inv_cdf(.975) * se
    return dict(estimate=point, ci95=[point - hw, point + hw])


def independent_statistics(totals, members):
    # Enumerate all 24 complete policy-switch orders, separately within each shared deal.
    # Summation over seats and seeds commutes with the path's finite differences.
    orders = list(permutations(range(4)))
    early, late, gain = [], [], []
    attribution = [[] for _ in STREETS]
    for pos in range(0, len(totals), 16):
        values = totals[pos:pos + 16]
        early.append(values[0])
        late.append(values[15])
        gain.append(values[15] - values[0])
        marginal = [0] * 4
        for order in orders:
            previous = 0
            for street in order:
                following = previous | (1 << street)
                marginal[street] += values[following] - values[previous]
                previous = following
        check(sum(marginal) == len(orders) * gain[-1], "Shapley allocation does not conserve cluster gain")
        for street, value in enumerate(marginal):
            attribution[street].append(value)
    ticks_per_bb100 = 200 / 100
    scale = ticks_per_bb100 * members
    return dict(endpoints={key:cluster_interval(x, scale) for key, x in
                           (("early_bb100", early), ("late_bb100", late), ("gain_bb100", gain))},
                street_shapley={name:cluster_interval(x, scale * len(orders))
                                for name, x in zip(STREETS, attribution)})


def compare_stats(independent, scored):
    for block in ("endpoints", "street_shapley"):
        for key, ref_value in independent[block].items():
            actual = scored[block][key]
            points = (ref_value["estimate"], *ref_value["ci95"])
            check(all(isclose(a, b, rel_tol=1e-12, abs_tol=1e-10) for a, b in
                      zip(points, (actual["estimate"], *actual["ci95"]), strict=True)),
                  f"independent cluster interval differs: {block}.{key}")


def bind_score(evidence, score_path):
    scored = read(score_path)
    check(evidence["accepted"] and sha(Path(__file__)) == evidence["verifier_sha256"]
          and evidence["clusters"] == scored["clusters"]
          and evidence["checks"]["pressure_pairs"] == scored["full_hand_pairs"]
          and {s: info["native_ledger_sha256"] for s, info in evidence["seeds"].items()} == scored["ledger_sha256"],
          "score uses a different population, ledger or verifier")
    compare_stats(evidence, scored)
    return {**evidence, "score_sha256": sha(score_path)}


def verify(args):
    freeze = read(ORIGINAL / "freeze.json")
    binding = freeze["binding"]
    check(sha(ORIGINAL / "verify.py") == binding["source_sha256"]["verify.py"], "frozen replay code changed")
    schedule_file = PREVIOUS / f"{args.phase}.json"
    schedule_sha = sha(schedule_file)
    schedule = read(schedule_file)
    count = len(schedule["stacks"])
    n = count if args.clusters is None else args.clusters
    check(schedule_sha == binding["schedules"][args.phase] and 0 < n <= count == binding["size"][args.phase],
          "wrong layout schedule or cluster count")
    check(args.seeds and len(set(args.seeds)) == len(args.seeds), "duplicate seed")
    scored_file = PREVIOUS / f"{args.phase}-score.json"
    old_result = read(ORIGINAL / "result.json")
    frozen_score = old_result["score_sha256"] if args.phase == "confirm" else freeze["dev"]["dev-score"]
    check(sha(scored_file) == frozen_score, "archived score changed")
    prior_hashes = read(scored_file)["raw_hashes"]
    if args.phase == "confirm":
        check(all(prior_hashes[k] == v for k, v in old_result["ledger_sha256"].items())
              and sha(PREVIOUS / "paired-evidence.zip") == old_result["archive"]["sha256"], "archived receipt changed")
    buckets = original.buckets_for(schedule["deck_seed"], min(n, LABEL_CLUSTERS),
                                   read(original.MODELS / "early-11.json"))
    totals = array("q", [0]) * (n * 16)
    checks, seeds = Counter(), {}
    for seed in args.seeds:
        seeds[str(seed)] = audit_seed(seed, n, args.runs, args.phase, schedule, prior_hashes,
                                     binding["models"]["exports"], buckets, totals, checks)
    stats = independent_statistics(totals, 8 * len(args.seeds))
    check(checks["pressure_pairs"] == n * len(args.seeds) * 8
          and checks["first_divergence_labels"] == min(n,LABEL_CLUSTERS) * len(args.seeds) * 8
          and checks["independent_mask_trajectories"] == min(n,HYBRID_CLUSTERS) * len(args.seeds) * 8 * 16,
          "incomplete verification population")
    return dict(accepted=True, phase=args.phase, full_formal_grid=(args.phase == "confirm" and
                n == count and set(args.seeds) == set(SEEDS)), clusters=n, seeds=seeds, checks=dict(checks),
                schedule_sha256=schedule_sha, original_score_sha256=frozen_score,
                score_sha256=None, verifier_sha256=sha(Path(__file__)), **stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("dev", "confirm"), default="confirm")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--runs", type=Path)
    mode.add_argument("--compare", type=Path, help="Earlier verifier receipt to bind to a completed score")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clusters", type=int)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--score", type=Path)
    args = parser.parse_args()
    if args.compare and not args.score:
        parser.error("--compare requires --score")
    result = read(args.compare) if args.compare else verify(args)
    if args.score:
        result = bind_score(result, args.score)
    publish(args.output, result)
    print(json.dumps(result["checks"]), flush=True)
