"""Independently verify the one-raise intervention, opponent responses, and historical parity."""
import argparse
import importlib.util
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import stdev

from protocol import PREVIOUS, publish, read, sha


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prior = load_module("prior_fork_verify", PREVIOUS / "verify.py")
oracle = load_module("terminal_math", PREVIOUS.parents[1]/"verification/action_oracle/math_ref.py")
check = prior.check
SEALED = "79a7ff6438d9a8b72fba63ae2b8486c7fc0514b5e205c09afe0a0c895a701bdc"
FIELD = 1
GROUP = "single_raise"
PARITY_CLUSTERS = 16


def old_reference(f):
    """Recompute the original conditional-group estimate and retain all lanes on 16 golden deals."""
    spec = f["baseline"]
    check(sha(spec["raw_file"]) == spec["raw_sha256"], "old diagnostic raw changed")
    n = spec["clusters"]
    deltas = [None] * n
    events = hands = 0
    example = {}
    with Path(spec["raw_file"]).open("rb") as stream:
        header = json.loads(next(stream))
        check(header["deck_seed"] == spec["deck_seed"] and header["clusters"] == n, "wrong old deck")
        for line in stream:
            r = json.loads(line)
            if r["type"] != "cluster" or r["field"] != FIELD:
                continue
            c = r["cluster"]
            check(0 <= c < n and deltas[c] is None, "bad old cluster")
            check(sorted(h["hero"] for h in r["hands"]) == list(range(8)), "incomplete old rotations")
            delta = 0
            for h in r["hands"]:
                hands += 1
                if h["group"] == GROUP:
                    events += 1
                    delta += h["late_ticks"] - h["early_ticks"]
                if c < PARITY_CLUSTERS:
                    example[c,h["hero"]] = h
            deltas[c] = delta
    stat = spec["statistic"]
    check(all(d is not None for d in deltas) and hands == n*8 == stat["hands"] and
          events == stat["forks"], "old sample/denominator differs")
    scale = 100 / (8*f["config"]["game"]["bb"])
    mean = sum(deltas)*scale/n
    half = 1.96*stdev(deltas)*scale/math.sqrt(n)
    for actual, expected in zip((mean, mean-half, mean+half), (stat["bb100"], *stat["ci95"]), strict=True):
        check(abs(actual-expected) < 1e-9, "old paired estimate or interval did not reproduce")
    return example, dict(hands=hands, forks=events, signed_ticks=sum(deltas), bb100=mean, ci95=[mean-half,mean+half])


def check_golden(current, old):
    applied = old["group"] == GROUP
    for name in ("hero", "late_ticks", "late_rake_ticks", "group", "divergence"):
        check(current[name] == old[name], f"golden {name} mismatch")
    check(current["applied"] is applied, "golden treatment mismatch")
    for suffix in ("ticks", "rake_ticks"):
        key = ("early_" if applied else "late_") + suffix
        check(current["early_"+suffix] == old[key], f"golden switched lane differs in {suffix}")


def budget_pick(state, cards):
    """The frozen opponent's deterministic preflop policy depends on its own two private cards."""
    a, b, _ = cards[state.actor]
    r, s = a//4, b//4
    if r == s and r >= 8:
        bb = 200
    elif r == s or min(r, s) >= 10:
        bb = 24
    elif a%4 == b%4:
        bb = 8
    else:
        bb = 4
    committed = state.paid[state.actor]
    price = state.current - committed
    remaining = max(0, bb*state.bb - committed)
    if price > remaining:
        return "fold"
    for move in reversed(state.menu()):
        if move.startswith("raise_to_") and int(move[9:]) - committed <= remaining // 2:
            return move
    return "check" if price == 0 else "call"


@lru_cache(maxsize=64)
def board_for_terminal(seed, cluster):
    """Reconstruct the five runout cards for postmortem showdown verification only."""
    cards = list(range(52))
    start = prior.mix(seed ^ prior.mix(cluster))
    a, b, c, d = (prior.mix(start+i*prior.GOLDEN) for i in range(4))
    for end in range(51, 0, -1):
        value = (prior.rotate((a+d) & prior.MASK, 23)+a) & prior.MASK
        j = ((value >> 32)*(end+1)) >> 32
        cards[end], cards[j] = cards[j], cards[end]
        c, d = c ^ a, d ^ b
        a, b, c, d = a ^ d, b ^ c, c ^ ((b << 17) & prior.MASK), prior.rotate(d, 45)
    check([(a,b) for a,b,_ in prior.deal_classes(seed, cluster)] == list(zip(cards[:16:2],cards[1:16:2])),
          "runout deal differs from Hero observations")
    return tuple(cards[16:21])


def verify_lane(f, fork, arm, lane, cards, hero, net, rake, board):
    state = prior.Preflop(f["config"])
    for entry in fork["history"]:
        state.advance(entry)
    state.advance(dict(seat=hero, to_call_ticks=fork["to_call_ticks"],
                       index=fork[arm+"_index"], action=fork[arm+"_action"]))
    opponents = 0
    for entry in lane["preflop_after_fork"]:
        seat = state.actor
        check(seat is not None, "action after preflop closure")
        before = state.paid[seat]
        if seat != hero:
            check(entry["action"] == budget_pick(state, cards), "opponent deviates from budget policy")
            opponents += 1
        state.advance(entry)
        check(state.paid[seat]-before == entry["paid_ticks"], "continuation incremental cost differs")
    check(state.actor is None, "incomplete preflop continuation")
    committed = lane["hero_committed_ticks"]
    live = lane["terminal_live"]
    folded = lane["hero_folded"]
    last = lane["last_action_street"]
    pre_live = len(state.stacks) - len(state.folded)
    check(type(last) is int and 0 <= last <= 3 and type(folded) is bool, "bad terminal metadata")
    check(type(committed) is int and state.paid[hero] <= committed <= state.stacks[hero],
          "terminal contribution outside bounds")
    check(type(live) is int and 1 <= live <= pre_live, "wrong terminal survivor count")
    if hero in state.folded:
        check(folded and committed == state.paid[hero], "Hero became active after folding")
    if folded:
        check(net == -committed, "folded Hero net differs from total investment")
    check(net >= -committed, "Hero lost more than total investment")
    remains = sum(p not in state.folded and v < state.stacks[p] for p,v in enumerate(state.paid))
    check((last == 0) == (pre_live == 1 or remains <= 1), "wrong street of last action")
    if last == 0:
        check(live == pre_live and folded == (hero in state.folded) and committed == state.paid[hero],
              "preflop terminal metadata differs")
        if live == 1:
            check(rake == 0 and net == (-committed if folded else sum(state.paid)-committed),
                  "wrong foldout net or rake")
        else:
            game = f["config"]["game"]
            folded = [p in state.folded for p in range(8)]
            holes = [() if folded[p] else cards[p][:2] for p in range(8)]
            resolved = oracle.settle(state.paid, folded, holes, board, 7, game["rake_bps"], game["cap_bb"]*game["bb"])
            check(rake == resolved["rake"], "wrong preflop all-in runout rake")
            check(net == resolved["utilities"][hero], "wrong preflop all-in showdown payoff")
    return opponents


def verify_table(f, filename, phase, files, examples=None):
    parity = phase == "parity"
    schedule = f["baseline"] if parity else f
    seed = schedule["deck_seed"]
    n = PARITY_CLUSTERS if parity else schedule["clusters"]
    groups = Counter()
    matched = opponents = 0
    preflop_terminals = 0
    seen = set()
    summary = None
    stacks = f["config"]["game"]["stacks"]
    max_rake = f["config"]["game"]["bb"] * f["config"]["game"]["cap_bb"]
    with Path(filename).open("rb") as stream:
        p = json.loads(next(stream))
        expected = dict(type="protocol", version=f["version"], clusters=n, deck_seed=seed, phase=phase,
                        fields=[f["fields"][FIELD]], field_index=FIELD, hero_rotations=8, selected_group=GROUP,
                        game=f["config"]["game"], sizing=f["config"]["sizing"], consumed_sha256=files)
        for arm in ("early", "late"):
            expected[arm+"_manifest"] = f["models"][arm]["manifest"]
        for name, value in expected.items():
            check(p[name] == value, f"wrong {phase} header {name}")
        for line in stream:
            row = json.loads(line)
            check(summary is None, "unexpected rows after summary")
            if row["type"] == "summary":
                summary = row
                continue
            cluster = row["cluster"]
            check(row["type"] == "cluster" and type(row["field"]) is int and row["field"] == FIELD
                  and type(cluster) is int and 0 <= cluster < n and cluster not in seen, "bad cluster identity")
            seen.add(cluster)
            check(sorted(h["hero"] for h in row["hands"]) == list(range(8)), "incomplete rotations")
            for h in row["hands"]:
                hero, group, fork = h["hero"], h["group"], h["divergence"]
                applied = group == GROUP
                check(type(hero) is int and ((fork is None) == (group is None)) and
                      h["applied"] is applied, "wrong treatment")
                for arm in ("early", "late"):
                    v, rake = h[arm+"_ticks"], h[arm+"_rake_ticks"]
                    check(type(v) is int and -stacks[hero] <= v <= sum(stacks)-stacks[hero]
                          and type(rake) is int and 0 <= rake <= max_rake, "terminal return/rake bounds")
                if not applied:
                    check(h["early_ticks"] == h["late_ticks"] and h["early_rake_ticks"] == h["late_rake_ticks"]
                          and h["early_lane"] is None and h["late_lane"] is None, "non-target lanes differ")
                if parity:
                    check_golden(h, examples[cluster,hero])
                    matched += 1
                if group is None:
                    continue
                try:
                    check(group in f["groups"], "unknown first-divergence category")
                    prior.verify_fork(fork, group, hero, FIELD, cluster, seed, f["config"])
                    if fork["late_action"] == "fold":
                        check(h["late_ticks"] == -fork["hero_contributed_ticks"], "incorrect late fold")
                    if applied:
                        cards = prior.deal_classes(seed, cluster)
                        state = prior.Preflop(f["config"])
                        for entry in fork["history"]:
                            if state.actor != hero:
                                check(entry["action"] == budget_pick(state, cards), "wrong shared opponent choice")
                                opponents += 1
                            state.advance(entry)
                        for arm in ("early", "late"):
                            lane = h[arm+"_lane"]
                            needs_board = lane["last_action_street"] == 0 and lane["terminal_live"] > 1
                            board = board_for_terminal(seed, cluster) if needs_board else None
                            opponents += verify_lane(f, fork, arm, lane, cards, hero,
                                                     h[arm+"_ticks"], h[arm+"_rake_ticks"], board)
                            preflop_terminals += lane["last_action_street"] == 0
                except (ValueError, KeyError, TypeError) as error:
                    raise ValueError(f"{phase} cluster={cluster} Hero={hero}: {error}") from error
                groups[group] += 1
    check(len(seen) == n and summary is not None, "incomplete data")
    expected = dict(clusters=n, fields=1, hands=n*8, applied=groups[GROUP], divergences=sum(groups.values()),
                    illegal_count=0, conservation_failures=0)
    check(all(summary[k] == v for k,v in expected.items()), "native and independent totals differ")
    return dict(phase=phase, raw_sha256=sha(filename), clusters=n, deck_seed=seed, full_hands=n*8,
                groups={g:groups[g] for g in f["groups"]}, applied=groups[GROUP], field_index=FIELD,
                selected_group=GROUP, native_summary=summary, historical_golden_hands_matched=matched,
                independently_settled_preflop_terminal_branches=preflop_terminals,
                independently_checked_opponent_preflop_actions_at_treated_hands=opponents)


def verify(freeze, fresh, integrity, golden):
    check(sha(freeze) == SEALED, "unrecognized freeze")
    f = read(freeze)
    files = prior.expected_files(f)
    final = read(integrity)
    check(final["unchanged_after_evaluation"] is True and final["consumed_sha256"] == files,
          "wrong checksummed model inputs or final integrity")
    examples, old = old_reference(f)
    parity = verify_table(f, golden, "parity", files, examples)
    result = verify_table(f, fresh, "fresh", files)
    result.update(freeze_sha256=SEALED, model_inputs=len(files), integrity_sha256=sha(integrity),
                  parity=parity, baseline_reconstructed=old)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("freeze","fresh","integrity","receipt"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--golden", required=True, type=Path)
    args = cli.parse_args()
    result = verify(args.freeze, args.fresh, args.integrity, args.golden)
    publish(args.receipt, result)
    print(f"Verified {result['full_hands']} hand rotations and {result['parity']['full_hands']} golden hands.")
