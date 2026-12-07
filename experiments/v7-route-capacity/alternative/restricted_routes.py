"""Combinatorial certificate for distinct abstract decision prefixes, with one real seed-11 root.

No deal enumeration, model reads or training. Chip amounts here are only upper bounds.
Every represented whole prefix is legal for the selected root.
"""
from functools import cache
from math import comb
import json
import sys
import random


MASK = (1 << 64) - 1


def mix(x):
    x = (x + 0x9E3779B97F4A7C15) & MASK
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & MASK
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB & MASK
    return x ^ (x >> 31)


def root(iteration):
    domain = mix(11 ^ 0x845137E9712AE035) ^ mix(iteration ^ 0x32C3D013398EE726)
    result = []
    for seat in range(8):
        stream = domain ^ mix(seat ^ 0xC02DC5457AFE2219)
        x = mix(stream)
        while x < (1 << 64) % 50001:
            stream = (stream + 0x9E3779B97F4A7C15) & MASK
            x = mix(stream)
        result.append(10000 + x % 50001)
    return result


def ceil100(x):
    return (x + 99) // 100 * 100


def options(pre, depth, highest, called_bound, extended):
    if pre and depth >= 3:
        return []
    if pre and depth == 0:
        percentages = [75, 100, 150] if extended else []
    elif depth == 0:
        percentages = [33, 50, 75, 120]
    else:
        percentages = [50, 100, 150] if pre and depth == 1 and extended else [50, 100]
    values = [(p, highest + (called_bound * p + 50) // 100) for p in percentages]
    return ([(1, 800)] if pre and depth == 0 else []) + values


def count(limit, extended=False):
    @cache
    def play(street, players, starting_pot, committed):
        # No further wager. Preflop the final straddler remains and checks;
        # the other seats can fold or pay. On later streets all check.
        total = 0
        pre = street == 0
        opening = 400 if pre else 0
        if street < 3:
            if pre:
                for survivors in range(2, players + 1):
                    total += comb(players - 1, survivors - 1) * play(
                        street + 1, survivors, ceil100(starting_pot + survivors * opening + 700),
                        committed + opening)
            else:
                total = play(street + 1, players, starting_pot, committed)

        @cache
        def raise_lines(depth, highest, live, dead):
            # Actor is fixed. Those who fold before this actor may have left
            # contributions within the street, bounded by 'dead'.
            # After a last wager and 0..live-2 responses, another actor always
            # remains. Both actions at each prior response are available. Count
            # distinct decision prefixes, including the endpoint before first
            # response. Last wager may always be an all-in.
            pending_prefixes = 2 ** (live - 1) - 1
            subtotal = pending_prefixes if street == 3 else 0
            called_bound = starting_pot + dead + live * highest
            for _, raised in options(pre, depth, highest, called_bound, extended):
                if raised + committed >= limit:
                    continue
                # The last raiser survives. Other seats independently fold or
                # call after the last raise. On the river count pending decisions.
                if street == 3:
                    subtotal += pending_prefixes
                else:
                    for survivors in range(2, live + 1):
                        multiplicity = comb(live - 1, survivors - 1)
                        pot_bound = starting_pot + dead + survivors * raised + (live - survivors) * highest
                        subtotal += multiplicity * play(street + 1, survivors,
                                                       ceil100(pot_bound), ceil100(committed + raised))
                # m is number of seats folding before the next raiser. Summing
                # all eligible raiser positions gives C(live-1,m+1).
                for m in range(live - 1):
                    subtotal += comb(live - 1, m + 1) * raise_lines(
                        depth + 1, raised, live - m, dead + m * highest)
            return subtotal

        if pre:
            for m in range(players - 1):
                total += comb(players, m + 1) * raise_lines(0, opening, players - m, m * opening)
        else:
            total += players * raise_lines(0, opening, players, 0)
        return total

    return play(0, 8, 0, 0)


def one_trace(rng, limit):
    # 0 = fold, -1 = check/call, -2 = final shove, 1 = native minimum,
    # otherwise the unclipped percentage in the production menu.
    history = []
    live, pot, committed = 8, 0, 0
    for street in range(4):
        pre, highest, dead = street == 0, 400 if street == 0 else 0, 0
        if street < 3 and rng.randrange(4) == 0:
            actions = [rng.choice([-1, -1, 0]) if pre and pos < live - 1 else -1
                       for pos in range(live)]
            live -= actions.count(0)
            if live < 2:
                return
            history += [[street, a] for a in actions]
            if pre:
                pot = ceil100(live * highest + 700)
                committed = highest
            continue
        skips = rng.randrange(live)
        before = [rng.choice([-1, 0]) if pre else -1 for _ in range(skips)]
        live -= before.count(0)
        if live < 2:
            return
        history += [[street, a] for a in before]
        dead = before.count(0) * highest
        depth = 0
        while True:
            allowed = [(p, raised) for p, raised in options(
                pre, depth, highest, pot + dead + live * highest, True)
                       if raised + committed < limit]
            if street == 3:
                allowed.append((-2, None))
            if not allowed:
                return
            role, raised = rng.choice(allowed)
            history.append([street, role])
            if street == 3 and (role == -2 or rng.randrange(2) == 0):
                history += [[street, rng.choice([0, -1])] for _ in range(rng.randrange(live - 1))]
                return history
            if rng.random() < .48 and (not pre or depth < 2):
                intermediate = [rng.choice([-1, 0]) for _ in range(rng.randrange(live - 1))]
                history += [[street, a] for a in intermediate]
                dead += highest * intermediate.count(0)
                live -= intermediate.count(0)
                highest = raised
                depth += 1
                continue
            if street == 3:
                return history
            responses = [rng.choice([-1, -1, 0]) for _ in range(live - 1)]
            removed = responses.count(0)
            live -= removed
            if live < 2:
                return
            history += [[street, a] for a in responses]
            pot = ceil100(pot + dead + live * raised + removed * highest)
            committed = ceil100(committed + raised)
            break


if __name__ == "__main__":
    real_iteration = 563851
    stacks = root(real_iteration)
    if len(sys.argv) > 1 and sys.argv[1] == "witness":
        rng = random.Random(14571)
        output = []
        while len(output) < 4096:
            trace = one_trace(rng, min(stacks))
            if trace:
                output.append(trace)
        print(json.dumps(output, separators=(",", ":")))
    else:
        print(json.dumps(dict(iteration=real_iteration, stacks=stacks, minimum=min(stacks),
                              conservative_prefixes=count(min(stacks)),
                              extended_prefixes=count(min(stacks), extended=True)), indent=2))
