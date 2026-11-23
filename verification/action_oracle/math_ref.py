"""Independent Hold'em terminal arithmetic. Chip amounts are integer ticks."""
import math
from fractions import Fraction
from functools import lru_cache
from itertools import chain


def _cards(values):
    cards = tuple(values)
    if (any(type(card) is not int or not 0 <= card < 52 for card in cards)
            or len(set(cards)) != len(cards)):
        raise ValueError("Cards must be distinct integers from 0 to 51")
    return cards


def _straight(mask):
    # Bit positions 2 through 14 are ranks. Copy ace to bit 1 for the wheel.
    mask |= (mask >> 13) & 2
    ends = mask & (mask << 1) & (mask << 2) & (mask << 3) & (mask << 4)
    return ends.bit_length() - 1 if ends else 0


@lru_cache(maxsize=65536)
def _strength(hand):
    counts = [0] * 15
    suits = [0] * 4
    for card in hand:
        rank, suit = divmod(card, 4)
        counts[rank + 2] += 1
        suits[suit] |= 1 << (rank + 2)
    ranks = [r for r in range(14, 1, -1) if counts[r]]
    flush = next((mask for mask in suits if mask.bit_count() >= 5), 0)
    if flush:
        run = _straight(flush)
        if run:
            return (8, run)
    quads = [r for r in ranks if counts[r] == 4]
    if quads:
        return (7, quads[0], next(r for r in ranks if r != quads[0]))
    triples = [r for r in ranks if counts[r] == 3]
    pairs = [r for r in ranks if counts[r] >= 2]
    if triples and len(pairs) >= 2:
        return (6, triples[0], next(r for r in pairs if r != triples[0]))
    if flush:
        return (5, *(r for r in ranks if flush & (1 << r)))[:6]
    run = _straight(suits[0] | suits[1] | suits[2] | suits[3])
    if run:
        return (4, run)
    if triples:
        kickers = [r for r in ranks if r != triples[0]]
        return (3, triples[0], *kickers[:2])
    if len(pairs) >= 2:
        return (2, *pairs[:2], next(r for r in ranks if r not in pairs[:2]))
    if pairs:
        kickers = [r for r in ranks if r != pairs[0]]
        return (1, pairs[0], *kickers[:3])
    return (0, *ranks[:5])


def rank7(cards):
    """Rank seven distinct cards, deuce=0..3, ace=48..51. Higher tuples win."""
    if len(cards) != 7:
        raise ValueError("rank7 requires seven cards")
    return rank_cards(cards)


def rank_cards(cards):
    """Best made hand from five to seven cards, category 0 (high) to 8 (SF)."""
    hand = _cards(cards)
    if not 5 <= len(hand) <= 7:
        raise ValueError("rank_cards requires five to seven cards")
    return _strength(tuple(sorted(hand)))


def settle(contributions, folded, holes, board, button, rake_bps=500,
           cap_ticks=1000, rake_preflop=False, flop_seen=True):
    """Settle 2–8 seats. Payouts exclude refunds. Utilities include both.

    A contested showdown requires live holes and a completed board. An unseen
    folded hand or an unrevealed hand won by folds may be given as an empty list.
    """
    n = len(contributions)
    if not 2 <= n <= 8 or len(folded) != n or len(holes) != n:
        raise ValueError("Seat arrays must have the same length from 2 to 8")
    if type(button) is not int or not 0 <= button < n:
        raise ValueError("Button must identify a seat")
    if any(type(x) is not int or x < 0 for x in contributions):
        raise ValueError("Contributions must be nonnegative integer ticks")
    if (type(rake_bps) is not int or not 0 <= rake_bps <= 10000
            or type(cap_ticks) is not int or cap_ticks < 0):
        raise ValueError("Invalid rake rate or cap")
    live = [s for s in range(n) if not folded[s]]
    if not live:
        raise ValueError("A terminal must have a surviving player")
    if len(board) > 5 or any(len(hand) not in (0, 2) for hand in holes):
        raise ValueError("Invalid board or hole-card count")
    _cards(chain(board, *holes))
    ranks = {}
    if len(live) > 1:
        if len(board) != 5 or any(len(holes[s]) != 2 for s in live):
            raise ValueError("Showdown requires five board cards and live hole pairs")
        ranks = {s: _strength(tuple(sorted((*board, *holes[s])))) for s in live}

    # Matching has a global ceiling: the second-largest original commitment.
    coverage = sorted(contributions)[-2]
    matched = [min(c, coverage) for c in contributions]
    refunds = [c - m for c, m in zip(contributions, matched)]
    total = sum(matched)
    rake = min(cap_ticks, total * rake_bps // 10000) if flop_seen or rake_preflop else 0
    payouts = [0] * n
    pots = []
    if total:
        # Each distinct live ceiling changes eligibility. The top surviving
        # group also receives any matched chips above all live ceilings.
        ceilings = sorted({matched[s] for s in live if matched[s]}) or [0]
        paid_gross = paid_fee = 0
        for i, ceiling in enumerate(ceilings):
            eligible = [s for s in live if matched[s] >= ceiling]
            gross_through = total if i == len(ceilings)-1 else sum(min(m, ceiling) for m in matched)
            fee_through = gross_through * rake // total
            gross = gross_through - paid_gross
            fee = fee_through - paid_fee
            best = max(ranks.get(s, ()) for s in eligible)
            winners = sorted((s for s in eligible if ranks.get(s, ()) == best),
                             key=lambda s: (s - button - 1) % n)
            share, odd = divmod(gross - fee, len(winners))
            for k, seat in enumerate(winners):
                payouts[seat] += share + int(k < odd)
            pots.append({"gross": gross, "rake": fee, "eligible": eligible, "winners": winners})
            paid_gross, paid_fee = gross_through, fee_through
    utilities = [p + r - c for p, r, c in zip(payouts, refunds, contributions)]
    return {"utilities": utilities, "rake": rake, "refunds": refunds, "payouts": payouts, "pots": pots}


def joint_worlds(ranges, known_cards):
    """Condition the product of finite seat ranges on all card removals.

    Return dictionaries with ordered seat 'holes' and a normalized 'weight'.
    Duplicate unordered pairs within one range add their masses.
    """
    known = set(_cards(known_cards))
    choices = []
    for seat_range in ranges:
        masses = {}
        for item in seat_range:
            pair = tuple(sorted(_cards(item["cards"])))
            w = item["weight"]
            if len(pair) != 2 or not math.isfinite(w) or w < 0:
                raise ValueError("Each entry needs two cards and finite nonnegative mass")
            if w and known.isdisjoint(pair):
                masses[pair] = masses.get(pair, 0) + Fraction(w)
        choices.append(masses)

    worlds = []
    def visit(holes, used, mass):
        if len(holes) == len(choices):
            worlds.append((holes, mass))
            return
        for pair, w in choices[len(holes)].items():
            if used.isdisjoint(pair):
                visit(holes + (pair,), used.union(pair), mass * w)
    visit((), known, Fraction(1))
    total = sum(w for _, w in worlds)
    if not total:
        raise ValueError("No compatible joint world has positive mass")
    return [{"holes": [list(pair) for pair in holes], "weight": float(w / total)}
            for holes, w in worlds]
