"""Independent, integer-tick terminal fixtures and five-card cross-check."""
import itertools
import random
import unittest
from collections import Counter

from verification.action_oracle.math_ref import joint_worlds, rank7, rank_cards, settle


def cards(s):
    return ["23456789TJQKA".index(r) * 4 + "cdhs".index(t) for r, t in s.split()]


def five(hand):
    values = [c // 4 + 2 for c in hand]
    groups = sorted(((n, r) for r, n in Counter(values).items()), reverse=True)
    ranks = tuple(r for n, r in groups)
    counts = tuple(n for n, r in groups)
    flush = len({c % 4 for c in hand}) == 1
    run = ranks[0] if counts == (1,) * 5 and ranks[0] - ranks[-1] == 4 else 0
    if ranks == (14, 5, 4, 3, 2):
        run = 5
    if run and flush:
        return (8, run)
    if counts[0] == 4:
        return (7,) + ranks
    if counts[:2] == (3, 2):
        return (6,) + ranks
    if flush:
        return (5,) + ranks
    if run:
        return (4, run)
    category = {(3, 1, 1): 3, (2, 2, 1): 2, (2, 1, 1, 1): 1}.get(counts, 0)
    return (category,) + ranks


class MathReference(unittest.TestCase):
    def test_current_made_hand(self):
        hand = cards("Ad 6c 5h 4d 3c 2h Kh")
        for size in (5, 6, 7):
            self.assertEqual(rank_cards(hand[:size]),
                             max(map(five, itertools.combinations(hand[:size], 5))))
        with self.assertRaises(ValueError):
            rank_cards(hand[:4])

    def test_rank7(self):
        for raw, expected in [
            ("Ac 2d 3c 4s 5h Jc 2s", (4, 5)),
            ("9d Td Jd Qd Kd As Ah", (8, 13)),
            ("Ac Kc Qc Jc 8c 6c 2d", (5, 14, 13, 12, 11, 8)),
            ("Ah Ad As 8h 8d 8s 6c", (6, 14, 8)),
        ]:
            self.assertEqual(rank7(cards(raw)), expected)
        rng = random.Random(31415)
        for _ in range(1000):
            hand = rng.sample(range(52), 7)
            self.assertEqual(rank7(hand), max(map(five, itertools.combinations(hand, 5))))

    def test_dead_money_and_odd_chip(self):
        h = [cards("2c 3h"), cards("4s 5d"), []]
        r = settle([3, 3, 1], [False, False, True], h,
                   cards("Ac Kc Qc Jc Tc"), 0, rake_bps=0)
        self.assertEqual(r["payouts"], [3, 4, 0])
        self.assertEqual(len(r["pots"]), 1)

    def test_matched_dead_tail(self):
        h = [cards("2c 3h"), cards("4s 5d"), [], []]
        r = settle([2, 2, 5, 8], [False, False, True, True], h,
                   cards("Ac Kc Qc Jc Tc"), 0, rake_bps=0)
        self.assertEqual(r["payouts"], [7, 7, 0, 0])
        self.assertEqual(r["refunds"], [0, 0, 0, 3])

    def test_sidepots_cumulative_rake_and_refund(self):
        h = [cards("Ac Ah"), cards("Kc Kh"), cards("Qc Qh")]
        r = settle([11, 26, 31], [False]*3, h, cards("2c 3h 7s 8d 9d"), 2,
                   rake_bps=2000, cap_ticks=10)
        # 33/63 of the capped 10-tick fee rounds down to 5 in the main pot.
        self.assertEqual(r["rake"], 10)
        self.assertEqual(r["payouts"], [28, 25, 0])
        self.assertEqual(r["refunds"], [0, 0, 5])
        self.assertEqual(r["utilities"], [17, -1, -26])

    def test_single_survivor_and_noflop(self):
        for folded, payouts in [([True, False], [0, 40000]), ([False, True], [40000, 0])]:
            r = settle([20101, 20000], folded, [[], []], [], 0, flop_seen=False)
            self.assertEqual(r["refunds"], [101, 0])
            self.assertEqual(r["payouts"], payouts)
            self.assertEqual(r["rake"], 0)
            self.assertEqual(sum(r["utilities"]), 0)
        r = settle([20101, 20000], [False, True], [[], []], [], 0,
                   flop_seen=False, rake_preflop=True)
        self.assertEqual(r["rake"], 1000)

    def test_one_joint_normalizer(self):
        def entry(a, b, w):
            return {"cards": [a, b], "weight": w}
        ranges = [[entry(0,1,2), entry(2,3,1), entry(20,9,50)],
                  [entry(0,4,3), entry(6,7,1)]]
        worlds = joint_worlds(ranges, [20])
        got = {tuple(map(tuple, w["holes"])): w["weight"] for w in worlds}
        self.assertEqual(got, {((0,1),(6,7)): 2/6, ((2,3),(0,4)): 3/6,
                               ((2,3),(6,7)): 1/6})
        with self.assertRaises(ValueError):
            joint_worlds([[entry(0,1,2)], [entry(0,2,3)]], [])

    def test_eight_seat_board_tie(self):
        r = settle([10]*8, [False]*8, [[i,i+1] for i in range(0,16,2)],
                   cards("Ac Kc Qc Jc Tc"), 5)
        self.assertEqual(r["rake"], 4)
        self.assertEqual(r["payouts"], [10,10,9,9,9,9,10,10])
