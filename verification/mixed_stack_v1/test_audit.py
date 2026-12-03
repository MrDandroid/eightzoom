import copy
import unittest

from . import audit


class MixedStackAudit(unittest.TestCase):
    def test_frozen_draws_and_tick_bounds(self):
        first = audit.random_case(0)
        self.assertEqual(first, audit.random_case(0))
        second = audit.random_case(1)
        self.assertNotEqual(first["stacks"],second["stacks"])
        self.assertEqual(sorted(first["deck"]),list(range(52)))
        self.assertTrue(all(10000<=x<=60000 for x in first["stacks"]))
        self.assertTrue(any(x%200 for x in first["stacks"]))

    def test_manual_short_allin_rights(self):
        a,b = list(audit.targeted_cases())[:2]
        x,y = audit.expected(a),audit.expected(b)
        # In both games UTG+1 opens to 60BB. Several short shoves do
        # not reopen betting until their cumulative increase reaches 58BB.
        for result,name,may_raise in ((x,"below_reopen",False),(y,"at_reopen",True)):
            decision = result["states"][8]
            self.assertEqual(decision["actor"],3)
            self.assertEqual(decision["bounds"] is not None,may_raise,name)

    def test_reject_corrupt_native_result(self):
        req = audit.random_case(8)
        expected = audit.expected(req)
        wrong = copy.deepcopy(expected)
        wrong["payout"][0] += 1
        with self.assertRaisesRegex(ValueError,"payout"):
            audit.compare(req,expected,wrong)

    def test_manually_verified_foldout_refund(self):
        case = next(c for c in audit.targeted_cases() if c["id"]=="preflop_uncalled")
        result = audit.expected(case)
        self.assertEqual(result["rake"],0)
        self.assertEqual(result["payout"],[-100,-200,-400,700,0,0,0,0])

    def test_four_separate_winners_sidepot_refund_and_cap(self):
        case = next(c for c in audit.targeted_cases() if c["id"]=="distinct_sidepot_winners")
        # Matched pot = 229338, refund to seat 3 = 14369. Four winners respectively
        # take post-rake layers up to 10000, 15731, 22000 and 45631.
        result = audit.expected(case)
        self.assertEqual(result["rake"],2000)
        self.assertEqual(result["payout"],[69303,23945,9071,31657,-45631,-15639,-43319,-31387])

    def test_belowcap_foldout_fee_on_matched_money_only(self):
        case = next(c for c in audit.targeted_cases() if c["id"]=="postflop_uncalled")
        result = audit.expected(case)
        self.assertEqual(result["rake"],65)
        self.assertEqual(result["payout"],[-100,835,-400,-400,0,0,0,0])


if __name__=="__main__":
    unittest.main()
