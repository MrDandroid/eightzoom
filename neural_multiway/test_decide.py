import copy
import unittest

from neural_multiway.decide import choose_action


def observation(legal=(0, 1), check=False):
    g = [0.] * 46
    g[17] = float(check)
    for action in legal:
        g[20 + action] = 1.
    if 1 in legal and not check:
        g[34] = .02
    return {"cards": [0.] * 208, "seats": [0.] * 176, "global": g, "history": []}


class DecisionAdapterTests(unittest.TestCase):
    def test_tick_roundtrip_uses_checkpoint_bb_and_chip_rule(self):
        o = observation((4,))
        o["global"][37] = .005 / 100
        a = choose_action(o, [[4, 1.]], {"bb": 200}, 7)
        self.assertEqual(a["action"], "RAISE_TO")
        self.assertEqual(a["amount_ticks"], 1)
        self.assertEqual(a["amount_bb"], .005)
        self.assertEqual(a["amount_chip"], .01)
        # The conversion reads checkpoint.bb, rather than a local 200 constant.
        self.assertEqual(choose_action(o, [[4, 1.]], {"bb": 400}, 7)["amount_ticks"], 2)

    def test_fold_check_call_raise_semantics(self):
        o = observation((0, 1, 3))
        o["global"][34], o["global"][36] = .02, 1.
        self.assertEqual(choose_action(o, [[0, 1.], [1, 0.], [3, 0.]], {"bb": 200}, 1)["action"], "FOLD")
        a = choose_action(o, [[0, 0.], [1, 1.], [3, 0.]], {"bb": 200}, 1)
        self.assertEqual((a["action"], a["amount_ticks"], a["amount_semantics"]), ("CALL", 400, "call_cost"))
        o["global"][17], o["global"][34] = 1., 0.
        self.assertEqual(choose_action(o, [[0, 0.], [1, 1.], [3, 0.]], {"bb": 200}, 1)["action"], "CHECK")
        self.assertEqual(choose_action(o, [[0, 0.], [1, 0.], [3, 1.]], {"bb": 200}, 1)["amount_semantics"], "total_street_raise_to")

    def test_seeded_mixed_policy_is_deterministic_and_samples_both(self):
        o = observation()
        a = [choose_action(o, [[0, .4], [1, .6]], {"bb": 200}, s)["legal_action_id"] for s in range(30)]
        b = [choose_action(o, [[0, .4], [1, .6]], {"bb": 200}, s)["legal_action_id"] for s in range(30)]
        self.assertEqual(a, b)
        self.assertEqual(set(a), {0, 1})

    def test_illegal_missing_duplicate_and_unnormalized_probabilities_abort(self):
        for policy in ([[2, 1.]], [[0, 1.]], [[0, .5], [0, .5]], [[0, .2], [1, .2]], [[0, float("nan")], [1, 1.]], [[0, -1.], [1, 2.]]):
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                choose_action(observation(), policy, {"bb": 200}, 1)

    def test_bad_mask_nonfinite_input_and_hidden_fields_abort(self):
        for mutation in (lambda o: o["global"].__setitem__(20, .5),
                         lambda o: o["global"].__setitem__(34, float("inf")),
                         lambda o: o.update(opponent_holes=[[1, 2]])):
            o = copy.deepcopy(observation())
            mutation(o)
            with self.assertRaises(ValueError):
                choose_action(o, [[0, .4], [1, .6]], {"bb": 200}, 1)


if __name__ == "__main__":
    unittest.main()
