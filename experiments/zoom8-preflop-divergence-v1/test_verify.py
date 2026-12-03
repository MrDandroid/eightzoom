import copy
import unittest

from protocol import HERE, read
from verify import POSITIONS, Preflop, action_draw, deal_classes, scramble, verify_fork, GOLDEN, MASK


class PublicReplayTests(unittest.TestCase):
    config = read(HERE / "freeze.json")["config"]

    def take(self, state, action):
        entry = dict(seat=state.actor, index=state.menu().index(action), action=action,
                     to_call_ticks=state.current - state.paid[state.actor])
        state.advance(entry)
        return entry

    def test_straddle_and_different_raises(self):
        state = Preflop(self.config)
        self.assertEqual(("unopened", 3, 700), (state.group(), state.actor, sum(state.paid)))
        self.assertEqual(["fold", "call", "raise_to_800", "raise_to_1200", "raise_to_40000"], state.menu())
        self.take(state, "fold")
        self.take(state, "call")
        self.assertEqual(state.group(), "limped")
        self.take(state, "raise_to_1200")
        self.assertEqual(state.group(), "single_raise")
        self.assertEqual(state.menu()[2], "raise_to_2950")
        self.take(state, "raise_to_2950")
        self.assertEqual(state.group(), "reraised")

    def test_straddle_gets_free_option(self):
        state = Preflop(self.config)
        for _ in range(7):
            self.take(state, "call")
        self.assertEqual((2, "limped", 7), (state.actor, state.group(), state.calls))
        self.assertEqual(["check", "raise_to_800", "raise_to_1200", "raise_to_40000"], state.menu())
        self.take(state, "check")
        self.assertIsNone(state.actor)
        self.assertEqual(state.calls, 7)

    def test_incorrect_amount_or_out_of_turn_is_rejected(self):
        for seat, action in ((3, "raise_to_801"), (4, "raise_to_800")):
            with self.assertRaises(ValueError):
                Preflop(self.config).advance(dict(seat=seat, index=2, action=action, to_call_ticks=400))

    def test_fork_checks_prior_hero_probabilities_and_amount(self):
        seed, cluster, field, hero = 17, 5, 1, 3
        state = Preflop(self.config)
        history = [self.take(state, "call"), self.take(state, "raise_to_1200")]
        history.extend(self.take(state, "fold") for _ in range(6))
        earlier = [0, 1, 0, 0, 0]
        first, second, bucket = deal_classes(seed, cluster)[hero]
        menu = state.menu()
        a = [1, 0, 0, 0, 0]
        b = [0, 1, 0, 0, 0]
        fork = dict(position=POSITIONS[hero], hero_hole=[first, second], history=history,
                    prior_hero=[dict(step=0, u=action_draw(seed, cluster, field, hero, 0),
                                     early_probs=earlier, late_probs=earlier, early_index=1, late_index=1)],
                    early_probs=a, late_probs=b, early_index=0, late_index=1, early_action="fold", late_action="call",
                    early_paid_ticks=0, late_paid_ticks=800, forced_straddle_ticks=400, hero_contributed_ticks=400,
                    stack_ticks=39600, to_call_ticks=800, pot_ticks=2300, current_bet_ticks=1200,
                    min_raise_to_ticks=2000, max_raise_to_ticks=40000, menu=menu, hist_key=state.hist,
                    preflop_bucket=bucket, infoset_key=scramble(state.hist ^ (((bucket+1)*GOLDEN)&MASK))|1,
                    u=action_draw(seed, cluster, field, hero, 1))
        def verify(sample):
            verify_fork(sample, "single_raise", hero, field, cluster, seed, self.config)
        verify(fork)
        for key, bad in (("hero_contributed_ticks", 800), ("late_paid_ticks", 900), ("early_index", 1),
                         ("prior_hero", []), ("hist_key", 1234), ("u", 0.0), ("hero_hole", [0,0])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify(dict(fork, **{key:bad}))
        modified = copy.deepcopy(fork)
        modified["prior_hero"][0]["early_probs"] = a
        with self.assertRaises(ValueError):
            verify(modified)


if __name__ == "__main__":
    unittest.main()
