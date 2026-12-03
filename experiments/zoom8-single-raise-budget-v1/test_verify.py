import unittest

from protocol import HERE, read
from verify import budget_pick, check_golden, prior, verify_lane


class BudgetReplayTests(unittest.TestCase):
    rules = read(HERE/"freeze.json")

    def setup_fork(self):
        state = prior.Preflop(self.rules["config"])
        cards = [(0,9,0)]*8
        cards[3] = (8,20,0)
        move = budget_pick(state, cards)
        self.assertEqual(move, "raise_to_800")
        entry = dict(seat=3, action=move, index=state.menu().index(move), to_call_ticks=400)
        state.advance(entry)
        fork = dict(history=[entry], to_call_ticks=800, late_index=state.menu().index("raise_to_40000"),
                    late_action="raise_to_40000")
        state.advance(dict(seat=4, to_call_ticks=800, index=fork["late_index"], action=fork["late_action"]))
        return state, cards, fork

    def lane(self, state, cards):
        records = []
        while state.actor is not None:
            seat = state.actor
            before = state.paid[seat]
            action = budget_pick(state, cards)
            step = dict(seat=seat, to_call_ticks=state.current-before, index=state.menu().index(action), action=action)
            state.advance(step)
            records.append(dict(step, paid_ticks=state.paid[seat]-before))
        return dict(preflop_after_fork=records, terminal_live=8-len(state.folded),
                    hero_committed_ticks=state.paid[4], hero_folded=False, last_action_street=0)

    def test_budget_model_charges_total_spend_and_half_for_raises(self):
        state = prior.Preflop(self.rules["config"])
        for cards, expected in [((0,9,0), "call"), ((0,8,0), "raise_to_800"),
                                ((0,1,0), "raise_to_1200"), ((48,49,0), "raise_to_1200")]:
            self.assertEqual(budget_pick(state, [cards]*8), expected)

    def test_foldout_and_rejected_response(self):
        state, cards, fork = self.setup_fork()
        lane = self.lane(state, cards)
        self.assertEqual(verify_lane(self.rules, fork, "late", lane, cards, 4, 1500, 0, None), 7)
        with self.assertRaisesRegex(ValueError, "wrong foldout"):
            verify_lane(self.rules, fork, "late", lane, cards, 4, 1501, 0, None)
        lane["preflop_after_fork"][0]["action"] = "call"
        with self.assertRaisesRegex(ValueError, "deviates from budget"):
            verify_lane(self.rules, fork, "late", lane, cards, 4, 1500, 0, None)

    def test_allin_showdown_can_have_its_last_action_preflop(self):
        state, cards, fork = self.setup_fork()
        cards[5] = (48,49,0)
        lane = self.lane(state,cards)
        self.assertEqual(lane["terminal_live"], 2)
        board = (4,12,20,28,36)
        self.assertEqual(verify_lane(self.rules, fork, "late", lane, cards, 4, -40000, 2000, board), 7)
        with self.assertRaisesRegex(ValueError, "showdown payoff"):
            verify_lane(self.rules, fork, "late", lane, cards, 4, 100, 2000, board)
        with self.assertRaisesRegex(ValueError, "runout rake"):
            verify_lane(self.rules, fork, "late", lane, cards, 4, -40000, 0, board)
        lane["preflop_after_fork"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete preflop"):
            verify_lane(self.rules, fork, "late", lane, cards, 4, -40000, 2000, board)

    def test_golden_unselected_uses_original_late_not_original_counterfactual(self):
        old = dict(hero=4, group="unopened", divergence={}, late_ticks=100, late_rake_ticks=0,
                   early_ticks=-900, early_rake_ticks=40)
        current = dict(old, early_ticks=100, early_rake_ticks=0, applied=False)
        check_golden(current, old)
        with self.assertRaisesRegex(ValueError, "switched lane"):
            check_golden(dict(current, early_ticks=-900), old)
        old["group"] = current["group"] = "single_raise"
        check_golden(dict(current, applied=True, early_ticks=-900, early_rake_ticks=40), old)


if __name__ == "__main__":
    unittest.main()
