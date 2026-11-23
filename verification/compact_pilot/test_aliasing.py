"""Independent compact aliasing checks (no learned evaluator)."""
import unittest

from verification.compact_pilot.aliasing import (
    MenuMismatchError, aliasing_loss, audit_probes, fixed_range_worlds, _gate, SERIOUS_CRITERION,
)
from verification.action_oracle.state_ref import State


def probe(identity, key_a="a", key_b="b", deck=None):
    state = State(deck or list(range(52)), 0, [20000] * 8)
    return {"id": identity, "cluster": "natural", "key_a": key_a, "key_b": key_b,
            "actor": state.actor, "street": state.street, "menu": state.menu(),
            "evaluation_only": {"deck52": state.deck, "button": 0,
                                "stacks8": [20000] * 8, "actions": []}}


class AliasingTests(unittest.TestCase):
    def test_weighted_max_is_after_averaging_shared_action_values(self):
        result = aliasing_loss([{"call": 4., "fold": 0.}, {"call": 0., "fold": 4.}], [.25, .75], {"call": .5, "fold": .5})
        self.assertAlmostEqual(result["state_aware_value_bb"], 4.)
        self.assertAlmostEqual(result["shared_action_value_bb"], 3.)
        self.assertAlmostEqual(result["aliasing_loss_bb"], 1.)
        self.assertAlmostEqual(result["mixture_loss_bb"], 2.)
        self.assertTrue(result["best_action_disagreement"])

    def test_same_key_incompatible_semantic_ids_hard_fails(self):
        one, two = probe("one"), probe("two")
        two["menu"] = [dict(a, kind="call") if a["kind"] == "raise" else a for a in two["menu"]]
        with self.assertRaises(MenuMismatchError):
            audit_probes({"probes": [one, two]}, evaluate=False)

    def test_hidden_world_and_global_suit_renaming_are_one_real_state(self):
        one = probe("one")
        hidden = list(range(52)); hidden[0], hidden[22] = hidden[22], hidden[0]
        rename = [c // 4 * 4 + (c % 4 + 1) % 4 for c in range(52)]
        result = audit_probes({"probes": [one, probe("hidden", deck=hidden), probe("rename", deck=rename)]}, evaluate=False)
        self.assertEqual(result["keys"]["A"][0]["distinct_real_states"], 1)
        self.assertEqual(result["keys"]["B"][0]["distinct_real_states"], 1)
        self.assertGreaterEqual(result["keys"]["B"][0]["next_action_structure_variants"], 1)

    def test_fixed_ranges_ignore_actual_hidden_holes(self):
        actions = [{"kind": "fold"}] * 6 + [{"kind": "call"}] * 6
        one = State(list(range(52)), 0, [20000] * 8)
        for action in actions:
            one.apply(action)
        self.assertEqual(one.street, 3)
        two = one.clone(); two.holes[3] = [50, 51]
        first = fixed_range_worlds(one, max_worlds=4)
        second = fixed_range_worlds(two, max_worlds=4)
        self.assertEqual([w["state"].holes for w in first], [w["state"].holes for w in second])
        self.assertGreater(len(first), 0)
        for world in first:
            cards = world["state"].board + [c for i in world["state"].live for c in world["state"].holes[i]]
            self.assertEqual(len(cards), len(set(cards)))

    def test_private_path_recall_witness_can_share_public_history_hash(self):
        actions = [{"kind": "fold"}] * 6 + [{"kind": "call"}] * 6
        altered = list(range(52))
        altered[4], altered[44] = altered[44], altered[4]
        altered[5], altered[45] = altered[45], altered[5]
        probes = []
        for index, deck in enumerate([list(range(52)), altered]):
            state = State(deck, 0, [20000] * 8)
            for action in actions:
                state.apply(action)
            common = {"history": [99, 88], "public_board": 7, "geometry": 3}
            probes.append({"id": str(index), "natural_cluster": False,
                           "key_a": dict(common, private=11 + index),
                           "key_b": dict(common, private=4),
                           "visible": {"actor": state.actor, "own_cards": state.holes[state.actor], "board": state.board},
                           "context": {"street": state.street}, "menu": state.menu(),
                           "evaluation_only": {"deck": deck, "button": 0, "stacks": [20000] * 8, "actions": actions}})
        result = audit_probes({"probes": probes}, evaluate=False)
        self.assertEqual(len(result["recall_witnesses"]), 1)
        self.assertTrue(result["recall_witnesses"][0]["isolated_own_private_recall_witness"])

    def test_gate_uses_source_cluster_mass_not_equal_key_groups(self):
        entries = []
        for loss, mass in [(10., 1.), (0., 3.)]:
            entries.append({"key_type": "B", "cluster_mass": mass,
                            "responses": {name: {"aliasing_loss_bb": loss}
                                          for name in ("station", "price_rank", "polar")}})
        result = _gate(entries, dict(SERIOUS_CRITERION))["B"]["models"]["station"]
        self.assertAlmostEqual(result["cluster_equal_mean_conditional_loss_bb"], 2.5)
        self.assertAlmostEqual(result["group_equal_mean_conditional_loss_bb"], 5.)

    def test_incompatible_ev_actions_are_rejected(self):
        with self.assertRaises(MenuMismatchError):
            aliasing_loss([{"a": 1}, {"b": 1}])


if __name__ == "__main__":
    unittest.main()
