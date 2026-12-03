import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from protocol import GROUPS, publish, sha
from score import POSITIONS, action_family, collect, describe, group_report, informed, replication, score, selection


FIELDS = ["rank_price_tree", "categorical_spend_budget", "synthetic_stochastic_lag"]


def fixture(n, deck, selected=None):
    yield dict(type="protocol", clusters=n, deck_seed=deck, selected_group=selected)
    divergences = applied = 0
    for f in range(3):
        for c in range(n):
            hands = []
            for hero in range(8):
                g = "unopened" if hero == 0 else ("limped" if hero == 1 and c%2 == 0 else None)
                treated = g is not None and (selected is None or g == selected)
                delta = ([200, -100, 200] if g == "unopened" else [300, -100, 20])[f] if treated else 0
                event = None if g is None else dict(position=POSITIONS[hero], early_action="fold",
                        late_action="raise_to_800", early_paid_ticks=0, late_paid_ticks=800,
                        early_own_reach=4, early_informed_weight=0 if f == 2 else 3,
                        early_probs=[.5,.5] if f == 2 else [.8,.2],
                        late_own_reach=0 if f == 1 else 3, late_informed_weight=0 if f == 1 else 1,
                        late_probs=[.5,.5] if f == 1 else [.1,.9])
                hands.append(dict(hero=hero, group=g, applied=treated, divergence=event,
                                  late_ticks=delta-200, early_ticks=-200, late_rake_ticks=0, early_rake_ticks=0))
                divergences += g is not None
                applied += treated
            yield dict(type="cluster", field=f, cluster=c, hands=hands)
    yield dict(type="summary", clusters=n, fields=3, hands=24*n, divergences=divergences, applied=applied)


def save_raw(path, rows):
    with path.open("w", encoding="utf8") as stream:
        for row in rows:
            stream.write(json.dumps(row)+"\n")


class PairedScores(unittest.TestCase):
    def test_zero_deals_and_ratio(self):
        count = np.array([0, 0, 1, 3])
        ticks = np.array([0, 0, 100, 900])
        result = describe(count, ticks, seats=8)
        self.assertEqual(result["occurrence_per100"]["point"], 12.5)
        self.assertEqual(result["weighted_bb100"]["point"], 15.625)
        self.assertEqual(result["conditional_bb100"]["point"], 125.)
        cluster = np.array([0., 0., 6.25, 56.25])
        half = 1.96 * np.std(cluster, ddof=1)/2
        np.testing.assert_allclose(result["weighted_bb100"]["ci95"], [15.625-half, 15.625+half])
        influence = 0.5 * (ticks - 250*count)
        half_cond = 1.96 * np.std(influence, ddof=1)/2
        np.testing.assert_allclose(result["conditional_bb100"]["ci95"], [125-half_cond, 125+half_cond])
        empty = describe(count*0,ticks*0,8)
        self.assertEqual(empty["events"], 0)
        self.assertEqual(empty["conditional_bb100"], {"point": None, "ci95": None})
        self.assertIsNone(describe(np.array([0,1]),np.array([0,90]),8)["conditional_bb100"]["ci95"])

    def test_field_contrast_preserves_covariance(self):
        delta = np.zeros(3*3*8,dtype=np.int64)
        ids = np.arange(0, delta.size, 8)
        delta[ids] = [80, 120, 40, 60, 100, 20, 55, 95, 15]
        r = group_report(ids, delta, 3, FIELDS, contrasts=True)
        effect = r["paired_source_contrasts_bb100"][FIELDS[0]+" minus "+FIELDS[1]]
        self.assertEqual(effect, {"point": 1.25, "ci95": [1.25, 1.25]})

    def test_largest_signed_mean_not_field_magnitudes_and_tie_order(self):
        def groups(sums):
            # Net ticks already summed over the three equally weighted sources.
            return {g:{"overall":{"signed_ticks":sum(v)}} for g,v in zip(GROUPS,sums)}
        self.assertEqual(selection(groups([[200,-200,0], [9,9,9], [-9,-9,-9], [0,0,0]])), "limped")
        self.assertIsNone(selection(groups([[0,0,0]]*4)))

    def test_action_family(self):
        self.assertEqual(action_family("raise_to_40000",40000),"allin_raise")
        self.assertEqual(action_family("raise_to_800",40000),"raise")
        self.assertEqual(action_family("call",40000),"call")

    def test_absent_or_invalid_fork_support(self):
        base = dict(early_own_reach=12., early_informed_weight=0., early_probs=[.5,.5])
        self.assertFalse(informed(base, "early"))
        self.assertFalse(informed({**base, "early_own_reach":0}, "early"))
        for weight in (-1, 13, float("nan")):
            with self.assertRaisesRegex(ValueError, "invalid preflop support"):
                informed({**base,"early_informed_weight":weight}, "early")
        with self.assertRaisesRegex(ValueError, "not uniform"):
            informed({**base,"early_probs":[.3,.7]}, "early")

    def test_discovery_and_one_selected_holdout(self):
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            freeze = d/"freeze.json"
            publish(freeze, dict(fields=FIELDS, config={"game":{"bb":200,"stacks":[40000]*8}}, groups=GROUPS,
                                 clusters=4, deck_seed=90, seed=11, confirmation=dict(clusters=4, deck_seed=91)))
            raw = d/"discovery.jsonl"
            save_raw(raw,fixture(4,90))
            v = d/"verified.json"
            publish(v,dict(freeze_sha256=sha(freeze), raw_sha256=sha(raw), phase="discovery", clusters=4,
                           deck_seed=90, full_hands=96, selected_group=None, applied=18,
                           groups=dict(unopened=12,limped=6,single_raise=0,reraised=0)))
            found = score(freeze,raw,receipt=v)
            self.assertEqual(found["selected_for_confirmation"], "unopened")
            a = found["groups"]["unopened"]
            self.assertEqual(a["overall"]["weighted_bb100"]["point"], 6.25)
            self.assertEqual(a["by_source"][FIELDS[1]]["weighted_bb100"]["point"], -6.25)
            self.assertEqual(a["by_position"]["SB"]["overall"]["events"], 12)
            self.assertEqual(a["by_ordered_action_pair"][0]["late_paid_ticks"], 800)
            self.assertEqual(a["by_ordered_action_pair"][0]["overall"]["signed_ticks"], 1200)
            self.assertEqual(a["by_action_family"][0]["late_family"], "raise")
            self.assertEqual(a["by_action_family"][0]["overall"]["signed_ticks"], 1200)
            support = a["fork_informed_support"]
            self.assertEqual(support["overall"], dict(both=4,early_only=4,late_only=4,neither=0))
            self.assertEqual(support["by_source"][FIELDS[0]]["both"], 4)
            self.assertEqual(support["by_source"][FIELDS[1]]["early_only"], 4)
            self.assertEqual(support["by_source"][FIELDS[2]]["late_only"], 4)
            result_file = d/"discovery.json"
            publish(result_file,found)
            fresh = d/"confirmation.jsonl"
            save_raw(fresh,fixture(4,91,"unopened"))
            with self.assertRaisesRegex(ValueError,"integrity receipt"):
                score(freeze,fresh,result_file,v)
            confirmed = score(freeze,fresh,result_file)
            self.assertEqual(list(confirmed["groups"]), ["unopened"])
            self.assertEqual(confirmed["applied"], 12)
            self.assertEqual(confirmed["all_divergences"], 18)
            self.assertTrue(confirmed["replication"]["overall_direction_replicates"])
            self.assertTrue(confirmed["replication"]["rank_categorical_tradeoff_confirmed"])
            unclear = copy.deepcopy(a)
            unclear["by_source"][FIELDS[1]]["weighted_bb100"]["ci95"] = [-20, 0]
            self.assertFalse(replication(a,unclear,FIELDS)["rank_categorical_tradeoff_confirmed"])
            same_sign_discovery = copy.deepcopy(a)
            same_sign_discovery["by_source"][FIELDS[1]]["weighted_bb100"]["point"] = 2
            self.assertFalse(replication(same_sign_discovery,a,FIELDS)["rank_categorical_tradeoff_confirmed"])

    def test_refuses_broken_pair_and_missing_deal(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory)/"raw.jsonl"
            rows = list(fixture(3,42,"unopened"))
            rows[1]["hands"][1]["late_ticks"] += 1  # another legal fork; holdout only tests unopened.
            save_raw(raw,rows)
            with self.assertRaisesRegex(ValueError, "unequal terminal"):
                collect(raw,3,42,FIELDS,"unopened")
            save_raw(raw,[row for row in list(fixture(3,42)) if not
                          (row.get("field") == 1 and row.get("cluster") == 0)])
            with self.assertRaisesRegex(ValueError, "missing deals"):
                collect(raw,3,42,FIELDS,None)


if __name__ == "__main__":
    unittest.main()
