import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from protocol import publish, sha
from score import (ADJUSTED_Z, BB, FIELD, POSITIONS, Fork, action_family, assemble,
                   collect, observe_lane, paired, score, size_direction)


def spec(n=4):
    return dict(clusters=n, deck_seed=777, field_index=1, fields=["other",FIELD,"other2"],
                selected_group="single_raise", family_tests=25, config={"game":{"bb":200,"stacks":[40000]*8}})


def lane(folded=False):
    return dict(hero_folded=folded, terminal_live=1, last_action_street=0, hero_committed_ticks=400,
                preflop_after_fork=[dict(seat=5,paid_ticks=200,action="call"),
                                    dict(seat=6,paid_ticks=0,action="fold"),
                                    dict(seat=1,paid_ticks=1000,action="raise_to_1200"),
                                    dict(seat=7,paid_ticks=40000,action="raise_to_40000")])


def hand(hero,c):
    h = dict(hero=hero, applied=False, group=None, divergence=None, late_ticks=0, early_ticks=0,
             late_rake_ticks=0,early_rake_ticks=0, late_lane=None, early_lane=None)
    if hero == 3:  # A real disagreement in an ineligible group.
        h.update(group="limped",divergence={"unused": True})
    if (c,hero) not in ((1,1),(2,1),(2,2)):
        return h
    before,after = ("call","raise_to_40000") if hero == 1 else ("raise_to_3000","raise_to_2000")
    delta = -1000 if hero == 1 else 400
    event = dict(position=POSITIONS[hero],early_action=before,late_action=after,current_bet_ticks=800,
                 early_paid_ticks=800,late_paid_ticks=40000 if hero == 1 else 2000,
                 early_own_reach=2.,late_own_reach=2.,early_informed_weight=0.,late_informed_weight=1.)
    return dict(h,applied=True,group="single_raise",divergence=event,early_ticks=600,late_ticks=600+delta,
                early_lane=lane(),late_lane=lane(True))


def rows(n=4):
    yield dict(type="protocol",phase="fresh",fields=[FIELD],field_index=1,clusters=n,deck_seed=777,
               selected_group="single_raise",hero_rotations=8)
    for c in range(n):
        yield dict(type="cluster",field=1,cluster=c,hands=[hand(h,c) for h in range(8)])
    yield dict(type="summary",fields=1,clusters=n,hands=n*8,applied=3,divergences=3+n,
               illegal_count=0,conservation_failures=0)


def save(path, data):
    path.write_text("".join(json.dumps(d)+"\n" for d in data),encoding="utf8")


class Regression(unittest.TestCase):
    def test_sparse_cluster_interval_includes_unaffected_deals_and_pairs_rotations(self):
        rows = [Fork(0,200,0),Fork(0,300,200),Fork(3,100,900)]
        r = paired(rows,5,adjust=True)
        scores = np.array([-300.,0,0,800,0]) * (100/(BB*8))
        point = scores.mean()
        se = scores.std(ddof=1)/np.sqrt(5)
        self.assertAlmostEqual(r["bb100"],point)
        np.testing.assert_allclose(r["ci95"],[point-1.96*se,point+1.96*se])
        np.testing.assert_allclose(r["simultaneous_ci95"],[point-ADJUSTED_Z*se,point+ADJUSTED_Z*se])
        self.assertAlmostEqual(r["conditional_bb"],500/(200*3))
        self.assertAlmostEqual(r["late_mean_net_bb"]-r["early_mean_net_bb"],r["conditional_bb"])
        self.assertIsNone(paired([],5)["conditional_bb"])
        self.assertAlmostEqual(ADJUSTED_Z,3.0902323062)

    def test_multiple_comparison_changes_decision(self):
        group = [Fork(i,200,0) for i in range(6)] # ordinary t/z above 1.96, below corrected 3.09
        r = paired(group,1000,adjust=True)
        self.assertLess(r["ci95"][1],0)
        self.assertGreater(r["simultaneous_ci95"][1],0)
        self.assertEqual(r["supported_direction"],"unresolved")

    def test_sizes_and_allin(self):
        self.assertEqual(action_family("raise_to_40000",40000),"allin_raise")
        self.assertEqual(action_family("call",40000),"call")
        self.assertEqual(size_direction("raise_to_30000","raise_to_10000"),"smaller_raise")
        self.assertEqual(size_direction("raise_to_10000","raise_to_30000"),"larger_raise")

    def test_response_window_excludes_hero_and_later_reopen(self):
        h = hand(1,1)
        result = observe_lane(h,"early")
        self.assertEqual(result["opponent_paid"],1)
        self.assertEqual(result["opponent_raised"],0)
        self.assertEqual(result["hero_sole_survivor"],1)
        h["divergence"]["late_action"] = "fold"
        r = observe_lane(h,"late")
        self.assertEqual(r["hero_folded"],1)
        self.assertEqual(r["response_eligible"],0)
        self.assertEqual(r["opponent_paid"],0)

    def test_receipt_control_and_additive_attribution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f,raw,receipt = (root / name for name in ("freeze.json","fresh.jsonl","audit.json"))
            publish(f,spec())
            save(raw,rows())
            publish(receipt,dict(phase="fresh",raw_sha256=sha(raw),freeze_sha256=sha(f),clusters=4,
                                 deck_seed=777,full_hands=32,field_index=1,selected_group="single_raise",
                                 applied=3,groups=dict(single_raise=3,limped=4)))
            r = score(f,raw,receipt)
            self.assertEqual(r["primary"]["signed_ticks"],-1600)
            self.assertEqual(r["primary"]["events"],3)
            a,b = r["action_families"]
            self.assertEqual([a["early"],a["late"]],["call","allin_raise"])
            self.assertEqual(a["by_open_to_bb"]["4.0"]["events"],2)
            self.assertEqual(a["signed_ticks"],-2000)
            self.assertEqual(b["signed_ticks"],400)
            self.assertEqual(r["size_direction"]["smaller_raise"]["signed_ticks"],400)
            self.assertEqual(r["fork_informed_support"]["late_only"],3)
            self.assertEqual(a["lanes"]["early"]["opponent_raised_pct"],0.)
            self.assertEqual(a["by_late_response"]["opponent_paid_without_raise"]["signed_ticks"],-2000)
            self.assertEqual(a["by_late_terminal"]["hero_folded"]["events"],2)
            self.assertEqual(a["lanes"]["early"]["net_bb_by_own_terminal"]["hero_sole_survivor"],
                             {"hands":2, "mean_net_bb":3.})
            self.assertEqual(a["lanes"]["late"]["net_bb_by_own_terminal"]["hero_folded"],
                             {"hands":2, "mean_net_bb":-2.})
            broken = list(rows())
            broken[1]["hands"][0]["late_ticks"] += 1
            save(raw,broken)
            with self.assertRaisesRegex(ValueError,"another trial"):
                score(f,raw,receipt)
            with self.assertRaisesRegex(ValueError,"untreated branch differs"):
                collect(spec(),raw)


if __name__ == "__main__":
    unittest.main()
