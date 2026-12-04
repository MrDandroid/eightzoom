from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import score


def write(path, records):
    path.write_text("".join(json.dumps(r)+"\n" for r in records),encoding="utf8")


class TurnScoring(unittest.TestCase):
    def test_estimators_retain_archived_units(self):
        x = score.base.np.zeros((2,3,3,8),dtype=int)
        y = x.copy()
        y[1] = 200
        out = score.base.matched(x,y)
        self.assertEqual(out["gain_bb100"]["estimate"],50)
        self.assertAlmostEqual(out["gain_bb100"]["ci95"][0], 50-50*score.base.Z)
        self.assertEqual(out["cvar10_gain_bb"],0)
        self.assertAlmostEqual(score.base.power_plan(100,100,256)["planned_main_pass_probability_at_true_3"],.5)

    def test_bounds_include_ten_seconds_and_match_river_reference(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"run"
            archive = Path(tmp)/"previous"
            for seed in score.SEEDS:
                src = root/f"seed-{seed}"
                prev = archive/f"seed-{seed}"
                src.mkdir(parents=True); prev.mkdir(parents=True)
                hands, old, events, river = [],[],[],[]
                for c,opp,h in product(range(2),score.SOURCES,range(8)):
                    key = dict(seed=seed,cluster=c,source=opp,hero=h)
                    trigger = c==h==0 and opp==score.SOURCES[0]
                    hands.append(dict(**key, a_ticks=0,b_ticks=-200 if trigger else 0,a_rake_ticks=1,b_rake_ticks=1,
                                      triggered=trigger,first_source="MISSING" if trigger else None,
                                      a_river_count=1,b_river_count=1,a_river_switch=1,b_river_switch=1,a_support=[],
                                      a_river_timeout=0,b_river_timeout=0,a_river_max_us=900,b_river_max_us=800))
                    old.append(dict(**key,b_ticks=0,b_rake_ticks=1,b_count=1,b_support=[]))
                    river.append(dict(**key,chosen=1,direct=0))
                    if trigger:
                        events.append(dict(**key,ordinal=1,base_source="MISSING",chosen=1,direct=0,menu=["Fold","CheckCall"],
                                           status="SWITCH",elapsed_us=10_000_000,direct_elapsed_us=1,pairs=100,ess=80))
                write(src/"hands.jsonl", hands); write(src/"decisions.jsonl", events)
                write(prev/"hands.jsonl", old); write(prev/"decisions.jsonl", river)
                (src/"summary.json").write_text(json.dumps(dict(hands=48,illegal=0,settlement_errors=0,
                    a_river_calls=48,b_river_calls=48,a_river_switch=48,b_river_switch=48,
                    a_river_timeout=0,b_river_timeout=0,a_river_max_us=900,b_river_max_us=800)))
            d = score.score(root,2,archive=archive)
            self.assertTrue(d["gates"]["turn_10s"] and d["gates"]["both_rivers_5s"])
            self.assertEqual(d["first_support"]["MISSING"],3)
            self.assertEqual(d["archived_direct_check"]["complete_paired_hands"],144)
            self.assertAlmostEqual(d["overall"]["gain_bb100"]["estimate"],-300/144)
            self.assertEqual(d["river_search"]["total"]["a_river_calls"],144)
            events[0]["elapsed_us"] += 1
            write(src/"decisions.jsonl", events)
            self.assertFalse(score.score(root,2)["gates"]["turn_10s"])
            hands[-1]["a_river_count"] = 2
            write(src/"hands.jsonl", hands)
            with self.assertRaisesRegex(ValueError,"untriggered river arms differ"):
                score.score(root,2)


if __name__ == "__main__":
    unittest.main()
