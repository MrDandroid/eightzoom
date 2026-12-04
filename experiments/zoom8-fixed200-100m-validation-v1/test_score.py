import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import score


class LongRunScoreTests(unittest.TestCase):
    def test_frozen_coverage_uses_three_streets_individually(self):
        self.assertEqual(score.audit.digest(score.PROTOCOL), score.FROZEN_SHA)
        rates = {"flop":{"point":.80, "ci95":[.79,.81]},
                 "turn":{"point":.79, "ci95":[.78,.80]},
                 "river":{"point":.74, "ci95":[.73,.75]}}
        self.assertEqual(score.coverage_gate(rates), {"flop":"PASS","turn":"INCONCLUSIVE","river":"FAIL"})

    def test_cluster_pairing_tail_and_shove_units(self):
        early = np.zeros((3, 3, 4, 8), dtype=int)
        late = early.copy()
        late[:, :, 0, 0] = -2000
        late[:, :, 1:, :] = 200
        result = score.audit.legacy.compare(early, late, early[0], 25)
        self.assertEqual(result["overall"]["delta"]["independent_deal_clusters"], 4)
        self.assertAlmostEqual(result["overall"]["delta"]["net_bb100"], (24-10)/32*100)
        tail = result["overall"]["tail_difference"]
        self.assertAlmostEqual(tail["delta_cvar10_bb"], -10/3.2)
        self.assertEqual(result["gate"]["positive_seeds"], 3)
        flags = np.zeros((3, 3, 4, 2), dtype=int)
        flags[:, :, 0, :] = 1
        rates = score.audit.shove_rates(flags*0, flags)
        self.assertEqual(rates["all"]["optional_preflop_shoves"]["new"]["point"], 100/32)

    def test_reader_binds_model_and_rejects_incomplete_schedule(self):
        cfg = {"players":8, "stacks":[40000]*8, "sb":100, "bb":200, "rake_bps":500,
               "cap_bb":10, "rake_preflop":False}
        header = dict(type="header", arm="compact-25000000-11", stage=25000000, training_seed=11,
                      family="new", game=cfg, sizing={}, model_sha256="a", protocol_sha256="b",
                      deck_seed=4, clusters=2, fields=score.FIELDS)
        rows = [dict(type="cluster", field=f, cluster=i, net=[0]*8, rake=[0]*8,
                     support=[[1,0,0]]*4, shoved=[False]*8, optional_shove=[False]*8)
                for i in range(2) for f in range(3)]
        summary = dict(type="summary", complete_hands=48, intervention_hands=0, illegal=0, settlement_errors=0)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / (header["arm"]+".jsonl")
            def save(items):
                path.write_text("\n".join(map(json.dumps,items)), encoding="utf-8")
            args = (path, "b", {"clusters":2, "deck_seed":4}, 25000000, 11, "a")
            save([header, *rows, summary])
            self.assertEqual(score.read_arm(*args)[0].shape, (3,2,8))
            with self.assertRaisesRegex(ValueError, "identity"):
                score.read_arm(*args[:-1], "wrong")
            save([header, *rows[:-1], summary])
            with self.assertRaisesRegex(ValueError, "incomplete"):
                score.read_arm(*args)


if __name__ == "__main__":
    unittest.main()
