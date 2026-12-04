import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import score


def lines(path, records):
    path.write_text("".join(json.dumps(row)+"\n" for row in records), encoding="utf8")


class ScoringTests(unittest.TestCase):
    def test_exact_fractional_tail_mass_keeps_decks_together(self):
        data = np.asarray([[-9, -3, 1], [2, 2, 2], [3, 4, 4], [4, 4, 5]])
        tail, influence = score.tail(data)
        self.assertAlmostEqual(tail["cvar10_bb"], (-9 - .6)/1.2)
        self.assertEqual(tail["worst10_mean_bb"], -6)
        self.assertEqual(influence.shape, (4,))

    def test_seats_and_seeds_do_not_multiply_independent_n(self):
        x = np.zeros((2,3,3,8), dtype=int)
        y = x.copy()
        y[1] = 200
        record = score.matched(x, y)["gain_bb100"]
        self.assertEqual(record["clusters"], 2)
        self.assertAlmostEqual(record["estimate"], 50)
        self.assertAlmostEqual(record["ci95"][0], 50-50*score.Z)

    def test_power_distinguishes_compound_gate_from_test_against_zero(self):
        p = score.power_plan(100, 100, 256)
        self.assertLessEqual(p["planned_main_pass_probability_at_true_3"], 0.501)
        self.assertGreaterEqual(p["planned_main_pass_probability_at_true_6"], .80)
        self.assertGreater(p["n_detect_true_3_against_zero"], p["n_pass_compound_at_true_6"])

    def test_ledger_pairing_trigger_rate_and_duplicate_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = []
            for c, seed, source, h in itertools.product(range(2), score.SEEDS, score.SOURCES, range(8)):
                r = dict(cluster=c,seed=seed,source=source,hero=h,a_ticks=0,b_ticks=0,triggered=False,
                         first_source=None,a_rake_ticks=0,b_rake_ticks=0)
                rows.append(r)
            last = rows[-1]
            last.update(triggered=True,b_ticks=200,first_source="HIT")
            hit = {k:last[k] for k in ("cluster","seed","source","hero")}
            hit.update(ordinal=0,base_source="HIT",direct=0,chosen=1,menu=["Fold","CheckCall"],status="searched",
                       elapsed_us=5_000_000,direct_elapsed_us=4,pairs=40,ess=20)
            lines(root/"hands.jsonl", rows)
            lines(root/"decisions.jsonl", [hit])
            (root/"summary.json").write_text(json.dumps(dict(hands=144,illegal=0,settlement_errors=0)))
            result = score.score(root, 2)
            self.assertAlmostEqual(result["overall"]["gain_bb100"]["estimate"], 100/144)
            self.assertEqual(result["trigger_hands"],1)
            self.assertEqual(result["decisions"]["deadline_breaches"],0)
            rows[0] = rows[1]
            lines(root/"hands.jsonl", rows)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                score.score(root, 2)


if __name__ == "__main__":
    unittest.main()
