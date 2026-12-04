import hashlib
import json
from pathlib import Path
from statistics import stdev
import tempfile
import unittest

import numpy as np

import score


class DoseStatistics(unittest.TestCase):
    def test_paired_deal_is_sampling_unit(self):
        early = np.arange(72 * 3).reshape(3, 3, 3, 8)
        change = np.array([0, 2, 4])[:, None, None, None]
        result = score.matched(early, early + change)
        gain = result["gain_bb100"]
        self.assertEqual(gain["estimate"], 1)
        self.assertEqual(gain["clusters"], 3)
        self.assertEqual(gain["sd"], 1)
        self.assertAlmostEqual(gain["se"], 1 / 3**0.5)
        self.assertAlmostEqual(gain["ci95"][1], 1 + 1.959963984540054 / 3**0.5)

    def test_fractional_cvar_and_ceiling_worst_tenth(self):
        # Of 24 observations, the lowest 2.4 have total -10 -8 -2 BB.
        early = np.zeros((3, 8), dtype=int)
        early[0, :2] = [-2000, -1600]
        early[1, 0] = -1000
        early[2, 0] = -800
        result = score.matched(early, early + 100)
        self.assertAlmostEqual(result["early_tail"]["cvar10_bb"], -20 / 2.4)
        self.assertAlmostEqual(result["early_tail"]["worst10_mean_bb"], -23 / 3)
        self.assertEqual(result["early_tail"]["worst_bb"], -10)
        for name in ("cvar10", "worst10_mean"):
            self.assertAlmostEqual(result[name + "_gain_bb"], .5)
            np.testing.assert_allclose(result[name + "_gain_ci95_bb"], [.5, .5])
        self.assertEqual(result["worst_hand_gain_bb"], .5)

    def test_nonzero_tail_error_uses_paired_cluster_contributions(self):
        early = np.zeros((4, 10), dtype=int)
        late = np.zeros_like(early)
        early[:, 0] = [-200, -400, -600, -800]
        late[:, 0] = [-400, -400, -400, -800]
        result = score.matched(early, late)
        for name in ("cvar10", "worst10_mean"):
            self.assertAlmostEqual(result[name + "_gain_bb"], 0)
            expected = 1.959963984540054 * stdev([-1, 0, 1, 0]) / 2
            np.testing.assert_allclose(result[name + "_gain_ci95_bb"], [-expected, expected])


class DoseLedger(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.schedule = self.root / "schedule.json"
        self.schedule.write_text(json.dumps(dict(deck_seed=123, stratum_cycle=["iid"], stacks=[[20000] * 8] * 3)))
        self.specs = self.root / "specs"
        self.specs.mkdir()
        for seed in score.SEEDS:
            folder = self.root / f"seed-{seed}"
            folder.mkdir()
            meta = dict(seed=seed, clusters=3, hands=72, completed_arms=144, hero_decisions=576,
                        illegal=0, settlement_errors=0,
                        executable_sha256="c" * 64, schedule_sha256=score.digest(self.schedule))
            for stage, iteration in (("early", 4194304), ("late", 16711680)):
                path = self.specs / f"{stage}-{seed}.json"
                model = hashlib.sha256(path.name.encode()).hexdigest()
                path.write_text(json.dumps(dict(seed=seed, stage=iteration, rules="zoom8-mixed-depth-v3",
                                                sha256=model, export_sidecar_sha256="a" * 64)))
                meta[stage + "_model_spec_sha256"] = score.digest(path)
                meta[stage + "_model_sha256"] = model
                meta[stage + "_export_sidecar_sha256"] = "a" * 64
            (folder / "summary.json").write_text(json.dumps(meta))
            with (folder / "hands.jsonl").open("w") as out:
                for c in reversed(range(3)):
                    for j, source in enumerate(score.SOURCES):
                        for hero in reversed(range(8)):
                            v = 100 * (c + hero)
                            row = dict(seed=seed, cluster=c, source=source, hero=hero, early_ticks=v,
                                       late_ticks=v + 2 * (j + 1), early_rake_ticks=20, late_rake_ticks=20)
                            for arm in ("early", "late"):
                                row[arm + "_support"] = [[1, 0, 0]] * 4
                            out.write(json.dumps(row) + "\n")

    def read(self):
        return score.score(self.root, self.schedule, self.specs)

    def test_complete_grid_and_source_robustness(self):
        result = self.read()
        self.assertEqual(result["full_hand_pairs"], 216)
        self.assertEqual(result["complete_hands"], 432)
        self.assertEqual(result["overall"]["gain_bb100"]["ci95"], [2, 2])
        for j, source in enumerate(score.SOURCES):
            self.assertEqual(result["by_source"][source]["gain_bb100"]["estimate"], j + 1)
            leave = result["source_robustness"]["leave_one_source_out_gain_bb100"][source]
            self.assertEqual(leave["estimate"], (6 - (j + 1)) / 2)
            for seed in score.SEEDS:
                self.assertEqual(result["by_source_seed"][source][str(seed)]["gain_bb100"]["estimate"], j + 1)
                self.assertEqual(result["by_seed"][str(seed)]["gain_bb100"]["estimate"], 2)

    def test_reject_wrong_seed_duplicates_missing_and_infeasible_outcomes(self):
        path = self.root / "seed-11" / "hands.jsonl"
        lines = path.read_bytes().splitlines(keepends=True)
        for case, bad in (
            ("missing", lines[:-1]),
            ("duplicate", [*lines[:-1], lines[0]]),
            ("seed", [json.dumps(dict(json.loads(lines[0]), seed=22)).encode() + b"\n", *lines[1:]]),
            ("bool", [json.dumps(dict(json.loads(lines[0]), hero=False)).encode() + b"\n", *lines[1:]]),
            ("loss", [json.dumps(dict(json.loads(lines[0]), early_ticks=-20001)).encode() + b"\n", *lines[1:]]),
            ("rake", [json.dumps(dict(json.loads(lines[0]), late_rake_ticks=2001)).encode() + b"\n", *lines[1:]]),
            ("support", [json.dumps(dict(json.loads(lines[0]), early_support=[[-1, 0, 0]] * 4)).encode() + b"\n", *lines[1:]]),
        ):
            with self.subTest(case=case):
                path.write_bytes(b"".join(bad))
                with self.assertRaises(ValueError):
                    self.read()

    def test_reject_wrong_summary_bindings(self):
        path = self.root / "seed-11" / "summary.json"
        original = json.loads(path.read_bytes())
        for key, value in (("schedule_sha256", "0" * 64), ("late_model_sha256", "0" * 64),
                           ("executable_sha256", "d" * 64), ("illegal", 1), ("hands", 71),
                           ("completed_arms", 143), ("hero_decisions", 575)):
            with self.subTest(key=key):
                path.write_text(json.dumps(dict(original, **{key: value})))
                with self.assertRaises(ValueError):
                    self.read()


if __name__ == "__main__":
    unittest.main()
