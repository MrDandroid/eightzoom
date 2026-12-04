import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

import score


def histogram(values):
    return np.bincount(np.asarray(values) + score.STACK, minlength=score.SEATS * score.STACK + 1)


class CrossSeedScoringTests(unittest.TestCase):
    def test_read_exact_bin_layout_rotation_and_settlement(self):
        data = np.zeros((2, 8, 9), dtype="<i4")
        for cluster in range(2):
            for seat in range(8):
                gain = (cluster + 1) * 100 + seat * 2
                data[cluster, seat, seat] = gain
                data[cluster, seat, (seat + 1) % 8] = -gain - 50
                data[cluster, seat, 8] = 50
        with TemporaryDirectory() as temp:
            path = Path(temp) / "cell.bin"
            data.tofile(path)
            cell = score.load_cell(path, 2)
            np.testing.assert_array_equal(cell.returns, [53.5, 103.5])
            self.assertEqual(cell.histogram.sum(), 16)
            self.assertEqual(cell.histogram[score.STACK + 100], 1)
            with self.assertRaisesRegex(ValueError, "ledger size"):
                score.load_cell(path, 3)
            data[0, 0, 2] += 2
            data.tofile(path)
            with self.assertRaisesRegex(ValueError, "conservation"):
                score.load_cell(path, 2)

    def test_tail_splits_threshold_observation_and_reports_per_hand(self):
        # Twelve hands; the bottom 1.2 hands contain one -2BB and 0.2 of -0.5BB.
        counts = histogram([-400, -100] + [200] * 10)
        self.assertAlmostEqual(score.tail10(counts), -1.75)
        self.assertEqual(score.tail10(histogram([-40_000])), -200.)

    def test_same_deal_shared_across_seeds_and_opponents(self):
        keys = [(11, 22, "early"), (33, 22, "early")]
        # The two encounters duplicate the same three independent deal differences.
        # Treating the six records as independent would spuriously narrow this interval.
        cells = {}
        for key in keys:
            for stage, returns in [("early", [100., 250., -50.]), ("late", [100., 256., -38.])]:
                cells[(*key, stage)] = score.Cell(np.array(returns), histogram([0, 0]))
        result = score.aggregate(cells, keys)
        self.assertAlmostEqual(result["late_minus_early"]["bb100"], 6)
        self.assertAlmostEqual(result["late_minus_early"]["se_bb100"], 6 / np.sqrt(3))
        self.assertAlmostEqual(result["late_minus_early"]["paired95"][1], 6 + score.Z * 6 / np.sqrt(3))

    def test_all_opponent_cells_have_equal_weight_and_age_intervals(self):
        cells = {}
        counts = histogram([0, 0])
        for focal in score.SEEDS:
            for opponent in score.SEEDS:
                if focal == opponent:
                    continue
                for opponent_age, delta in [("early", 2.0), ("late", 6.0)]:
                    baseline = np.array([opponent, focal], dtype=float)
                    cells[focal, opponent, opponent_age, "early"] = score.Cell(baseline, counts)
                    cells[focal, opponent, opponent_age, "late"] = score.Cell(baseline + delta, counts)
        result = score.breakdown(cells)
        self.assertEqual(result["overall"]["late_minus_early"]["bb100"], 4)
        self.assertEqual(len(result["by_seed_pair"]), 6)
        self.assertEqual(len(result["by_encounter"]), 12)
        self.assertEqual(result["by_opponent_stage"]["early"]["late_minus_early"]["simultaneous95"], [2., 2.])
        self.assertEqual(result["by_opponent_stage"]["late"]["late_minus_early"]["simultaneous95"], [6., 6.])

    def test_reject_incomplete_design_or_single_deal(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            score.breakdown({})
        with self.assertRaisesRegex(ValueError, "two independent"):
            score.interval([5.])

    def test_predeclared_decisions(self):
        positive = [1, 3]
        negative = [-3, -1]
        ambiguous = [-1, 1]
        self.assertEqual(score.verdict(positive, [1, -2, 1], [ambiguous, positive]), "CROSS_SEED_LATE_ADVANTAGE")
        self.assertEqual(score.verdict(negative, [-1, -2, 1], [ambiguous, negative]), "CROSS_SEED_EARLY_ADVANTAGE")
        self.assertEqual(score.verdict(positive, [1, 2, 3], [negative, positive]), "OPPONENT_AGE_DEPENDENT")
        self.assertEqual(score.verdict(positive, [1, -2, -1], [ambiguous] * 2), "INCONCLUSIVE")
        self.assertEqual(score.verdict(ambiguous, [1, 2, 3], [ambiguous] * 2), "INCONCLUSIVE")


if __name__ == "__main__":
    unittest.main()
