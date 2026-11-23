import unittest
import json
from pathlib import Path
from verification.action_oracle.analysis import ranking_metrics,paired_interval


class DiagnosticStatistics(unittest.TestCase):
    def test_non_equivalent_controls_have_no_stale_locked_truth(self):
        root=Path(__file__).resolve().parents[2]
        path=root/'experiments/generated/action-value-oracle-v1/suit-equivalence.json'
        if not path.exists():self.skipTest('Run the bounded suit diagnostic first')
        for model in json.loads(path.read_text())['models']:
            for row in model['observations']:
                if row['test']=='non_equivalent_structure_change':self.assertNotIn('locked_q_correct_after',row)

    def test_completed_summary_retains_all_six_exact_calibrations(self):
        root=Path(__file__).resolve().parents[2]
        paths=[root/'experiments/generated/action-value-oracle-v1/summary.json',root/'experiments/action-value-oracle-v1/summary.json']
        path=next((p for p in paths if p.exists()),None)
        if path is None:self.skipTest('Run the bounded diagnostic before artifact validation')
        rows=json.loads(path.read_text())['exact_locked_calibration']
        self.assertIsInstance(rows,list)
        self.assertEqual(len(rows),6)

    def test_wrong_ranking_and_value_units(self):
        x=ranking_metrics([-4.,-1.],[0.,-2.])
        self.assertEqual(x['value_mae_bb'],2.5)
        self.assertEqual(x['value_bias_bb'],1.5)
        self.assertFalse(x['top1_correct'])
        self.assertEqual(x['top1_opportunity_loss_bb'],3.)
        self.assertEqual(x['pairwise_accuracy'],0.)
        self.assertEqual(x['gap_weighted_ranking_error'],1.)

    def test_uncertain_small_gaps_excluded(self):
        x=ranking_metrics([0.,.01],[.02,0.])
        self.assertTrue(x['top1_correct']);self.assertIsNone(x['pairwise_accuracy'])
        self.assertEqual(x['ranked_pairs'],0)

    def test_paired_interval_uses_difference_sample_variance(self):
        x=paired_interval([1.,3.])
        self.assertEqual(x['mean'],2.)
        self.assertAlmostEqual(x['lower95'],.04)
        self.assertAlmostEqual(x['upper95'],3.96)


if __name__=='__main__':unittest.main()
