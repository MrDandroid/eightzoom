"""Hand-derived fixtures catch pseudo-replication, tail ties and power errors."""
import unittest

from verification.compact_pilot import paired_stats as stats


class PairedStatisticsTests(unittest.TestCase):
    def test_pairing_removes_perfectly_correlated_noise(self):
        result = stats.paired_cluster_ci([1, 100, -40], [1.5, 100.5, -39.5], [0, 1, 2])
        self.assertEqual(result['estimate_bb100'], 50)
        self.assertEqual(result['standard_error_bb100'], 0)
        self.assertEqual(result['ci95_bb100'], [50, 50])

    def test_nodes_in_same_deck_do_not_inflate_independent_count(self):
        result = stats.paired_cluster_ci([0]*6, [0, 0, 0, 1, 1, 1], ['x']*3+['y']*3)
        self.assertEqual(result['independent_clusters'], 2)
        self.assertAlmostEqual(result['standard_error_bb100'], 50)
        self.assertEqual(result['status'], 'inconclusive_insufficient_clusters')

    def test_fractional_tail_mass_does_not_expand_at_ties(self):
        result = stats.tail_metrics([-10, -10]+[0]*23)
        self.assertEqual(result['cvar10_bb'], -8)
        self.assertAlmostEqual(result['worst10_mean_bb'], -20/3)
        self.assertEqual(result['worst_hand_bb'], -10)

    def test_power_joint_gate_cannot_reach_point_floor_boundary(self):
        result = stats.plan_power([-100, 100]*30, available_clusters=10000, true_delta=25)
        self.assertLessEqual(result['power_per_seed'], .5)
        self.assertIsNone(result['required_clusters_per_seed'])

    def test_power_planning_rejects_final_data(self):
        with self.assertRaises(ValueError):
            stats.plan_power([0, 100], available_clusters=100, calibration_label='final')

    def test_full_return_gate_power_accounts_for_pooled_primary(self):
        result=stats.plan_power([-100,100]*30,available_clusters=100)
        p=result['power_per_seed']
        self.assertAlmostEqual(result['power_full_return_gate_sufficient_bound'],max(0,3*p-2))
        self.assertGreaterEqual(result['required_clusters_per_seed'],result['required_clusters_for_two_of_three_only'])

    def test_three_seed_pool_retains_shared_cluster_and_strata(self):
        records=[]
        for seed in (7, 11, 19):
            for cluster in range(30):
                for policy, value in [('A', 0), ('B', .5), ('fold', -.2), ('Teacher', .7)]:
                    records.append(dict(seed=seed, cluster_id=cluster, case_id=cluster,
                                        policy=policy, payoff_bb=value, source='audit_recipes',
                                        style='tight', street='river', seat=0))
        result=stats.summarize_records(records)
        self.assertEqual(result['pooled']['B-A']['independent_clusters'], 30)
        self.assertEqual(result['seeds_passing'], 3)
        self.assertEqual(result['cohorts']['source']['audit_recipes']['B-A']['estimate_bb100'], 50)
        self.assertIn('tight', result['cohorts']['style'])
        self.assertIn('river', result['cohorts']['street'])
        self.assertAlmostEqual(result['pooled']['B-Teacher']['estimate_bb100'], -20)
        self.assertFalse(result['teacher_promotion_allowed'])

    def test_unmatched_policy_or_changed_stratum_is_rejected(self):
        rows=[dict(seed=1,cluster_id=0,case_id=0,policy=p,payoff_bb=0,
                   source=s,style='tight',street='river') for p,s in [('A','x'),('B','y')]]
        with self.assertRaises(ValueError):
            stats.summarize_records(rows)


if __name__ == '__main__':
    unittest.main()
