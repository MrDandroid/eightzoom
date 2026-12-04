import unittest

from independent import cluster_effects, interval, check_gate


class PairedChecks(unittest.TestCase):
    def test_counts_all_rotations_including_unchanged(self):
        baseline = dict(net=[-40000, 11, 0, 0, 0, 0, 0, 0], rake=[100, 0, 0, 0, 0, 0, 0, 0])
        row = dict(baseline, rank_arms=[[-4000, 11, 0, 0, 0, 0, 0, 0], baseline["net"]],
                   rank_rakes=[baseline["rake"],baseline["rake"]], rank_changed=[[1]+[0]*7,[0]*8])
        self.assertEqual(cluster_effects(row), ((36000, 0), (1,0), (1,0), -39989))
        row["rank_rakes"][1] = [101]+[0]*7
        with self.assertRaisesRegex(ValueError, "unchanged"):
            cluster_effects(row)

    def test_changed_and_unchanged_attempts_keep_correct_denominators(self):
        row = dict(net=[0]*8,rake=[0]*8,rank_arms=[[0]*8,[0]*8],rank_rakes=[[0]*8,[0]*8],
                   rank_changed=[[0,0,0,1,0,0,0,0],[2,0,1,0,0,0,0,0]])
        self.assertEqual(cluster_effects(row), ((0,0), (1,2), (1,3), 0))
        row["rank_changed"][0][0] = 2
        with self.assertRaisesRegex(ValueError, "count"):
            cluster_effects(row)

    def test_paired_gate_applied_to_difference_not_marginal_bounds(self):
        old = [90., 110., 100., 120.]
        candidate = [x*.5-1 for x in old]
        self.assertEqual(check_gate(old,candidate)["verdict"],"PASS")
        self.assertEqual(check_gate(old,[x*.5+1 for x in old])["verdict"],"FAIL")
        self.assertEqual(check_gate(old,[x*.5 for x in old])["verdict"],"INCONCLUSIVE")
        self.assertEqual(interval([0.,2.])["ci95"],[-.96,2.96])


if __name__ == "__main__":
    unittest.main()
