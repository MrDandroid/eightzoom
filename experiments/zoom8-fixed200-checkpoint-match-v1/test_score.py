import unittest

import numpy as np

import score


class CheckpointMatchTests(unittest.TestCase):
    def test_scores_each_policy_per_seat_and_reciprocal_singletons(self):
        m = score.lineups(15)
        net = np.empty((32, 8), dtype=np.int32)
        rake = np.zeros(32, dtype=np.int32)
        for i, mask in enumerate(m):
            # Four late seats earn 1 BB each. The early seats each lose 2 BB; house keeps 4 BB.
            if i < 16:
                net[i] = [200 if (mask >> j) & 1 else -400 for j in range(8)]
                rake[i] = 800
            elif i < 24:
                net[i] = [1400 if (mask >> j) & 1 else -200 for j in range(8)]
            else:
                net[i] = [200 if (mask >> j) & 1 else -1400 for j in range(8)]
        means = score.cluster_values([dict(base=15, masks=m, net=net.tolist(), rake=rake.tolist())])
        summary = score.summary(np.repeat(means, 2, axis=0))
        a, b = summary['four_four'], summary['one_seven']
        self.assertEqual(a['late']['bb100'], 100)
        self.assertEqual(a['late_minus_early']['bb100'], 300)
        self.assertEqual(a['table_rake']['bb100'], 400)
        self.assertEqual(b['reciprocal_singleton_delta']['bb100'], 1400)
        self.assertEqual(b['late_singleton_minus_seven_early']['bb100'], 800)
        self.assertEqual(b['early_singleton_minus_seven_late']['bb100'], -800)

        rake[0] += 1
        with self.assertRaisesRegex(ValueError,'conservation'):
            score.cluster_values([dict(base=15, masks=m, net=net.tolist(), rake=rake.tolist())])
        swapped = m.copy()
        swapped[0] ^= 255
        with self.assertRaisesRegex(ValueError,'rotation'):
            score.cluster_values([dict(base=15,masks=swapped,net=net.tolist(),rake=rake.tolist())])

    def test_clusters_and_joint_intervals(self):
        # Three columns of data per seat/seed must not create three independent deals.
        v = np.array([0., 6., 12.])
        z = score.interval(v, primary=True)
        self.assertEqual(z['bb100'], 6.)
        self.assertAlmostEqual(z['paired95'][1], 6. + 1.96*6/np.sqrt(3))
        self.assertAlmostEqual(z['simultaneous95'][1], 6. + score.FAMILY_Z*6/np.sqrt(3))
        points = [[1.,2.,-1.],[12.,-1.,8.]]
        self.assertEqual(score.verdict([[1.,3.],[0.1,4]], points), 'LATE_WINS_BOTH')
        self.assertEqual(score.verdict([[1.,3.],[-3.,-1]], points), 'FORMAT_DEPENDENT')
        self.assertEqual(score.verdict([[1.,3.],[-1.,3]], points), 'INCONCLUSIVE')
        self.assertEqual(score.verdict([[1.,3.],[0.1,3]], [[-1.,-1.,6.],points[1]]), 'INCONCLUSIVE')
        self.assertEqual(score.verdict([[-2.,-1.],[-2.,-1.]], [[-2.,-1.,1.],[-1.,-1.,1.]]), 'EARLY_WINS_BOTH')


if __name__ == '__main__':
    unittest.main()
