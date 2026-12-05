import unittest

from run import freeze_phases, scaled_space


class AuditDesign(unittest.TestCase):
    def test_two_repeats_have_reversed_order_and_disjoint_seeds(self):
        phases = freeze_phases(20000)
        self.assertEqual([p[0] for p in phases], ['hot', 'mixed', 'uniform', 'uniform', 'mixed', 'hot'])
        self.assertEqual(len({p[2] for p in phases}), 6)
        self.assertEqual(sum(p[1] * 20 for p in phases), 2400000)

    def test_scaling_uses_bytes_and_correct_units(self):
        result = scaled_space(1000000, 50000000)
        self.assertEqual(result['bytes_per_row'], 50)
        self.assertEqual(result['decimal_GB_per_100m'], 5)
        self.assertLess(result['GiB_per_100m'], 5)


if __name__ == '__main__':
    unittest.main()
