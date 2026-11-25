import unittest
from .export_oracle import expected_slots, check_row, check_shape


class ExportOracle(unittest.TestCase):
    def test_street_flag_is_part_of_row_shape(self):
        check_shape({'n': 2, 'avg': 1}, 0, 2)
        check_shape({'n': 2, 'avg': 0}, 3, 2)
        for row, street in [({'n':2,'avg':0},0),({'n':2,'avg':1},2),({'n':3,'avg':1},0)]:
            with self.assertRaises(ValueError): check_shape(row,street,2)

    def test_exact_counts_and_rounding(self):
        self.assertEqual(expected_slots([1, 3]), [250000, 750000])
        self.assertEqual(expected_slots([1, 1, 1]), [333333]*3)
        self.assertEqual(expected_slots([0, 0]), [0, 0])
        self.assertEqual(expected_slots([0, 7]), [0, 1000000])

    def test_missing_and_empty_are_distinct(self):
        self.assertEqual(check_row(None, None, 2)[0], 'KEY_MISSING')
        self.assertEqual(check_row([0,0], [0,0], 2)[0], 'AVERAGE_EMPTY')

    def test_corruption_and_shape_are_rejected(self):
        for a,b,n in [([250000,750000],[500000,500000],2),(None,[0,0],2),([0,0],None,2),([0,0],[0,0],3)]:
            with self.assertRaises(ValueError): check_row(a,b,n)
        with self.assertRaises(ValueError): expected_slots([-1,2])
        with self.assertRaises(ValueError): expected_slots([-1,1])
