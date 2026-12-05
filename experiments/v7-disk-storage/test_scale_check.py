import struct
import unittest
from scale_check import compare_value


class ScaleReference(unittest.TestCase):
    def test_promoted_counter_preserves_other_action(self):
        source = bytes([2]) + struct.pack('<bb', 127, -3)
        actual = bytes([2 | 32]) + struct.pack('<hh', 130, -3)
        compare_value(source, actual, increments=3)
        with self.assertRaises(ValueError):
            compare_value(source, actual[:-2]+b'\x00\x00', increments=3)

    def test_positive_saturation_with_average(self):
        source = bytes([1 | 16 | 64]) + struct.pack('<ii', 2147483647, 4)
        compare_value(source, source, increments=15)

if __name__ == '__main__':
    unittest.main()
