import hashlib
from pathlib import Path
import tempfile
import unittest
import struct
from . import independent as I


class IndependentTests(unittest.TestCase):
    def test_frozen_dense_arithmetic(self):
        p = I.dense_arithmetic()
        self.assertEqual(p['groups'], 9_119_920)
        self.assertEqual(p['rows'], 583_674_880)
        self.assertEqual(p['unique_payload_page_bytes'], 37_355_192_320)
        self.assertAlmostEqual(p['unique_payload_gib'], 34.78973388671875)
        self.assertFalse(p['next_group_fits'])

    def test_bitmap_full_partial_and_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / 'bits'
            p.write_bytes(b'\xff\x03')
            got = I.verify_bitmap(p, 10, 10)
            self.assertTrue(got['full_coverage'])
            self.assertEqual(got['sha256'], hashlib.sha256(p.read_bytes()).hexdigest())
            p.write_bytes(b'\x81\x00')
            self.assertEqual(I.verify_bitmap(p, 10, 2)['distinct_pages'], 2)
            with self.assertRaises(ValueError):
                I.verify_bitmap(p, 10, 10)
            p.write_bytes(b'\xff\x04')
            with self.assertRaises(ValueError):
                I.verify_bitmap(p, 10)

    def test_entire_frozen_domain_bitmap(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / 'all-pages'
            p.write_bytes(b'\xff' * (9_119_920 // 8))
            result = I.verify_bitmap(p, 9_119_920, 9_119_920)
            self.assertEqual(result['bitmap_bytes'], 1_139_990)
            self.assertEqual(result['distinct_page_address_bytes'], 37_355_192_320)
            p.write_bytes(b'\xff')
            with self.assertRaises(ValueError):
                I.verify_bitmap(p, 10)

    def test_manifest_cap_and_checksum(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / 'artifact'
            p.write_bytes(b'abc')
            self.assertEqual(I.hash_manifest([p])['files'][0]['sha256'], hashlib.sha256(b'abc').hexdigest())
            with self.assertRaises(ValueError):
                I.hash_manifest([p], max_bytes=2)
        self.assertEqual(I.legacy_query_checksum([0]), 255 * 256 ** 6)
        self.assertEqual(I.legacy_query_checksum([0], [0]), (510 * 256 ** 6) % 2 ** 64)

    def test_true_overram_stage_checksum(self):
        bins = [0] * 39902
        bins[1] = 10
        histogram = dict(bins_counts=bins, operations=10, max_ns_exact=1000,
                         p50_ns_upper_bound=1000, p95_ns_upper_bound=1000,
                         p99_ns_upper_bound=1000)
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / 'bits'
            p.write_bytes(b'\xff\x03')
            stage = dict(queries=10, compact_find_calls=10, compact_entry_calls=10,
                         checksum_all_64_bytes=2550, bitmap_path=str(p),
                         unique_pages=10, full_global_coverage=True,
                         compact=histogram, query_end_to_end=histogram)
            self.assertEqual(I.verify_stage(stage, 10)['verified_checksum_all_64_bytes'], 2550)
            stage['checksum_all_64_bytes'] = 2549
            with self.assertRaises(ValueError):
                I.verify_stage(stage, 10)

    def test_order_stream_complete_partial_and_bad_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            p, bitmap = Path(temp) / 'order', Path(temp) / 'bitmap'
            p.write_bytes(struct.pack('<4I', 2, 0, 3, 1))
            bitmap.write_bytes(b'\x0f')
            result = I.verify_order_stream(p, 4, bitmap)
            self.assertEqual(result['page_sum'], 6)
            self.assertEqual(result['page_xor'], 0)
            self.assertEqual(result['first_pages'], [2, 0, 3, 1])
            for bad in (struct.pack('<4I', 2, 0, 3, 2), struct.pack('<4I', 2, 0, 3, 4), b'abc'):
                p.write_bytes(bad)
                with self.assertRaises(ValueError):
                    I.verify_order_stream(p, 4)
            p.write_bytes(struct.pack('<2I', 2, 0))
            with self.assertRaises(ValueError):
                I.verify_order_stream(p, 4)
            self.assertFalse(I.verify_order_stream(p, 4, require_complete=False)['complete'])

    def test_histogram_quantiles_and_lie(self):
        bins = [0] * 39902
        bins[1], bins[10001] = 95, 5
        value = dict(bins_counts=bins, operations=100, max_ns_exact=10_000_001,
                     p50_ns_upper_bound=1000, p95_ns_upper_bound=1000,
                     p99_ns_upper_bound=10_100_000)
        self.assertEqual(I.verify_histogram(value)['operations'], 100)
        value['p95_ns_upper_bound'] = 10_100_000
        with self.assertRaises(ValueError):
            I.verify_histogram(value)


if __name__ == '__main__':
    unittest.main()
