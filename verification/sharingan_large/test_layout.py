import tempfile
import os
import time
import unittest
from pathlib import Path
from . import layout as L


class LayoutTests(unittest.TestCase):
    def test_dense_maximal_and_real_probability_pressure(self):
        p = L.dense_plan('unused')
        self.assertEqual(p['file_bytes'], 40 * L.GIB)
        self.assertEqual(p['dir_bits'], 25)
        self.assertEqual(p['n'], p['groups'] * 64)
        self.assertGreater(p['groups'] * 4096, L.HOST_PHYSICAL_RAM)
        self.assertGreater(p['groups'] * 4096, 32 * L.GIB)
        self.assertLess(p['file_bytes'] - p['offsets'][4] - p['blob_len'], 4096)
        self.assertLess(p['n'], 1 << 30)
        L.validate_plan(p)
        with self.assertRaises(ValueError):
            q = dict(p, groups=p['groups']+1, n=p['n']+64, blob_len=p['blob_len']+4096)
            L.validate_plan(q)

    def test_sparse_addresses_and_no_accidental_creation(self):
        p = L.sparse_plan('unused')
        self.assertEqual(p['file_bytes'], 169906172488)
        self.assertEqual(p['offsets'], [4096, 4*L.GIB-4096, 32*L.GIB, 64*L.GIB, 128*L.GIB])
        self.assertEqual(L.group_base(p, 15)+4096, p['blob_len'])
        self.assertGreater(p['offsets'][1]+8*p['n'], 4*L.GIB)
        L.validate_plan(p)

    def test_small_roundtrip_and_corrupt_header_or_probability(self):
        with tempfile.TemporaryDirectory() as d:
            p = L.make_plan(Path(d)/'small', 128, 4, 'pressure')
            L.write_small_fixture(p)
            result = L.verify_file(p, [0, 31, 32, 63, 64, 127])
            self.assertEqual(result['verified_rows'], 6)
            actual = result['samples'][4]
            self.assertEqual(actual['row'],64)
            self.assertEqual(actual['key'],(64 << 34)|1)
            self.assertEqual(actual['na'],64)
            self.assertEqual(actual['base'],4096)
            self.assertEqual(actual['absolute_probability_offset'],p['offsets'][4]+4096)
            self.assertEqual(actual['dirlo'],0)
            self.assertEqual(actual['dirhi'],128)
            with open(p['path'],'rb') as f:
                f.seek(actual['absolute_probability_offset'])
                self.assertEqual(actual['qbytes'],list(f.read(64)))
            with open(p['path'], 'r+b') as f:
                f.seek(p['offsets'][4]+64); f.write(b'\xff')
            with self.assertRaises(ValueError): L.verify_file(p, [1])
            with open(p['path'], 'r+b') as f:
                f.seek(32); f.write((4097).to_bytes(8,'little'))
            with self.assertRaises(ValueError): L.verify_file(p, [0])

    def test_non_overlap_and_formula(self):
        p = L.make_plan('unused', 128, 4, 'pressure')
        p['offsets'][2] = p['offsets'][1]
        with self.assertRaises(ValueError): L.validate_plan(p)
        for row in [0, 31, 32, 63, 64, (1 << 29)-1]:
            q = L.expected_q(row)
            self.assertEqual(len(q), 64)
            self.assertEqual(sum(q), 255)
            self.assertEqual(q[7:], bytes(57))

    def test_reader_rejects_each_metadata_corruption_and_endianness(self):
        with tempfile.TemporaryDirectory() as d:
            for name,section,delta,replacement in [
                ('directory',0,8,(0).to_bytes(8,'little')),
                ('key',1,64*8,(1).to_bytes(8,'little')),
                ('action',2,64,b'\x3f'),
                ('base',3,8,(4097).to_bytes(8,'little')),
                ('endianness',None,8,(128).to_bytes(8,'big')),
            ]:
                with self.subTest(name=name):
                    p = L.make_plan(Path(d)/name,128,4)
                    L.write_small_fixture(p)
                    with open(p['path'],'r+b') as f:
                        f.seek((p['offsets'][section] if section is not None else 0)+delta)
                        f.write(replacement)
                    with self.assertRaises(ValueError): L.verify_file(p,[64])

    def test_sparse_scatter_formula_without_sparse_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = L.make_plan(Path(d)/'scatter',1024,4,'sparse')
            p['blob_len'] += 8192+72
            p['file_bytes'] = p['offsets'][4]+p['blob_len']
            L.write_small_fixture(p)
            self.assertEqual(L.verify_file(p,range(1024))['verified_rows'],1024)

    def test_bitmap_counts_and_invalid_tail(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d)/'bitmap'; f.write_bytes(b'\xff\x03')
            result = L.verify_trace_bitmap(f, 10)
            self.assertEqual(result['distinct_groups'], 10)
            self.assertEqual(result['distinct_probability_bytes'], 40960)
            f.write_bytes(b'\xff\x83')
            with self.assertRaises(ValueError): L.verify_trace_bitmap(f, 10)

    @unittest.skipUnless(os.name == 'nt', 'Windows sparse EOF API')
    def test_native_sparse_extension_above_4gib_allocates_under_1mb(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'owned-sparse-test'
            logical = 4*L.GIB+123
            start = time.monotonic()
            with path.open('xb') as f:
                L._set_sparse_length(f, logical)
                f.seek(0); f.write(b'header')
                f.seek(logical-4); f.write(b'tail')
                f.flush(); os.fsync(f.fileno())
            self.assertEqual(path.stat().st_size,logical)
            self.assertLess(L.physical_bytes(path),1_000_000)
            self.assertLess(time.monotonic()-start,10)
            with path.open('rb') as f:
                self.assertEqual(f.read(6),b'header')
                f.seek(4*L.GIB); self.assertEqual(f.read(16),bytes(16))
                f.seek(logical-4); self.assertEqual(f.read(4),b'tail')


if __name__ == '__main__': unittest.main()
