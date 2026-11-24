"""Small synthetic format tests only; these are not evidence of real policy records."""
import hashlib
import struct
import unittest

from verification.sharingan_real.reference import (
    VerifiedRanges, decode_key, parse_header, verify_native,
)


def synthetic():
    # 70 keys exercise the second 64-record base group and variable action counts.
    keys = [(1 << 62) + 2 * i + 1 for i in range(70)]
    qs = [bytes([255]) if i % 2 else bytes([51, 76, 128]) for i in range(70)]
    offsets = [4096, 8192, 12288, 16384, 20480]
    blob = b''.join(qs)
    size = offsets[-1] + len(blob)
    data = bytearray(size)
    data[:8] = b'PLCP1\0\0\0'
    struct.pack_into('<14Q', data, 8, 70, 2, len(blob), *offsets, 70, 0, 0, 0, 0, size)
    struct.pack_into('<5Q', data, offsets[0], 0, 0, 70, 70, 70)
    struct.pack_into('<70Q', data, offsets[1], *keys)
    data[offsets[2]:offsets[2]+70] = bytes(map(len, qs))
    struct.pack_into('<2Q', data, offsets[3], 0, sum(map(len, qs[:64])))
    data[offsets[4]:] = blob
    return data, keys, qs


class ReferenceTests(unittest.TestCase):
    def test_header_and_second_group(self):
        data, keys, qs = synthetic()
        h = parse_header(data[:4096], len(data))
        reads = []
        def reader(o, n):
            reads.append((o, n))
            return bytes(data[o:o+n])
        result = decode_key(h, keys[68], reader, expected_actions=3)
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['index'], 68)
        self.assertEqual(result['u8_weights'], list(qs[68]))
        self.assertEqual(result['record_offset'], 20480 + sum(map(len, qs[:68])))
        self.assertAlmostEqual(sum(result['normalized_action_probs']), 1)
        self.assertEqual(result['read_ranges'], [{'offset':o, 'length':n,
            'sha256':hashlib.sha256(data[o:o+n]).hexdigest()} for o,n in reads])
        verify_native(result, 68, list(qs[68]))
        with self.assertRaises(ValueError):
            verify_native(result, 67, list(qs[68]))

    def test_absent_and_action_mismatch(self):
        data, keys, qs = synthetic()
        h = parse_header(data[:4096])
        read = lambda o,n: bytes(data[o:o+n])
        absent = decode_key(h, keys[-1]+1, read)
        self.assertEqual(absent['status'], 'absent')
        verify_native(absent, None, None)
        mismatch = decode_key(h, keys[0], read, expected_actions=2)
        self.assertEqual(mismatch['status'], 'action_count_mismatch')
        self.assertIsNone(mismatch['normalized_action_probs'])

    def test_float32_arena_normalization(self):
        data, keys, _ = synthetic()
        result = decode_key(parse_header(data[:4096]), keys[0], lambda o,n: bytes(data[o:o+n]))
        f32 = lambda x: struct.unpack('<f', struct.pack('<f', x))[0]
        weights = [f32(v * f32(1/255)) for v in (51,76,128)]
        self.assertEqual(result['compact_f32_weights'], weights)
        self.assertEqual(result['normalized_action_probs'], [v/sum(weights) for v in weights])

    def test_binary_probe_matches_bucket_decode_and_short_reads_fail(self):
        data, keys, qs = synthetic()
        h = parse_header(data[:4096])
        for index in (0, 31, 64, 69):
            result = decode_key(h, keys[index], lambda o,n: bytes(data[o:o+n]), max_bucket_keys=1)
            self.assertEqual((result['index'], result['u8_weights']), (index, list(qs[index])))
            self.assertTrue(all(r['length'] <= 64 for r in result['read_ranges']))
        with self.assertRaises(ValueError):
            decode_key(h, keys[0], lambda o,n: b'')

    def test_positive_non255_mass_is_flagged_with_original_bytes(self):
        data, keys, _ = synthetic()
        data[20480:20483] = bytes([1, 2, 3])
        result = decode_key(parse_header(data[:4096]), keys[0], lambda o,n: bytes(data[o:o+n]))
        self.assertFalse(result['valid_quantized_mass'])
        self.assertEqual(result['weight_sum'], 6)
        self.assertEqual(result['u8_weights'], [1,2,3])
        self.assertAlmostEqual(sum(result['normalized_action_probs']), 1)

    def test_zero_mass_and_empty_never_fabricate_policy(self):
        data, keys, _ = synthetic()
        data[20480:20483] = b'\0\0\0'
        h = parse_header(data[:4096])
        result = decode_key(h, keys[0], lambda o,n: bytes(data[o:o+n]))
        self.assertEqual(result['status'], 'zero_mass')
        self.assertIsNone(result['normalized_action_probs'])
        data[12288] = 0
        result = decode_key(h, keys[0], lambda o,n: bytes(data[o:o+n]))
        self.assertEqual(result['status'], 'empty_record')

    def test_header_bounds_and_corrupt_directory(self):
        data, keys, _ = synthetic()
        with self.assertRaises(ValueError):
            parse_header(data[:4096], len(data)-1)
        bad = bytearray(data[:4096]); struct.pack_into('<Q', bad, 32, 4097)
        with self.assertRaises(ValueError):
            parse_header(bad)
        struct.pack_into('<Q', data, 4096+16, 71)
        with self.assertRaises(ValueError):
            decode_key(parse_header(data[:4096]), keys[0], lambda o,n: bytes(data[o:o+n]))

    def test_verified_fragments_refuse_holes_hashes_conflicts(self):
        v = VerifiedRanges(100)
        v.add(10, b'abcd', sha256=hashlib.sha256(b'abcd').hexdigest())
        v.add(14, b'ef', sha256=hashlib.sha256(b'ef').hexdigest())
        self.assertEqual(v.read(11, 5), b'bcdef')
        with self.assertRaises(ValueError): v.read(9, 2)
        with self.assertRaises(ValueError): v.read(15, 2)
        with self.assertRaises(ValueError): v.add(12, b'xx', sha256=hashlib.sha256(b'xx').hexdigest())
        with self.assertRaises(ValueError): v.add(20, b'xx', sha256='0'*64)
        with self.assertRaises(ValueError): v.add(99, b'xx', sha256=hashlib.sha256(b'xx').hexdigest())


if __name__ == '__main__':
    unittest.main()
