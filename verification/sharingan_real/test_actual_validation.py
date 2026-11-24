"""Guard tests for the offline real-data auditor, using tiny temporary pages."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from .actual_validation import PageReader, preflop_class, load_audit_rows


class ActualValidationTests(unittest.TestCase):
    def test_mode_selects_separate_inputs_and_drive_completion_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for mode in ('query','drive'):
                (root/f'{mode}-native.jsonl').write_text(json.dumps({'event':'result','id':mode})+'\n')
                (root/f'{mode}-independent.jsonl').write_text(json.dumps({'id':mode,'reference':{'key':mode}})+'\n')
            native, previous = load_audit_rows(root, 'query')
            self.assertEqual(native[0]['id'], 'query')
            self.assertEqual(previous, {'query':{'key':'query'}})
            with self.assertRaises(ValueError): load_audit_rows(root, 'drive')
            (root/'drive-result.json').write_text('{}')
            native, previous = load_audit_rows(root, 'drive')
            self.assertEqual(native[0]['id'], 'drive')
            self.assertEqual(previous, {'drive':{'key':'drive'}})
            with self.assertRaises(ValueError): load_audit_rows(root, 'invalid')

    def test_pages_fail_closed_on_holes_and_bad_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'real-pages').mkdir()
            data = bytes(range(256))*16
            manifest = {'global_offset':4096, 'part':0, 'part_offset':4096,
                        'length':4096, 'sha256':hashlib.sha256(data).hexdigest()}
            (root/'page-provenance.jsonl').write_text(json.dumps(manifest)+'\n')
            page = root/'real-pages'/'4096.bin'
            page.write_bytes(data)
            reader = PageReader(root, 12288)
            self.assertEqual(reader.read(4100,4), bytes([4,5,6,7]))
            with self.assertRaises(ValueError): reader.read(4095,2)
            with self.assertRaises(ValueError): reader.read(8191,2)
            page.write_bytes(b'x'*4096)
            with self.assertRaises(ValueError): PageReader(root,12288).read(4096,1)

    def test_preflop_lossless_ranges_and_suit_categories(self):
        self.assertEqual(preflop_class([48,49]), 12)
        self.assertEqual(preflop_class([48,44]), 90)
        self.assertEqual(preflop_class([48,45]), 168)
        classes = {preflop_class([a,b]) for a in range(52) for b in range(a+1,52)}
        self.assertEqual(classes, set(range(169)))


if __name__ == '__main__':
    unittest.main()
