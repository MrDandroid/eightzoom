"""Tiny raw PLBP4 fixtures; never loads production checkpoints or trains."""
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

from . import verify_density


class DensityVerification(unittest.TestCase):
    def fixture(self, root, name, values=None, records=None, snapshot=b'same snapshot'):
        directory = root / name
        directory.mkdir()
        records = records or [(101, 0, 2, 1), (202, 4, 2, 0), (303, 6, 1, 1)]
        values = values or [4, -2, 1, 0, 9, -1, 5, 2]
        raw = directory / 'blueprint.bin'
        raw.write_bytes(struct.pack('<8sQQ', b'PLBP4\0\0\0', 3, 8)
                        + b''.join(struct.pack('<QQBB', *r) for r in records)
                        + struct.pack('<8i', *values))
        snap = directory / 'snapshots.sum'
        snap.write_bytes(snapshot)
        marker = dict(checkpoint_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                      snapshot_sha256=hashlib.sha256(snapshot).hexdigest())
        (directory / 'complete.json').write_text(json.dumps(marker))
        return directory

    def test_only_phi_changes_pass_and_report_support(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            root_key = verify_density.infoset_key(verify_density.ROOT_HISTORY, 0)
            records = [(root_key, 0, 2, 1), (202, 4, 2, 0), (303, 6, 1, 1)]
            a = self.fixture(root, 'a', records=records)
            b = self.fixture(root, 'b', records=records, values=[4, -2, 3, 1, 9, -1, 5, 2])
            result = verify_density.verify(a, b, record_chunk=1, arena_chunk=2)
            self.assertTrue(result['passed'])
            self.assertEqual(result['phi_slots'], 3)
            self.assertEqual(result['phi_changed_slots'], 2)
            self.assertTrue(result['phi_slotwise_b_ge_a'])
            self.assertEqual(result['phi_nonzero_slots_a'], 2)
            self.assertEqual(result['phi_nonzero_slots_b'], 3)
            self.assertEqual(result['phi_new_nonzero_slots'], 1)
            self.assertEqual(result['regret_sha256_a'], result['regret_sha256_b'])
            self.assertEqual(result['roots']['covered_buckets'], 1)
            self.assertEqual(result['roots']['buckets'][0]['bucket'], 0)
            self.assertEqual(result['roots']['a']['phi_total'], 1)
            self.assertEqual(result['roots']['b']['phi_total'], 4)

    def test_regret_difference_rejected_after_valid_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = self.fixture(root, 'a')
            b = self.fixture(root, 'b', values=[5, -2, 1, 0, 9, -1, 5, 2])
            with self.assertRaisesRegex(AssertionError, 'current-regret bytes differ'):
                verify_density.verify(a, b)

    def test_all_metadata_fields_and_record_order_are_compared(self):
        original = [(101, 0, 2, 1), (202, 4, 2, 0), (303, 6, 1, 1)]
        variants = [[(102, 0, 2, 1), *original[1:]],
                    [(101, 1, 2, 1), *original[1:]],
                    [(101, 0, 1, 1), *original[1:]],
                    [(101, 0, 2, 0), *original[1:]], list(reversed(original))]
        for variant in variants:
            with self.subTest(records=variant), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                a = self.fixture(root, 'a')
                b = self.fixture(root, 'b', records=variant)
                with self.assertRaisesRegex(AssertionError, 'index metadata/order differs'):
                    verify_density.verify(a, b)

    def test_snapshot_difference_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = self.fixture(root, 'a')
            b = self.fixture(root, 'b', snapshot=b'different snapshot')
            with self.assertRaisesRegex(AssertionError, 'snapshot SHA256 differs'):
                verify_density.verify(a, b)

    def test_checkpoint_manifest_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = self.fixture(root, 'a')
            b = self.fixture(root, 'b')
            with (b / 'blueprint.bin').open('r+b') as f:
                f.seek(-1, 2)
                f.write(b'!')
            with self.assertRaisesRegex(AssertionError, 'committed checkpoint SHA256 mismatch'):
                verify_density.verify(a, b)


if __name__ == '__main__':
    unittest.main()
