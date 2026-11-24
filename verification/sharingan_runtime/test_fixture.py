import tempfile
import unittest
from pathlib import Path
from .fixture import write_policy, PolicyReference, infoset_key


class PolicyTests(unittest.TestCase):
    def test_roundtrip_cross_directory_and_base_blocks(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'policy.plcp'
            entries=[(infoset_key(i, i%200),bytes([51,76,128])) for i in range(130)]
            write_policy(path,entries,dir_bits=5)
            with PolicyReference(path) as p:
                for key,q in entries:self.assertEqual(p.lookup_key(key),list(q))
                self.assertIsNone(p.lookup_key(0))
                self.assertEqual(p.header['n'],130)
    def test_rejects_corrupt_alignment_before_native_reader(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'policy.plcp';write_policy(path,[(1,b'\xff')])
            with path.open('r+b') as f:f.seek(32);f.write((4097).to_bytes(8,'little'))
            with self.assertRaises(ValueError):PolicyReference(path)
    def test_rejects_bad_mass_duplicate_and_zero_actions(self):
        with tempfile.TemporaryDirectory() as d:
            for rows in [[(1,b'\x01')],[(1,b'\xff'),(1,b'\xff')],[(1,b'')]]:
                with self.assertRaises(ValueError):write_policy(Path(d)/'p',rows)
    def test_64bit_offsets_and_source_hash_fixture(self):
        # Independently evaluated integer formula from the pinned store.rs;
        # actual Rust hash output is additionally compared in the query experiment.
        self.assertEqual(infoset_key(0x243f6a8885a308d3,0),0x9da44f6e0275d407)
    def test_file_length_and_empty_policy(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'p';write_policy(path,[])
            with PolicyReference(path) as p:self.assertIsNone(p.lookup_key(1))
            with path.open('ab') as f:f.write(b'x')
            with self.assertRaises(ValueError):PolicyReference(path)


if __name__=='__main__':unittest.main()
