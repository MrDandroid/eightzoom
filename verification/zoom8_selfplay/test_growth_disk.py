import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
from . import growth_disk as d

class DiskChecks(unittest.TestCase):
    def test_allocated_accounting_deduplicates_hardlinks(self):
        base=Path('E:/eightzoom/outputs/zoom8-test-temp');base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as folder:
            root=Path(folder);p=root/'a';p.write_bytes(b'abcdef');(root/'b').hardlink_to(p)
            with patch.object(d,'allocation_bytes',return_value=4):
                self.assertEqual(d.allocated_tree(root),4)
    def test_windows_allocation_matches_small_real_file(self):
        base=Path('E:/eightzoom/outputs/zoom8-test-temp');base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as folder:
            p=Path(folder)/'a';p.write_bytes(bytes(8192))
            self.assertGreater(d.allocation_bytes(p),0)
    def test_missing_allocation_fails_closed(self):
        with self.assertRaises(OSError):d.allocation_bytes(Path('E:/eightzoom/outputs/definitely-absent-allocation-record'))
    def test_uncompressed_single_byte_charges_allocated_cluster(self):
        base=Path('E:/eightzoom/outputs/zoom8-test-temp');base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as folder:
            p=Path(folder)/'tiny';p.write_bytes(b'x')
            self.assertGreater(d.allocation_bytes(p),1)
    def test_missing_tree_cannot_be_charged_as_zero(self):
        with self.assertRaises(OSError):d.allocated_tree(Path('E:/eightzoom/outputs/definitely-absent-allocation-record'))
    def test_new_checkpoint_files_inherit_transparent_compression(self):
        base=Path('E:/eightzoom/outputs/zoom8-test-temp');base.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as folder:
            root=Path(folder);d.mark_inheritable(root)
            child=root/'checkpoint';child.mkdir();p=child/'raw.bin';payload=bytes(1<<20);p.write_bytes(payload)
            self.assertEqual(p.read_bytes(),payload)
            self.assertLess(d.allocation_bytes(p),p.stat().st_size)

if __name__=='__main__':unittest.main()
