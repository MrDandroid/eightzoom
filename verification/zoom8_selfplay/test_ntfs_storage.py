import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import subprocess
from . import ntfs_storage
from .campaign import sha


@unittest.skipUnless(os.name=='nt','Windows NTFS-specific integration')
class TransparentCompression(unittest.TestCase):
    def test_exact_bytes_and_path_survive_real_builtin_compression(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'checkpoint.bin'
            path.write_bytes((b'PLBP4'+bytes(4091))*4096)
            before=sha(path)
            result=ntfs_storage.compress_preserving(path,before,root)
            self.assertEqual(sha(path),before)
            self.assertEqual(result['logical_bytes_before'],result['logical_bytes_after'])
            self.assertLess(result['allocated_data_bytes_after'],result['allocated_data_bytes_before'])
            self.assertTrue(result['compressed_attribute_after'])
            self.assertEqual(result['sha256_after'],before)

    def test_bad_expected_hash_or_outside_scope_never_mutates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'checkpoint.bin';path.write_bytes(b'original')
            with self.assertRaises(AssertionError):ntfs_storage.compress_preserving(path,'0'*64,root)
            with self.assertRaises(AssertionError):ntfs_storage.compress_preserving(path,sha(path),root/'another')
            self.assertEqual(path.read_bytes(),b'original')

    def test_command_exceptions_still_verify_source_before_propagating(self):
        for error in (RuntimeError('executor failed'),subprocess.TimeoutExpired('compact',1)):
            with self.subTest(error=type(error).__name__),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);path=root/'checkpoint.bin';path.write_bytes(b'original')
                def fail(_):raise error
                with mock.patch.object(ntfs_storage,'sha',wraps=sha)as digest:
                    with self.assertRaises(type(error)):ntfs_storage.compress_preserving(path,sha(path),root,fail)
                    self.assertEqual(digest.call_count,2,'Must check content after a command exception')

    def test_corruption_is_detected_even_when_executor_also_raises(self):
        with tempfile.TemporaryDirectory()as tmp:
            root=Path(tmp);path=root/'checkpoint.bin';path.write_bytes(b'original')
            def fail(_):path.write_bytes(b'changed!');raise RuntimeError('executor failed')
            with self.assertRaisesRegex(AssertionError,'logical source bytes changed'):
                ntfs_storage.compress_preserving(path,sha(path),root,fail)


if __name__=='__main__':unittest.main()
