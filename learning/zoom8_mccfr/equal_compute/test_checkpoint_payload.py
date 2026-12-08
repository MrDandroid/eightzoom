"""Verify the queue delegates compressed integrity checks and requires a positive receipt."""
from pathlib import Path
from subprocess import CompletedProcess
import tempfile
import unittest
from unittest.mock import patch

from checkpoint_payload import verify_encoded_checkpoint


class VerifyEncodedTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.native = self.path / "native"

    def test_raw_uses_original_validation(self):
        with patch("checkpoint_payload.subprocess.run") as run:
            self.assertFalse(verify_encoded_checkpoint(self.path, {"checkpoint_sha256": "a"}, None))
            run.assert_not_called()

    def test_declaration_invokes_exact_verifier(self):
        with patch("checkpoint_payload.subprocess.run",
                   return_value=CompletedProcess([], 0, b'{"verified":true}', b"")) as run:
            self.assertTrue(verify_encoded_checkpoint(self.path, {"checkpoint_encoding": "zstd-1"}, self.native))
        self.assertEqual(run.call_args.args[0], [self.native, "verify-checkpoint", self.path])

    def test_unclaimed_file_and_partial_metadata_cannot_bypass(self):
        for marker in [{"checkpoint_storage_bytes": 12}, {"checkpoint_encoding": "future"}]:
            with self.subTest(marker=marker), self.assertRaisesRegex(ValueError, "verify-checkpoint"):
                verify_encoded_checkpoint(self.path, marker, None)
        (self.path / "blueprint.bin.zst").touch()
        with self.assertRaisesRegex(ValueError, "verify-checkpoint"):
            verify_encoded_checkpoint(self.path, {}, None)

    def test_bad_native_result_rejected(self):
        for status, stdout in [(1, b""), (0, b"usage"), (0, b'{"verified":false}'), (0, b'{"verified":1}')]:
            with self.subTest(status=status, stdout=stdout), patch("checkpoint_payload.subprocess.run",
                    return_value=CompletedProcess([], status, stdout, b"decode error")), self.assertRaises(ValueError):
                verify_encoded_checkpoint(self.path, {"checkpoint_encoding": "zstd-1"}, self.native)
        with self.assertRaisesRegex(ValueError, "无法运行"):
            verify_encoded_checkpoint(self.path, {"checkpoint_encoding": "zstd-1"}, self.native)
