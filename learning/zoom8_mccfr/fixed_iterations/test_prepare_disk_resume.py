import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from prepare_disk_resume import prepare


class PrepareDiskResumeTests(unittest.TestCase):
    def fixture(self, directory, encoded):
        run = Path(directory) / "origin"
        ck = run / "checkpoint-12"
        ck.mkdir(parents=True)

        def write(path, data):
            path.write_bytes(data)
            return hashlib.sha256(data).hexdigest()

        cfg = dict(format="zoom8-mixed-depth-v7", seed=11, schedule={"avg_after": 6}, snapshot_every=6)
        cfg_hash = write(run / "config.json", json.dumps(cfg).encode())
        mark = dict(iteration=12, rules=cfg["format"], seed=11, v7_checkpoint_schema=1,
                    full=False, collisions=0, config_sha256=cfg_hash)
        for name, field in [("v7-street-stats.bin", "street_stats_sha256"),
                            ("preflop-fill.bin", "preflop_fill_sha256"),
                            ("snapshots.sum", "snapshot_sha256")]:
            mark[field] = write(ck / name, name.encode())
        if encoded:
            # The native codec is covered separately. Check exactly what the private copy transfers.
            mark.update(checkpoint_encoding="zstd-1", checkpoint_sha256=hashlib.sha256(b"logical").hexdigest(),
                        checkpoint_storage_sha256=write(ck / "blueprint.bin.zst", b"stored"))
        else:
            mark["checkpoint_sha256"] = write(ck / "blueprint.bin", b"logical")
        write(ck / "complete.json", json.dumps(mark).encode())
        return ck

    def test_raw_private_copy_uses_existing_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            source = self.fixture(directory, False)
            out = Path(directory) / "copy"
            with patch("prepare_disk_resume.shutil.disk_usage") as usage:
                usage.return_value.free = 1 << 40
                prepare(source, out, 24)
            for f in source.iterdir():
                self.assertEqual(f.read_bytes(), (out / source.name / f.name).read_bytes())

    def test_encoded_private_copy_verifies_source_and_copied_storage(self):
        with tempfile.TemporaryDirectory() as directory:
            source = self.fixture(directory, True)
            out = Path(directory) / "copy"
            with self.assertRaisesRegex(ValueError, "verify-checkpoint"):
                prepare(source, out, 24)
            self.assertFalse(out.exists())
            with patch("prepare_disk_resume.verify_encoded_checkpoint", return_value=True) as verify, \
                    patch("prepare_disk_resume.shutil.disk_usage") as usage:
                usage.return_value.free = 1 << 40
                prepare(source, out, 24, native="native")
                verify.assert_called_once_with(source, json.loads((source / "complete.json").read_bytes()), "native")
                for f in source.iterdir():
                    self.assertEqual(f.read_bytes(), (out / source.name / f.name).read_bytes())
                self.assertFalse((out / source.name / "blueprint.bin").exists())
                (source / "blueprint.bin.zst").write_bytes(b"changed after verification")
                rejected = Path(directory) / "rejected"
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    prepare(source, rejected, 24, native="native")
                self.assertFalse(rejected.exists())
