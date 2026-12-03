"""Portable Release bundle integrity and relocation checks on miniature package inputs."""
from pathlib import Path
import json
import shutil
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

from scripts import mixed_bundle as b


class MixedReleaseBundle(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.repo = self.base/"repo"
        self.bucket = self.base/"tiny-tables"
        self.bucket.mkdir()
        for name in b.BUCKET_HASHES:
            (self.bucket/name).write_text("fixture-"+name)
        expected = {n:b.sha_file(self.bucket/n) for n in b.BUCKET_HASHES}
        p = patch.object(b,"BUCKET_HASHES",expected)
        p.start()
        self.addCleanup(p.stop)
        caps=patch.object(b.subprocess,"run")
        self.native_call=caps.start()
        self.native_call.return_value.stdout=json.dumps({"mixed_depth_format":"zoom8-mixed-depth-v1"}).encode()
        self.addCleanup(caps.stop)
        for dest,relative in b.STATIC.items():
            path=self.repo/relative
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_text("fixture-"+dest)
        self.exe=self.base/"native.exe"
        contents=bytearray(512)
        contents[:2]=b"MZ"
        struct.pack_into("<I",contents,60,128)
        struct.pack_into("<4sH",contents,128,b"PE\x00\x00",0x8664)
        self.exe.write_bytes(contents)
        self.archive = self.base/"bundle.zip"

    def build(self):
        return b.build(self.exe,self.exe,self.bucket,self.archive,root=self.repo)

    def test_copy_archive_extract_verify_both(self):
        original=self.build()
        new=self.base/"copied"/"new name.zip"
        new.parent.mkdir()
        shutil.copyfile(self.archive,new)
        shutil.rmtree(self.repo)
        shutil.rmtree(self.bucket)
        self.assertEqual(b.verify(new)["sha256"],original["sha256"])
        extracted=new.parent/"other location"
        with zipfile.ZipFile(new) as z:z.extractall(extracted)
        result=b.verify(extracted)
        self.assertEqual(result["files"],original["files"])
        self.assertTrue((extracted/"tool"/"mixed_bundle.py").is_file())
        (extracted/"bin"/b.TRAINER).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"digest|size"):
            b.verify(extracted)

    def test_hash_missing_extra_traversal_and_no_overwrite(self):
        self.build()
        initial = self.archive.read_bytes()
        with self.assertRaises(FileExistsError):
            self.build()
        self.assertEqual(self.archive.read_bytes(),initial)
        with self.assertRaisesRegex(ValueError,"archive digest"):
            b.verify(self.archive,expected_sha="0"*64)
        with zipfile.ZipFile(self.archive,"a") as z:z.writestr("../outside",b"bad")
        with self.assertRaisesRegex(ValueError,"unexpected"):
            b.verify(self.archive)

    def test_wrong_or_missing_bucket_blocks_publication(self):
        (self.bucket/"flop.u16").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"bucket"):
            self.build()
        self.assertFalse(self.archive.exists())
        (self.bucket/"flop.u16").write_text("fixture-flop.u16")
        (self.bucket/"turn.u16").unlink()
        with self.assertRaises(FileNotFoundError):
            self.build()
        self.assertFalse(self.archive.exists())

    def test_bundle_without_judge_explicitly_declares_omission(self):
        result=b.build(self.exe,None,self.bucket,self.archive,root=self.repo)
        with zipfile.ZipFile(self.archive) as z:
            self.assertFalse(json.loads(z.read("manifest.json"))["native_judge"])
            self.assertNotIn("bin/"+b.JUDGE,z.namelist())
        self.assertEqual(b.verify(self.archive)["files"],result["files"])

    def test_v2_requires_native_profile_and_embeds_operator_switch(self):
        with self.assertRaisesRegex(ValueError,"trainer"):
            b.build(self.exe,self.exe,self.bucket,self.archive,root=self.repo,profile="v2")
        self.native_call.return_value.stdout=json.dumps({
            "mixed_depth_format":"zoom8-mixed-depth-v1",
            "mixed_depth_formats":["zoom8-mixed-depth-v1","zoom8-mixed-depth-v2"]
        }).encode()
        b.build(self.exe,self.exe,self.bucket,self.archive,root=self.repo,profile="v2")
        with zipfile.ZipFile(self.archive) as z:
            meta=json.loads(z.read(b.MANIFEST))
            readme=z.read("README.md").decode()
        self.assertEqual(meta["profile"],"zoom8-mixed-depth-v2")
        self.assertEqual(meta["trainer_profiles"],["zoom8-mixed-depth-v1","zoom8-mixed-depth-v2"])
        commands=[line for line in readme.splitlines() if "mixed_run.py train" in line]
        self.assertEqual(len(commands),2)
        self.assertTrue(all("--profile v2" in command for command in commands))
        self.assertIn("verify . --profile v2",readme)
        self.assertEqual(b.verify(self.archive,profile="v2")["profile"],meta["profile"])
        with self.assertRaisesRegex(ValueError,"profile"):
            b.verify(self.archive,profile="v1")

    def test_v1_without_capability_list_remains_verifiable_but_v2_does_not(self):
        self.build()
        legacy=self.base/"legacy"
        with zipfile.ZipFile(self.archive) as z:z.extractall(legacy)
        manifest=legacy/b.MANIFEST
        meta=json.loads(manifest.read_bytes())
        meta.pop("trainer_profiles")
        manifest.write_text(json.dumps(meta))
        self.assertEqual(b.verify(legacy,profile="v1")["profile"],"zoom8-mixed-depth-v1")
        meta["profile"]="zoom8-mixed-depth-v2"
        manifest.write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError,"trainer"):
            b.verify(legacy)


if __name__=="__main__":
    unittest.main()
